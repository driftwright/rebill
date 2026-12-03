"""Request logs written by :mod:`rebill.record` around Anthropic, OpenAI or Google SDK calls.

Each line keeps the provider's raw ``usage``, so this reader applies each
provider's own rules: Anthropic's buckets are already disjoint; OpenAI's
``input_tokens`` (``prompt_tokens`` on Chat Completions) includes cached reads
and cache writes; Google's ``prompt_token_count`` includes cached tokens and
leaves out thinking tokens. The service tier is the one the provider reports
having served. Requests are grouped into sessions by the ``session`` they were
logged with (the file name when none was given).
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from rebill.importers import Loaded, claude_code, gemini_cli
from rebill.importers._common import (
    anthropic_mode,
    as_int,
    geo_of,
    iter_jsonl_files,
    openai_mode,
    parse_time,
    read_jsonl,
)
from rebill.model import STANDARD, Session, Turn, Usage
from rebill.record import default_dir, provider_of

AGENT = "sdk"


def default_paths() -> list[Path]:
    """``$REBILL_LOG`` when set, plus ``~/.rebill/requests``, whichever exist."""
    found = [Path(os.environ["REBILL_LOG"]).expanduser()] if os.environ.get("REBILL_LOG") else []
    found.append(default_dir())
    return [p for p in found if p.exists()]


def _details(raw: Mapping[str, Any], *names: str) -> Mapping[str, Any]:
    for name in names:
        value = raw.get(name)
        if isinstance(value, Mapping):
            return value
    return {}


def openai_usage(raw: Mapping[str, Any]) -> Usage:
    """Responses API or Chat Completions ``usage`` as disjoint buckets."""
    prompt = as_int(raw.get("input_tokens", raw.get("prompt_tokens")))
    inp = _details(raw, "input_tokens_details", "prompt_tokens_details")
    out = _details(raw, "output_tokens_details", "completion_tokens_details")
    cached = min(as_int(inp.get("cached_tokens")), prompt)
    writes_total = min(as_int(inp.get("cache_write_tokens")), prompt - cached)
    by_ttl = _details(inp, "cache_write_tokens_details")
    writes = {
        "30m": as_int(by_ttl.get("ttl_30m_tokens")),
        "12h": as_int(by_ttl.get("ttl_12h_tokens")),
    }
    if sum(writes.values()) != writes_total:
        writes = {"30m": writes_total}  # no lifetime split: OpenAI's default is 30 minutes
    output = as_int(raw.get("output_tokens", raw.get("completion_tokens")))
    return Usage(
        input=prompt - cached - writes_total,
        cache_read=cached,
        cache_writes=writes,
        output=output,
        reasoning=min(as_int(out.get("reasoning_tokens")), output),
    )


def google_usage(raw: Mapping[str, Any]) -> Usage:
    """``usage_metadata`` (snake or camel case) as disjoint buckets."""

    def pick(snake: str, camel: str) -> int:
        return as_int(raw.get(snake, raw.get(camel)))

    return gemini_cli._usage(
        {
            "input": pick("prompt_token_count", "promptTokenCount"),
            "cached": pick("cached_content_token_count", "cachedContentTokenCount"),
            "output": pick("candidates_token_count", "candidatesTokenCount"),
            "thoughts": pick("thoughts_token_count", "thoughtsTokenCount"),
            "tool": pick("tool_use_prompt_token_count", "toolUsePromptTokenCount"),
            "total": pick("total_token_count", "totalTokenCount"),
        }
    )


def _turn(rec: Mapping[str, Any], fallback_id: str) -> Turn | None:
    usage = rec.get("usage")
    if not isinstance(usage, Mapping):
        return None
    provider = rec.get("provider") or provider_of(usage)
    mode, geo = STANDARD, None
    if provider == "anthropic":
        parsed = claude_code._usage(dict(usage))
        mode = anthropic_mode(usage.get("service_tier"), usage.get("speed"))
        geo = geo_of(usage.get("inference_geo"))
    elif provider == "openai":
        parsed = openai_usage(usage)
        mode = openai_mode(rec.get("service_tier"))
    elif provider == "google":
        parsed = google_usage(usage)
    else:
        return None
    return Turn(
        id=str(rec.get("id") or fallback_id),
        model=str(rec.get("model") or "unknown"),
        usage=parsed,
        timestamp=parse_time(rec.get("ts")),
        provider=provider,
        sidechain=str(rec.get("thread") or "main") != "main",
        thread=str(rec.get("thread") or "main"),
        mode=mode,
        geo=geo,
    )


def load(paths: Iterable[str | Path] | None = None) -> Loaded:
    """Read request logs from files or directories (default: ``~/.rebill/requests``)."""
    files = list(iter_jsonl_files(default_paths() if paths is None else paths))
    result = Loaded(files=len(files))
    sessions: dict[str, Session] = {}
    seen: dict[str, set[str]] = {}
    for path in files:
        for n, rec in read_jsonl(path):
            if rec is None:
                result.malformed_lines += 1
                continue
            if "rebill_log" not in rec:
                continue
            turn = _turn(rec, f"{path.stem}:{n}")
            if turn is None:
                result.warnings.append(f"{path}:{n}: no usage this reader understands; skipped")
                continue
            session_id = str(rec.get("session") or path.stem)
            session = sessions.setdefault(session_id, Session(id=session_id, agent=AGENT))
            if str(path) not in session.sources:
                session.sources.append(str(path))
            ids = seen.setdefault(session_id, set())
            if turn.id in ids:
                result.duplicate_records += 1
                continue
            ids.add(turn.id)
            session.turns.append(turn)
    for session in sessions.values():
        session.turns.sort(key=lambda t: (t.timestamp is None, t.timestamp or 0, t.id))
        result.sessions.append(session)
    result.sessions.sort(key=lambda s: (s.started is None, s.started or 0, s.id))
    return result
