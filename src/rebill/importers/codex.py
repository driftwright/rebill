"""Codex CLI rollout logs (``~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl``).

Codex records usage in ``event_msg`` lines of type ``token_count``. Each carries
the running ``total_token_usage`` and, when known, the ``last_token_usage`` of the
request that just finished. The same event is often written more than once with
an unchanged total, so a frame is only counted when the running total moved.

OpenAI's ``input_tokens`` already includes ``cached_input_tokens`` and, on models
that bill prompt-cache writes, ``cache_write_input_tokens``; we split both out so
uncached input, cache reads and cache writes stay disjoint. The rollout doesn't
record the write lifetime Codex asked for, so writes are taken as OpenAI's
default 30-minute ones. Whether ``output_tokens`` includes
``reasoning_output_tokens`` is decided per frame from ``total_tokens``.

The service tier is not on each request. Codex writes the thread's settings in
``thread_settings_applied`` events (``service_tier`` is ``"priority"`` in fast
mode, ``"flex"`` in flex mode, absent for standard), and every request after one
is billed in that mode until the next. It is the tier Codex asked for; the
rollout doesn't say which tier OpenAI actually served.

Tool outputs (``function_call_output`` and friends in ``response_item`` lines) are
sized and attached to the next request, which is the one that carried them in.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from rebill.importers import Loaded
from rebill.importers._common import (
    as_int,
    estimate_tokens,
    iter_jsonl_files,
    openai_mode,
    parse_time,
    read_jsonl,
    text_of,
)
from rebill.model import STANDARD, Session, Turn, Usage

AGENT = "codex"
_FIELDS = (
    "input_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "output_tokens",
    "reasoning_output_tokens",
)
DEFAULT_WRITE_TTL = "30m"  # OpenAI's default prompt_cache_options.ttl


def default_paths() -> list[Path]:
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    return [p for p in (home / "sessions", home / "archived_sessions") if p.is_dir()]


def _counts(raw: Any) -> dict[str, int] | None:
    if not isinstance(raw, Mapping):
        return None
    counts = {k: as_int(raw.get(k)) for k in (*_FIELDS, "total_tokens")}
    return counts if any(counts.values()) else None


def _usage(c: Mapping[str, int]) -> Usage:
    cached = min(c["cached_input_tokens"], c["input_tokens"])
    writes = min(c["cache_write_input_tokens"], c["input_tokens"] - cached)
    output, reasoning = c["output_tokens"], c["reasoning_output_tokens"]
    if reasoning and c["total_tokens"] == c["input_tokens"] + output + reasoning:
        output += reasoning  # this frame reported reasoning separately from output
    return Usage(
        input=c["input_tokens"] - cached - writes,
        cache_read=cached,
        cache_writes={DEFAULT_WRITE_TTL: writes},
        output=output,
        reasoning=min(reasoning, output),
    )


_TOOL_OUTPUTS = ("function_call_output", "custom_tool_call_output", "local_shell_call_output")


def _tool_output_text(payload: Mapping[str, Any]) -> str:
    """The text a tool returned. Older rollouts JSON-encode ``{"output": ..., "metadata": ...}``."""
    output = payload.get("output")
    if isinstance(output, str):
        try:
            decoded = json.loads(output)
        except json.JSONDecodeError:
            return output
        if isinstance(decoded, dict) and isinstance(decoded.get("output"), str):
            return decoded["output"]
        return output
    if isinstance(output, Mapping) and isinstance(output.get("content"), (str, list)):
        return text_of(output["content"])
    return text_of(output)


def _delta(now: Mapping[str, int], before: Mapping[str, int] | None) -> dict[str, int]:
    before = before or {}
    return {k: max(now[k] - before.get(k, 0), 0) for k in now}


def load_file(path: Path) -> Loaded:
    result = Loaded(files=1)
    session = Session(id=path.stem, agent=AGENT, sources=[str(path)])
    model = "unknown"
    provider = "openai"
    mode = STANDARD
    previous_total: dict[str, int] | None = None
    pending: list[int] = []  # tool outputs since the last request; they go into the next one

    for _, rec in read_jsonl(path):
        if rec is None:
            result.malformed_lines += 1
            continue
        kind = rec.get("type")
        payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else {}
        if kind == "session_meta" or (kind is None and "id" in rec and "instructions" in rec):
            meta = payload or rec
            session.id = str(meta.get("id") or session.id)
            session.cwd = meta.get("cwd") or session.cwd
            provider = meta.get("model_provider") or provider
            model = meta.get("model") or model
        elif kind == "response_item" and payload.get("type") in _TOOL_OUTPUTS:
            pending.append(estimate_tokens(_tool_output_text(payload)))
        elif kind == "turn_context":
            model = payload.get("model") or model
            session.cwd = session.cwd or payload.get("cwd")
        elif kind == "event_msg" and payload.get("type") == "thread_settings_applied":
            settings = payload.get("thread_settings")
            if isinstance(settings, Mapping):
                mode = openai_mode(settings.get("service_tier"))
                model = settings.get("model") or model
        elif kind == "event_msg" and payload.get("type") == "token_count":
            info = payload.get("info")
            if not isinstance(info, Mapping):
                continue
            total = _counts(info.get("total_token_usage"))
            last = _counts(info.get("last_token_usage"))
            if total is not None and total == previous_total:
                result.duplicate_records += 1
                continue
            counts = (
                last if last is not None else (_delta(total, previous_total) if total else None)
            )
            if total is not None:
                previous_total = total
            if counts is None:
                continue
            session.turns.append(
                Turn(
                    id=f"{session.id}:{len(session.turns) + 1}",
                    model=model,
                    usage=_usage(counts),
                    timestamp=parse_time(rec.get("timestamp")),
                    provider=provider,
                    tool_results=tuple(pending),
                    mode=mode,
                )
            )
            pending = []
    if session.turns:
        # Turn ids were minted before session_meta may have renamed the session.
        session.turns = [replace(t, id=f"{session.id}:{i}") for i, t in enumerate(session.turns, 1)]
        result.sessions.append(session)
    return result


def load(paths: Iterable[str | Path] | None = None) -> Loaded:
    """Read Codex rollouts from files or directories (default: ``$CODEX_HOME/sessions``)."""
    result = Loaded()
    for path in iter_jsonl_files(default_paths() if paths is None else paths):
        result.extend(load_file(path))
    result.sessions.sort(key=lambda s: (s.started is None, s.started or 0, s.id))
    return result
