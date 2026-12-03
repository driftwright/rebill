"""Claude Code session logs (``~/.claude/projects/<project>/<session>.jsonl``).

Claude Code writes one JSONL line per content block, so a single API response
with a thinking block, a text block and two tool calls appears as four
``assistant`` lines that share ``message.id`` and repeat the same ``usage``.
Summing every line overcounts by the number of blocks. We key requests by
``message.id`` (falling back to ``requestId``) and merge repeats field by field,
keeping the largest count, since streamed snapshots only ever grow.

Each ``usage`` also says how the request was served: ``speed`` (``"fast"`` under
``/fast``), ``service_tier`` and ``inference_geo`` (``"us"`` for US-only
inference). These set ``Turn.mode`` and ``Turn.geo``.

Subagent transcripts (``<session>/subagents/agent-*.jsonl``, or lines marked
``isSidechain``) carry the parent's ``sessionId`` and are folded into that
session with ``Turn.sidechain`` set.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

from rebill.importers import Loaded
from rebill.importers._common import (
    anthropic_mode,
    as_int,
    estimate_tokens,
    geo_of,
    iter_jsonl_files,
    parse_time,
    read_jsonl,
    text_of,
)
from rebill.model import STANDARD, Session, Turn, Usage

AGENT = "claude-code"
SYNTHETIC_MODEL = "<synthetic>"


def default_paths() -> list[Path]:
    roots = os.environ.get("CLAUDE_CONFIG_DIR")
    bases = [Path(p) for p in roots.split(",")] if roots else [Path.home() / ".claude"]
    return [b / "projects" for b in bases if (b / "projects").is_dir()]


def _usage(raw: dict[str, Any]) -> Usage:
    creation = raw.get("cache_creation")
    writes: dict[str, int] = {}
    if isinstance(creation, dict):
        writes["5m"] = as_int(creation.get("ephemeral_5m_input_tokens"))
        writes["1h"] = as_int(creation.get("ephemeral_1h_input_tokens"))
    total_writes = as_int(raw.get("cache_creation_input_tokens"))
    # Older logs only have the total; anything not broken down was a 5-minute write.
    if total_writes > sum(writes.values()):
        writes["5m"] = writes.get("5m", 0) + total_writes - sum(writes.values())
    return Usage(
        input=as_int(raw.get("input_tokens")),
        output=as_int(raw.get("output_tokens")),
        cache_read=as_int(raw.get("cache_read_input_tokens")),
        cache_writes=writes,
    )


def _tool_result_sizes(message: Any) -> list[int]:
    if not isinstance(message, dict) or not isinstance(message.get("content"), list):
        return []
    return [
        estimate_tokens(text_of(block.get("content")))
        for block in message["content"]
        if isinstance(block, dict) and block.get("type") == "tool_result"
    ]


def _writes(a: Usage, b: Usage) -> dict[str, int]:
    """Cache writes of repeated snapshots of one request, split by lifetime.

    A streamed line can carry only the flat ``cache_creation_input_tokens``,
    which is read as a 5-minute write, while the next line of the same message
    breaks the same tokens down (often all 1-hour). Taking the max per lifetime
    would count them twice, so the split comes from one snapshot: the one with
    the larger total, or on a tie the one that puts more in a longer lifetime.
    """

    def rank(u: Usage) -> tuple[int, int]:
        longer = sum(v for ttl, v in u.cache_writes.items() if ttl != "5m")
        return (u.cache_write, longer)

    return dict(max((a, b), key=rank).cache_writes)


def _merge(a: Usage, b: Usage) -> Usage:
    return Usage(
        input=max(a.input, b.input),
        output=max(a.output, b.output),
        cache_read=max(a.cache_read, b.cache_read),
        cache_writes=_writes(a, b),
        reasoning=max(a.reasoning, b.reasoning),
    )


def _oldest_first(files: Iterable[Path]) -> list[Path]:
    """Transcripts oldest first, so a fork is read after the session it copied.

    A forked or resumed session's file can begin with a copy of another session's
    lines. Billing each response where it first appears then puts the copied
    history in the original session. Ties fall back to the path order.
    """

    def key(path: Path) -> tuple[float, str]:
        try:
            return (path.stat().st_mtime, str(path))
        except OSError:
            return (0.0, str(path))

    return sorted(files, key=key)


def load(paths: Iterable[str | Path] | None = None) -> Loaded:
    """Read Claude Code transcripts from files or directories (default: local install)."""
    files = _oldest_first(iter_jsonl_files(default_paths() if paths is None else paths))
    result = Loaded(files=len(files))
    sessions: dict[str, Session] = {}
    turns: dict[str, dict[str, Turn]] = {}
    # Tool results seen since the last request, per (session, thread).
    pending: dict[tuple[str, str], list[int]] = {}
    # Where each response was first billed: a forked or resumed session's file can
    # start with a copy of another session's lines, same message.id and usage.
    owner: dict[str, str] = {}

    for path in files:
        is_subagent_file = path.parent.name == "subagents" or path.name.startswith("agent-")
        for _, rec in read_jsonl(path):
            if rec is None:
                result.malformed_lines += 1
                continue
            sidechain = bool(rec.get("isSidechain")) or is_subagent_file
            thread = "main"
            if sidechain:
                agent_id = rec.get("agentId")
                thread = f"agent-{agent_id}" if agent_id else path.stem
            session_id = str(rec.get("sessionId") or path.stem)
            if rec.get("type") == "user":
                sizes = _tool_result_sizes(rec.get("message"))
                if sizes:
                    pending.setdefault((session_id, thread), []).extend(sizes)
                continue
            if rec.get("type") != "assistant":
                continue
            msg = rec.get("message")
            if not isinstance(msg, dict) or not isinstance(msg.get("usage"), dict):
                continue
            model = msg.get("model") or "unknown"
            if model == SYNTHETIC_MODEL:
                continue
            key = str(msg.get("id") or rec.get("requestId") or rec.get("uuid") or "")
            if not key:
                result.warnings.append(f"{path}: assistant record without an id; skipped")
                continue

            session = sessions.get(session_id)
            if session is None:
                session = sessions[session_id] = Session(id=session_id, agent=AGENT)
                turns[session_id] = {}
            if session.cwd is None and isinstance(rec.get("cwd"), str):
                session.cwd = rec["cwd"]
            if str(path) not in session.sources:
                session.sources.append(str(path))

            cost = rec.get("costUSD")
            raw_usage = msg["usage"]
            turn = Turn(
                id=key,
                model=model,
                usage=_usage(raw_usage),
                timestamp=parse_time(rec.get("timestamp")),
                provider="anthropic",
                sidechain=sidechain,
                recorded_cost=float(cost) if isinstance(cost, (int, float)) else None,
                thread=thread,
                mode=anthropic_mode(raw_usage.get("service_tier"), raw_usage.get("speed")),
                geo=geo_of(raw_usage.get("inference_geo")),
            )
            first = owner.setdefault(key, session_id)
            if first != session_id:
                result.duplicate_records += 1
                session_id = first
            seen = turns[session_id].get(key)
            if seen is None:
                results = pending.pop((session_id, thread), [])
                turns[session_id][key] = replace(turn, tool_results=tuple(results))
                continue
            result.duplicate_records += 1
            turns[session_id][key] = replace(
                seen,
                usage=_merge(seen.usage, turn.usage),
                timestamp=seen.timestamp or turn.timestamp,
                sidechain=seen.sidechain or turn.sidechain,
                recorded_cost=seen.recorded_cost
                if seen.recorded_cost is not None
                else turn.recorded_cost,
                # Early streamed snapshots can lack the fields; keep whichever has them.
                mode=seen.mode if seen.mode != STANDARD else turn.mode,
                geo=seen.geo or turn.geo,
            )

    for session_id, session in sessions.items():
        session.turns = sorted(
            turns[session_id].values(),
            key=lambda t: (t.timestamp is None, t.timestamp or 0, t.id),
        )
        result.sessions.append(session)
    result.sessions.sort(key=lambda s: (s.started is None, s.started or 0, s.id))
    return result
