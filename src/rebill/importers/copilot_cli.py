"""GitHub Copilot CLI session logs (``~/.copilot/session-state/<id>/events.jsonl``).

Copilot CLI does not persist per-request usage: ``assistant.usage`` events are
ephemeral. What it does write, since v0.0.422, is a ``session.shutdown`` event
whose ``modelMetrics`` hold the session's running totals per model (request
count, input, output, cache read and cache write tokens). Totals belong to the
session and carry over a resume, so the last shutdown in a session is the
whole session; earlier ones are superseded, not added.

``inputTokens`` already includes both cache counts; uncached input is what is
left after taking them out. When ``agentMetrics`` is present it splits the same
totals between the main conversation and named subagents.

Each per-model total becomes one record with ``Turn.requests`` set to its
request count. That is enough to bill it and to swap its model, but replays
that need request order (cache lifetime, compaction, tool-output caps) leave
these records as recorded. Copilot plans bill premium requests rather than
tokens; rebill prices the tokens at API list prices.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from rebill.importers import Loaded
from rebill.importers._common import as_int, parse_time, read_jsonl
from rebill.model import Session, Turn, Usage

AGENT = "copilot-cli"


def default_paths() -> list[Path]:
    home = Path(os.environ.get("COPILOT_HOME") or Path.home() / ".copilot")
    state = home / "session-state"
    return [state] if state.is_dir() else []


def event_files(paths: Iterable[str | Path]) -> Iterator[Path]:
    """``events*.jsonl`` journals (and legacy ``<id>.jsonl`` files) under the given paths."""
    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_file():
            yield path
        elif path.is_dir():
            yield from sorted(p for p in path.rglob("*.jsonl") if p.is_file())


def _usage(raw: Mapping[str, Any]) -> Usage:
    read = as_int(raw.get("cacheReadTokens"))
    write = as_int(raw.get("cacheWriteTokens"))
    output = as_int(raw.get("outputTokens"))
    return Usage(
        input=max(as_int(raw.get("inputTokens")) - read - write, 0),
        cache_read=read,
        # Copilot doesn't say how long its cache writes live; 5 minutes is the
        # default for Anthropic, the only provider here that bills writes.
        cache_writes={"5m": write},
        output=output,
        reasoning=min(as_int(raw.get("reasoningTokens")), output),
    )


def _turns(session_id: str, data: Mapping[str, Any], when) -> list[Turn]:
    agents = data.get("agentMetrics")
    if isinstance(agents, Mapping) and agents:
        groups = [(str(name), m.get("modelMetrics")) for name, m in agents.items()]
    else:
        groups = [("main", data.get("modelMetrics"))]
    turns = []
    for agent, metrics in groups:
        if not isinstance(metrics, Mapping):
            continue
        for model, metric in metrics.items():
            if not isinstance(metric, Mapping) or not isinstance(metric.get("usage"), Mapping):
                continue
            usage = _usage(metric["usage"])
            requests = metric.get("requests")
            count = as_int(requests.get("count")) if isinstance(requests, Mapping) else 0
            if not usage.total:
                continue
            turns.append(
                Turn(
                    id=f"{session_id}:{agent}:{model}",
                    model=str(model),
                    usage=usage,
                    timestamp=when,
                    sidechain=agent != "main",
                    thread="main" if agent == "main" else f"agent-{agent}",
                    requests=max(count, 1),
                )
            )
    return turns


def load(paths: Iterable[str | Path] | None = None) -> Loaded:
    """Read Copilot CLI event journals (default: ``$COPILOT_HOME/session-state``)."""
    files = list(event_files(default_paths() if paths is None else paths))
    result = Loaded(files=len(files))
    sessions: dict[str, Session] = {}
    last: dict[str, tuple[Any, Mapping[str, Any]]] = {}
    for path in files:
        session_id = path.parent.name if path.name.startswith("events") else path.stem
        for _, rec in read_jsonl(path):
            if rec is None:
                result.malformed_lines += 1
                continue
            data = rec.get("data") if isinstance(rec.get("data"), Mapping) else {}
            kind = rec.get("type")
            if kind == "session.start":
                session_id = str(data.get("sessionId") or session_id)
                session = sessions.setdefault(session_id, Session(id=session_id, agent=AGENT))
                context = data.get("context")
                if isinstance(context, Mapping) and isinstance(context.get("cwd"), str):
                    session.cwd = session.cwd or context["cwd"]
            elif kind == "session.shutdown":
                when = parse_time(rec.get("timestamp"))
                seen = last.get(session_id)
                if seen is not None:
                    result.duplicate_records += 1
                if seen is None or (when and (seen[0] is None or when >= seen[0])):
                    last[session_id] = (when, data)
            else:
                continue
            session = sessions.setdefault(session_id, Session(id=session_id, agent=AGENT))
            if str(path) not in session.sources:
                session.sources.append(str(path))
    for session_id, (when, data) in last.items():
        session = sessions[session_id]
        session.turns = _turns(session_id, data, when)
        if session.turns:
            result.sessions.append(session)
    result.sessions.sort(key=lambda s: (s.started is None, s.started or 0, s.id))
    return result
