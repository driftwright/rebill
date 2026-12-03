"""OpenCode's local store (``~/.local/share/opencode``).

Recent OpenCode keeps sessions in ``opencode.db`` (tables ``session_v2`` and
``session_message``); earlier releases used a ``message`` table, and before that
one JSON file per message under ``storage/message/<session>/``. All three record
the same per-message shape::

    {"tokens": {"input", "output", "reasoning", "cache": {"read", "write"}}, "cost", ...}

``input`` excludes cache reads and writes, and ``reasoning`` is counted beside
``output`` rather than inside it, so the reader adds it to output. OpenCode also
stores its own ``cost`` per message, which ``rebill bill`` compares against.

Child sessions (spawned by the task tool) are folded into their root session
as sidechain turns.

Tool calls are stored as ``tool`` parts of the assistant message that made them;
their output enters the prompt of the *next* request in the same session, so
that is where the reader attaches their sizes.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rebill.importers import Loaded
from rebill.importers._common import as_int, estimate_tokens, text_of
from rebill.model import Session, Turn, Usage

AGENT = "opencode"


def default_paths() -> list[Path]:
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "opencode"
    found = [base / "opencode.db"] if (base / "opencode.db").is_file() else []
    if not found and (base / "storage" / "message").is_dir():
        found.append(base / "storage")
    return found


def _time(ms: Any) -> datetime | None:
    if isinstance(ms, (int, float)) and ms > 0:
        return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
    return None


def _turn(msg_id: str, data: Mapping[str, Any], sidechain: bool, thread: str) -> Turn | None:
    tokens = data.get("tokens")
    if not isinstance(tokens, Mapping):
        return None
    cache = tokens.get("cache") if isinstance(tokens.get("cache"), Mapping) else {}
    reasoning = as_int(tokens.get("reasoning"))
    usage = Usage(
        input=as_int(tokens.get("input")),
        output=as_int(tokens.get("output")) + reasoning,
        cache_read=as_int(cache.get("read")),
        cache_writes={"5m": as_int(cache.get("write"))},
        reasoning=reasoning,
    )
    if usage.total == 0:
        return None
    model_info = data.get("model") if isinstance(data.get("model"), Mapping) else {}
    model = model_info.get("id") or data.get("modelID") or "unknown"
    provider = model_info.get("providerID") or data.get("providerID")
    time = data.get("time") if isinstance(data.get("time"), Mapping) else {}
    cost = data.get("cost")
    return Turn(
        id=msg_id,
        model=str(model),
        usage=usage,
        timestamp=_time(time.get("created")),
        provider=provider,
        sidechain=sidechain,
        recorded_cost=float(cost) if isinstance(cost, (int, float)) and cost > 0 else None,
        thread=thread,
    )


def _part_size(raw: Any) -> int | None:
    try:
        data = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
    except json.JSONDecodeError:
        return None
    if not isinstance(data, Mapping) or data.get("type", "tool") != "tool":
        return None
    state = data.get("state")
    if not isinstance(state, Mapping):
        return None
    for key in ("output", "content", "error"):
        value = state.get(key)
        if isinstance(value, (str, list)):
            return estimate_tokens(text_of(value))
    return None


def _parts_db(con: sqlite3.Connection, tables: set[str]) -> dict[str, list[int]]:
    parts: dict[str, list[int]] = {}
    if "session_part" in tables:
        rows = con.execute(
            "select message_id, data from session_part where type = 'tool' order by ordinal"
        )
    elif "part" in tables and {"message_id", "data"} <= {
        r[1] for r in con.execute("pragma table_info(part)")
    }:
        rows = con.execute("select message_id, data from part")
    else:
        return parts
    for message_id, raw in rows:
        size = _part_size(raw)
        if size is not None:
            parts.setdefault(message_id, []).append(size)
    return parts


def _parts_storage(root: Path) -> dict[str, list[int]]:
    parts: dict[str, list[int]] = {}
    for file in sorted((root / "part").glob("*/*.json")):
        size = _part_size(file.read_text(encoding="utf-8", errors="replace"))
        if size is not None:
            parts.setdefault(file.parent.name, []).append(size)
    return parts


def _root(session_id: str, parents: Mapping[str, str | None]) -> str:
    seen = set()
    while parents.get(session_id) and session_id not in seen:
        seen.add(session_id)
        session_id = parents[session_id]  # type: ignore[assignment]
    return session_id


def _tables(con: sqlite3.Connection) -> set[str]:
    return {r[0] for r in con.execute("select name from sqlite_master where type='table'")}


def _rows_v2(con: sqlite3.Connection) -> Iterator[tuple[str, str, Any]]:
    yield from con.execute(
        "select id, session_id, data from session_message where type = 'assistant' order by seq"
    )


def _rows_legacy(con: sqlite3.Connection) -> Iterator[tuple[str, str, Any]]:
    yield from con.execute("select id, session_id, data from message")


def load_db(path: Path) -> Loaded:
    result = Loaded(files=1)
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = _tables(con)
        parents: dict[str, str | None] = {}
        dirs: dict[str, str] = {}
        if "session_v2" in tables:
            for sid, parent, directory in con.execute(
                "select id, parent_id, directory from session_v2"
            ):
                parents[sid], dirs[sid] = parent, directory
        elif "session" in tables:
            cols = {r[1] for r in con.execute("pragma table_info(session)")}
            if {"id", "parent_id", "directory"} <= cols:
                for sid, parent, directory in con.execute(
                    "select id, parent_id, directory from session"
                ):
                    parents[sid], dirs[sid] = parent, directory
        if "session_message" in tables:
            rows = _rows_v2(con)
        elif "message" in tables:
            rows = _rows_legacy(con)
        else:
            result.warnings.append(f"{path}: no OpenCode message table found")
            return result
        _collect(result, rows, parents, dirs, str(path), _parts_db(con, tables))
    finally:
        con.close()
    return result


def _iter_storage(root: Path) -> Iterator[tuple[str, str, Any]]:
    for file in sorted((root / "message").glob("*/*.json")):
        yield file.stem, file.parent.name, file.read_text(encoding="utf-8", errors="replace")


def load_storage(root: Path) -> Loaded:
    result = Loaded(files=1)
    parents: dict[str, str | None] = {}
    dirs: dict[str, str] = {}
    for info in (root / "session").glob("*/*.json"):
        try:
            doc = json.loads(info.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(doc, dict) and doc.get("id"):
            parents[doc["id"]] = doc.get("parentID")
            if doc.get("directory"):
                dirs[doc["id"]] = doc["directory"]
    _collect(result, _iter_storage(root), parents, dirs, str(root), _parts_storage(root))
    return result


def _collect(
    result: Loaded,
    rows: Iterable[tuple[str, str, Any]],
    parents: Mapping[str, str | None],
    dirs: Mapping[str, str],
    source: str,
    parts: Mapping[str, list[int]] | None = None,
) -> None:
    parts = parts or {}
    # Every assistant message per original session, in order, including ones with
    # no usage: their tool output still flows into the next request.
    threads: dict[str, list[tuple[float, int, str, Turn | None]]] = {}
    for order, (msg_id, session_id, raw) in enumerate(rows):
        try:
            data = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
        except json.JSONDecodeError:
            result.malformed_lines += 1
            continue
        if not isinstance(data, Mapping) or data.get("role", "assistant") != "assistant":
            continue
        root = _root(session_id, parents)
        child = root != session_id
        turn = _turn(str(msg_id), data, sidechain=child, thread=session_id if child else "main")
        time = data.get("time") if isinstance(data.get("time"), Mapping) else {}
        created = time.get("created") if isinstance(time.get("created"), (int, float)) else 0
        threads.setdefault(session_id, []).append((created, order, str(msg_id), turn))

    sessions: dict[str, Session] = {}
    for session_id, entries in threads.items():
        root = _root(session_id, parents)
        pending: list[int] = []
        for _, _, msg_id, turn in sorted(entries):
            if turn is not None:
                session = sessions.get(root)
                if session is None:
                    session = sessions[root] = Session(
                        id=root, agent=AGENT, cwd=dirs.get(root), sources=[source]
                    )
                session.turns.append(replace(turn, tool_results=tuple(pending)))
                pending = []
            pending.extend(parts.get(msg_id, ()))
    for session in sessions.values():
        session.turns.sort(key=lambda t: (t.timestamp is None, t.timestamp or 0, t.id))
        result.sessions.append(session)
    result.sessions.sort(key=lambda s: (s.started is None, s.started or 0, s.id))


def load(paths: Iterable[str | Path] | None = None) -> Loaded:
    """Read OpenCode databases (``*.db``) or ``storage`` directories (default: local)."""
    result = Loaded()
    for raw in default_paths() if paths is None else paths:
        path = Path(raw).expanduser()
        if path.is_file():
            result.extend(load_db(path))
        elif (path / "message").is_dir():
            result.extend(load_storage(path))
        elif (path / "opencode.db").is_file():
            result.extend(load_db(path / "opencode.db"))
        elif (path / "storage" / "message").is_dir():
            result.extend(load_storage(path / "storage"))
    return result
