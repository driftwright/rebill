"""Gemini CLI chat recordings (``~/.gemini/tmp/<project>/chats/session-*.jsonl``).

A recording is an append-only JSONL log. The first line is session metadata
(``sessionId``, ``projectHash``, ``kind``); then come message records, and
``$set`` / ``$patch`` / ``$rewindTo`` records that edit the conversation. A
message is appended again in full whenever it changes, which is how its
``tokens`` arrive after its text, so the last copy of each message id wins.

A rewind hides messages from the conversation, but the requests behind them
were made and billed, so rebill keeps them. Older versions wrote one JSON file
(``session-*.json``) holding the whole conversation; both are read.

``tokens`` copies the Gemini API's ``usageMetadata``: ``input`` is the whole
prompt including the ``cached`` tokens (implicit caching, no write charge),
``output`` excludes ``thoughts``, and ``tool`` is the extra tool-use prompt.
Uncached input is ``input - cached + tool``; output is ``output + thoughts``.

Subagent recordings live in ``chats/<parent session id>/<id>.jsonl`` and are
folded into the parent session as sidechains. Tool results recorded on one
model message are sized and attached to the next request, which carried them.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from rebill.importers import Loaded
from rebill.importers._common import as_int, estimate_tokens, parse_time, read_jsonl
from rebill.model import Session, Turn, Usage

AGENT = "gemini-cli"


def default_paths() -> list[Path]:
    home = Path(os.environ.get("GEMINI_CLI_HOME") or Path.home())
    tmp = home / ".gemini" / "tmp"
    return [tmp] if tmp.is_dir() else []


def recording_files(paths: Iterable[str | Path]) -> Iterator[Path]:
    """Recording files given directly, plus those under ``chats`` directories below a path."""
    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_file():
            yield path
        elif path.is_dir():
            found = {
                p
                for pattern in ("*.jsonl", "session-*.json")
                for p in path.rglob(pattern)
                if p.is_file() and ("chats" in p.parts or path.name == "chats")
            }
            yield from sorted(found)


def _usage(tokens: Mapping[str, Any]) -> Usage:
    prompt = as_int(tokens.get("input"))
    cached = min(as_int(tokens.get("cached")), prompt)
    tool = as_int(tokens.get("tool"))
    thoughts = as_int(tokens.get("thoughts"))
    output = as_int(tokens.get("output"))
    total = as_int(tokens.get("total"))
    # usageMetadata reports thoughts beside the candidates; a total that
    # leaves them out means this recording already folded them into output.
    if total and total == prompt + output + tool:
        thoughts = min(thoughts, output)
    else:
        output += thoughts
    return Usage(input=prompt - cached + tool, cache_read=cached, output=output, reasoning=thoughts)


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, Mapping):
        if "inlineData" in value or "fileData" in value:
            return
        for key, item in value.items():
            if key not in ("id", "name", "mimeType"):
                yield from _strings(item)


def _tool_result_sizes(message: Mapping[str, Any]) -> list[int]:
    calls = message.get("toolCalls")
    if not isinstance(calls, list):
        return []
    return [
        estimate_tokens("".join(_strings(call.get("result"))))
        for call in calls
        if isinstance(call, Mapping) and call.get("result") is not None
    ]


def _records(path: Path, result: Loaded) -> Iterator[Mapping[str, Any]]:
    if path.suffix == ".json":
        try:
            doc = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except json.JSONDecodeError:
            result.malformed_lines += 1
            return
        if isinstance(doc, Mapping):
            yield {k: v for k, v in doc.items() if k != "messages"}
            yield from (m for m in doc.get("messages") or [] if isinstance(m, Mapping))
        return
    for _, rec in read_jsonl(path):
        if rec is None:
            result.malformed_lines += 1
            continue
        if isinstance(rec.get("$set"), Mapping):
            meta = dict(rec["$set"])
            yield from (m for m in meta.pop("messages", None) or [] if isinstance(m, Mapping))
            yield meta
        elif "$patch" in rec or "$rewindTo" in rec:
            continue  # edits to the visible conversation; billed requests stay billed
        else:
            yield rec


def _read(path: Path, result: Loaded) -> tuple[dict[str, Any], list[Mapping[str, Any]]]:
    meta: dict[str, Any] = {}
    messages: dict[str, Mapping[str, Any]] = {}
    for rec in _records(path, result):
        if isinstance(rec.get("id"), str) and "type" in rec:
            if rec["id"] in messages:
                result.duplicate_records += 1
            messages[rec["id"]] = rec  # dicts keep first-insertion order
        else:
            meta.update(rec)
    return meta, list(messages.values())


def load(paths: Iterable[str | Path] | None = None) -> Loaded:
    """Read Gemini CLI recordings from files or directories (default: ``~/.gemini/tmp``)."""
    files = list(recording_files(default_paths() if paths is None else paths))
    result = Loaded(files=len(files))
    sessions: dict[str, Session] = {}
    for path in files:
        meta, messages = _read(path, result)
        own_id = str(meta.get("sessionId") or path.stem)
        subagent = meta.get("kind") == "subagent"
        session_id = path.parent.name if subagent else own_id
        thread = f"agent-{own_id}" if subagent else "main"
        session = sessions.setdefault(session_id, Session(id=session_id, agent=AGENT))
        session.sources.append(str(path))
        dirs = meta.get("directories")
        if session.cwd is None and isinstance(dirs, list) and dirs and isinstance(dirs[0], str):
            session.cwd = dirs[0]
        pending: list[int] = []
        for msg in messages:
            if msg.get("type") != "gemini":
                continue
            tokens = msg.get("tokens")
            if isinstance(tokens, Mapping) and any(as_int(v) for v in tokens.values()):
                session.turns.append(
                    Turn(
                        id=f"{own_id}:{msg['id']}",
                        model=str(msg.get("model") or "unknown"),
                        usage=_usage(tokens),
                        timestamp=parse_time(msg.get("timestamp")),
                        provider="google",
                        sidechain=subagent,
                        thread=thread,
                        tool_results=tuple(pending),
                    )
                )
                pending = []
            pending.extend(_tool_result_sizes(msg))
    for session in sessions.values():
        if not session.turns:
            continue
        session.turns.sort(key=lambda t: (t.timestamp is None, t.timestamp or 0, t.id))
        result.sessions.append(session)
    result.sessions.sort(key=lambda s: (s.started is None, s.started or 0, s.id))
    return result
