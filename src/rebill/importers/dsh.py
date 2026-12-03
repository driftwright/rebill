"""DeepSeek Harness (``dsh``) session logs.

dsh keeps every session on disk under ``$DSH_HOME/sessions`` (``~/.dsh/sessions``
by default), one directory per session:
``sessions/<project>/<session-id>/session[.vN].jsonl[.zstd]``. The first line is
a header (``{"type": "session", "version": N, "id": ...}``), then one event per
line. Files are Zstandard by default (a concatenation of frames); with
``compression: 'none'`` they are plain JSONL. When a session was migrated to a
newer log format, older generations stay next to the current one, and dsh uses
the highest ``vN``.

Token usage comes from the provider, as dsh's own token meter reads it:

* ``assistant/message`` carries ``data.usage``; when that is missing, the last
  ``usage`` chunk in its embedded ``stream`` is used. Log formats v0 and v1
  kept stream chunks as separate ``assistant/chunk`` events instead.
* ``assistant/attempt`` is an attempt that produced no message (failed,
  retried or cancelled). It can still report usage in its stream.
* A later sample for the same ``(turn, step)`` replaces the earlier one, unless
  ``llm/retry-started`` came between them; then the retried attempt is a new
  billed request and adds to the total.
* ``compaction/summary`` can carry the usage of the summarization request.

dsh's counts are disjoint: ``inputTokens`` is uncached input, and cached input
is ``cacheReadTokens`` / ``cacheWriteTokens``.

A forked session's file starts with the history copied from its parent, up to
a ``session/end-seed`` event with ``inherited: true``. Those requests were
already billed in the parent, so they are skipped.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rebill.importers._common import as_int, estimate_tokens, text_of
from rebill.importers._zstd import ZSTD_MAGIC, ZstdUnavailable, decoder
from rebill.model import Session, Turn, Usage

if TYPE_CHECKING:
    from rebill.importers import Loaded

AGENT = "dsh"
_FILENAME = re.compile(r"^session(?:\.v([1-9][0-9]*))?\.jsonl(\.zstd)?$")
_SETTLED = ("assistant/message", "assistant/attempt")


def default_paths() -> list[Path]:
    home = os.environ.get("DSH_HOME", "").strip()
    base = Path(home).expanduser() if home else Path.home() / ".dsh"
    root = base / "sessions"
    return [root] if root.is_dir() else []


def generation(path: Path) -> int | None:
    """The log format generation a file name denotes, or ``None`` if not a session log."""
    match = _FILENAME.match(path.name)
    if match is None:
        return None
    return int(match.group(1)) if match.group(1) else 0


def is_compressed(path: Path) -> bool:
    if path.name.endswith(".zstd"):
        return True
    try:
        with path.open("rb") as fh:
            return fh.read(4) == ZSTD_MAGIC
    except OSError:
        return False


def can_decode_zstd() -> bool:
    try:
        decoder()
    except ZstdUnavailable:
        return False
    return True


def session_files(paths: Iterable[str | Path]) -> list[Path]:
    """Session logs under ``paths``, one generation per session directory.

    A file given directly is read as given. Under a directory, each session
    directory contributes its highest generation; if that generation exists
    both compressed and plain, the plain one is read.
    """
    chosen: dict[Path, Path] = {}
    direct: list[Path] = []
    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_file():
            direct.append(path)
            continue
        if not path.is_dir():
            continue
        for candidate in sorted(path.rglob("session*.jsonl*")):
            version = generation(candidate)
            if version is None or not candidate.is_file():
                continue
            current = chosen.get(candidate.parent)
            if current is None or _rank(candidate) > _rank(current):
                chosen[candidate.parent] = candidate
    result = list(direct)
    for path in chosen.values():
        if path not in result:
            result.append(path)
    return sorted(result)


def current_generations(files: Iterable[str | Path]) -> list[Path]:
    """Drop older format generations that sit next to a newer one in the same directory."""
    best: dict[Path, Path] = {}
    for raw in files:
        path = Path(raw)
        current = best.get(path.parent)
        if current is None or _rank(path) > _rank(current):
            best[path.parent] = path
    return sorted(best.values())


def _rank(path: Path) -> tuple[int, int]:
    return (generation(path) or 0, 0 if path.name.endswith(".zstd") else 1)


def read_records(path: Path) -> Iterator[tuple[int, dict[str, Any] | None]]:
    """``(line number, record)`` per non-blank line; ``None`` for a malformed line."""
    data = path.read_bytes()
    if data[:4] == ZSTD_MAGIC:
        data = decoder()(data)
    lines = data.decode("utf-8", errors="replace").split("\n")
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            # A torn tail after a crash leaves the last line incomplete.
            if n == len(lines):
                continue
            yield n, None
            continue
        yield n, record if isinstance(record, dict) else None


def is_session_log(path: Path) -> bool:
    """True when the file's first record is a dsh session header."""
    try:
        for _, rec in read_records(path):
            if rec is None:
                continue
            return rec.get("type") == "session" and isinstance(rec.get("version"), int)
    except (OSError, ZstdUnavailable):
        return False
    return False


def _time(value: Any) -> datetime | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        return None
    try:
        return datetime.fromtimestamp(value / 1000, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


def _usage(raw: Any) -> Usage | None:
    if not isinstance(raw, dict):
        return None
    writes = as_int(raw.get("cacheWriteTokens"))
    return Usage(
        input=as_int(raw.get("inputTokens")),
        output=as_int(raw.get("outputTokens")),
        cache_read=as_int(raw.get("cacheReadTokens")),
        cache_writes={"5m": writes} if writes else {},
        reasoning=as_int(raw.get("reasoningTokens")),
    )


def _stream_usage(stream: Any) -> dict[str, Any] | None:
    """The last usage chunk in an embedded stream (packed runs never hold usage)."""
    if not isinstance(stream, list):
        return None
    for record in reversed(stream):
        if isinstance(record, dict) and record.get("type") == "chunk":
            chunk = record.get("chunk")
            if isinstance(chunk, dict) and chunk.get("type") == "usage":
                usage = chunk.get("usage")
                return usage if isinstance(usage, dict) else None
    return None


def _settled_usage(rec: dict[str, Any]) -> dict[str, Any] | None:
    data = rec.get("data")
    if not isinstance(data, dict):
        return None
    if rec.get("type") == "assistant/message" and isinstance(data.get("usage"), dict):
        return data["usage"]
    return _stream_usage(data.get("stream"))


def _model_of(rec: dict[str, Any]) -> tuple[str | None, str | None]:
    """``(model, provider)`` a request/header, request/context or selection names."""
    data = rec.get("data")
    if not isinstance(data, dict):
        return None, None
    if rec.get("type") == "request/header":
        header = data.get("header")
        config = header.get("config") if isinstance(header, dict) else None
        source = config if isinstance(config, dict) else {}
    else:
        source = data
    model = source.get("model")
    provider = source.get("provider")
    return (
        model if isinstance(model, str) else None,
        provider if isinstance(provider, str) else None,
    )


def _tool_result_size(rec: dict[str, Any]) -> int | None:
    data = rec.get("data")
    message = data.get("message") if isinstance(data, dict) else None
    if not isinstance(message, dict):
        return None
    return estimate_tokens(text_of(message.get("content")))


@dataclass
class _Slot:
    """The last usage sample, which a repeat of the same step may replace."""

    turn: Any
    step: Any
    index: int


def load(paths: Iterable[str | Path] | None = None) -> Loaded:
    from rebill.importers import Loaded

    files = session_files(default_paths() if paths is None else paths)
    result = Loaded()
    by_id: dict[str, Session] = {}
    seen_turns: dict[str, set[str]] = {}
    for path in files:
        try:
            records = list(read_records(path))
        except ZstdUnavailable as exc:
            result.warnings.append(f"{path}: {exc}")
            continue
        except OSError as exc:
            result.warnings.append(f"{path}: {exc}")
            continue
        if not any(
            rec is not None and rec.get("type") == "session" and isinstance(rec.get("version"), int)
            for _, rec in records[:1]
        ):
            continue
        result.files += 1
        session = _read_session(path, records, result)
        if session is None or not session.turns:
            continue
        # The same session copied into another directory (a backup, a moved
        # project) is one session: its requests are counted once.
        known = by_id.get(session.id)
        if known is None:
            by_id[session.id] = session
            seen_turns[session.id] = {t.id for t in session.turns}
            result.sessions.append(session)
            continue
        known.sources.extend(src for src in session.sources if src not in known.sources)
        for turn in session.turns:
            if turn.id in seen_turns[session.id]:
                result.duplicate_records += 1
                continue
            seen_turns[session.id].add(turn.id)
            known.turns.append(turn)
    return result


def _read_session(
    path: Path, records: list[tuple[int, dict[str, Any] | None]], result
) -> Session | None:
    header: dict[str, Any] = {}
    events: list[dict[str, Any]] = []
    for _, rec in records:
        if rec is None:
            result.malformed_lines += 1
            continue
        if not header and rec.get("type") == "session":
            header = rec
            continue
        events.append(rec)

    session_id = str(header.get("id") or path.parent.name)
    session = Session(id=session_id, agent=AGENT, sources=[str(path)])
    if isinstance(header.get("cwd"), str):
        session.cwd = header["cwd"]
    subagent = header.get("origin") == "subagent"

    start = 0
    if header.get("isSeeded"):
        for i, rec in enumerate(events):
            data = rec.get("data")
            if (
                rec.get("type") == "session/end-seed"
                and isinstance(data, dict)
                and data.get("inherited") is True
            ):
                start = i + 1

    model: str | None = None
    provider: str | None = None
    slot: _Slot | None = None
    pending: list[int] = []
    counter = 0

    def add(
        usage_raw: dict[str, Any] | None,
        rec: dict[str, Any],
        turn_no: Any,
        step_no: Any,
        req_model: str | None,
        req_provider: str | None,
        replaceable: bool,
    ) -> None:
        nonlocal slot, counter
        usage = _usage(usage_raw)
        if usage is None:
            return
        counter += 1
        turn = Turn(
            id=f"{session_id}:{rec.get('seq', counter)}",
            model=req_model or "unknown",
            usage=usage,
            timestamp=_time(rec.get("time")) or _time(header.get("createdAt")),
            provider=req_provider,
            sidechain=subagent,
            thread=session_id if subagent else "main",
            tool_results=tuple(pending),
        )
        if replaceable and slot is not None and slot.turn == turn_no and slot.step == step_no:
            previous = session.turns[slot.index]
            if previous.usage == usage:
                result.duplicate_records += 1
                counter -= 1
                return
            result.duplicate_records += 1
            session.turns[slot.index] = replace(
                turn, id=previous.id, tool_results=previous.tool_results
            )
            counter -= 1
            return
        pending.clear()
        session.turns.append(turn)
        slot = _Slot(turn_no, step_no, len(session.turns) - 1) if replaceable else None

    # The model in force can be named inside an inherited prefix.
    for rec in events[:start]:
        if rec.get("type") in ("request/header", "request/context", "model/selection"):
            new_model, new_provider = _model_of(rec)
            if new_model:
                model, provider = new_model, new_provider

    for rec in events[start:]:
        kind = rec.get("type")
        data = rec.get("data") if isinstance(rec.get("data"), dict) else {}
        if kind in ("request/header", "request/context", "model/selection"):
            new_model, new_provider = _model_of(rec)
            if new_model:
                model, provider = new_model, new_provider
        elif kind == "llm/retry-started":
            if slot is not None and slot.turn == data.get("turn") and slot.step == data.get("step"):
                slot = None
        elif kind == "tool/result":
            size = _tool_result_size(rec)
            if size:
                pending.append(size)
        elif kind in _SETTLED:
            message = data.get("message")
            source = message.get("source") if isinstance(message, dict) else None
            req_model, req_provider = model, provider
            if isinstance(source, dict) and isinstance(source.get("model"), str):
                req_model = source["model"]
                req_provider = (
                    source.get("provider") if isinstance(source.get("provider"), str) else provider
                )
            add(
                _settled_usage(rec),
                rec,
                data.get("turn"),
                data.get("step"),
                req_model,
                req_provider,
                True,
            )
        elif kind == "assistant/chunk":
            chunk = data.get("chunk")
            if isinstance(chunk, dict) and chunk.get("type") == "usage":
                add(
                    chunk.get("usage"),
                    rec,
                    data.get("turn"),
                    data.get("step"),
                    model,
                    provider,
                    True,
                )
        elif kind == "compaction/summary" and isinstance(data.get("usage"), dict):
            add(
                data["usage"],
                rec,
                None,
                None,
                data.get("model") or model,
                data.get("provider") or provider,
                False,
            )
    return session
