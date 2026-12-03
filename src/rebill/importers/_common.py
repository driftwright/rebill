from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any


def iter_jsonl_files(paths: Iterable[str | Path]) -> Iterator[Path]:
    """Files given directly, plus every ``*.jsonl`` under given directories, sorted."""
    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_dir():
            yield from sorted(p for p in path.rglob("*.jsonl") if p.is_file())
        elif path.is_file():
            yield path


def read_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any] | None]]:
    """``(line_number, record)`` for each non-blank line; ``None`` for a malformed one."""
    with path.open(encoding="utf-8", errors="replace") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                yield n, None
                continue
            yield n, record if isinstance(record, dict) else None


def parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def as_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return max(int(value), 0)
    return 0


def estimate_tokens(text: str) -> int:
    """Rough token count for text whose exact count the transcript doesn't give.

    Four characters per token is the usual estimate for English and code with
    BPE tokenizers; it is only used to size content, never to bill a request.
    """
    return -(-len(text) // 4)


def text_of(content: Any) -> str:
    """Concatenated text of a message content value (a string or a list of blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return ""
