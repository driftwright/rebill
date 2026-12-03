"""Readers that turn an agent's on-disk transcripts into :class:`rebill.Session` records."""

from __future__ import annotations

from dataclasses import dataclass, field

from rebill.model import Session


@dataclass
class Loaded:
    """Sessions read from disk plus what had to be skipped or merged on the way."""

    sessions: list[Session] = field(default_factory=list)
    files: int = 0
    malformed_lines: int = 0
    duplicate_records: int = 0
    warnings: list[str] = field(default_factory=list)

    def extend(self, other: Loaded) -> None:
        self.sessions.extend(other.sessions)
        self.files += other.files
        self.malformed_lines += other.malformed_lines
        self.duplicate_records += other.duplicate_records
        self.warnings.extend(other.warnings)


def detect(path) -> str | None:
    """Guess which agent wrote a JSONL transcript from its first records."""
    from rebill.importers._common import read_jsonl

    for n, (_, rec) in enumerate(read_jsonl(path)):
        if n >= 20:
            break
        if rec is None:
            continue
        if rec.get("type") in ("session_meta", "turn_context", "event_msg", "response_item"):
            return "codex"
        if "sessionId" in rec or rec.get("type") in ("summary", "assistant", "user"):
            return "claude-code"
    return None


def load_any(paths=None, agents: tuple[str, ...] = ("claude-code", "codex")) -> Loaded:
    """Load every supported transcript under ``paths`` (default: each agent's local store)."""
    from rebill.importers import claude_code, codex
    from rebill.importers._common import iter_jsonl_files

    readers = {"claude-code": claude_code, "codex": codex}
    result = Loaded()
    if paths is None:
        for name in agents:
            result.extend(readers[name].load())
        return result
    buckets: dict[str, list] = {name: [] for name in agents}
    for path in iter_jsonl_files(paths):
        kind = detect(path)
        if kind in buckets:
            buckets[kind].append(path)
    for name, files in buckets.items():
        if files:
            result.extend(readers[name].load(files))
    return result
