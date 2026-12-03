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
