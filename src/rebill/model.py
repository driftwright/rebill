"""Provider-neutral records for one billed model request and the session around it.

Every importer turns its agent's transcript format into these records. Token
fields are disjoint, so a request's prompt is ``input + cache_read + sum(cache_writes)``
and nothing is counted twice. That differs from some provider payloads (OpenAI's
``input_tokens`` already contains its cached tokens); importers do the conversion.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType

STANDARD = "standard"
# How a request was served, as far as price goes. Importers map each provider's
# wording onto these (Codex's "priority" tier is "fast").
MODES = (STANDARD, "batch", "flex", "fast", "ultrafast", "priority")


def _frozen(mapping: Mapping[str, int] | None) -> Mapping[str, int]:
    return MappingProxyType({k: int(v) for k, v in (mapping or {}).items() if v})


@dataclass(frozen=True)
class Usage:
    """Billed token counts for one model request.

    ``cache_writes`` maps a cache lifetime label (``"5m"``, ``"1h"``, ``"30m"``,
    ``"12h"``) to the tokens written with that lifetime, because providers price
    each lifetime differently. ``reasoning`` is informational: it is already
    included in ``output``.
    """

    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_writes: Mapping[str, int] = field(default_factory=dict)
    reasoning: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "cache_writes", _frozen(self.cache_writes))
        for name in ("input", "output", "cache_read", "reasoning"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")
        if any(v < 0 for v in self.cache_writes.values()):
            raise ValueError("cache_writes must not be negative")

    @property
    def cache_write(self) -> int:
        return sum(self.cache_writes.values())

    @property
    def prompt(self) -> int:
        """Every input-side token the provider processed for this request."""
        return self.input + self.cache_read + self.cache_write

    @property
    def total(self) -> int:
        return self.prompt + self.output

    def __add__(self, other: Usage) -> Usage:
        if not isinstance(other, Usage):
            return NotImplemented
        writes = dict(self.cache_writes)
        for ttl, n in other.cache_writes.items():
            writes[ttl] = writes.get(ttl, 0) + n
        return Usage(
            input=self.input + other.input,
            output=self.output + other.output,
            cache_read=self.cache_read + other.cache_read,
            cache_writes=writes,
            reasoning=self.reasoning + other.reasoning,
        )

    @classmethod
    def sum(cls, usages: Iterable[Usage]) -> Usage:
        total = cls()
        for u in usages:
            total = total + u
        return total


@dataclass(frozen=True)
class Turn:
    """One model request: who served it, when, and what it was billed for.

    ``recorded_cost`` is the cost the agent itself wrote down, when it did. It is
    kept next to the recomputed cost so the two can be compared, never mixed.
    ``sidechain`` marks requests made by a subagent rather than the main thread.
    ``thread`` names the conversation the request belongs to inside its session
    (``"main"`` or a subagent id); prompt caches are per thread, so cache timing
    is always measured between requests of the same thread.
    ``tool_results`` holds the estimated token size of each tool result that
    entered the conversation just before this request, when the transcript has
    the content.
    ``mode`` is how the request was served (one of ``MODES``) and ``geo`` where
    inference ran (``"us"``, ``"global"``), when the transcript records them;
    both change the price, not the tokens.
    ``requests`` is more than one when the transcript only keeps a total for
    several requests (Copilot CLI's per-model session totals): the usage is
    their sum, a long-context tier is chosen from the average prompt, and
    replays that need request order leave it as recorded.
    """

    id: str
    model: str
    usage: Usage
    timestamp: datetime | None = None
    provider: str | None = None
    sidechain: bool = False
    recorded_cost: float | None = None
    thread: str = "main"
    tool_results: tuple[int, ...] = ()
    mode: str = STANDARD
    geo: str | None = None
    requests: int = 1


@dataclass
class Session:
    """One agent conversation, as reconstructed from its transcript files."""

    id: str
    agent: str
    turns: list[Turn] = field(default_factory=list)
    cwd: str | None = None
    sources: list[str] = field(default_factory=list)

    @property
    def usage(self) -> Usage:
        return Usage.sum(t.usage for t in self.turns)

    @property
    def started(self) -> datetime | None:
        stamps = [t.timestamp for t in self.turns if t.timestamp is not None]
        return min(stamps) if stamps else None

    @property
    def models(self) -> list[str]:
        return sorted({t.model for t in self.turns})
