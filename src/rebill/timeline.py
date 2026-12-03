"""Cache timing within a session: which requests hit the prompt cache and why others missed.

Prompt caches are per thread and per model and expire a fixed time after their
last use (a read refreshes them). So for every request we look at the previous
request in the same thread: how long ago it was, whether the model changed, and
how much of what that request had cached this one read back.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from rebill.model import Session, Turn
from rebill.pricing import normalize_model

TTL_SECONDS = {"5m": 300, "30m": 1800, "1h": 3600, "12h": 43200}
DEFAULT_TTL = {"anthropic": "5m"}

KINDS = ("first", "hit", "idle-rebuild", "model-switch", "rebuild", "uncached")


@dataclass(frozen=True)
class Step:
    """One request in its thread, with the context needed to judge its cache use.

    ``kind`` is one of:

    - ``first``: first request of the thread; there was nothing to read.
    - ``hit``: read back most of what the previous request had cached.
    - ``idle-rebuild``: missed after a gap longer than the cache lifetime.
    - ``model-switch``: the model changed, and caches don't carry across models.
    - ``rebuild``: missed for another reason (compaction, an edited prefix).
    - ``uncached``: no cache reads or writes at all.
    """

    turn: Turn
    previous: Turn | None
    gap: float | None
    kind: str
    ttl: str | None

    @property
    def prior_prefix(self) -> int:
        """Tokens the previous request left in the cache (read or written by it)."""
        if self.previous is None:
            return 0
        return self.previous.usage.cache_read + self.previous.usage.cache_write


def _ttl_of(turn: Turn) -> str | None:
    writes = turn.usage.cache_writes
    return max(writes, key=lambda k: writes[k]) if writes else None


def _classify(turn: Turn, previous: Turn | None, gap: float | None, ttl: str | None) -> str:
    u = turn.usage
    if previous is None:
        return "first"
    if normalize_model(previous.model) != normalize_model(turn.model):
        return "model-switch"
    if u.cache_read == 0 and u.cache_write == 0:
        return "uncached"
    prior = previous.usage.cache_read + previous.usage.cache_write
    if prior and u.cache_read >= prior / 2:
        return "hit"
    if gap is not None and ttl in TTL_SECONDS and gap > TTL_SECONDS[ttl]:
        return "idle-rebuild"
    return "rebuild"


def threads(session: Session) -> dict[str, list[Step]]:
    """Every request of ``session`` as a :class:`Step`, grouped by thread in time order."""
    grouped: dict[str, list[Turn]] = defaultdict(list)
    for turn in session.turns:
        grouped[turn.thread].append(turn)
    out: dict[str, list[Step]] = {}
    for name, turns in grouped.items():
        turns.sort(key=lambda t: (t.timestamp is None, t.timestamp or 0, t.id))
        steps: list[Step] = []
        ttl: str | None = None
        previous: Turn | None = None
        for turn in turns:
            ttl = _ttl_of(turn) or ttl or DEFAULT_TTL.get(turn.provider or "")
            gap = None
            if previous is not None and previous.timestamp and turn.timestamp:
                gap = (turn.timestamp - previous.timestamp).total_seconds()
            steps.append(Step(turn, previous, gap, _classify(turn, previous, gap, ttl), ttl))
            previous = turn
        out[name] = steps
    return out
