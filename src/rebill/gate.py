"""Compare cost per session between two sets of transcripts, for a CI check.

Run the same tasks before and after a change (a new system prompt, another
model, a different tool setup), keep both sets of transcripts, and ask whether
the change made sessions more expensive. Each set is priced with the same price
table, so only the work differs.

Session costs are skewed (a few long sessions dominate), and CI runs are small,
so besides the change in the mean the gate reports a bootstrap interval for it:
resampling sessions within each set, with a fixed seed so a rerun gives the same
answer. ``confident=True`` fails only when even the low end of that interval
passes the limit, which keeps a noisy handful of sessions from failing a build.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean, median

from rebill.bill import bill
from rebill.model import Session
from rebill.pricing import PriceBook

METRICS = ("mean", "median")
BREAKDOWNS = ("model", "agent")
UNITS = ("session", "request")
RESAMPLES = 2_000
SEED = 20261203


@dataclass(frozen=True)
class Side:
    """One transcript set, priced."""

    sessions: int
    requests: int
    unpriced: int
    costs: tuple[float, ...]  # per session, or per request when the unit is "request"
    total: float

    def value(self, metric: str) -> float:
        if not self.costs:
            return 0.0
        return mean(self.costs) if metric == "mean" else median(self.costs)


@dataclass(frozen=True)
class Verdict:
    before: Side
    after: Side
    metric: str
    unit: str
    limit_pct: float
    change_pct: float | None
    interval: tuple[float, float] | None
    confident: bool
    min_sessions: int

    @property
    def too_few(self) -> bool:
        return min(self.before.sessions, self.after.sessions) < self.min_sessions

    @property
    def failed(self) -> bool:
        if self.too_few or self.change_pct is None:
            return False
        if self.confident:
            return self.interval is not None and self.interval[0] > self.limit_pct
        return self.change_pct > self.limit_pct


def price_side(sessions: Sequence[Session], book: PriceBook, unit: str = "session") -> Side:
    if unit not in UNITS:
        raise ValueError(f"unit must be one of {', '.join(UNITS)}")
    _, total = bill(sessions, book, group="total")
    if unit == "session":
        # One bill per session object: two sessions that share an id stay two.
        costs = tuple(bill([s], book, group="total")[1].cost.total for s in sessions)
    else:
        costs = []
        for session in sessions:
            for turn in session.turns:
                priced = book.price(turn)
                if priced is not None:
                    share = priced.total / turn.requests
                    costs.extend([share] * turn.requests)
        costs = tuple(costs)
    return Side(
        sessions=len(sessions),
        requests=total.turns,
        unpriced=total.unpriced_turns,
        costs=costs,
        total=total.cost.total,
    )


def _pct(before: float, after: float) -> float | None:
    return (after - before) / before * 100 if before else None


def bootstrap(
    before: Sequence[float],
    after: Sequence[float],
    metric: str = "mean",
    level: float = 0.9,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> tuple[float, float] | None:
    """A percentile interval for the % change in ``metric``, resampling each side."""
    if len(before) < 2 or len(after) < 2:
        return None
    rng = random.Random(seed)
    stat = mean if metric == "mean" else median
    changes = []
    for _ in range(resamples):
        b = stat(rng.choices(before, k=len(before)))
        a = stat(rng.choices(after, k=len(after)))
        if b:
            changes.append((a - b) / b * 100)
    if not changes:
        return None
    changes.sort()
    lo = changes[int((1 - level) / 2 * (len(changes) - 1))]
    hi = changes[int((1 + level) / 2 * (len(changes) - 1))]
    return lo, hi


@dataclass(frozen=True)
class Share:
    """One model's or agent's part in the change of mean cost per session (or request)."""

    key: str
    before: float
    after: float

    @property
    def change(self) -> float:
        return self.after - self.before


def breakdown(
    before: Sequence[Session],
    after: Sequence[Session],
    book: PriceBook,
    by: str = "model",
    unit: str = "session",
) -> list[Share]:
    """Split the change in *mean* cost per ``unit`` by model or agent, largest move first.

    Each side's cost for a key is divided by that side's number of sessions (or
    requests), so the rows add up exactly to the change in the mean. A model only
    one side used shows up with zero on the other.
    """
    if by not in BREAKDOWNS:
        raise ValueError(f"breakdown must be one of {', '.join(BREAKDOWNS)}")

    def per_key(sessions: Sequence[Session]) -> dict[str, float]:
        lines, total = bill(sessions, book, group=by)
        count = len(sessions) if unit == "session" else total.turns
        return {line.key: line.cost.total / count for line in lines} if count else {}

    b, a = per_key(before), per_key(after)
    rows = [Share(k, b.get(k, 0.0), a.get(k, 0.0)) for k in sorted(set(b) | set(a))]
    return sorted(rows, key=lambda r: (-abs(r.change), r.key))


def gate(
    before: Sequence[Session],
    after: Sequence[Session],
    book: PriceBook,
    limit_pct: float = 10.0,
    metric: str = "mean",
    unit: str = "session",
    confident: bool = False,
    min_sessions: int = 3,
) -> Verdict:
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {', '.join(METRICS)}")
    b, a = price_side(before, book, unit), price_side(after, book, unit)
    return Verdict(
        before=b,
        after=a,
        metric=metric,
        unit=unit,
        limit_pct=limit_pct,
        change_pct=_pct(b.value(metric), a.value(metric)),
        interval=bootstrap(b.costs, a.costs, metric),
        confident=confident,
        min_sessions=min_sessions,
    )
