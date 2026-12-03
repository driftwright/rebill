"""Group priced requests into a bill: per session, model, day or agent."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from rebill.model import Session, Turn, Usage
from rebill.pricing import Cost, PriceBook

GROUPS = ("session", "model", "day", "agent", "mode", "total")


@dataclass
class Line:
    """Totals for one group. Unpriced requests are counted, never priced as zero."""

    key: str
    turns: int = 0
    usage: Usage = field(default_factory=Usage)
    cost: Cost = field(default_factory=Cost)
    unpriced_turns: int = 0
    unpriced_models: set[str] = field(default_factory=set)
    recorded_cost: float = 0.0
    recorded_turns: int = 0
    # The same requests on both sides: recorded by the agent and priced here.
    compared_turns: int = 0
    compared_recorded: float = 0.0
    cost_of_recorded: float = 0.0

    def add(self, turn: Turn, cost: Cost | None) -> None:
        self.turns += turn.requests
        self.usage = self.usage + turn.usage
        if cost is None:
            self.unpriced_turns += turn.requests
            self.unpriced_models.add(turn.model)
        else:
            self.cost = self.cost + cost
        if turn.recorded_cost is not None:
            self.recorded_cost += turn.recorded_cost
            self.recorded_turns += turn.requests
            if cost is not None:
                self.compared_turns += turn.requests
                self.compared_recorded += turn.recorded_cost
                self.cost_of_recorded += cost.total

    def to_dict(self) -> dict:
        u, c = self.usage, self.cost
        return {
            "key": self.key,
            "requests": self.turns,
            "tokens": {
                "input": u.input,
                "output": u.output,
                "cache_read": u.cache_read,
                "cache_writes": dict(u.cache_writes),
                "reasoning": u.reasoning,
            },
            "cost": {
                "input": c.input,
                "output": c.output,
                "cache_read": c.cache_read,
                "cache_write": c.cache_write,
                "total": c.total,
            },
            "unpriced_requests": self.unpriced_turns,
            "unpriced_models": sorted(self.unpriced_models),
            "recorded_cost": self.recorded_cost if self.recorded_turns else None,
            "recorded_requests": self.recorded_turns,
            "compared": {
                "requests": self.compared_turns,
                "recorded": self.compared_recorded,
                "computed": self.cost_of_recorded,
            },
            "notes": list(c.notes),
        }


def _key_fn(group: str) -> Callable[[Session, Turn], str]:
    if group == "session":
        return lambda s, t: s.id
    if group == "model":
        return lambda s, t: t.model
    if group == "day":
        return lambda s, t: t.timestamp.date().isoformat() if t.timestamp else "unknown"
    if group == "agent":
        return lambda s, t: s.agent
    if group == "mode":
        return lambda s, t: f"{t.mode} ({t.geo})" if t.geo else t.mode
    if group == "total":
        return lambda s, t: "total"
    raise ValueError(f"unknown group {group!r}; expected one of {', '.join(GROUPS)}")


def bill(
    sessions: Iterable[Session],
    book: PriceBook,
    group: str = "session",
    reprice: Callable[[Session, Turn], Turn | Sequence[Turn]] | None = None,
) -> tuple[list[Line], Line]:
    """Price every request and total it by ``group``.

    ``reprice`` lets a caller rewrite each request before it is priced (for
    example to run it on a different model), or replace it with several requests
    (a compaction adds a summary request); the default bills what happened.
    """
    key_of = _key_fn(group)
    lines: dict[str, Line] = {}
    total = Line("total")
    for session in sessions:
        for recorded in session.turns:
            # Rows are keyed by what happened, so a re-priced request stays in its row.
            key = key_of(session, recorded)
            out = reprice(session, recorded) if reprice else recorded
            for turn in out if isinstance(out, (list, tuple)) else (out,):
                cost = book.price(turn)
                lines.setdefault(key, Line(key)).add(turn, cost)
                total.add(turn, cost)
    ordered = sorted(lines.values(), key=lambda line: (-line.cost.total, line.key))
    if group == "day":
        ordered.sort(key=lambda line: line.key)
    return ordered, total


@dataclass
class Comparison:
    key: str
    baseline: Line
    scenario: Line

    @property
    def change(self) -> float:
        return self.scenario.cost.total - self.baseline.cost.total

    @property
    def change_pct(self) -> float | None:
        base = self.baseline.cost.total
        return self.change / base * 100 if base else None


def compare(
    sessions: Iterable[Session],
    book: PriceBook,
    policy: Callable[[Session, Turn], Turn | Sequence[Turn]],
    group: str = "session",
) -> tuple[list[Comparison], Comparison]:
    """Bill the recorded sessions and the same sessions under ``policy``, side by side."""
    sessions = list(sessions)
    base_lines, base_total = bill(sessions, book, group)
    new_lines, new_total = bill(sessions, book, group, reprice=policy)
    by_key = {line.key: line for line in new_lines}
    rows = [Comparison(b.key, b, by_key.get(b.key, Line(b.key))) for b in base_lines]
    rows.extend(
        Comparison(k, Line(k), n) for k, n in by_key.items() if k not in {r.key for r in rows}
    )
    return rows, Comparison("total", base_total, new_total)
