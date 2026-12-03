"""Check a price table against the costs agents wrote down, and infer missing prices.

OpenCode (and older Claude Code) store a dollar cost per request. Comparing it
with a recomputed cost shows when a price is stale or a model id is mapped to
the wrong entry. For models with no price at all, the recorded costs can be
solved for per-token rates: each request gives one linear equation

    cost = input * r_in + output * r_out + cache_read * r_read + cache_write * r_write

and least squares over many requests recovers the rates the agent used.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from rebill.model import Session, Turn
from rebill.pricing import PER, PriceBook

BUCKETS = ("input", "output", "cache_read", "cache_write")


@dataclass
class Disagreement:
    session: str
    turn: Turn
    recorded: float
    computed: float

    @property
    def gap(self) -> float:
        return self.computed - self.recorded


@dataclass
class ModelCheck:
    model: str
    turns: int = 0
    recorded: float = 0.0
    computed: float | None = None
    worst: list[Disagreement] = field(default_factory=list)
    inferred: dict[str, float] | None = None
    fit_error: float | None = None

    @property
    def gap_pct(self) -> float | None:
        if self.computed is None or not self.recorded:
            return None
        return (self.computed - self.recorded) / self.recorded * 100


def _vector(turn: Turn) -> list[float]:
    u = turn.usage
    return [u.input, u.output, u.cache_read, u.cache_write]


def solve_least_squares(
    rows: Sequence[Sequence[float]], y: Sequence[float]
) -> list[float | None] | None:
    """Least-squares solution of ``rows @ x = y`` via the normal equations.

    Columns that are zero in every row can't be determined and come back as
    ``None``. Returns ``None`` when the remaining system is singular.
    """
    n = len(rows[0]) if rows else 0
    used = [j for j in range(n) if any(r[j] for r in rows)]
    if not used:
        return None
    # Scale columns so token counts in the millions don't swamp small ones.
    scale = [max(abs(r[j]) for r in rows) for j in used]
    a = [[r[j] / s for j, s in zip(used, scale, strict=True)] for r in rows]
    k = len(used)
    m = [[sum(row[i] * row[j] for row in a) for j in range(k)] for i in range(k)]
    v = [sum(row[i] * yi for row, yi in zip(a, y, strict=True)) for i in range(k)]
    for col in range(k):
        pivot = max(range(col, k), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            return None
        m[col], m[pivot] = m[pivot], m[col]
        v[col], v[pivot] = v[pivot], v[col]
        for r in range(k):
            if r != col:
                f = m[r][col] / m[col][col]
                m[r] = [x - f * p for x, p in zip(m[r], m[col], strict=True)]
                v[r] -= f * v[col]
    solution: list[float | None] = [None] * n
    for i, j in enumerate(used):
        solution[j] = v[i] / m[i][i] / scale[i]
    return solution


def check(sessions: Iterable[Session], book: PriceBook, worst: int = 3) -> list[ModelCheck]:
    """Per model: recorded vs recomputed cost, the biggest disagreements, inferred rates."""
    by_model: dict[str, ModelCheck] = {}
    samples: dict[str, list[Turn]] = {}
    for session in sessions:
        for turn in session.turns:
            if turn.recorded_cost is None:
                continue
            mc = by_model.setdefault(turn.model, ModelCheck(turn.model))
            mc.turns += 1
            mc.recorded += turn.recorded_cost
            samples.setdefault(turn.model, []).append(turn)
            cost = book.cost(turn.usage, turn.model, turn.timestamp)
            if cost is None:
                continue
            mc.computed = (mc.computed or 0.0) + cost.total
            mc.worst.append(Disagreement(session.id, turn, turn.recorded_cost, cost.total))
    for model, mc in by_model.items():
        mc.worst = sorted(mc.worst, key=lambda d: -abs(d.gap))[:worst]
        turns = samples[model]
        if len(turns) < len(BUCKETS):
            continue
        rows = [_vector(t) for t in turns]
        y = [t.recorded_cost or 0.0 for t in turns]
        x = solve_least_squares(rows, y)
        if x is None or any(r is not None and r < -1e-12 for r in x):
            continue
        mc.inferred = {
            b: max(r, 0.0) * PER for b, r in zip(BUCKETS, x, strict=True) if r is not None
        }
        coef = [r or 0.0 for r in x]
        fitted = sum(sum(a * b for a, b in zip(row, coef, strict=True)) for row in rows)
        mc.fit_error = (fitted - mc.recorded) / mc.recorded * 100 if mc.recorded else None
    return sorted(by_model.values(), key=lambda mc: -mc.recorded)


def price_table(checks: Iterable[ModelCheck], as_of: str | None = None) -> dict:
    """A ``--prices`` document holding the inferred rates of unpriced models."""
    models = {}
    for mc in checks:
        if mc.computed is not None or not mc.inferred:
            continue
        r = {k: round(v, 6) for k, v in mc.inferred.items()}
        if "input" not in r or "output" not in r:
            continue
        tier: dict = {"input": r["input"], "output": r["output"]}
        # A bucket never seen in the samples stays out: unknown is not free.
        if "cache_read" in r:
            tier["cache_read"] = r["cache_read"]
        if "cache_write" in r:
            tier["cache_write"] = {"5m": r["cache_write"]}
        models[mc.model] = {
            "source": "inferred from recorded per-request costs by rebill check",
            "periods": [{"from": None, "tiers": [tier]}],
        }
    doc: dict = {"schema": 1, "models": models}
    if as_of:
        doc["as_of"] = as_of
    return doc
