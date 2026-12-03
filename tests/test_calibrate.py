import random

import pytest

from rebill import Session, Turn, Usage
from rebill.calibrate import check, price_table, solve_least_squares
from rebill.pricing import PriceBook


def test_least_squares_recovers_exact_rates_and_skips_empty_columns():
    rows = [[1, 2, 0], [3, 1, 0], [5, 7, 0]]
    y = [1 * 2 + 2 * 3, 3 * 2 + 1 * 3, 5 * 2 + 7 * 3]
    x = solve_least_squares(rows, y)
    assert x[:2] == pytest.approx([2, 3]) and x[2] is None
    assert solve_least_squares([[0, 0]], [1]) is None
    assert solve_least_squares([[1, 2], [2, 4]], [1, 2]) is None


def _turns(model, rates, n=12, noise=0.0):
    rng = random.Random(7)
    turns = []
    for i in range(n):
        u = Usage(
            input=rng.randint(100, 20_000),
            output=rng.randint(10, 3_000),
            cache_read=rng.randint(0, 200_000),
            cache_writes={"5m": rng.randint(0, 10_000)},
        )
        cost = (
            u.input * rates[0]
            + u.output * rates[1]
            + u.cache_read * rates[2]
            + u.cache_write * rates[3]
        ) / 1e6
        turns.append(Turn(f"{model}-{i}", model, u, recorded_cost=cost * (1 + noise)))
    return turns


def test_unpriced_model_gets_inferred_rates_and_a_price_table():
    s = Session("s", "opencode", turns=_turns("unlisted-model-x", (0.6, 2.2, 0.11, 0)))
    (mc,) = check([s], PriceBook.default())
    assert mc.computed is None
    assert mc.inferred["input"] == pytest.approx(0.6)
    assert mc.inferred["output"] == pytest.approx(2.2)
    assert mc.inferred["cache_read"] == pytest.approx(0.11)
    assert mc.fit_error == pytest.approx(0, abs=1e-6)
    doc = price_table([mc], as_of="2026-12-03")
    book = PriceBook.default().merged(PriceBook.from_dict(doc))
    turn = s.turns[0]
    assert book.cost(turn.usage, "unlisted-model-x").total == pytest.approx(turn.recorded_cost)


def test_priced_model_reports_gap_and_worst_requests():
    turns = _turns("claude-sonnet-4-6", (3, 15, 0.3, 3.75), noise=0.10)
    (mc,) = check([Session("s", "opencode", turns=turns)], PriceBook.default(), worst=2)
    assert mc.gap_pct == pytest.approx(-100 / 11, rel=1e-6)
    assert len(mc.worst) == 2
    assert abs(mc.worst[0].gap) >= abs(mc.worst[1].gap)
    assert price_table([mc])["models"] == {}


def test_too_few_requests_to_infer():
    s = Session("s", "opencode", turns=_turns("tiny", (1, 1, 1, 1), n=3))
    (mc,) = check([s], PriceBook.default())
    assert mc.inferred is None
