import json
from datetime import datetime, timezone

import pytest

from rebill import Session, Turn, Usage
from rebill.bill import compare
from rebill.cli import main
from rebill.importers import load_any
from rebill.policies import SwapModel, scale_usage
from rebill.pricing import PriceBook

T = datetime(2026, 11, 30, tzinfo=timezone.utc)


def _session():
    u = Usage(input=1_000_000, output=100_000, cache_read=2_000_000, cache_writes={"1h": 500_000})
    return Session(
        id="s",
        agent="claude-code",
        turns=[
            Turn("a", "claude-opus-4-5-20251101", u, T),
            Turn("b", "claude-haiku-4-5", u, T, sidechain=True),
        ],
    )


def test_swap_reprices_every_bucket_at_the_new_model():
    rows, total = compare([_session()], PriceBook.default(), SwapModel("claude-sonnet-4-6"))
    sonnet = 1 * 3 + 0.1 * 15 + 2 * 0.3 + 0.5 * 6
    assert total.scenario.cost.total == pytest.approx(2 * sonnet)
    opus = 1 * 5 + 0.1 * 25 + 2 * 0.5 + 0.5 * 10
    haiku = 1 * 1 + 0.1 * 5 + 2 * 0.1 + 0.5 * 2
    assert total.baseline.cost.total == pytest.approx(opus + haiku)


def test_scope_and_glob_limit_what_moves():
    book = PriceBook.default()
    _, main_only = compare([_session()], book, SwapModel("claude-sonnet-4-6", scope="main"))
    _, by_glob = compare([_session()], book, SwapModel("claude-sonnet-4-6", match="claude-opus-*"))
    assert main_only.scenario.cost.total == pytest.approx(by_glob.scenario.cost.total)
    _, subs = compare([_session()], book, SwapModel("claude-opus-4-5", scope="subagents"))
    assert subs.change > 0


def test_rows_stay_keyed_by_the_recorded_model():
    rows, _ = compare([_session()], PriceBook.default(), SwapModel("gpt-5"), group="model")
    assert sorted(r.key for r in rows) == ["claude-haiku-4-5", "claude-opus-4-5-20251101"]
    assert all(r.scenario.turns == 1 for r in rows)


def test_token_scale_and_validation():
    u = Usage(input=10, output=3, cache_writes={"5m": 7}, reasoning=1)
    assert scale_usage(u, 1.3) == Usage(input=13, output=4, cache_writes={"5m": 9}, reasoning=1)
    with pytest.raises(ValueError):
        SwapModel("x", token_scale=0)
    with pytest.raises(ValueError):
        SwapModel("x", scope="side")


def test_swapped_requests_drop_the_agents_recorded_cost():
    turn = Turn("a", "claude-sonnet-4", Usage(input=1), recorded_cost=0.5)
    assert SwapModel("gpt-5")(_session(), turn).recorded_cost is None


def test_cli_whatif(fixtures, capsys):
    argv = [
        "whatif",
        str(fixtures),
        "--model",
        "claude-sonnet-4-6",
        "--only-model",
        "claude-opus-*",
    ]
    assert main([*argv, "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["total"]["whatif"]["cost"]["total"] < doc["total"]["recorded"]["cost"]["total"]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "claude-sonnet-4-6 for 2 request(s). 2 of 30 request(s) billed differently." in out


def test_cli_whatif_rejects_unpriced_target(fixtures, capsys):
    assert main(["whatif", str(fixtures), "--model", "made-up-1"]) == 2
    assert "No price" in capsys.readouterr().err


def test_fixture_corpus_round_trip(fixtures):
    sessions = load_any([fixtures]).sessions
    _, total = compare(sessions, PriceBook.default(), SwapModel("claude-opus-4-5", match="nothing"))
    assert total.change == pytest.approx(0)


def test_a_policy_may_add_requests_and_chain_keeps_them_with_their_origin():
    from dataclasses import replace

    from rebill.policies import Chain

    def add_summary(session, turn):
        if turn.id != "a":
            return turn
        extra = replace(turn, id="a#summary", usage=Usage(input=1_000_000))
        return [extra, turn]

    s = _session()
    rows, total = compare([s], PriceBook.default(), add_summary, group="session")
    assert total.scenario.turns == 3 and total.baseline.turns == 2
    assert total.change == pytest.approx(5.0)  # one million Opus 4.5 input tokens
    chained = Chain((add_summary, SwapModel("claude-sonnet-4-6")))
    out = chained(s, s.turns[0])
    assert [t.id for t in out] == ["a#summary", "a"]
    assert {t.model for t in out} == {"claude-sonnet-4-6"}
    assert chained(s, s.turns[1]).id == "b"
