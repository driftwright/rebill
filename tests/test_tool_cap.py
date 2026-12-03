from datetime import datetime, timedelta, timezone

import pytest

from rebill import Session, Turn, Usage
from rebill.bill import compare
from rebill.policies import ToolOutputCap
from rebill.pricing import PriceBook

T0 = datetime(2026, 11, 30, 9, tzinfo=timezone.utc)


def turn(id, secs, read=0, write=0, inp=10, results=()):
    return Turn(
        id,
        "claude-sonnet-4-6",
        Usage(input=inp, output=50, cache_read=read, cache_writes={"5m": write}),
        T0 + timedelta(seconds=secs),
        provider="anthropic",
        tool_results=results,
    )


def session():
    return Session(
        "s",
        "claude-code",
        turns=[
            turn("a", 0, write=10_000),
            turn("b", 10, read=10_000, write=30_200, results=(30_000,)),  # a 30k-token dump
            turn("c", 20, read=40_200, write=300, results=(200,)),
            turn("d", 30, read=40_500, write=100),
            turn("e", 40, read=3_000, write=2_000),  # compacted
            turn("f", 50, read=5_000, write=100),
        ],
    )


def test_cap_removes_excess_from_the_new_tail_then_from_every_later_prefix():
    policy = ToolOutputCap(cap=2_000)
    s = session()
    out = {t.id: policy(s, t).usage for t in s.turns}
    assert out["a"] == s.turns[0].usage
    # 28k of the dump is cut where it was first written...
    assert (out["b"].cache_read, out["b"].cache_write) == (10_000, 2_200)
    # ...and from the cached prefix of each later request (the 200-token result is under cap).
    assert (out["c"].cache_read, out["c"].cache_write) == (12_200, 300)
    assert out["d"].cache_read == 12_500
    # After compaction the dump is gone from the prompt: nothing left to save.
    assert out["e"] == s.turns[4].usage and out["f"] == s.turns[5].usage


def test_saving_is_priced_at_the_buckets_it_came_from():
    _, total = compare([session()], PriceBook.default(), ToolOutputCap(cap=2_000))
    saved = 28_000 * 3.75 + 28_000 * 0.3 * 2  # one 5m write, then two cache reads
    assert total.change == pytest.approx(-saved / 1e6)


def test_cut_never_goes_below_zero_and_validation():
    s = Session("s", "claude-code", turns=[turn("a", 0, inp=5, results=(10_000,))])
    assert ToolOutputCap(cap=0)(s, s.turns[0]).usage.prompt == 0
    with pytest.raises(ValueError):
        ToolOutputCap(cap=-1)


def test_chain_feeds_each_policy_the_previous_ones_output():
    from rebill.policies import CacheTTL, Chain

    s = session()
    chained = Chain((ToolOutputCap(cap=2_000), CacheTTL("1h")))
    c = chained(s, s.turns[2])
    assert c.usage.cache_read == 12_200
    assert dict(c.usage.cache_writes) == {"1h": 300}
    reverse = Chain((CacheTTL("1h"), ToolOutputCap(cap=2_000)))
    assert reverse(s, s.turns[2]).usage == c.usage


def test_cli_cap_tool_output(fixtures, capsys):
    import json

    from rebill.cli import main

    path = str(fixtures / "claude_code")
    assert main(["whatif", path, "--cap-tool-output", "200", "--by", "total", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["changed_requests"] == 1
    recorded, whatif = doc["total"]["recorded"], doc["total"]["whatif"]
    # msg_02 carried a 1000-token result: 800 tokens fewer 1h cache writes on Opus 4.5.
    assert recorded["cost"]["total"] - whatif["cost"]["total"] == pytest.approx(800 * 10 / 1e6)
