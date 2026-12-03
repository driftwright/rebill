from datetime import datetime, timedelta, timezone

import pytest

from rebill import Session, Turn, Usage
from rebill.bill import compare
from rebill.policies import CacheTTL, Chain, SwapModel
from rebill.pricing import PriceBook
from rebill.timeline import threads

T0 = datetime(2026, 11, 30, 9, tzinfo=timezone.utc)
M = "claude-sonnet-4-6"


def turn(id, secs, read=0, writes=None, model=M, thread="main", inp=10, out=100):
    return Turn(
        id,
        model,
        Usage(input=inp, output=out, cache_read=read, cache_writes=writes or {}),
        T0 + timedelta(seconds=secs),
        provider="anthropic",
        thread=thread,
    )


def five_minute_session():
    return Session(
        "s",
        "claude-code",
        turns=[
            turn("a", 0, writes={"5m": 10_000}),
            turn("b", 60, read=10_000, writes={"5m": 500}),
            turn("c", 660, writes={"5m": 10_600}),  # 10 minutes idle: the 5m cache expired
            turn("d", 7_860, writes={"5m": 10_700}),  # 2 hours idle
            turn("e", 7_900, model="claude-opus-4-5", writes={"5m": 10_800}),
            turn("x", 30, writes={"5m": 4_000}, thread="agent-1", model="claude-haiku-4-5"),
        ],
    )


def test_steps_are_classified_per_thread():
    steps = threads(five_minute_session())
    main = steps["main"]
    assert [s.kind for s in main] == [
        "first",
        "hit",
        "idle-rebuild",
        "idle-rebuild",
        "model-switch",
    ]
    assert [s.gap for s in main] == [None, 60, 600, 7200, 40]
    assert main[2].prior_prefix == 10_500
    assert [s.kind for s in steps["agent-1"]] == ["first"]
    assert all(s.ttl == "5m" for s in main)


def test_rebuild_and_uncached_kinds():
    s = Session(
        "s",
        "claude-code",
        turns=[
            turn("a", 0, writes={"5m": 50_000}),
            turn("b", 30, read=2_000, writes={"5m": 3_000}),  # compacted: new short prefix
            turn("c", 40),
        ],
    )
    assert [st.kind for st in threads(s)["main"]] == ["first", "rebuild", "uncached"]


def test_one_hour_cache_turns_short_idle_rebuilds_into_reads():
    policy = CacheTTL("1h")
    s = five_minute_session()
    c = policy(s, s.turns[2])
    assert c.usage.cache_read == 10_500
    assert dict(c.usage.cache_writes) == {"1h": 100}
    # Two hours outlives a 1h cache too: still a rebuild, but billed at the 1h rate.
    d = policy(s, s.turns[3])
    assert d.usage.cache_read == 0 and dict(d.usage.cache_writes) == {"1h": 10_700}


def test_one_hour_cache_cost_change_is_exact():
    book = PriceBook.default()
    _, total = compare([five_minute_session()], book, CacheTTL("1h"))
    sonnet_5m, sonnet_1h, sonnet_read = 3.75, 6.0, 0.3
    haiku_5m, haiku_1h = 1.25, 2.0
    opus_5m, opus_1h = 6.25, 10.0
    main_writes = 10_000 + 500 + 10_700
    before = (
        (main_writes + 10_600) * sonnet_5m
        + 10_000 * sonnet_read
        + 4_000 * haiku_5m
        + 10_800 * opus_5m
    )
    after = (
        (main_writes + 100) * sonnet_1h
        + (10_000 + 10_500) * sonnet_read
        + 4_000 * haiku_1h
        + 10_800 * opus_1h
    )
    assert total.change == pytest.approx((after - before) / 1e6)


def test_shorter_cache_turns_long_gap_hits_into_writes():
    s = Session(
        "s",
        "claude-code",
        turns=[
            turn("a", 0, writes={"1h": 20_000}),
            turn("b", 1_200, read=20_000, writes={"1h": 300}),  # 20 min later, still cached
        ],
    )
    b = CacheTTL("5m")(s, s.turns[1])
    assert b.usage.cache_read == 0
    assert dict(b.usage.cache_writes) == {"5m": 20_300}


def test_threads_without_a_cache_are_left_alone():
    s = Session(
        "s",
        "codex",
        turns=[
            Turn("a", "gpt-5", Usage(input=100), T0, provider="openai"),
            Turn("b", "gpt-5", Usage(input=50, cache_read=100), T0 + timedelta(hours=1), "openai"),
        ],
    )
    policy = CacheTTL("1h")
    assert [policy(s, t) for t in s.turns] == s.turns


def test_chain_applies_cache_then_model():
    s = five_minute_session()
    chained = Chain((CacheTTL("1h"), SwapModel("claude-opus-4-5", scope="main")))
    c = chained(s, s.turns[2])
    assert c.model == "claude-opus-4-5" and c.usage.cache_read == 10_500


def test_unknown_ttl_rejected():
    with pytest.raises(ValueError):
        CacheTTL("2h")


def test_cli_timeline_and_cache_whatif(fixtures, capsys):
    from rebill.cli import main

    assert main(["timeline", "7f3c", str(fixtures)]) == 0
    out = capsys.readouterr().out
    assert "[agent-b81e]" in out and "2 first, 1 hit" in out
    assert main(["timeline", "nope", str(fixtures)]) == 1
    capsys.readouterr()
    # The fixture wrote 1h caches for requests seconds apart: a 5m cache is cheaper.
    assert main(["whatif", str(fixtures), "--cache-ttl", "5m", "--json"]) == 0
    import json

    doc = json.loads(capsys.readouterr().out)
    assert doc["changed_requests"] == 2
    assert doc["total"]["whatif"]["cost"]["total"] < doc["total"]["recorded"]["cost"]["total"]
    assert main(["whatif", str(fixtures)]) == 2
    assert "at least one" in capsys.readouterr().err
