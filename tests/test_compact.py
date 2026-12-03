from datetime import datetime, timedelta, timezone

import pytest

from rebill import Session, Turn, Usage
from rebill.bill import compare
from rebill.policies import CacheTTL, Chain, CompactAt
from rebill.pricing import PriceBook

T0 = datetime(2026, 11, 30, 9, tzinfo=timezone.utc)


def growing(prompts, gaps=None, provider="anthropic", model="claude-sonnet-4-6"):
    """A thread whose prompt grows through ``prompts``; each request reads the previous one."""
    turns, prev, t = [], 0, T0
    for i, p in enumerate(prompts):
        gap = (gaps or {}).get(i, 10)
        t += timedelta(seconds=gap)
        cached = provider == "anthropic"
        read = prev if prev < p and gap <= 300 else 0  # a 5m cache expires when idle
        usage = Usage(
            input=10 if cached else p - read,
            cache_read=read,
            cache_writes={"5m": p - read - 10} if cached else {},
            output=100,
        )
        turns.append(Turn(f"t{i}", model, usage, t, provider=provider))
        prev = p
    return Session("s", "claude-code", turns=turns)


def test_compaction_adds_a_summary_and_restarts_from_the_opening_prompt():
    s = growing([10_000, 30_000, 50_000, 70_000, 90_000])
    policy = CompactAt(60_000)
    out = [policy(s, t) for t in s.turns]
    assert out[:3] == s.turns[:3]
    summary, t3 = out[3]
    assert summary.id == "t3#compact" and summary.timestamp < t3.timestamp
    assert summary.usage == Usage(input=600, cache_read=50_000, output=4_000)
    # opening 10k (cached) + summary 4k + the 20k that was new in t3
    assert t3.usage == Usage(input=10, cache_read=10_000, cache_writes={"5m": 23_990}, output=100)
    # t4 carries 36k less history, taken from its cached prefix.
    assert out[4].usage == Usage(
        input=10, cache_read=34_000, cache_writes={"5m": 19_990}, output=100
    )
    assert policy.compactions == 1


def test_compacting_again_when_the_replayed_prompt_crosses_again():
    s = growing(list(range(10_000, 130_000, 10_000)))
    policy = CompactAt(60_000)
    out = [policy(s, t) for t in s.turns]
    assert [i for i, o in enumerate(out) if isinstance(o, list)] == [6, 10]
    assert policy.compactions == 2
    assert all((o[-1] if isinstance(o, list) else o).usage.prompt <= 60_000 for o in out)


def test_cold_cache_summary_resends_history_uncached():
    s = growing([10_000, 30_000, 50_000, 70_000], gaps={3: 900})  # 15 minutes idle
    summary, t3 = CompactAt(60_000)(s, s.turns[3])
    assert summary.usage.cache_read == 0
    assert summary.usage.input == 50_000 + 600
    assert t3.usage.cache_read == 0


def test_a_compaction_the_agent_already_did_resets_the_replay():
    s = growing([10_000, 50_000, 70_000, 12_000, 30_000])
    policy = CompactAt(60_000)
    out = [policy(s, t) for t in s.turns]
    assert isinstance(out[2], list)
    assert out[3] == s.turns[3] and out[4] == s.turns[4]


def test_without_explicit_cache_writes_the_rebuilt_prompt_is_input():
    s = growing([10_000, 30_000, 50_000, 70_000], provider="openai", model="gpt-5")
    _, t3 = CompactAt(60_000)(s, s.turns[3])
    assert t3.usage.cache_writes == {}
    assert t3.usage.prompt == 10_000 + 4_000 + 20_000


def test_cost_change_and_chain_with_cache_lifetime():
    s = growing([10_000, 30_000, 50_000, 70_000, 90_000])
    book = PriceBook.default()
    _, total = compare([s], book, CompactAt(60_000))
    assert total.scenario.turns == 6
    rate = {"in": 3, "read": 0.3, "w5": 3.75, "out": 15}
    summary = 600 * rate["in"] + 50_000 * rate["read"] + 4_000 * rate["out"]
    t3_before = 10 * rate["in"] + 50_000 * rate["read"] + 19_990 * rate["w5"]
    t3_after = 10 * rate["in"] + 10_000 * rate["read"] + 23_990 * rate["w5"]
    t4_saving = 36_000 * rate["read"]
    expected = summary + t3_after - t3_before - t4_saving
    assert total.change == pytest.approx(expected / 1e6)
    chained = Chain((CompactAt(60_000), CacheTTL("1h")))
    summary_turn, t3 = chained(s, s.turns[3])
    assert dict(t3.usage.cache_writes) == {"1h": 23_990}


def test_threshold_must_exceed_summary():
    with pytest.raises(ValueError):
        CompactAt(3_000)


def test_token_count_parsing():
    import argparse

    from rebill.cli import token_count

    assert token_count("150k") == 150_000
    assert token_count("1.5M") == 1_500_000
    assert token_count("2_000") == 2_000
    with pytest.raises(argparse.ArgumentTypeError):
        token_count("lots")
    with pytest.raises(argparse.ArgumentTypeError):
        token_count("-5k")


def test_cli_compact_at(tmp_path, capsys):
    import json

    from rebill.cli import main

    # A Claude Code thread that grows by 20k tokens per request.
    lines, prev = [], 0
    for i, p in enumerate([10_000, 30_000, 50_000, 70_000, 90_000]):
        usage = {
            "input_tokens": 10,
            "cache_read_input_tokens": prev,
            "cache_creation_input_tokens": p - prev - 10,
            "output_tokens": 100,
        }
        lines.append(
            {
                "type": "assistant",
                "sessionId": "grow",
                "timestamp": f"2026-11-30T09:00:{10 * i:02d}Z",
                "message": {"id": f"msg_{i}", "model": "claude-sonnet-4-6", "usage": usage},
            }
        )
        prev = p
    path = tmp_path / "grow.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    assert main(["whatif", str(path), "--compact-at", "60k", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["compactions"] == 1
    assert doc["total"]["whatif"]["requests"] == 6
    assert main(["whatif", str(path), "--compact-at", "60k"]) == 0
    assert "Replayed 1 compaction(s)" in capsys.readouterr().out
    assert main(["whatif", str(path), "--compact-at", "3k"]) == 2
    assert "larger than summary_tokens" in capsys.readouterr().err
