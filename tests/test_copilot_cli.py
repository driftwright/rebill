import pytest

from rebill import Usage
from rebill.bill import bill
from rebill.importers import copilot_cli, detect, load_any
from rebill.policies import CacheTTL
from rebill.pricing import PriceBook

SID = "7e2a4c10-0000-4000-8000-0000000c0001"


def _session(fixtures):
    loaded = copilot_cli.load([fixtures / "copilot_cli"])
    (session,) = loaded.sessions
    return loaded, session


def test_last_shutdown_holds_the_whole_session(fixtures):
    loaded, s = _session(fixtures)
    assert s.id == SID and s.cwd == "/home/dev/app"
    assert loaded.duplicate_records == 1  # the shutdown before the resume is superseded
    main = next(t for t in s.turns if not t.sidechain)
    assert main.requests == 14
    # inputTokens includes both cache counts.
    assert main.usage == Usage(
        input=24000, cache_read=215000, cache_writes={"5m": 21000}, output=6100
    )


def test_agent_metrics_split_main_from_subagents(fixtures):
    _, s = _session(fixtures)
    side = next(t for t in s.turns if t.sidechain)
    assert (side.model, side.thread, side.requests) == ("gpt-5-mini", "agent-explore", 3)
    assert side.usage == Usage(input=16000, cache_read=8000, output=900, reasoning=500)


def test_requests_count_and_average_prompt_picks_the_tier(fixtures):
    _, s = _session(fixtures)
    lines, total = bill([s], PriceBook.default(), group="model")
    assert total.turns == 17
    sonnet = next(line for line in lines if line.key == "claude-sonnet-4.5")
    # 260k prompt over 14 requests is far below the 200k long-context line.
    expected = (24000 * 3 + 215000 * 0.3 + 21000 * 3.75 + 6100 * 15) / 1e6
    assert sonnet.cost.total == pytest.approx(expected)


def test_order_dependent_replays_leave_totals_alone(fixtures):
    _, s = _session(fixtures)
    policy = CacheTTL("1h")
    assert all(policy(s, t) is t for t in s.turns)


def test_load_any_detects_copilot_journals(fixtures):
    journal = next((fixtures / "copilot_cli").rglob("events.jsonl"))
    assert detect(journal) == "copilot-cli"
    loaded = load_any([fixtures / "copilot_cli"])
    assert [s.agent for s in loaded.sessions] == ["copilot-cli"]


def test_default_paths_follow_copilot_home(tmp_path, monkeypatch):
    (tmp_path / "session-state").mkdir()
    monkeypatch.setenv("COPILOT_HOME", str(tmp_path))
    assert copilot_cli.default_paths() == [tmp_path / "session-state"]
