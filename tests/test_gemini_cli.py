import pytest

from rebill import Usage
from rebill.bill import bill
from rebill.importers import detect, gemini_cli, load_any
from rebill.pricing import PriceBook

SID = "4b7d2e90-0000-4000-8000-00000000aa01"


def _session(fixtures, sid=SID):
    loaded = gemini_cli.load([fixtures / "gemini_cli"])
    return loaded, next(s for s in loaded.sessions if s.id == sid)


def test_last_copy_of_each_message_wins_and_rewound_requests_stay_billed(fixtures):
    loaded, s = _session(fixtures)
    main = [t for t in s.turns if not t.sidechain]
    assert [t.id.split(":")[1] for t in main] == ["g1", "g2", "g3"]
    assert loaded.duplicate_records == 1
    assert loaded.malformed_lines == 1


def test_usage_metadata_is_split_into_disjoint_buckets(fixtures):
    _, s = _session(fixtures)
    g1, g2, g3 = (t for t in s.turns if not t.sidechain)
    # Thoughts are billed as output; cached tokens come out of the prompt.
    assert g1.usage == Usage(input=12000, output=600, reasoning=420)
    assert g2.usage == Usage(input=1500, cache_read=11800, output=550, reasoning=200)
    # The tool-use prompt is extra input.
    assert g3.usage == Usage(input=1750, cache_read=11800, output=220)
    assert g3.model == "gemini-3-flash-preview" and g3.provider == "google"


def test_tool_results_go_to_the_next_request(fixtures):
    _, s = _session(fixtures)
    g1, g2, _ = (t for t in s.turns if not t.sidechain)
    assert g1.tool_results == ()
    assert g2.tool_results == (1000,)


def test_subagent_recording_joins_its_parent_session(fixtures):
    _, s = _session(fixtures)
    side = [t for t in s.turns if t.sidechain]
    assert len(side) == 1 and side[0].thread.startswith("agent-5c8e3fa1")
    assert len(s.sources) == 2
    assert [t.id.split(":")[1] for t in s.turns] == ["g1", "g2", "s1", "g3"]


def test_legacy_json_sessions_are_read(fixtures):
    _, s = _session(fixtures, "legacy-0001")
    (turn,) = s.turns
    assert turn.usage == Usage(input=2000, output=40)


def test_load_any_detects_gemini_recordings(fixtures):
    root = fixtures / "gemini_cli"
    main = next(root.rglob("session-*.jsonl"))
    assert detect(main) == "gemini-cli"
    loaded = load_any([root])
    assert {s.agent for s in loaded.sessions} == {"gemini-cli"}
    assert len(loaded.sessions) == 2


def test_gemini_requests_are_priced(fixtures):
    _, s = _session(fixtures)
    _, total = bill([s], PriceBook.default(), group="total")
    assert total.unpriced_turns == 0
    g1 = 12000 * 2 / 1e6 + 600 * 12 / 1e6
    assert total.cost.total > g1
    assert PriceBook.default().cost(
        Usage(input=1_000_000), "models/gemini-3-flash-preview"
    ).input == (pytest.approx(0.5))


def test_default_paths_follow_gemini_cli_home(tmp_path, monkeypatch):
    (tmp_path / ".gemini" / "tmp").mkdir(parents=True)
    monkeypatch.setenv("GEMINI_CLI_HOME", str(tmp_path))
    assert gemini_cli.default_paths() == [tmp_path / ".gemini" / "tmp"]
