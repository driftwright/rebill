import json
from datetime import datetime, timezone

import pytest

from rebill import Session, Turn, Usage
from rebill.bill import bill, compare
from rebill.cli import main
from rebill.policies import ServeAs
from rebill.pricing import PriceBook
from rebill.scenarios import Settings, build

T = datetime(2026, 11, 30, tzinfo=timezone.utc)
OUT = Usage(output=1_000_000)


def _session():
    return Session(
        id="s",
        agent="claude-code",
        turns=[
            Turn("a", "claude-opus-5-5", OUT, T, mode="fast", geo="us"),
            Turn("b", "claude-opus-5-5", OUT, T),
        ],
    )


def test_serve_as_standard_prices_what_fast_mode_cost():
    _, total = compare([_session()], PriceBook.default(), ServeAs(mode="standard"))
    assert total.baseline.cost.total == pytest.approx(40 * 1.1 + 20)
    assert total.scenario.cost.total == pytest.approx(20 * 1.1 + 20)


def test_serve_as_global_drops_only_the_geo_multiplier():
    policy = ServeAs(geo="global")
    a, b = _session().turns
    assert (policy(None, a).mode, policy(None, a).geo) == ("fast", None)
    assert policy(None, b) is b


def test_serve_as_rejects_unknown_modes():
    with pytest.raises(ValueError, match="mode must be one of"):
        ServeAs(mode="turbo")
    with pytest.raises(ValueError, match="mode must be one of"):
        Settings(mode="turbo")


def test_settings_build_mode_and_geo_last_in_the_chain():
    built = build(Settings.from_mapping({"model": "claude-sonnet-5", "mode": "batch", "geo": "US"}))
    names = [type(step).__name__ for step in built.policy.policies]
    assert names == ["SwapModel", "ServeAs"]
    assert Settings(geo="US").geo == "us"
    assert Settings(mode="fast").describe() == ["fast mode"]


def test_bill_by_mode_splits_fast_from_standard():
    lines, _ = bill([_session()], PriceBook.default(), group="mode")
    assert {line.key: round(line.cost.total, 6) for line in lines} == {
        "fast (us)": 44.0,
        "standard": 20.0,
    }


def _transcript(tmp_path):
    usage = {"input_tokens": 0, "output_tokens": 1_000_000, "speed": "fast"}
    rec = {
        "sessionId": "s1",
        "type": "assistant",
        "timestamp": "2026-11-30T10:00:00Z",
        "message": {"id": "m1", "model": "claude-opus-5-5", "usage": usage},
    }
    path = tmp_path / "s1.jsonl"
    path.write_text(json.dumps(rec) + "\n")
    return path


def test_cli_whatif_mode_standard(tmp_path, capsys):
    path = _transcript(tmp_path)
    assert (
        main(["whatif", str(path), "--agent", "claude-code", "--mode", "standard", "--json"]) == 0
    )
    doc = json.loads(capsys.readouterr().out)
    assert doc["policy"]["mode"] == "standard"
    assert doc["total"]["recorded"]["cost"]["total"] == pytest.approx(40)
    assert doc["total"]["whatif"]["cost"]["total"] == pytest.approx(20)
    assert main(["whatif", str(path), "--agent", "claude-code", "--mode", "standard"]) == 0
    text = capsys.readouterr().out
    assert "What-if: standard mode." in text
    assert "no cache misses from switching speed" in text


def test_cli_compare_sweeps_modes(tmp_path, capsys):
    path = _transcript(tmp_path)
    args = ["compare", str(path), "--agent", "claude-code", "--sweep", "mode=standard,fast"]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "mode=standard" in out and "-50.0%" in out
