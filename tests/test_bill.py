import json

import pytest

from rebill.bill import bill
from rebill.cli import main
from rebill.importers import load_any
from rebill.pricing import PriceBook


def test_load_any_detects_each_agent(fixtures):
    loaded = load_any([fixtures])
    agents = {s.agent for s in loaded.sessions}
    assert agents == {"claude-code", "codex", "gemini-cli", "copilot-cli"}
    assert len(loaded.sessions) == 7


def test_bill_by_model_prices_every_request(fixtures):
    sessions = load_any([fixtures]).sessions
    lines, total = bill(sessions, PriceBook.default(), group="model")
    opus = next(line for line in lines if line.key.startswith("claude-opus-4-5"))
    # msg_01: 12 in, 310 out, 18000 1h writes; msg_02: 3 in, 120 out, 18000 read, 2500 1h writes.
    expected = (15 * 5 + 430 * 25 + 18000 * 0.5 + 20500 * 10) / 1e6
    assert opus.cost.total == pytest.approx(expected)
    assert total.turns == 30  # 17 of them in Copilot's two per-model totals
    assert total.unpriced_turns == 0
    assert total.cost.total == pytest.approx(sum(line.cost.total for line in lines))


def test_unknown_models_are_counted_not_priced_as_free(fixtures):
    sessions = load_any([fixtures]).sessions
    empty = PriceBook({})
    _, total = bill(sessions, empty)
    assert total.cost.total == 0
    assert total.unpriced_turns == 30
    assert "gpt-5" in total.unpriced_models


def test_recorded_cost_is_compared_against_the_same_requests(fixtures):
    sessions = load_any([fixtures / "claude_code" / "-home-dev-blog.jsonl"]).sessions
    _, total = bill(sessions, PriceBook.default())
    assert total.recorded_cost == pytest.approx(0.0123)
    assert total.cost_of_recorded == pytest.approx(
        (1000 * 3 + 300 * 15 + 5000 * 0.3 + 2000 * 3.75) / 1e6
    )


def test_group_by_day_is_chronological(fixtures):
    lines, _ = bill(load_any([fixtures]).sessions, PriceBook.default(), group="day")
    assert [line.key for line in lines] == ["2025-06-02", "2026-10-02", "2026-11-29", "2026-11-30"]


def test_cli_json_output(fixtures, capsys):
    assert main(["bill", str(fixtures), "--by", "agent", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    keys = {line["key"] for line in doc["lines"]}
    assert keys == {"claude-code", "codex", "gemini-cli", "copilot-cli"}
    assert doc["import"]["duplicate_records"] == 5
    assert doc["total"]["cost"]["total"] > 0


def test_cli_text_marks_unpriced_rows(fixtures, tmp_path, capsys):
    prices = tmp_path / "p.json"
    prices.write_text(json.dumps({"aliases": {"gpt-5": "nope"}}))
    assert main(["bill", str(fixtures / "codex"), "--prices", str(prices)]) == 0
    out = capsys.readouterr().out
    assert "*" in out and "no price" in out


def test_cli_since_filters_requests(fixtures, capsys):
    assert main(["bill", str(fixtures), "--since", "2026-11-30", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["sessions"] == 3


def test_cli_reports_no_sessions(tmp_path, capsys):
    assert main(["bill", str(tmp_path)]) == 1


def test_comparison_skips_recorded_requests_that_have_no_price(fixtures, tmp_path, capsys):
    prices = tmp_path / "p.json"
    prices.write_text(json.dumps({"aliases": {"claude-sonnet-4": "missing"}}))
    path = str(fixtures / "claude_code" / "-home-dev-blog.jsonl")
    assert main(["bill", path, "--prices", str(prices), "--json"]) == 0
    total = json.loads(capsys.readouterr().out)["total"]
    assert total["recorded_requests"] == 1
    assert total["compared"] == {"requests": 0, "recorded": 0.0, "computed": 0.0}
    assert main(["bill", path, "--prices", str(prices)]) == 0
    assert "on models with no price here" in capsys.readouterr().out
