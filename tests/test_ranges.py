import json
from datetime import datetime, timedelta, timezone

import pytest

from rebill import Session, Turn, Usage
from rebill.bill import bill
from rebill.cli import main
from rebill.pricing import PriceBook
from rebill.scenarios import Settings, build, cost_range, estimates, summary_bounds
from rebill.sizing import calibrate, quantile

T0 = datetime(2026, 11, 30, 9, tzinfo=timezone.utc)
BOOK = PriceBook.default()


def loop(factors, est=4_000, out=100, start=10_000):
    """A tool loop whose prompt grows by the previous output plus factor * estimate each step."""
    turns, prompt = [], start
    for i, factor in enumerate([None, *factors]):
        if factor is not None:
            prompt += out + round(factor * est)
        turns.append(
            Turn(
                f"t{i}",
                "claude-sonnet-4-6",
                Usage(input=10, cache_read=prompt - 10, output=out),
                T0 + timedelta(seconds=10 * i),
                provider="anthropic",
                tool_results=(est,) if factor is not None else (),
            )
        )
    return Session("s", "claude-code", turns=turns)


SPREAD = loop([0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8])


def test_quantiles_of_the_size_ratios_bound_the_median():
    assert quantile([1.0, 2.0, 3.0, 4.0], 0.5) == pytest.approx(2.5)
    assert calibrate(SPREAD).factor == pytest.approx(1.2, abs=0.01)
    assert calibrate(SPREAD, 0.25).factor == pytest.approx(0.9, abs=0.01)
    assert calibrate(SPREAD, 0.75).factor == pytest.approx(1.5, abs=0.01)
    with pytest.raises(ValueError):
        calibrate(SPREAD, 1.5)


def total(settings, end="mid", sessions=(SPREAD,)):
    return bill(list(sessions), BOOK, group="total", reprice=build(settings, end).policy)[1]


def test_tool_cap_range_contains_the_point_estimate():
    settings = Settings(cap_tool_output=1_000)
    point = total(settings).cost.total
    low, high = cost_range([SPREAD], BOOK, settings)
    assert low < point < high
    # Bigger real sizes mean more to cut, so the high-size end is the cheap one.
    assert total(settings, "high").cost.total == low


def test_compaction_range_runs_half_and_double_the_summary():
    settings = Settings(compact_at=30_000, summary_tokens=4_000)
    assert summary_bounds(settings) == (2_000, 8_000)
    assert summary_bounds(Settings(compact_at=6_000, summary_tokens=4_000)) == (2_000, 5_999)
    low_end, high_end = total(settings, "low"), total(settings, "high")
    assert low_end.cost.total < total(settings).cost.total < high_end.cost.total
    assert cost_range([SPREAD], BOOK, settings) == (low_end.cost.total, high_end.cost.total)


def test_exact_what_ifs_have_no_range():
    for settings in (Settings(model="claude-opus-4-5"), Settings(cache_ttl="1h")):
        assert estimates(settings) == []
        assert cost_range([SPREAD], BOOK, settings) is None
    with pytest.raises(ValueError):
        build(Settings(cache_ttl="1h"), end="worst")


def test_cli_reports_the_range(fixtures, capsys):
    argv = ["whatif", str(fixtures), "--cap-tool-output", "2k"]
    assert main([*argv, "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["range"]["low"] <= doc["total"]["whatif"]["cost"]["total"] <= doc["range"]["high"]
    assert "percentile" in doc["range"]["from"][0]
    assert main(["whatif", str(fixtures), "--model", "claude-opus-4-5", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["range"] is None
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "too short to calibrate" in out
    assert "Range:" not in out  # the fixtures' range rounds to a single figure


def test_compare_json_carries_a_range_per_scenario(fixtures, capsys):
    argv = ["compare", str(fixtures), "--sweep", "cap_tool_output=1k,4k", "--json"]
    assert main(argv) == 0
    doc = json.loads(capsys.readouterr().out)
    assert all(sc["range"]["low"] <= sc["range"]["high"] for sc in doc["scenarios"])
    assert main(["compare", str(fixtures), "--sweep", "cache_ttl=5m,1h", "--json"]) == 0
    assert all(sc["range"] is None for sc in json.loads(capsys.readouterr().out)["scenarios"])


def _requests(capsys) -> int:
    return json.loads(capsys.readouterr().out)["total"]["requests"]


def test_cli_until_is_inclusive(fixtures, capsys):
    root = str(fixtures)
    assert main(["bill", root, "--json"]) == 0
    everything = _requests(capsys)
    assert main(["bill", root, "--until", "2026-11-29", "--json"]) == 0
    before = _requests(capsys)
    assert main(["bill", root, "--since", "2026-11-30", "--json"]) == 0
    after = _requests(capsys)
    assert 0 < before < everything and before + after == everything
    assert main(["bill", root, "--since", "2026-11-29", "--until", "2026-11-29", "--json"]) == 0
    one_day = _requests(capsys)
    assert main(["bill", root, "--until", "2026-11-28", "--json"]) == 0
    assert one_day + _requests(capsys) == before


def test_cli_rejects_a_window_that_ends_before_it_starts(fixtures, capsys):
    assert main(["bill", str(fixtures), "--since", "2026-12-02", "--until", "2026-12-01"]) == 2
    assert "--until 2026-12-01 is before --since 2026-12-02" in capsys.readouterr().err


def test_gate_compares_two_days_of_one_store(fixtures, capsys):
    root = str(fixtures)
    code = main(
        [
            "gate",
            root,
            root,
            "--before-since",
            "2026-11-29",
            "--before-until",
            "2026-11-29",
            "--after-since",
            "2026-11-30",
            "--after-until",
            "2026-11-30",
            "--min-sessions",
            "1",
            "--json",
        ]
    )
    assert code in (0, 1)
    doc = json.loads(capsys.readouterr().out)
    assert doc["sides"]["before"]["requests"] == 4
    assert doc["sides"]["after"]["requests"] == 24


def test_gate_names_the_window_when_a_side_is_empty(fixtures, capsys):
    root = str(fixtures)
    assert main(["gate", root, root, "--before-since", "2027-01-01"]) == 2
    assert "from 2027-01-01" in capsys.readouterr().err


@pytest.mark.parametrize(
    "content",
    ["{bad", '{"models": {"x": 5}}', "[1, 2]", '{"schema": 2, "models": {}}'],
)
def test_cli_bad_price_file_is_a_clean_error(fixtures, tmp_path, capsys, content):
    prices = tmp_path / "prices.json"
    prices.write_text(content)
    assert main(["bill", str(fixtures), "--prices", str(prices)]) == 2
    err = capsys.readouterr().err
    assert err.startswith(f"Can't read the price table {prices}:")
    assert "Traceback" not in err


def test_cli_missing_price_file_is_a_clean_error(fixtures, tmp_path, capsys):
    missing = tmp_path / "nope.json"
    assert main(["whatif", str(fixtures), "--model", "gpt-5", "--prices", str(missing)]) == 2
    assert "No such file or directory" in capsys.readouterr().err


def test_cli_unwritable_report_is_a_clean_error(fixtures, tmp_path, capsys):
    target = tmp_path / "missing-dir" / "report.html"
    assert main(["report", str(fixtures), "--format", "html", "-o", str(target)]) == 2
    assert f"Can't write the report to {target}" in capsys.readouterr().err


def test_cli_file_that_is_not_a_database(tmp_path, capsys):
    fake = tmp_path / "opencode.db"
    fake.write_text("not a database")
    assert main(["bill", str(fake)]) == 2
    err = capsys.readouterr().err
    assert "Can't read an OpenCode database" in err and "Traceback" not in err
