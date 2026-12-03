import json
from datetime import datetime, timedelta, timezone

import pytest

from rebill import Session, Turn, Usage
from rebill.cli import main
from rebill.gate import bootstrap, gate, price_side
from rebill.pricing import PriceBook

BOOK = PriceBook.default()
T0 = datetime(2026, 12, 1, 9, tzinfo=timezone.utc)


def sessions(outputs, model="claude-sonnet-4-6", requests=1):
    """One session per entry; each session's output tokens set its cost."""
    return [
        Session(
            f"s{i}",
            "sdk",
            turns=[
                Turn(
                    f"s{i}-t",
                    model,
                    Usage(input=1_000, output=out),
                    T0 + timedelta(minutes=i),
                    provider="anthropic",
                    requests=requests,
                )
            ],
        )
        for i, out in enumerate(outputs)
    ]


BASE = [10_000, 12_000, 9_000, 11_000, 10_500, 9_500]


def test_same_work_passes_and_more_work_fails():
    same = gate(sessions(BASE), sessions(BASE), BOOK)
    assert same.change_pct == pytest.approx(0) and not same.failed
    worse = gate(sessions(BASE), sessions([o * 1.3 for o in BASE]), BOOK)
    assert worse.change_pct == pytest.approx(29.7, abs=0.5)  # input cost is unchanged
    assert worse.failed
    assert not gate(sessions(BASE), sessions([o * 1.3 for o in BASE]), BOOK, limit_pct=35).failed


def test_confident_mode_needs_the_whole_interval_past_the_limit():
    noisy_after = [2_000, 40_000, 3_000, 30_000, 4_000, 12_000]
    v = gate(sessions(BASE), sessions(noisy_after), BOOK, confident=True)
    low, high = v.interval
    assert v.change_pct > 10 and low < 10 < high
    assert not v.failed
    assert gate(sessions(BASE), sessions(noisy_after), BOOK).failed
    clear = gate(sessions(BASE), sessions([o * 2 for o in BASE]), BOOK, confident=True)
    assert clear.interval[0] > 10 and clear.failed


def test_bootstrap_is_repeatable_and_needs_two_per_side():
    assert bootstrap([1, 2, 3], [2, 3, 4]) == bootstrap([1, 2, 3], [2, 3, 4])
    assert bootstrap([1], [2, 3]) is None


def test_median_and_per_request_units():
    after = sessions([*BASE[:-1], 100_000])  # one runaway session
    assert gate(sessions(BASE), after, BOOK, metric="median").change_pct < 5
    assert gate(sessions(BASE), after, BOOK).change_pct > 50
    side = price_side(sessions([10_000], requests=4), BOOK, unit="request")
    assert len(side.costs) == 4 and sum(side.costs) == pytest.approx(side.total)
    with pytest.raises(ValueError):
        gate(sessions(BASE), sessions(BASE), BOOK, metric="p99")


def test_sessions_sharing_an_id_are_counted_apart():
    side = price_side(sessions(BASE[:2]) + sessions(BASE[:2]), BOOK)
    assert side.sessions == 4 and len(side.costs) == 4


def test_too_few_sessions_never_fail():
    v = gate(sessions(BASE[:2]), sessions([o * 3 for o in BASE[:2]]), BOOK)
    assert v.too_few and not v.failed


def write_set(path, outputs, model="claude-sonnet-4-6"):
    path.mkdir()
    for i, out in enumerate(outputs):
        line = {
            "rebill_log": 1,
            "ts": f"2026-12-01T09:{i:02d}:00Z",
            "provider": "anthropic",
            "model": model,
            "id": f"msg_{i}",
            "session": f"s{i}",
            "usage": {"input_tokens": 1_000, "output_tokens": out},
        }
        (path / f"s{i}.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
    return str(path)


def test_cli_exit_codes(tmp_path, capsys):
    before = write_set(tmp_path / "before", BASE)
    same = write_set(tmp_path / "same", BASE)
    worse = write_set(tmp_path / "worse", [o * 1.5 for o in BASE])
    assert main(["gate", before, same]) == 0
    assert "PASS" in capsys.readouterr().out
    assert main(["gate", before, worse, "--format", "markdown"]) == 1
    out = capsys.readouterr().out
    assert "| before |" in out and "FAIL" in out
    assert main(["gate", before, worse, "--max-increase", "60"]) == 0
    capsys.readouterr()
    assert main(["gate", before, worse, "--json"]) == 1
    doc = json.loads(capsys.readouterr().out)
    assert doc["failed"] and doc["sides"]["after"]["sessions"] == 6
    assert main(["gate", before, str(tmp_path / "missing")]) == 2


def test_cli_refuses_to_judge_unpriced_models(tmp_path, capsys):
    before = write_set(tmp_path / "before", BASE)
    unknown = write_set(tmp_path / "unknown", BASE, model="acme-free-tier")
    assert main(["gate", before, unknown]) == 2
    assert "would count as free" in capsys.readouterr().out
    assert main(["gate", before, unknown, "--allow-unpriced"]) == 0


def test_breakdown_adds_up_to_the_change_in_the_mean():
    from rebill.gate import breakdown

    before = sessions(BASE)
    after = sessions(BASE[:3]) + sessions(BASE[3:], model="claude-opus-4-5")
    for i, s in enumerate(after):
        s.id = f"a{i}"
    rows = breakdown(before, after, BOOK, by="model")
    v = gate(before, after, BOOK)
    moved = sum(r.change for r in rows)
    assert moved == pytest.approx(v.after.value("mean") - v.before.value("mean"))
    assert rows[0].key == "claude-opus-4-5" and rows[0].before == 0 and rows[0].change > 0
    sonnet = next(r for r in rows if r.key == "claude-sonnet-4-6")
    assert sonnet.change < 0
    per_request = breakdown(before, after, BOOK, by="agent", unit="request")
    assert [r.key for r in per_request] == ["sdk"]
    with pytest.raises(ValueError):
        breakdown(before, after, BOOK, by="day")


def test_cli_breakdown(tmp_path, capsys):
    before = write_set(tmp_path / "before", BASE)
    after = write_set(tmp_path / "after", BASE, model="claude-opus-4-5")
    assert main(["gate", before, after, "--by", "model"]) == 1
    out = capsys.readouterr().out
    assert "Where the mean cost per session moved, by model:" in out
    assert out.index("claude-opus-4-5") < out.index("claude-sonnet-4-6")
    assert main(["gate", before, after, "--by", "agent", "--format", "markdown"]) == 1
    assert "| agent | before | after | change |" in capsys.readouterr().out
    assert main(["gate", before, after, "--by", "model", "--json"]) == 1
    doc = json.loads(capsys.readouterr().out)
    assert doc["breakdown"]["by"] == "model"
    assert sum(r["change"] for r in doc["breakdown"]["rows"]) == pytest.approx(
        doc["sides"]["after"]["value"] - doc["sides"]["before"]["value"]
    )
    assert main(["gate", before, before, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["breakdown"] is None
