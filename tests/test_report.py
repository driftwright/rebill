from datetime import datetime, timezone
from html.parser import HTMLParser

import pytest

from rebill import Session, Turn, Usage
from rebill.bill import bill, compare
from rebill.cli import main
from rebill.importers import load_any
from rebill.pricing import PriceBook
from rebill.report import build_report, html, markdown, render
from rebill.scenarios import Settings, build, cost_range

BOOK = PriceBook.default()
T0 = datetime(2026, 11, 30, 9, tzinfo=timezone.utc)


@pytest.fixture
def sessions(fixtures):
    return load_any([fixtures]).sessions


def test_report_adds_up_to_the_bill(sessions):
    _, total = bill(sessions, BOOK, group="total")
    report = build_report(sessions, BOOK, top=2)
    assert len(report.sessions) == 2 and report.omitted == len(sessions) - 2
    shown = sum(s.cost for s in report.sessions)
    assert shown + report.omitted_cost == pytest.approx(total.cost.total)
    assert report.cost == pytest.approx(total.cost.total)
    assert report.sessions[0].cost >= report.sessions[1].cost
    for s in report.sessions:
        assert sum(m.cost for m in s.models) == pytest.approx(s.cost)
    assert report.whatif is None and report.held == []


def test_whatif_report_matches_whatif_and_carries_ranges(sessions):
    settings = Settings(compact_at=6_000, summary_tokens=1_000)
    report = build_report(sessions, BOOK, settings=settings)
    _, expected = compare(sessions, BOOK, build(settings).policy, group="total")
    assert report.whatif == pytest.approx(expected.scenario.cost.total)
    assert sum(s.whatif for s in report.sessions) == pytest.approx(report.whatif)
    low, high = cost_range(sessions, BOOK, settings)
    assert report.range == (low, high) and low <= report.whatif <= high
    assert report.compactions == 4
    assert any(s.range for s in report.sessions)
    assert "summaries of 500 to 2,000 tokens" in report.estimates[0]
    for s in report.sessions:
        assert sum(m.whatif for m in s.models) == pytest.approx(s.whatif)


def odd_session():
    turn = Turn(
        "r1",
        "acme|model<b>",
        Usage(input=1_000, output=10),
        T0,
        provider="acme",
    )
    return Session("id|<script>alert(1)</script>", "sdk", turns=[turn], cwd="/tmp/`x`<i>")


def test_markdown_escapes_cells_and_marks_unpriced():
    text = markdown(build_report([odd_session()], BOOK))
    table_rows = [line for line in text.splitlines() if line.startswith("| ")]
    # Every table row keeps its column count: a raw "|" would add a cell.
    for row in table_rows:
        cells = row.replace("\\|", "").count("|")
        assert cells in (6, 8)
    assert "<summary>id|&lt;script&gt;" in text  # raw HTML is escaped; code spans are inert
    assert "acme\\|model\\<b\\>" in text
    assert "$0.00\\*" in text and "no price are left out: acme|model<b>" not in text
    assert "<details>" in text and "</details>" in text


class Tags(HTMLParser):
    VOID = {"meta", "br"}

    def __init__(self):
        super().__init__()
        self.stack, self.seen = [], []

    def handle_starttag(self, tag, attrs):
        self.seen.append(tag)
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        assert self.stack.pop() == tag


def test_html_is_balanced_escaped_and_script_free(sessions):
    page = html(build_report([*sessions, odd_session()], BOOK, settings=Settings(cache_ttl="1h")))
    parser = Tags()
    parser.feed(page)
    assert parser.stack == []
    assert "script" not in parser.seen and "i" not in parser.seen and "b" not in parser.seen
    assert "&lt;script&gt;" in page
    assert parser.seen.count("details") == len(sessions) + 1


def test_render_rejects_unknown_formats(sessions):
    with pytest.raises(ValueError):
        render(build_report(sessions, BOOK), "pdf")


def test_cli_report(fixtures, tmp_path, capsys):
    assert main(["report", str(fixtures), "--top", "3"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("## Cost report") and out.count("<details>") == 3
    assert "cheaper session(s) not shown" in out
    target = tmp_path / "r.html"
    argv = [
        "report",
        str(fixtures),
        "--format",
        "html",
        "--cap-tool-output",
        "2k",
        "-o",
        str(target),
    ]
    assert main([*argv, "--title", "PR 12 agent cost"]) == 0
    page = target.read_text(encoding="utf-8")
    assert "<title>PR 12 agent cost</title>" in page and "Held fixed" in page
    assert main(["report", str(fixtures), "--model", "no-such-model"]) == 2
