"""Markdown and HTML bills with a drill-down per session.

A report is the same arithmetic as ``rebill bill`` (and ``rebill whatif`` when
settings are given), laid out for pasting into a pull request, an issue or a
wiki page: a summary, a table of sessions, and a collapsible section per session
with its cost by model. Where a what-if rests on estimates, the total and every
session carry the range from :func:`rebill.scenarios.cost_range`.

Rendering is plain string building with escaping; the HTML is one self-contained
file with no scripts and no external assets.
"""

from __future__ import annotations

import html as _html
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

from rebill.bill import Line, bill, compare
from rebill.model import Session, Usage
from rebill.pricing import PriceBook
from rebill.scenarios import Settings, build, cost_range, estimates
from rebill.sizing import calibrate

FORMATS = ("markdown", "html")


@dataclass
class ModelRow:
    model: str
    requests: int
    usage: Usage
    cost: float
    unpriced: int = 0
    whatif: float | None = None


@dataclass
class SessionReport:
    id: str
    agent: str
    started: datetime | None
    cwd: str | None
    requests: int
    cost: float
    unpriced: int = 0
    whatif: float | None = None
    range: tuple[float, float] | None = None
    models: list[ModelRow] = field(default_factory=list)


@dataclass
class Report:
    title: str
    prices_as_of: str
    requests: int
    usage: Usage
    cost: float
    unpriced: int = 0
    unpriced_models: list[str] = field(default_factory=list)
    whatif: float | None = None
    range: tuple[float, float] | None = None
    described: list[str] = field(default_factory=list)
    estimates: list[str] = field(default_factory=list)
    held: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    compactions: int = 0
    sessions: list[SessionReport] = field(default_factory=list)
    omitted: int = 0
    omitted_cost: float = 0.0


def held_fixed(settings: Settings, sessions: Sequence[Session]) -> list[str]:
    """What a what-if with ``settings`` keeps as it was, in words."""
    held = ["the same requests in the same order"]
    if not settings.cache_ttl and not settings.compact_at:
        held.append("the same cache hits")
    else:
        held.append("the same timing; only misses caused by cache expiry change")
    if settings.cap_tool_output is not None:
        held.append("no extra requests to recover truncated output (sizes estimated)")
        raw = sum(
            1
            for s in sessions
            if any(t.tool_results for t in s.turns) and not calibrate(s).calibrated
        )
        if raw:
            held.append(
                f"tool-output sizes in {raw} session(s) too short to calibrate, as estimated"
            )
    if settings.compact_at:
        held.append("no re-reads after a compaction; compactions the agent did are kept")
    if settings.mode:
        held.append("no cache misses from switching speed mid-thread")
    replayed = settings.cache_ttl or settings.compact_at or settings.cap_tool_output is not None
    totals = sum(1 for s in sessions for t in s.turns if t.requests > 1)
    if totals and replayed:
        held.append(f"{totals} per-model session total(s) with no request order, left as recorded")
    return held


def _ranged(spread: tuple[float, float] | None) -> tuple[float, float] | None:
    """Drop a range that rounds to a single figure in cents."""
    if spread is None or round(spread[0], 2) == round(spread[1], 2):
        return None
    return spread


def build_report(
    sessions: Sequence[Session],
    book: PriceBook,
    settings: Settings | None = None,
    top: int | None = None,
    title: str | None = None,
) -> Report:
    """Price ``sessions`` (and, with ``settings``, a what-if on them) into a report."""
    sessions = list(sessions)
    whatif = settings is not None and not settings.empty
    built = build(settings) if whatif else None
    _, total = bill(sessions, book, group="total")
    report = Report(
        title=title or ("What-if report" if whatif else "Cost report"),
        prices_as_of=book.as_of,
        requests=total.turns,
        usage=total.usage,
        cost=total.cost.total,
        unpriced=total.unpriced_turns,
        unpriced_models=sorted(total.unpriced_models),
        notes=list(dict.fromkeys(total.cost.notes)),
    )
    if built is not None:
        assert settings is not None
        _, scenario = compare(sessions, book, built.policy, group="total")
        report.whatif = scenario.scenario.cost.total
        report.range = _ranged(cost_range(sessions, book, settings))
        report.described = settings.describe()
        report.estimates = estimates(settings)
        report.held = held_fixed(settings, sessions)
        report.compactions = built.compact.compactions if built.compact else 0
        report.unpriced = max(report.unpriced, scenario.scenario.unpriced_turns)
    rows = []
    for session in sessions:
        if built is not None:
            by_model, line = compare([session], book, built.policy, group="model")
            base, after = line.baseline, line.scenario
        else:
            lines, base = bill([session], book, group="model")
            by_model, after = [], None
        row = SessionReport(
            id=session.id,
            agent=session.agent,
            started=session.started,
            cwd=session.cwd,
            requests=base.turns,
            cost=base.cost.total,
            unpriced=base.unpriced_turns,
        )
        if after is not None:
            assert settings is not None
            row.whatif = after.cost.total
            row.range = _ranged(cost_range([session], book, settings))
            row.models = [_model_row(c.baseline, c.scenario) for c in by_model]
        else:
            row.models = [_model_row(m, None) for m in lines]
        rows.append(row)
    rows.sort(key=lambda r: (-r.cost, r.id))
    if top is not None and len(rows) > top:
        report.omitted = len(rows) - top
        report.omitted_cost = sum(r.cost for r in rows[top:])
        rows = rows[:top]
    report.sessions = rows
    return report


def _model_row(base: Line, after: Line | None) -> ModelRow:
    return ModelRow(
        model=base.key,
        requests=base.turns,
        usage=base.usage,
        cost=base.cost.total,
        unpriced=base.unpriced_turns,
        whatif=after.cost.total if after is not None else None,
    )


# --- formatting -----------------------------------------------------------


def money(x: float) -> str:
    return f"${x:,.2f}" if x >= 0.01 or x == 0 else f"${x:.4f}"


def tokens(n: int) -> str:
    for unit, size in (("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if n >= size:
            return f"{n / size:.1f}{unit}"
    return str(n)


def change(before: float, after: float) -> str:
    sign = "+" if after >= before else "-"
    pct = f" ({(after - before) / before * 100:+.1f}%)" if before else ""
    return f"{sign}{money(abs(after - before))}{pct}"


def span(spread: tuple[float, float] | None) -> str:
    return f"{money(spread[0])} to {money(spread[1])}" if spread else ""


def _when(started: datetime | None) -> str:
    if started is None:
        return "unknown"
    if started.tzinfo is not None:
        started = started.astimezone(timezone.utc)
    return started.strftime("%Y-%m-%d %H:%M")


def _short(text: str, width: int = 24) -> str:
    return text if len(text) <= width else text[: width - 3] + "..."


def _summary_lines(r: Report) -> list[str]:
    """The prose under the title, shared by both formats (unescaped)."""
    out = [
        f"{len(r.sessions) + r.omitted} session(s), {r.requests:,} request(s), "
        f"{money(r.cost)} at list prices as of {r.prices_as_of}."
    ]
    if r.whatif is not None:
        line = (
            f"What-if ({' and '.join(r.described)}): {money(r.whatif)}, {change(r.cost, r.whatif)}."
        )
        out.append(line)
        if r.range:
            out.append(f"Range {span(r.range)}, with {' and '.join(r.estimates)}.")
        if r.compactions:
            out.append(f"Replayed {r.compactions} compaction(s).")
        out.append(f"Held fixed: {', '.join(r.held)}.")
    return out


def _footnotes(r: Report) -> list[str]:
    out = []
    if r.unpriced:
        out.append(
            f"* {r.unpriced} request(s) on models with no price are left out: "
            f"{', '.join(r.unpriced_models)}."
        )
    out.extend(r.notes)
    if r.omitted:
        out.append(f"{r.omitted} cheaper session(s) not shown, {money(r.omitted_cost)} together.")
    return out


# --- Markdown ---------------------------------------------------------------


def _md(text: str) -> str:
    """Escape text for a Markdown table cell or paragraph."""
    for ch in "\\`*_[]<>|":
        text = text.replace(ch, "\\" + ch)
    return text.replace("\n", " ")


def _code(text: str) -> str:
    """A code span safe in a GFM table cell: no backticks, ``|`` escaped (GFM honours it there)."""
    return "`" + text.replace("`", "'").replace("|", "\\|").replace("\n", " ") + "`"


def _md_table(header: Sequence[str], rows: Sequence[Sequence[str]], left: int = 1) -> list[str]:
    align = ["---"] * left + ["---:"] * (len(header) - left)
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    out += ["| " + " | ".join(row) + " |" for row in rows]
    return out


def _star(cost: float, unpriced: int) -> str:
    return money(cost) + ("\\*" if unpriced else "")


def markdown(r: Report) -> str:
    """GitHub-flavoured Markdown; drill-downs use ``<details>``, which GitHub and GitLab render."""
    out = [f"## {_md(r.title)}", ""]
    out += [_md(line) for line in _summary_lines(r)]
    out.append("")
    whatif = r.whatif is not None
    header = ["session", "agent", "started (UTC)", "reqs", "cost"]
    if whatif:
        header += ["what-if", "change"] + (["range"] if r.range or _any_range(r) else [])
    rows = []
    for s in r.sessions:
        row = [_code(_short(s.id)), _md(s.agent), _when(s.started), f"{s.requests:,}"]
        row.append(_star(s.cost, s.unpriced))
        if whatif and s.whatif is not None:
            row += [money(s.whatif), change(s.cost, s.whatif)]
            if len(header) == 8:
                row.append(span(s.range))
        rows.append(row)
    out += _md_table(header, rows, left=3)
    for s in r.sessions:
        out += ["", "<details>", f"<summary>{_h(s.id)} - {_h(_costs(s))}</summary>", ""]
        if s.cwd:
            out += [f"Directory: {_code(s.cwd)}", ""]
        mh = ["model", "reqs", "input", "cache rd", "cache wr", "output", "cost"]
        if whatif:
            mh += ["what-if"]
        mrows = []
        for m in s.models:
            u = m.usage
            mrow = [_md(m.model), f"{m.requests:,}", tokens(u.input), tokens(u.cache_read)]
            mrow += [tokens(u.cache_write), tokens(u.output), _star(m.cost, m.unpriced)]
            if whatif:
                mrow.append(money(m.whatif or 0.0))
            mrows.append(mrow)
        out += _md_table(mh, mrows)
        if s.range:
            out += ["", f"Range for this session: {span(s.range)}."]
        out += ["", "</details>"]
    notes = _footnotes(r)
    if notes:
        out += [""] + ["\\* " + _md(n[2:]) if n.startswith("* ") else _md(n) for n in notes]
    out += ["", "Generated by [rebill](https://github.com/driftwright/rebill)."]
    return "\n".join(out) + "\n"


def _costs(s: SessionReport) -> str:
    """``$1.20``, or ``$1.20 -> $0.90`` for a what-if."""
    return money(s.cost) + (f" -> {money(s.whatif)}" if s.whatif is not None else "")


def _any_range(r: Report) -> bool:
    return any(s.range for s in r.sessions)


# --- HTML -------------------------------------------------------------------

_CSS = """
body{font:14px/1.45 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;
color:#1d2125}
h1{font-size:1.4rem}table{border-collapse:collapse;width:100%;margin:.5rem 0}
th,td{padding:.25rem .5rem;border-bottom:1px solid #d8dde3;text-align:right;white-space:nowrap}
th:first-child,td:first-child,td.l,th.l{text-align:left}
code{font-size:.9em}details{margin:.4rem 0}summary{cursor:pointer}
.down{color:#1a7f37}.up{color:#b42318}.note{color:#57606a}
""".strip()


def _h(text: object) -> str:
    return _html.escape(str(text), quote=True)


def _html_table(header: Sequence[str], rows: Sequence[Sequence[str]], left: int = 1) -> str:
    """``rows`` hold HTML already escaped; the first ``left`` columns align left."""
    attrs = [' class="l"' if i < left else "" for i in range(len(header))]
    head = "".join(f"<th{a}>{_h(t)}</th>" for a, t in zip(attrs, header, strict=True))
    body = "".join(
        "<tr>" + "".join(f"<td{a}>{c}</td>" for a, c in zip(attrs, row, strict=True)) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _delta(before: float, after: float) -> str:
    cls = "down" if after < before else "up" if after > before else ""
    return (
        f'<span class="{cls}">{_h(change(before, after))}</span>'
        if cls
        else _h(change(before, after))
    )


def html(r: Report) -> str:
    """One self-contained HTML page: no scripts, no external assets."""
    whatif = r.whatif is not None
    parts = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        f"<title>{_h(r.title)}</title><style>{_CSS}</style></head><body>",
        f"<h1>{_h(r.title)}</h1>",
    ]
    parts += [f"<p>{_h(line)}</p>" for line in _summary_lines(r)]
    header = ["session", "agent", "started (UTC)", "reqs", "cost"]
    show_range = whatif and (bool(r.range) or _any_range(r))
    if whatif:
        header += ["what-if", "change"] + (["range"] if show_range else [])
    rows = []
    for s in r.sessions:
        row = [f"<code>{_h(_short(s.id))}</code>", _h(s.agent), _h(_when(s.started))]
        row += [f"{s.requests:,}", _h(money(s.cost)) + ("*" if s.unpriced else "")]
        if whatif and s.whatif is not None:
            row += [_h(money(s.whatif)), _delta(s.cost, s.whatif)]
            if show_range:
                row.append(_h(span(s.range)))
        rows.append(row)
    parts.append(_html_table(header, rows, left=3))
    for s in r.sessions:
        parts.append(f"<details><summary><code>{_h(s.id)}</code> - {_h(_costs(s))}</summary>")
        if s.cwd:
            parts.append(f"<p>Directory: <code>{_h(s.cwd)}</code></p>")
        mh = ["model", "reqs", "input", "cache rd", "cache wr", "output", "cost"]
        if whatif:
            mh.append("what-if")
        mrows = []
        for m in s.models:
            u = m.usage
            mrow = [_h(m.model), f"{m.requests:,}", tokens(u.input), tokens(u.cache_read)]
            mrow += [tokens(u.cache_write), tokens(u.output)]
            mrow.append(_h(money(m.cost)) + ("*" if m.unpriced else ""))
            if whatif:
                mrow.append(_h(money(m.whatif or 0.0)))
            mrows.append(mrow)
        parts.append(_html_table(mh, mrows))
        if s.range:
            parts.append(f"<p>Range for this session: {_h(span(s.range))}.</p>")
        parts.append("</details>")
    for note in _footnotes(r):
        parts.append(f'<p class="note">{_h(note)}</p>')
    parts.append(
        '<p class="note">Generated by '
        '<a href="https://github.com/driftwright/rebill">rebill</a>.</p></body></html>'
    )
    return "\n".join(parts) + "\n"


def render(r: Report, fmt: str) -> str:
    if fmt == "markdown":
        return markdown(r)
    if fmt == "html":
        return html(r)
    raise ValueError(f"format must be one of {', '.join(FORMATS)}")
