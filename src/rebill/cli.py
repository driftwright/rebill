"""Command line: ``rebill bill``, ``whatif``, ``compare``, ``report``, ``gate``, ``timeline``,
``check`` and ``prices``."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections.abc import Sequence
from datetime import date

from rebill import __version__
from rebill.bill import GROUPS, Comparison, Line, bill, compare
from rebill.calibrate import check, price_table
from rebill.gate import BREAKDOWNS, METRICS, UNITS, breakdown, gate
from rebill.importers import AGENTS, Loaded, load_any
from rebill.model import MODES, Session
from rebill.policies import SCOPES
from rebill.pricing import PriceBook
from rebill.report import FORMATS, build_report, held_fixed, render
from rebill.scenarios import (
    Scenario,
    Settings,
    build,
    cost_range,
    estimates,
    expand,
    load_file,
    parse_sweep,
    parse_tokens,
)
from rebill.sizing import calibrate
from rebill.timeline import KINDS, TTL_SECONDS, threads


class InputError(Exception):
    """A file the user named can't be read or isn't what it should be."""


def _book(path: str | None) -> PriceBook:
    book = PriceBook.default()
    if not path:
        return book
    try:
        extra = PriceBook.load(path)
    except (OSError, ValueError) as exc:
        raise InputError(f"Can't read the price table {path}: {_why(exc)}") from None
    except (TypeError, KeyError, AttributeError) as exc:
        raise InputError(
            f"Can't read the price table {path}: not in the price table format"
            f" (see `rebill check --infer-prices` or the bundled table; {exc})"
        ) from None
    return book.merged(extra)


def _why(exc: Exception) -> str:
    if isinstance(exc, OSError) and exc.strerror:
        return exc.strerror
    if isinstance(exc, json.JSONDecodeError):
        return f"not valid JSON ({exc.msg}, line {exc.lineno})"
    return str(exc) or type(exc).__name__


def _tokens(n: int) -> str:
    for unit, size in (("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if n >= size:
            return f"{n / size:.1f}{unit}"
    return str(n)


def _money(x: float) -> str:
    return f"${x:,.2f}" if x >= 0.01 or x == 0 else f"${x:.4f}"


JSON_FORMAT = 1  # bump only for a breaking change to --json output; see docs/json.md


def _emit_json(command: str, doc: dict) -> None:
    """Print ``doc`` with the header every ``--json`` output starts with."""
    head = {"format": JSON_FORMAT, "command": command, "rebill_version": __version__}
    json.dump({**head, **doc}, sys.stdout, indent=2)
    print()


def token_count(text: str) -> int:
    """``150000``, ``150k`` or ``1.5m`` as a token count, for argparse."""
    try:
        return parse_tokens(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _filter(
    sessions: list[Session], since: date | None, until: date | None = None
) -> list[Session]:
    """Keep requests dated ``since`` to ``until`` (UTC days, both inclusive).

    Requests without a timestamp are kept, as they can't be placed on a day.
    """
    if since is None and until is None:
        return sessions
    for s in sessions:
        s.turns = [
            t
            for t in s.turns
            if t.timestamp is None
            or (
                (since is None or t.timestamp.date() >= since)
                and (until is None or t.timestamp.date() <= until)
            )
        ]
    return [s for s in sessions if s.turns]


def _window_text(args: argparse.Namespace, side: str = "") -> str:
    since, until = getattr(args, f"{side}since"), getattr(args, f"{side}until")
    parts = [f"from {since}" if since else "", f"to {until}" if until else ""]
    parts = [p for p in parts if p]
    return ", " + " ".join(parts) if parts else ""


def _window(args: argparse.Namespace, side: str = "") -> tuple[date | None, date | None]:
    since = getattr(args, f"{side}since")
    until = getattr(args, f"{side}until")
    if since and until and until < since:
        raise InputError(
            f"--{side.replace('_', '-')}until {until} is before --"
            f"{side.replace('_', '-')}since {since}."
        )
    return since, until


def _table(lines: list[Line], total: Line, group: str) -> str:
    header = (group, "reqs", "input", "cache rd", "cache wr", "output", "cost")
    rows = [header]
    for line in [*lines, total]:
        u = line.usage
        cost = _money(line.cost.total) + ("*" if line.unpriced_turns else "")
        rows.append(
            (
                line.key if len(line.key) <= 40 else line.key[:37] + "...",
                str(line.turns),
                _tokens(u.input),
                _tokens(u.cache_read),
                _tokens(u.cache_write),
                _tokens(u.output),
                cost,
            )
        )
    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]

    def fmt(r: Sequence[str]) -> str:
        cells = [r[0].ljust(widths[0])] + [
            c.rjust(w) for c, w in zip(r[1:], widths[1:], strict=True)
        ]
        return "  ".join(cells)

    rule = fmt(["-" * w for w in widths])
    out = [fmt(rows[0]), rule, *(fmt(r) for r in rows[1:-1])]
    if len(rows) > 2:
        out.append(rule)
    out.append(fmt(rows[-1]))
    return "\n".join(out)


def _footer(total: Line, loaded: Loaded, book: PriceBook) -> list[str]:
    notes = []
    if total.unpriced_turns:
        models = ", ".join(sorted(total.unpriced_models))
        notes.append(
            f"* {total.unpriced_turns} request(s) on models with no price, not included: {models}."
            " Add them with --prices FILE, or infer rates from recorded costs"
            " with `rebill check --infer-prices FILE`."
        )
    if total.compared_turns:
        theirs, ours = total.compared_recorded, total.cost_of_recorded
        gap = (ours - theirs) / theirs * 100 if theirs else 0
        notes.append(
            f"The agent recorded {_money(theirs)} for {total.compared_turns} priced"
            f" request(s); these prices give {_money(ours)} for the same requests ({gap:+.1f}%)."
        )
    if total.recorded_turns > total.compared_turns:
        left = total.recorded_turns - total.compared_turns
        notes.append(
            f"The agent recorded {_money(total.recorded_cost - total.compared_recorded)}"
            f" for {left} request(s) on models with no price here."
        )
    if loaded.duplicate_records:
        notes.append(f"Merged {loaded.duplicate_records} repeated usage record(s).")
    if loaded.malformed_lines:
        notes.append(f"Skipped {loaded.malformed_lines} unreadable line(s).")
    notes.extend(dict.fromkeys(total.cost.notes))
    notes.append(f"List prices as of {book.as_of}; cache writes priced per lifetime.")
    return notes


def cmd_bill(args: argparse.Namespace) -> int:
    book = _book(args.prices)
    agents = tuple(args.agent) if args.agent else AGENTS
    loaded = load_any(args.paths or None, agents=agents)
    sessions = _filter(loaded.sessions, *_window(args))
    if not sessions:
        print("No sessions found.", file=sys.stderr)
        return 1
    lines, total = bill(sessions, book, group=args.by)
    if args.json:
        doc = {
            "group": args.by,
            "prices_as_of": book.as_of,
            "sessions": len(sessions),
            "lines": [line.to_dict() for line in lines],
            "total": total.to_dict(),
            "import": {
                "files": loaded.files,
                "duplicate_records": loaded.duplicate_records,
                "malformed_lines": loaded.malformed_lines,
                "warnings": loaded.warnings,
            },
        }
        _emit_json("bill", doc)
        return 0
    if args.by != "total":
        print(_table(lines[: args.top] if args.top else lines, total, args.by))
    else:
        print(_table([], total, args.by))
    print()
    for note in _footer(total, loaded, book):
        print(note)
    return 0


def _compare_table(rows: list[Comparison], total: Comparison, group: str) -> str:
    def pct(row: Comparison) -> str:
        p = row.change_pct
        return "n/a" if p is None else f"{p:+.1f}%"

    def cost(line: Line) -> str:
        return _money(line.cost.total) + ("*" if line.unpriced_turns else "")

    header = (group, "reqs", "recorded", "what-if", "change", "%")
    table = [header]
    for row in [*rows, total]:
        key = row.key if len(row.key) <= 40 else row.key[:37] + "..."
        sign = "+" if row.change >= 0 else "-"
        table.append(
            (
                key,
                str(row.baseline.turns),
                cost(row.baseline),
                cost(row.scenario),
                f"{sign}{_money(abs(row.change))}",
                pct(row),
            )
        )
    widths = [max(len(r[i]) for r in table) for i in range(len(header))]

    def fmt(r: Sequence[str]) -> str:
        cells = [r[0].ljust(widths[0])] + [
            c.rjust(w) for c, w in zip(r[1:], widths[1:], strict=True)
        ]
        return "  ".join(cells).rstrip()

    rule = fmt(["-" * w for w in widths])
    out = [fmt(table[0]), rule, *(fmt(r) for r in table[1:-1])]
    if len(table) > 2:
        out.append(rule)
    out.append(fmt(table[-1]))
    return "\n".join(out)


def _settings_from_args(args: argparse.Namespace) -> Settings:
    return Settings(
        model=args.model,
        only_model=args.only_model,
        scope=args.scope,
        token_scale=args.token_scale,
        cache_ttl=args.cache_ttl,
        cap_tool_output=args.cap_tool_output,
        compact_at=args.compact_at,
        summary_tokens=args.summary_tokens,
        mode=args.mode,
        geo=args.geo,
    )


def cmd_whatif(args: argparse.Namespace) -> int:
    book = _book(args.prices)
    try:
        settings = _settings_from_args(args)
    except ValueError as exc:
        print(f"{exc}.", file=sys.stderr)
        return 2
    if settings.empty:
        print(
            "Give at least one of --model, --cache-ttl, --cap-tool-output, --compact-at,"
            " --mode or --geo.",
            file=sys.stderr,
        )
        return 2
    if args.model and args.model not in book:
        print(f"No price for {args.model!r}; add it with --prices FILE.", file=sys.stderr)
        return 2
    built = build(settings)
    policy, swap, compact = built.policy, built.swap, built.compact
    described = settings.describe(include_model=False)
    agents = tuple(args.agent) if args.agent else AGENTS
    loaded = load_any(args.paths or None, agents=agents)
    sessions = _filter(loaded.sessions, *_window(args))
    if not sessions:
        print("No sessions found.", file=sys.stderr)
        return 1
    rows, total = compare(sessions, book, policy, group=args.by)
    changed = sum(t.requests for s in sessions for t in s.turns if policy(s, t) != t)
    spread = cost_range(sessions, book, settings)
    if args.json:
        doc = {
            "group": args.by,
            "policy": {
                "swap_model": args.model,
                "match": args.only_model,
                "scope": args.scope,
                "token_scale": args.token_scale,
                "cache_ttl": args.cache_ttl,
                "cap_tool_output": args.cap_tool_output,
                "compact_at": args.compact_at,
                "summary_tokens": args.summary_tokens if args.compact_at else None,
                "mode": settings.mode,
                "geo": settings.geo,
            },
            "compactions": compact.compactions if compact else 0,
            "changed_requests": changed,
            "prices_as_of": book.as_of,
            "rows": [
                {"key": r.key, "recorded": r.baseline.to_dict(), "whatif": r.scenario.to_dict()}
                for r in rows
            ],
            "total": {"recorded": total.baseline.to_dict(), "whatif": total.scenario.to_dict()},
            "range": _range_doc(spread, settings),
        }
        _emit_json("whatif", doc)
        return 0
    shown = rows[: args.top] if args.top else rows
    print(_compare_table(shown if args.by != "total" else [], total, args.by))
    print()
    if swap is not None:
        moved = sum(t.requests for s in sessions for t in s.turns if swap.applies(t))
        scale = f" with tokens x{args.token_scale:g}" if args.token_scale != 1 else ""
        described.append(f"{args.model} for {moved} request(s){scale}")
    print(
        f"What-if: {' and '.join(described)}. {changed} of {total.baseline.turns} request(s)"
        " billed differently."
    )
    if spread is not None and _money(spread[0]) != _money(spread[1]):
        print(f"Range: {_money(spread[0])} to {_money(spread[1])}, {_range_words(settings)}.")
    if compact is not None:
        print(
            f"Replayed {compact.compactions} compaction(s), each adding a summary request"
            f" of {args.summary_tokens:,} output tokens."
        )
    held = held_fixed(settings, sessions)
    print(f"Held fixed: {', '.join(held)}.")
    if total.baseline.unpriced_turns or total.scenario.unpriced_turns:
        print("* includes requests with no price, left out of that column.")
    return 0


def _range_words(settings: Settings) -> str:
    return "with " + " and ".join(estimates(settings))


def _range_doc(spread: tuple[float, float] | None, settings: Settings) -> dict | None:
    if spread is None:
        return None
    return {"low": spread[0], "high": spread[1], "from": estimates(settings)}


def cmd_compare(args: argparse.Namespace) -> int:
    book = _book(args.prices)
    try:
        base, scenarios = load_file(args.policies) if args.policies else (Settings(), [])
        scenarios = expand(base, scenarios, [parse_sweep(spec) for spec in args.sweep or []])
    except (OSError, ValueError) as exc:
        print(f"{exc}", file=sys.stderr)
        return 2
    if not scenarios:
        print("Nothing to compare: give --policies FILE and/or --sweep KEY=V1,V2.", file=sys.stderr)
        return 2
    for sc in scenarios:
        if sc.settings.model and sc.settings.model not in book:
            print(f"{sc.name}: no price for {sc.settings.model!r}.", file=sys.stderr)
            return 2
    agents = tuple(args.agent) if args.agent else AGENTS
    sessions = _filter(load_any(args.paths or None, agents=agents).sessions, *_window(args))
    if not sessions:
        print("No sessions found.", file=sys.stderr)
        return 1
    _, recorded = bill(sessions, book, group="total")
    results: list[tuple[Scenario, Line, int, tuple[float, float] | None]] = []
    for sc in scenarios:
        built = build(sc.settings)
        _, line = bill(sessions, book, group="total", reprice=built.policy)
        n = built.compact.compactions if built.compact else 0
        results.append((sc, line, n, cost_range(sessions, book, sc.settings)))
    if args.json:
        doc = {
            "prices_as_of": book.as_of,
            "recorded": recorded.to_dict(),
            "scenarios": [
                {
                    "name": sc.name,
                    "settings": {k: getattr(sc.settings, k) for k in Settings.names()},
                    "compactions": n,
                    "total": line.to_dict(),
                    "range": _range_doc(spread, sc.settings),
                }
                for sc, line, n, spread in results
            ],
        }
        _emit_json("compare", doc)
        return 0
    base_cost = recorded.cost.total
    cheapest = min(results, key=lambda r: r[1].cost.total)[0].name
    table = [("scenario", "reqs", "cost", "change", "%", "")]
    table.append(("recorded", str(recorded.turns), _money(base_cost), "", "", ""))
    for sc, line, n, spread in results:
        change = line.cost.total - base_cost
        pct = f"{change / base_cost * 100:+.1f}%" if base_cost else "n/a"
        notes = []
        if spread is not None and _money(spread[0]) != _money(spread[1]):
            notes.append(f"{_money(spread[0])}-{_money(spread[1])}")
        if n:
            notes.append(f"{n} compactions")
        if sc.name == cheapest and change < 0:
            notes.append("cheapest")
        sign = "+" if change >= 0 else "-"
        table.append(
            (
                sc.name,
                str(line.turns),
                _money(line.cost.total) + ("*" if line.unpriced_turns else ""),
                f"{sign}{_money(abs(change))}",
                pct,
                ", ".join(notes),
            )
        )
    widths = [max(len(r[i]) for r in table) for i in range(len(table[0]))]
    for i, row in enumerate(table):
        cells = [row[0].ljust(widths[0])]
        cells += [c.rjust(w) for c, w in zip(row[1:5], widths[1:5], strict=True)]
        print("  ".join([*cells, row[5]]).rstrip())
        if i == 0:
            print("  ".join("-" * w for w in widths[:5]))
    ranged = [
        sc.settings
        for sc, _, _, spread in results
        if spread is not None and _money(spread[0]) != _money(spread[1])
    ]
    if ranged:
        found = sorted({e for st in ranged for e in estimates(st)})
        print(f"\nRanges rest on {'; '.join(found)}.")
    if recorded.unpriced_turns:
        print("\n* requests on models with no price are left out; add them with --prices FILE.")
    return 0


def _gap(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.1f}h"


def cmd_report(args: argparse.Namespace) -> int:
    book = _book(args.prices)
    try:
        settings = _settings_from_args(args)
    except ValueError as exc:
        print(f"{exc}.", file=sys.stderr)
        return 2
    if args.model and args.model not in book:
        print(f"No price for {args.model!r}; add it with --prices FILE.", file=sys.stderr)
        return 2
    agents = tuple(args.agent) if args.agent else AGENTS
    sessions = _filter(load_any(args.paths or None, agents=agents).sessions, *_window(args))
    if not sessions:
        print("No sessions found.", file=sys.stderr)
        return 1
    report = build_report(
        sessions,
        book,
        settings=None if settings.empty else settings,
        top=args.top or None,
        title=args.title,
    )
    text = render(report, args.format)
    if args.output:
        try:
            with open(args.output, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        except OSError as exc:
            raise InputError(f"Can't write the report to {args.output}: {_why(exc)}") from None
        print(f"Wrote {args.output}.", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0


def _gate_lines(v, markdown: bool) -> list[str]:
    def side(name: str, sd) -> tuple[str, ...]:
        each = _money(sd.value(v.metric))
        return (name, str(sd.sessions), f"{sd.requests:,}", _money(sd.total), each)

    pct = "n/a" if v.change_pct is None else f"{v.change_pct:+.1f}%"
    spread = f"{v.interval[0]:+.1f}% to {v.interval[1]:+.1f}%" if v.interval else "n/a"
    judged = ", judged on the low end of the interval" if v.confident else ""
    rows = [side("before", v.before), side("after", v.after)]
    head = ("", "sessions", "requests", "cost", f"{v.metric} per {v.unit}")
    if markdown:
        out = ["| " + " | ".join(head) + " |", "| --- | ---: | ---: | ---: | ---: |"]
        out += ["| " + " | ".join(r) + " |" for r in rows]
    else:
        widths = [max(len(r[i]) for r in [head, *rows]) for i in range(len(head))]
        out = [
            "  ".join(
                c.ljust(w) if i == 0 else c.rjust(w)
                for i, (c, w) in enumerate(zip(r, widths, strict=True))
            )
            for r in [head, *rows]
        ]
    out += [
        "",
        f"Change in {v.metric} cost per {v.unit}: {pct} (90% interval {spread}); "
        f"limit +{v.limit_pct:g}%{judged}.",
    ]
    return out


def _share_lines(rows, by: str, unit: str, markdown: bool) -> list[str]:
    head = (by, "before", "after", "change")
    table = [
        (
            r.key,
            _money(r.before),
            _money(r.after),
            ("+" if r.change >= 0 else "-") + _money(abs(r.change)),
        )
        for r in rows
    ]
    title = f"Where the mean cost per {unit} moved, by {by}:"
    if markdown:
        out = [title, "", "| " + " | ".join(head) + " |", "| --- | ---: | ---: | ---: |"]
        return out + ["| " + " | ".join(_md_cell(c) for c in r) + " |" for r in table]
    widths = [max(len(r[i]) for r in [head, *table]) for i in range(len(head))]
    out = [title]
    for r in [head, *table]:
        cells = [r[0].ljust(widths[0])] + [
            c.rjust(w) for c, w in zip(r[1:], widths[1:], strict=True)
        ]
        out.append("  ".join(cells).rstrip())
    return out


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|")


def cmd_gate(args: argparse.Namespace) -> int:
    book = _book(args.prices)
    agents = tuple(args.agent) if args.agent else AGENTS
    before = _filter(load_any([args.before], agents=agents).sessions, *_window(args, "before_"))
    after = _filter(load_any([args.after], agents=agents).sessions, *_window(args, "after_"))
    for name, found in (("before", before), ("after", after)):
        if not found:
            where = _window_text(args, f"{name}_")
            print(
                f"No sessions found in the {name} set ({getattr(args, name)}{where}).",
                file=sys.stderr,
            )
            return 2
    verdict = gate(
        before,
        after,
        book,
        limit_pct=args.max_increase,
        metric=args.metric,
        unit=args.per,
        confident=args.confident,
        min_sessions=args.min_sessions,
    )
    unpriced = verdict.before.unpriced + verdict.after.unpriced
    shares = breakdown(before, after, book, by=args.by, unit=args.per) if args.by else None
    if args.json:
        doc = {
            "metric": verdict.metric,
            "unit": verdict.unit,
            "limit_pct": verdict.limit_pct,
            "change_pct": verdict.change_pct,
            "interval_pct": list(verdict.interval) if verdict.interval else None,
            "confident": verdict.confident,
            "failed": verdict.failed,
            "too_few_sessions": verdict.too_few,
            "prices_as_of": book.as_of,
            "sides": {
                name: {
                    "sessions": sd.sessions,
                    "requests": sd.requests,
                    "unpriced_requests": sd.unpriced,
                    "cost": sd.total,
                    "value": sd.value(verdict.metric),
                }
                for name, sd in (("before", verdict.before), ("after", verdict.after))
            },
            "breakdown": None
            if shares is None
            else {
                "by": args.by,
                "rows": [
                    {"key": r.key, "before": r.before, "after": r.after, "change": r.change}
                    for r in shares
                ],
            },
        }
        _emit_json("gate", doc)
    else:
        print("\n".join(_gate_lines(verdict, args.format == "markdown")))
        if shares is not None:
            print()
            print("\n".join(_share_lines(shares, args.by, args.per, args.format == "markdown")))
    status, message = 0, f"PASS: within +{args.max_increase:g}%."
    if unpriced and not args.allow_unpriced:
        status = 2
        message = (
            f"CAN'T JUDGE: {unpriced} request(s) on models with no price would count as free."
            " Add them with --prices FILE, or pass --allow-unpriced."
        )
    elif verdict.too_few:
        status = 2
        message = (
            f"CAN'T JUDGE: fewer than {args.min_sessions} sessions on a side"
            f" ({verdict.before.sessions} before, {verdict.after.sessions} after)."
        )
    elif verdict.failed:
        status = 1
        message = f"FAIL: cost per {args.per} rose past +{args.max_increase:g}%."
    print(("\n" if not args.json else "") + message, file=sys.stderr if args.json else sys.stdout)
    return status


def cmd_timeline(args: argparse.Namespace) -> int:
    book = _book(args.prices)
    agents = tuple(args.agent) if args.agent else AGENTS
    sessions = load_any(args.paths or None, agents=agents).sessions
    matches = [s for s in sessions if s.id.startswith(args.session)]
    if len(matches) != 1:
        found = "no session" if not matches else f"{len(matches)} sessions"
        print(f"{found} matching {args.session!r}.", file=sys.stderr)
        return 1
    session = matches[0]
    counts = dict.fromkeys(KINDS, 0)
    idle_cost = 0.0
    out = [f"session {session.id} ({session.agent}) {session.cwd or ''}".rstrip()]
    for name, steps in threads(session).items():
        out.append(f"\n[{name}]")
        out.append(
            f"{'time':8}  {'gap':>6}  {'kind':12}  {'prompt':>7}  {'read':>7}  {'write':>7}"
            f"  {'out':>6}  {'cost':>8}  model"
        )
        for step in steps:
            t, u = step.turn, step.turn.usage
            counts[step.kind] += 1
            cost = book.price(t)
            if step.kind == "idle-rebuild" and cost is not None:
                idle_cost += cost.cache_write
            when = t.timestamp.strftime("%H:%M:%S") if t.timestamp else "-"
            out.append(
                f"{when:8}  {_gap(step.gap):>6}  {step.kind:12}  {_tokens(u.prompt):>7}"
                f"  {_tokens(u.cache_read):>7}  {_tokens(u.cache_write):>7}"
                f"  {_tokens(u.output):>6}  {_money(cost.total) if cost else '?':>8}  {t.model}"
            )
    print("\n".join(out))
    print()
    print(", ".join(f"{n} {k}" for k, n in counts.items() if n))
    cal = calibrate(session)
    if cal.calibrated:
        print(
            f"Tool output sizes: real prompt growth is x{cal.factor:.2f} the text estimate"
            f" (median of {cal.samples} tool steps)."
        )
    if counts["idle-rebuild"]:
        print(
            f"Cache writes on idle rebuilds: {_money(idle_cost)}. Try: rebill whatif --cache-ttl 1h"
        )
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    book = _book(args.prices)
    agents = tuple(args.agent) if args.agent else AGENTS
    loaded = load_any(args.paths or None, agents=agents)
    sessions = _filter(loaded.sessions, *_window(args))
    checks = check(sessions, book, worst=args.worst)
    if args.infer_prices:
        doc = price_table(checks, as_of=date.today().isoformat())
        try:
            with open(args.infer_prices, "w", encoding="utf-8") as fh:
                json.dump(doc, fh, indent=1)
                fh.write("\n")
        except OSError as exc:
            raise InputError(
                f"Can't write inferred prices to {args.infer_prices}: {_why(exc)}"
            ) from None
    if args.json:
        out = []
        for mc in checks:
            out.append(
                {
                    "model": mc.model,
                    "requests": mc.turns,
                    "recorded": mc.recorded,
                    "computed": mc.computed,
                    "gap_pct": mc.gap_pct,
                    "inferred_rates": mc.inferred,
                    "fit_error_pct": mc.fit_error,
                    "worst": [
                        {
                            "session": d.session,
                            "turn": d.turn.id,
                            "recorded": d.recorded,
                            "computed": d.computed,
                        }
                        for d in mc.worst
                    ],
                }
            )
        _emit_json("check", {"prices_as_of": book.as_of, "models": out})
        return 0
    if not checks:
        print("No requests with a recorded cost to check against.")
        return 0
    for mc in checks:
        head = f"{mc.model}: {mc.turns} request(s), agent recorded {_money(mc.recorded)}"
        if mc.computed is None:
            print(head + "; no price here.")
        else:
            print(head + f", list price gives {_money(mc.computed)} ({mc.gap_pct:+.1f}%).")
            for d in mc.worst:
                if abs(d.gap) < 1e-9:
                    continue
                print(
                    f"    {d.session} {d.turn.id}: recorded {_money(d.recorded)},"
                    f" computed {_money(d.computed)}"
                )
        if mc.inferred:
            rates = "  ".join(f"{k} {v:.4g}" for k, v in mc.inferred.items())
            fit = f" (fits recorded total within {abs(mc.fit_error or 0):.2f}%)"
            print(f"    implied $/MTok: {rates}{fit}")
    if args.infer_prices:
        print(f"\nWrote inferred prices for unpriced models to {args.infer_prices}.")
    return 0


def cmd_prices(args: argparse.Namespace) -> int:
    book = _book(args.prices)
    want = args.model
    for key in sorted(book._models):
        price = book._models[key]
        if want and want.lower().replace(".", "-") not in key:
            continue
        for period in price.periods:
            when = f" from {period.start}" if period.start else ""
            groups = [("", period.tiers), *((f" {m}", t) for m, t in period.modes.items())]
            for mode, tiers in groups:
                for tier in tiers:
                    r = tier.rates
                    writes = " ".join(f"{k}={v:g}" for k, v in r.cache_write.items())
                    above = f" above {tier.above:,} prompt tokens" if tier.above else ""
                    print(
                        f"{key}{mode}{when}{above}: in {r.input:g}  out {r.output:g}"
                        f"  cache read {r.cache_read:g}  {writes}".rstrip()
                    )
    if not want:
        for label, scales in (("mode", book._mode_scales), ("geo", book._geo_scales)):
            for provider, by_name in sorted(scales.items()):
                for name, factor in sorted(by_name.items()):
                    print(f"{provider} {name} ({label}): x{factor:g} on standard prices")
    return 0


def _whatif_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", help="bill matching requests as this model")
    p.add_argument(
        "--cache-ttl", choices=tuple(TTL_SECONDS), help="replay with this prompt-cache lifetime"
    )
    p.add_argument(
        "--cap-tool-output",
        type=token_count,
        metavar="TOKENS",
        help="cut every tool result to this many tokens (e.g. 4k)",
    )
    p.add_argument(
        "--compact-at",
        type=token_count,
        metavar="TOKENS",
        help="compact a thread when its prompt would pass this size (e.g. 150k)",
    )
    p.add_argument(
        "--summary-tokens",
        type=token_count,
        default=4_000,
        metavar="TOKENS",
        help="size of each compaction summary (default 4k)",
    )
    p.add_argument(
        "--mode", choices=MODES, help="bill every request in this mode (e.g. standard, fast)"
    )
    p.add_argument("--geo", help="bill every request as run here (us, or global for default)")
    p.add_argument("--only-model", metavar="GLOB", help="only swap requests whose model matches")
    p.add_argument("--scope", choices=SCOPES, default="all", help="main thread, subagents or all")
    p.add_argument(
        "--token-scale", type=float, default=1.0, help="multiply token counts (tokenizer change)"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rebill", description="Re-bill coding-agent sessions from local transcripts."
    )
    p.add_argument("--version", action="version", version=f"rebill {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("bill", help="price sessions at list prices")
    b.add_argument("paths", nargs="*", help="transcript files or directories (default: local)")
    b.add_argument("--by", choices=GROUPS, default="session", help="group rows by")
    b.add_argument("--agent", action="append", choices=AGENTS)
    b.add_argument("--prices", help="JSON price table merged over the bundled one")
    b.add_argument("--top", type=int, help="show only the N most expensive rows")
    b.add_argument("--json", action="store_true", help="machine-readable output")
    b.set_defaults(func=cmd_bill)

    w = sub.add_parser("whatif", help="what the same sessions would cost on another model")
    w.add_argument("paths", nargs="*", help="transcript files or directories (default: local)")
    _whatif_options(w)
    w.add_argument("--by", choices=GROUPS, default="total", help="group rows by")
    w.add_argument("--agent", action="append", choices=AGENTS)
    w.add_argument("--prices", help="JSON price table merged over the bundled one")
    w.add_argument("--top", type=int, help="show only the N most expensive rows")
    w.add_argument("--json", action="store_true", help="machine-readable output")
    w.set_defaults(func=cmd_whatif)

    cp = sub.add_parser("compare", help="several what-ifs side by side (policy file, sweeps)")
    cp.add_argument("paths", nargs="*", help="transcript files or directories (default: local)")
    cp.add_argument("--policies", metavar="FILE", help="TOML file with [base] and [scenario.*]")
    cp.add_argument(
        "--sweep",
        action="append",
        metavar="KEY=V1,V2",
        help="one scenario per value, e.g. compact-at=60k,100k (repeat to cross)",
    )
    cp.add_argument("--agent", action="append", choices=AGENTS)
    cp.add_argument("--prices", help="JSON price table merged over the bundled one")
    cp.add_argument("--json", action="store_true", help="machine-readable output")
    cp.set_defaults(func=cmd_compare)

    rp = sub.add_parser("report", help="a Markdown or HTML bill with a drill-down per session")
    rp.add_argument("paths", nargs="*", help="transcript files or directories (default: local)")
    rp.add_argument("--format", choices=FORMATS, default="markdown", help="default: markdown")
    rp.add_argument("-o", "--output", metavar="FILE", help="write here instead of stdout")
    rp.add_argument("--title", help="heading for the report")
    rp.add_argument("--top", type=int, default=20, help="sessions to detail (default 20; 0 = all)")
    _whatif_options(rp)
    rp.add_argument("--agent", action="append", choices=AGENTS)
    rp.add_argument("--prices", help="JSON price table merged over the bundled one")
    rp.set_defaults(func=cmd_report)

    g = sub.add_parser("gate", help="fail when cost per session rose between two transcript sets")
    g.add_argument("before", help="transcripts from before the change (file or directory)")
    g.add_argument("after", help="transcripts from after the change (file or directory)")
    g.add_argument(
        "--max-increase", type=float, default=10.0, metavar="PCT", help="limit in %% (default 10)"
    )
    g.add_argument("--metric", choices=METRICS, default="mean", help="default: mean")
    g.add_argument("--per", choices=UNITS, default="session", help="cost per session or request")
    g.add_argument(
        "--confident",
        action="store_true",
        help="fail only when the low end of the 90%% interval passes the limit",
    )
    g.add_argument("--min-sessions", type=int, default=3, help="per side (default 3)")
    g.add_argument(
        "--by", choices=BREAKDOWNS, help="also show where the mean cost moved, by model or agent"
    )
    g.add_argument("--allow-unpriced", action="store_true", help="judge even with unpriced models")
    g.add_argument("--format", choices=("text", "markdown"), default="text")
    for side in ("before", "after"):
        g.add_argument(
            f"--{side}-since",
            type=date.fromisoformat,
            metavar="YYYY-MM-DD",
            help=f"only requests on/after this day (UTC) in the {side} set",
        )
        g.add_argument(
            f"--{side}-until",
            type=date.fromisoformat,
            metavar="YYYY-MM-DD",
            help=f"only requests on/before this day (UTC) in the {side} set",
        )
    g.add_argument("--agent", action="append", choices=AGENTS)
    g.add_argument("--prices", help="JSON price table merged over the bundled one")
    g.add_argument("--json", action="store_true", help="machine-readable output")
    g.set_defaults(func=cmd_gate)

    t = sub.add_parser("timeline", help="cache hits and misses, request by request")
    t.add_argument("session", help="session id or a unique prefix of it")
    t.add_argument("paths", nargs="*", help="transcript files or directories (default: local)")
    t.add_argument("--agent", action="append", choices=AGENTS)
    t.add_argument("--prices", help="JSON price table merged over the bundled one")
    t.set_defaults(func=cmd_timeline)

    c = sub.add_parser("check", help="compare prices with costs the agents recorded")
    c.add_argument("paths", nargs="*", help="transcript files or directories (default: local)")
    c.add_argument("--agent", action="append", choices=AGENTS)
    c.add_argument("--prices", help="JSON price table merged over the bundled one")
    c.add_argument("--worst", type=int, default=3, help="disagreeing requests to list per model")
    c.add_argument(
        "--infer-prices", metavar="FILE", help="write rates implied for unpriced models to FILE"
    )
    c.add_argument("--json", action="store_true", help="machine-readable output")
    c.set_defaults(func=cmd_check)

    pr = sub.add_parser("prices", help="show the price table")
    pr.add_argument("model", nargs="?", help="filter by model id substring")
    pr.add_argument("--prices", help="JSON price table merged over the bundled one")
    pr.set_defaults(func=cmd_prices)
    for sub_ in (b, w, cp, rp, c):
        sub_.add_argument(
            "--since", type=date.fromisoformat, help="only requests on/after YYYY-MM-DD (UTC)"
        )
        sub_.add_argument(
            "--until", type=date.fromisoformat, help="only requests on/before YYYY-MM-DD (UTC)"
        )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except InputError as exc:
        print(exc, file=sys.stderr)
        return 2
    except sqlite3.DatabaseError as exc:
        print(f"Can't read an OpenCode database: {exc}.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
