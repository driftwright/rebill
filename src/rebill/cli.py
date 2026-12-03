"""Command line: ``rebill bill`` and ``rebill prices``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import date

from rebill import __version__
from rebill.bill import GROUPS, Line, bill
from rebill.importers import Loaded, load_any
from rebill.model import Session
from rebill.pricing import PriceBook


def _book(path: str | None) -> PriceBook:
    book = PriceBook.default()
    return book.merged(PriceBook.load(path)) if path else book


def _tokens(n: int) -> str:
    for unit, size in (("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if n >= size:
            return f"{n / size:.1f}{unit}"
    return str(n)


def _money(x: float) -> str:
    return f"${x:,.2f}" if x >= 0.01 or x == 0 else f"${x:.4f}"


def _filter(sessions: list[Session], since: date | None) -> list[Session]:
    if since is None:
        return sessions
    for s in sessions:
        s.turns = [t for t in s.turns if t.timestamp is None or t.timestamp.date() >= since]
    return [s for s in sessions if s.turns]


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
            " Add them with --prices FILE."
        )
    if total.recorded_turns:
        ours = total.cost_of_recorded
        gap = (ours - total.recorded_cost) / total.recorded_cost * 100 if total.recorded_cost else 0
        notes.append(
            f"The agent recorded {_money(total.recorded_cost)} for {total.recorded_turns}"
            f" request(s) itself; these prices give {_money(ours)} for the same requests"
            f" ({gap:+.1f}%)."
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
    agents = tuple(args.agent) if args.agent else ("claude-code", "codex")
    loaded = load_any(args.paths or None, agents=agents)
    sessions = _filter(loaded.sessions, args.since)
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
        json.dump(doc, sys.stdout, indent=2)
        print()
        return 0
    if args.by != "total":
        print(_table(lines[: args.top] if args.top else lines, total, args.by))
    else:
        print(_table([], total, args.by))
    print()
    for note in _footer(total, loaded, book):
        print(note)
    return 0


def cmd_prices(args: argparse.Namespace) -> int:
    book = _book(args.prices)
    want = args.model
    for key in sorted(book._models):
        price = book._models[key]
        if want and want.lower().replace(".", "-") not in key:
            continue
        for period in price.periods:
            for tier in period.tiers:
                r = tier.rates
                writes = " ".join(f"{k}={v:g}" for k, v in r.cache_write.items())
                when = f" from {period.start}" if period.start else ""
                above = f" above {tier.above:,} prompt tokens" if tier.above else ""
                print(
                    f"{key}{when}{above}: in {r.input:g}  out {r.output:g}"
                    f"  cache read {r.cache_read:g}  {writes}".rstrip()
                )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rebill", description="Re-bill coding-agent sessions from local transcripts."
    )
    p.add_argument("--version", action="version", version=f"rebill {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("bill", help="price sessions at list prices")
    b.add_argument("paths", nargs="*", help="transcript files or directories (default: local)")
    b.add_argument("--by", choices=GROUPS, default="session", help="group rows by")
    b.add_argument("--agent", action="append", choices=("claude-code", "codex"))
    b.add_argument("--since", type=date.fromisoformat, help="only requests on/after YYYY-MM-DD")
    b.add_argument("--prices", help="JSON price table merged over the bundled one")
    b.add_argument("--top", type=int, help="show only the N most expensive rows")
    b.add_argument("--json", action="store_true", help="machine-readable output")
    b.set_defaults(func=cmd_bill)

    pr = sub.add_parser("prices", help="show the price table")
    pr.add_argument("model", nargs="?", help="filter by model id substring")
    pr.add_argument("--prices", help="JSON price table merged over the bundled one")
    pr.set_defaults(func=cmd_prices)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
