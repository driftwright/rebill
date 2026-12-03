"""Compare rebill's bundled price table with the providers' published prices.

    python scripts/check_prices.py                      # fetch the pages, print the differences
    python scripts/check_prices.py --pages DIR          # use saved copies instead of fetching
    python scripts/check_prices.py --apply              # write the differences into prices.json

Each provider publishes a Markdown version of its pricing page; this script
reads the tables in it and compares them, model by model and field by field,
with the period in force today in ``src/rebill/data/prices.json``:

* standard prices, including long-context tiers;
* per-model mode prices the page lists (Anthropic and OpenAI fast, OpenAI
  ultrafast), and scheduled ultrafast list prices against a dated period;
* batch and flex prices against the table's ``mode_scales`` (Anthropic, OpenAI),
  or against per-model tiers (Gemini's Batch, Flex and Priority tabs).

``--apply`` writes changed prices for models already in the table and sets
``as_of``; new models, scheduled prices and scale mismatches are only listed,
since they need a decision. The report names each page it read, so it can go
straight into the pull request that carries the change. Exit status is 1 when
the table disagrees with a page, 0 when it matches.

This is a maintenance tool: rebill itself never makes network calls.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

TABLE = Path(__file__).resolve().parent.parent / "src" / "rebill" / "data" / "prices.json"

PAGES = {
    "anthropic": "https://platform.claude.com/docs/en/about-claude/pricing.md",
    "openai": "https://developers.openai.com/api/docs/pricing.md",
    "google": "https://ai.google.dev/gemini-api/docs/pricing.md.txt",
    "deepseek": "https://api-docs.deepseek.com/quick_start/pricing.md",
    "zai": "https://docs.z.ai/guides/overview/pricing.md",
}
OPENAI_LONG = 272_000
PRICE = re.compile(r"\$\s*(\d[\d,]*(?:\.\d+)?)")
FIELDS = ("input", "output", "cache_read", "cache_write")


@dataclass
class Published:
    """What one page lists: standard tiers and mode tiers per model, in table form."""

    source: str
    standard: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    modes: dict[str, dict[str, list[dict[str, Any]]]] = field(default_factory=dict)
    # Prices announced to start later: model -> mode -> tiers.
    later: dict[str, dict[str, list[dict[str, Any]]]] = field(default_factory=dict)


@dataclass(frozen=True)
class Finding:
    kind: str  # "changed", "new tier", "new model", "scheduled", "scale"
    provider: str
    model: str
    what: str
    table: Any = None
    page: Any = None

    def line(self) -> str:
        if self.kind == "new model":
            return f"- {self.model}: on the page, not in the table"
        if self.kind == "new tier":
            return f"- {self.model} {self.what}: on the page ({_fmt(self.page)}), not in the table"
        return f"- {self.model} {self.what}: table {_fmt(self.table)}, page {_fmt(self.page)}"


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, dict):
        return ", ".join(f"{k} {_fmt(v)}" for k, v in value.items())
    return str(value)


# --- reading the pages ------------------------------------------------------


def price(cell: str) -> float | None:
    """``$12.50 / MTok<sup>1</sup>`` as 12.5; ``-`` or no price as None."""
    found = PRICE.search(cell)
    return float(found.group(1).replace(",", "")) if found else None


def md_tables(text: str) -> Iterator[tuple[str, list[dict[str, str]]]]:
    """Each pipe table with the nearest heading above it, rows keyed by header."""
    heading = ""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
        if line.startswith("|") and i + 1 < len(lines) and set(lines[i + 1].strip()) <= set("|:- "):
            header = [c.strip() for c in line.strip("|").split("|")]
            rows = []
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows.append(dict(zip(header, cells, strict=False)))
                i += 1
            yield heading, rows
            continue
        i += 1


def _tiered(rows: list[tuple[int, dict[str, Any]]]) -> list[dict[str, Any]]:
    return [dict(t, above=above) for above, t in sorted(rows, key=lambda r: r[0])]


def _claude_id(name: str) -> tuple[str, int]:
    """``Claude Haiku 5.5 (for prompts over 100,000 tokens)`` -> (``claude-haiku-5-5``, 100000)."""
    over = re.search(r"over ([\d,]+) tokens", name)
    name = re.sub(r"\(.*", "", name).strip()
    model = "-".join(name.lower().replace(".", "-").split())
    return model, int(over.group(1).replace(",", "")) if over else 0


def parse_anthropic(text: str, source: str = PAGES["anthropic"]) -> Published:
    out = Published(source)
    std: dict[str, list] = {}
    modes: dict[str, dict[str, list]] = {"fast": {}, "batch": {}}
    for heading, rows in md_tables(text):
        if not rows or "Model" not in rows[0]:
            continue
        for row in rows:
            model, above = _claude_id(row["Model"])
            if not model.startswith("claude-"):
                continue
            if heading == "Model pricing":
                tier = {
                    "input": price(row.get("Base input tokens", "")),
                    "output": price(row.get("Output tokens", "")),
                    "cache_read": price(row.get("Cache hits and refreshes", "")),
                    "cache_write": {
                        "5m": price(row.get("5m cache writes", "")),
                        "1h": price(row.get("1h cache writes", "")),
                    },
                }
                std.setdefault(model, []).append((above, tier))
            elif heading == "Fast mode pricing":
                tier = {
                    "input": price(row.get("Input", "")),
                    "output": price(row.get("Output", "")),
                }
                modes["fast"].setdefault(model, []).append((above, tier))
            elif heading == "Batch processing":
                tier = {
                    "input": price(row.get("Batch input", "")),
                    "output": price(row.get("Batch output", "")),
                }
                modes["batch"].setdefault(model, []).append((above, tier))
    out.standard = {m: _tiered(rows) for m, rows in std.items()}
    out.modes = {mode: {m: _tiered(r) for m, r in by.items()} for mode, by in modes.items()}
    return out


_OPENAI_SECTIONS = {
    "Standard pricing data": ("now", "standard"),
    "Batch pricing data": ("now", "batch"),
    "Flex pricing data": ("now", "flex"),
    "Fast pricing data": ("now", "fast"),
    "Ultrafast pricing data": ("now", "ultrafast"),
    "Ultrafast promotion pricing data": ("now", "ultrafast"),
    "Ultrafast list pricing data": ("later", "ultrafast"),
}


def _openai_tiers(row: dict[str, str]) -> list[dict[str, Any]]:
    def tier(prefix: str) -> dict[str, Any] | None:
        get = lambda name: price(row.get(f"{prefix}{name}", "-"))  # noqa: E731
        t = {
            "input": get("input"),
            "output": get("output"),
            "cache_read": get("cached input"),
            "cache_write": {"30m": get("30m write"), "12h": get("12h write")},
        }
        return t if t["input"] is not None else None

    if "Input" in row:  # the short table: one tier
        t = {
            "input": price(row["Input"]),
            "output": price(row.get("Output", "-")),
            "cache_read": price(row.get("Cached input", "-")),
        }
        return [dict(t, above=0)] if t["input"] is not None else []
    tiers = []
    for above, prefix in ((0, "Short context "), (OPENAI_LONG, "Long context ")):
        t = tier(prefix)
        if t is not None:
            tiers.append(dict(t, above=above))
    return tiers


def parse_openai(text: str, source: str = PAGES["openai"]) -> Published:
    out = Published(source)
    for heading, rows in md_tables(text):
        if heading not in _OPENAI_SECTIONS:
            continue
        when, mode = _OPENAI_SECTIONS[heading]
        for row in rows:
            model = re.sub(r"\(.*", "", row.get("Model", "")).strip()
            tiers = _openai_tiers(row)
            if not model or not tiers:
                continue
            if when == "later":
                out.later.setdefault(model, {})[mode] = tiers
            elif mode == "standard":
                out.standard[model] = tiers
            else:
                out.modes.setdefault(mode, {})[model] = tiers
    return out


def _gemini_amounts(cell: str) -> list[tuple[int, float]]:
    """``$2.00, prompts <= 200k tokens / $4.00, prompts > 200k`` as [(0, 2.0), (200000, 4.0)]."""
    found: dict[int, float] = {}
    for line in cell.splitlines():
        line = line.strip()
        if "storage" in line or "per hour" in line or not line.startswith("$"):
            continue
        lower = line.lower()
        if "audio" in lower and "text" not in lower:
            continue
        over = re.search(r">\s*(\d+)k", lower)
        above = int(over.group(1)) * 1000 if over else 0
        value = price(line)
        if value is not None:
            found.setdefault(above, value)
    return sorted(found.items())


# Gemini models priced per image, per second of audio or per session, not per text token.
GEMINI_SKIP = re.compile(r"live|image|banana|robotics|native-audio|tts|transcribe|omni|embedding")


def _row(rows: dict[str, list], prefix: str) -> list:
    return next((v for k, v in rows.items() if k.startswith(prefix)), [])


GEMINI_MODES = ("batch", "flex", "priority")  # tabs read besides Standard


def _gemini_tiers(body: str) -> list[dict[str, Any]]:
    """Tiers from one Markdoc pricing table: input, output and context-caching rows."""
    rows: dict[str, list[tuple[int, float]]] = {}
    for block in body.split("---"):
        bullets = [b for b in re.split(r"\n\s*\* ", "\n" + block.strip()) if b.strip()]
        if len(bullets) >= 3:
            rows[bullets[0].strip().lower()] = _gemini_amounts(bullets[2])
    inp, outp, cache = (_row(rows, k) for k in ("input price", "output price", "context caching"))
    if not inp or not outp:
        return []  # audio-only, image or live models: not token-priced the same way
    tiers = []
    for above, value in inp:
        tier: dict[str, Any] = {"input": value, "output": dict(outp).get(above)}
        if cache:
            # "Same as Standard" on batch and flex tabs: the price is still printed below it.
            tier["cache_read"] = dict(cache).get(above)
        tiers.append(dict(tier, above=above))
    return tiers


def parse_google(text: str, source: str = PAGES["google"]) -> Published:
    out = Published(source)
    for section in re.split(r"\n## ", text)[1:]:
        head = section.split("{% hr /%}")[0]
        ids = re.findall(r"\[`([a-z0-9.\-]+)`\]", head)
        if not ids or not ids[0].startswith("gemini") or GEMINI_SKIP.search(ids[0]):
            continue
        tabs = dict(re.findall(r'\{% tab title="([^"]+)" %\}(.*?)\{% /tab %\}', section, re.S))
        standard = _gemini_tiers(tabs.get("Standard", section.split("{% /table %}")[0]))
        if not standard:
            continue
        for model in ids:
            out.standard[model] = standard
        for mode in GEMINI_MODES:
            tiers = _gemini_tiers(tabs.get(mode.title(), ""))
            for model in ids if tiers else ():
                out.modes.setdefault(mode, {})[model] = tiers
    return out


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def parse_deepseek(text: str, source: str = PAGES["deepseek"]) -> Published:
    """DeepSeek lists models as columns and peak/off-peak as rows.

    Standard tiers hold the peak prices; the off-peak prices go in an
    ``off-peak`` mode, which the table's schedule picks by request time.
    """
    published = Published(source)
    lines = text.splitlines()
    models: list[str] = []
    peak: dict[str, dict[str, Any]] = {}
    off_peak: dict[str, dict[str, Any]] = {}
    for line in lines:
        if not line.strip().startswith("|"):
            continue
        cells = _cells(line)
        if not models and cells[0] == "MODEL":
            models = [re.sub(r"\(\d+\)$", "", c) for c in cells if c != "MODEL"]
            peak = {m: {"above": 0} for m in models}
            off_peak = {m: {"above": 0} for m in models}
            continue
        if not models or not cells[0].startswith("PRICING"):
            continue
        label = " ".join(cells[1 : -len(models)]).upper()
        period = cells[-len(models) - 1].upper()
        if "CACHE HIT" in label:
            field_name = "cache_read"
        elif "CACHE MISS" in label or "INPUT" in label:
            field_name = "input"
        elif "OUTPUT" in label:
            field_name = "output"
        else:
            continue
        target = peak if period == "PEAK" else off_peak if period == "OFF-PEAK" else None
        if target is None:
            continue
        for model, cell in zip(models, cells[-len(models) :], strict=True):
            value = price(cell)
            if value is not None:
                target[model][field_name] = value
    for model in models:
        if "input" in peak[model]:
            published.standard[model] = [peak[model]]
        if "input" in off_peak[model]:
            published.modes.setdefault("off-peak", {})[model] = [off_peak[model]]
    return published


def parse_zai(text: str, source: str = PAGES["zai"]) -> Published:
    """Z.ai's model tables: Model | Input | Cached Input | Cached Input Storage | Output."""
    published = Published(source)
    for _, rows in md_tables(text):
        for row in rows:
            name = row.get("Model", "").strip().strip("`")
            if not name.lower().startswith("glm-") or "input" not in {k.lower() for k in row}:
                continue
            lower = {k.lower(): v for k, v in row.items()}
            tier: dict[str, Any] = {"above": 0}
            for column, field_name in (
                ("input", "input"),
                ("output", "output"),
                ("cached input", "cache_read"),
            ):
                value = price(lower.get(column, ""))
                if value is not None:
                    tier[field_name] = value
            if "input" in tier and "output" in tier:
                published.standard[name.lower()] = [tier]
    return published


PARSERS = {
    "anthropic": parse_anthropic,
    "openai": parse_openai,
    "google": parse_google,
    "deepseek": parse_deepseek,
    "zai": parse_zai,
}


# --- comparing --------------------------------------------------------------


def period_in_force(entry: dict[str, Any], today: date) -> dict[str, Any]:
    started = [p for p in entry["periods"] if p["from"] is None or p["from"] <= today.isoformat()]
    return max(started, key=lambda p: p["from"] or "")


def _close(a: Any, b: Any, tolerance: float = 1e-9) -> bool:
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= tolerance


def _compare_tiers(
    provider: str,
    model: str,
    label: str,
    table: list[dict],
    page: list[dict],
    tolerance: float = 1e-9,
) -> Iterator[Finding]:
    for i, published in enumerate(page):
        name = "long-context tier" if published["above"] else "base tier"
        where = f"{label} {name}"
        if i >= len(table):
            yield Finding("new tier", provider, model, where, page=_strip(published))
            continue
        bundled = table[i]
        if published["above"] and published["above"] != bundled.get("above"):
            yield Finding(
                "changed",
                provider,
                model,
                f"{where} starts above",
                bundled.get("above"),
                published["above"],
            )
        for key in FIELDS:
            new = published.get(key)
            if new is None:
                continue
            if isinstance(new, dict):
                for ttl, value in new.items():
                    old = (bundled.get(key) or {}).get(ttl)
                    if value is not None and not _close(old, value, tolerance):
                        yield Finding(
                            "changed", provider, model, f"{where} {key} {ttl}", old, value
                        )
            elif not _close(bundled.get(key), new, tolerance):
                yield Finding("changed", provider, model, f"{where} {key}", bundled.get(key), new)


def _strip(tier: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in tier.items() if k != "above" and v is not None}


def compare(table: dict[str, Any], provider: str, page: Published, today: date) -> list[Finding]:
    models = {k: v for k, v in table["models"].items() if v.get("provider") == provider}
    found: list[Finding] = []
    for model, tiers in page.standard.items():
        if model not in models:
            if model not in table.get("aliases", {}):
                found.append(Finding("new model", provider, model, ""))
            continue
        period = period_in_force(models[model], today)
        found += _compare_tiers(provider, model, "standard", period["tiers"], tiers)
    scales = table.get("mode_scales", {}).get(provider, {})
    for mode, by_model in page.modes.items():
        for model, tiers in by_model.items():
            if model not in models:
                continue
            period = period_in_force(models[model], today)
            if mode in period.get("modes", {}):
                found += _compare_tiers(provider, model, mode, period["modes"][mode], tiers)
            elif mode in scales:
                derived = [
                    {k: _scaled(v, scales[mode]) for k, v in t.items() if k != "above"}
                    | {"above": t["above"]}
                    for t in period["tiers"]
                ]
                # Pages print scaled prices to the cent (half of $0.25 shows as $0.13).
                for f in _compare_tiers(
                    provider, model, mode, derived, tiers, tolerance=0.005 + 1e-9
                ):
                    found.append(Finding("scale", f.provider, f.model, f.what, f.table, f.page))
            else:
                found.append(
                    Finding("new tier", provider, model, f"{mode} prices", page=_strip(tiers[0]))
                )
    for model, by_mode in page.later.items():
        if model not in models:
            continue
        future = [
            p for p in models[model]["periods"] if p["from"] and p["from"] > today.isoformat()
        ]
        for mode, tiers in by_mode.items():
            listed = [p for p in future if mode in p.get("modes", {})]
            if not listed:
                found.append(
                    Finding(
                        "scheduled",
                        provider,
                        model,
                        f"{mode} list price (later)",
                        "no dated period",
                        _strip(tiers[0]),
                    )
                )
                continue
            for f in _compare_tiers(
                provider,
                model,
                f"{mode} from {listed[-1]['from']}",
                listed[-1]["modes"][mode],
                tiers,
            ):
                found.append(Finding("scheduled", f.provider, f.model, f.what, f.table, f.page))
    return found


def _scaled(value: Any, factor: float) -> Any:
    if isinstance(value, dict):
        return {k: v * factor for k, v in value.items()}
    return value * factor if isinstance(value, (int, float)) else value


def apply(
    table: dict[str, Any], findings: list[Finding], pages: dict[str, Published], today: date
) -> int:
    """Write changed standard and mode prices into ``table``; returns how many models changed."""
    changed = set()
    for f in findings:
        if f.kind not in ("changed", "new tier") or f.what.endswith("prices"):
            continue
        entry = table["models"][f.model]
        period = period_in_force(entry, today)
        page = pages[f.provider]
        label = f.what.split(" ")[0]
        tiers = page.standard[f.model] if label == "standard" else page.modes[label][f.model]
        target = period["tiers"] if label == "standard" else period["modes"][label]
        for i, published in enumerate(tiers):
            values = {k: v for k, v in published.items() if v is not None}
            if isinstance(values.get("cache_write"), dict):
                values["cache_write"] = {k: v for k, v in values["cache_write"].items() if v}
                if not values["cache_write"]:
                    del values["cache_write"]
            if i < len(target):
                target[i].update(values)
            else:
                target.append(values)
        changed.add(f.model)
    if changed:
        table["as_of"] = today.isoformat()
    return len(changed)


# --- command line -----------------------------------------------------------


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "rebill-price-check"})
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
        return response.read().decode("utf-8")


def report(findings: list[Finding], pages: dict[str, Published], today: date) -> str:
    out = [f"Price check, {today.isoformat()}", ""]
    titles = {
        "changed": "Prices that differ",
        "new tier": "Prices on the page the table lacks",
        "scale": "Mode prices that don't match mode_scales",
        "scheduled": "Announced prices",
        "new model": "Models on the page, not in the table",
    }
    for provider, page in pages.items():
        mine = [f for f in findings if f.provider == provider]
        out.append(f"## {provider}: {page.source}")
        priced = sum(len(by) for by in page.modes.values())
        out += ["", f"Read {len(page.standard)} model(s) and {priced} mode price list(s)."]
        if not mine:
            out += ["", "Matches the table.", ""]
            continue
        for kind, title in titles.items():
            rows = [f.line() for f in mine if f.kind == kind]
            if rows:
                out += ["", f"{title}:", *rows]
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--pages", type=Path, help="read <provider>.md from this directory")
    p.add_argument("--provider", action="append", choices=tuple(PAGES))
    p.add_argument("--table", type=Path, default=TABLE, help="price table to check")
    p.add_argument("--apply", action="store_true", help="write changed prices into the table")
    p.add_argument("--today", type=date.fromisoformat, default=date.today())
    p.add_argument("--save", type=Path, help="save the fetched pages to this directory")
    args = p.parse_args(argv)
    table = json.loads(args.table.read_text(encoding="utf-8"))
    pages: dict[str, Published] = {}
    for provider in args.provider or PAGES:
        if args.pages:
            text = (args.pages / f"{provider}.md").read_text(encoding="utf-8")
        else:
            text = fetch(PAGES[provider])
            if args.save:
                args.save.mkdir(parents=True, exist_ok=True)
                (args.save / f"{provider}.md").write_text(text, encoding="utf-8")
        pages[provider] = PARSERS[provider](text)
        if not pages[provider].standard:
            print(
                f"{provider}: no prices found on the page; has its layout changed?", file=sys.stderr
            )
            return 2
    findings = [f for prov, page in pages.items() for f in compare(table, prov, page, args.today)]
    print(report(findings, pages, args.today))
    if args.apply:
        n = apply(table, findings, pages, args.today)
        args.table.write_text(json.dumps(table, indent=1, ensure_ascii=False) + "\n", "utf-8")
        print(f"Updated {n} model(s) in {args.table}.")
    return 1 if any(f.kind != "new model" for f in findings) else 0


if __name__ == "__main__":
    raise SystemExit(main())
