import copy
import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("check_prices", ROOT / "scripts" / "check_prices.py")
cp = importlib.util.module_from_spec(spec)
sys.modules["check_prices"] = cp  # dataclasses look their module up here
spec.loader.exec_module(cp)

PAGES = Path(__file__).parent / "fixtures" / "pricing"
TODAY = date(2026, 12, 3)


def tier(above=0, **prices):
    return {"above": above, **prices}


def model(provider, tiers, modes=None, periods=()):
    first = {"from": None, "tiers": tiers}
    if modes:
        first["modes"] = modes
    return {"provider": provider, "periods": [first, *periods]}


CW_A = {"5m": 6.25, "1h": 10}
TABLE = {
    "schema": 1,
    "as_of": "2026-11-01",
    "aliases": {},
    "mode_scales": {"anthropic": {"batch": 0.5}, "openai": {"batch": 0.5}},
    "models": {
        "claude-opus-9": model(
            "anthropic",
            [tier(input=5, output=25, cache_read=0.5, cache_write=CW_A)],
            modes={"fast": [tier(input=10, output=50, cache_read=1, cache_write=CW_A)]},
        ),
        "claude-haiku-9": model(
            "anthropic",
            [tier(input=0.1, output=0.5, cache_read=0.01, cache_write={"5m": 0.125, "1h": 0.2})],
        ),
        "claude-sonnet-9": model(
            "anthropic",
            [tier(input=3, output=15, cache_read=0.3, cache_write={"5m": 3.75, "1h": 6})],
        ),
        "gpt-9": model(
            "openai",
            [
                tier(input=2, output=9, cache_read=0.1, cache_write={"30m": 2.5, "12h": 5}),
                tier(
                    272_000, input=4, output=15, cache_read=0.2, cache_write={"30m": 5, "12h": 10}
                ),
            ],
            modes={
                "fast": [
                    tier(input=4, output=20, cache_read=0.2, cache_write={"30m": 5, "12h": 10}),
                    tier(
                        272_000,
                        input=8,
                        output=30,
                        cache_read=0.4,
                        cache_write={"30m": 10, "12h": 20},
                    ),
                ]
            },
            # A later price change for standard must not be compared with today's page.
            periods=[{"from": "2027-06-01", "tiers": [tier(input=99, output=99)]}],
        ),
        "gpt-9-mini": model("openai", [tier(input=0.25, output=2, cache_read=0.025)]),
        "gemini-9-pro": model(
            "google",
            [
                tier(input=2, output=12, cache_read=0.2),
                tier(200_000, input=4, output=18, cache_read=0.4),
            ],
        ),
    },
}


def pages():
    return {p: cp.PARSERS[p]((PAGES / f"{p}.md").read_text(encoding="utf-8")) for p in cp.PAGES}


def findings(table=TABLE):
    return {
        (f.kind, f.model, f.what): (f.table, f.page)
        for prov, page in pages().items()
        for f in cp.compare(table, prov, page, TODAY)
    }


def test_prices_cells_and_names():
    assert cp.price("$12.50 / MTok<sup>1</sup>") == 12.5
    assert cp.price("$1,200.00") == 1200
    assert cp.price("-") is None
    assert cp._claude_id("Claude Haiku 9 (for prompts over 100,000 tokens)") == (
        "claude-haiku-9",
        100_000,
    )
    assert cp._claude_id("Claude Sonnet 9 ([limited availability](https://x))") == (
        "claude-sonnet-9",
        0,
    )


def test_pages_parse_into_tiers():
    p = pages()
    haiku = p["anthropic"].standard["claude-haiku-9"]
    assert [t["above"] for t in haiku] == [0, 100_000]
    assert haiku[1]["cache_write"] == {"5m": 0.625, "1h": 1.0}
    assert p["anthropic"].modes["fast"]["claude-opus-9"] == [tier(input=10, output=50)]
    gpt = p["openai"].standard["gpt-9"]
    assert gpt[1]["above"] == 272_000 and gpt[1]["cache_write"] == {"30m": 5, "12h": 10}
    assert p["openai"].standard["gpt-9-pro"][0]["cache_read"] is None
    assert "gpt-9-audio" not in p["openai"].standard  # grouped modality tables are skipped
    assert p["openai"].later["gpt-9"]["ultrafast"][0]["input"] == 12
    google = p["google"]
    assert set(google.standard) == {"gemini-9-pro", "gemini-9-pro-tools"}  # live is skipped
    assert google.standard["gemini-9-pro"][1] == tier(200_000, input=4, output=18, cache_read=0.4)
    # Batch keeps the standard cache price ("Same as Standard"); a tab without both input
    # and output prices (Flex here) gives nothing. Priority is read like Batch.
    assert google.modes["batch"]["gemini-9-pro"] == [
        tier(input=1, output=6, cache_read=0.2),
        tier(200_000, input=2, output=9, cache_read=0.4),
    ]
    assert set(google.modes) == {"batch", "priority"}
    assert google.modes["priority"]["gemini-9-pro"] == [tier(input=3.6, output=21.6)]


def test_differences_are_found_and_matches_are_quiet():
    got = findings()
    assert got[("changed", "gpt-9", "standard base tier output")] == (9, 10)
    assert ("new tier", "claude-haiku-9", "standard long-context tier") in got
    # Batch at 0.5x would be $1.50; the page says $1.40.
    assert got[("scale", "claude-sonnet-9", "batch base tier input")] == (1.5, 1.4)
    # $0.125 printed as $0.13 is rounding, not a difference.
    assert not any(k[1] == "gpt-9-mini" for k in got)
    assert ("scheduled", "gpt-9", "ultrafast list price (later)") in got
    assert ("new model", "gpt-9-pro", "") in got
    assert ("new model", "gemini-9-pro-tools", "") in got
    assert not any(k[1] == "claude-opus-9" for k in got)
    # The table has no Gemini batch prices and no google mode_scales: listed, not guessed.
    assert ("new tier", "gemini-9-pro", "batch prices") in got
    assert ("new tier", "gemini-9-pro", "priority prices") in got
    assert not any(k[1] == "gpt-9" and "fast" in k[2] and k[0] == "changed" for k in got)


def test_apply_writes_only_decided_changes():
    table = copy.deepcopy(TABLE)
    found = [f for prov, page in pages().items() for f in cp.compare(table, prov, page, TODAY)]
    assert cp.apply(table, found, pages(), TODAY) == 2
    assert table["as_of"] == "2026-12-03"
    assert table["models"]["gpt-9"]["periods"][0]["tiers"][0]["output"] == 10
    assert table["models"]["gpt-9"]["periods"][1]["tiers"][0]["input"] == 99
    haiku = table["models"]["claude-haiku-9"]["periods"][0]["tiers"]
    assert haiku[1]["above"] == 100_000 and haiku[1]["output"] == 2.5
    left = {(k[0], k[2]) for k in findings(table) if k[0] in ("new tier", "changed")}
    # whole new modes are left for a person
    assert left == {("new tier", "batch prices"), ("new tier", "priority prices")}
    assert {k[0] for k in findings(table)} == {"scale", "scheduled", "new model", "new tier"}


def test_command_line(tmp_path, capsys):
    path = tmp_path / "prices.json"
    path.write_text(json.dumps(TABLE, indent=1) + "\n", encoding="utf-8")
    argv = ["--pages", str(PAGES), "--table", str(path), "--today", "2026-12-03"]
    assert cp.main(argv) == 1
    out = capsys.readouterr().out
    assert "## openai: https://developers.openai.com/api/docs/pricing.md" in out
    assert "- gpt-9 standard base tier output: table 9, page 10" in out
    assert cp.main([*argv, "--apply"]) == 1
    assert "Updated 2 model(s)" in capsys.readouterr().out
    assert json.loads(path.read_text())["as_of"] == "2026-12-03"
    assert cp.main([*argv, "--provider", "google"]) == 1  # batch, priority prices it lacks
    table = json.loads(path.read_text())
    table["models"]["gemini-9-pro"]["periods"][0]["modes"] = {
        "batch": [
            tier(input=1, output=6, cache_read=0.2),
            tier(200_000, input=2, output=9, cache_read=0.4),
        ],
        "priority": [tier(input=3.6, output=21.6)],
    }
    path.write_text(json.dumps(table), encoding="utf-8")
    assert cp.main([*argv, "--provider", "google"]) == 0  # only a new model: nothing to fix


def test_an_unreadable_page_is_an_error(tmp_path, capsys):
    (tmp_path / "google.md").write_text("# moved\n", encoding="utf-8")
    assert cp.main(["--pages", str(tmp_path), "--provider", "google"]) == 2
    assert "layout changed" in capsys.readouterr().err


@pytest.mark.parametrize("provider", sorted(cp.PAGES))
def test_bundled_table_has_every_parsed_provider(provider):
    table = json.loads((ROOT / "src" / "rebill" / "data" / "prices.json").read_text("utf-8"))
    assert any(m["provider"] == provider for m in table["models"].values())
