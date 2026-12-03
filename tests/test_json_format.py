"""Pin the --json contract in docs/json.md: required fields and their types, per command."""

import json
import re
from pathlib import Path

import pytest

from rebill import __version__
from rebill.cli import JSON_FORMAT, main

DOC = (Path(__file__).resolve().parent.parent / "docs" / "json.md").read_text(encoding="utf-8")
NUM = (int, float)
OPT_NUM = (int, float, type(None))

TOKENS = {
    "input": int,
    "output": int,
    "cache_read": int,
    "reasoning": int,
    "cache_writes": dict,
}
LINE = {
    "key": str,
    "requests": int,
    "tokens": TOKENS,
    "cost": {k: NUM for k in ("input", "output", "cache_read", "cache_write", "total")},
    "unpriced_requests": int,
    "unpriced_models": list,
    "recorded_cost": OPT_NUM,
    "recorded_requests": int,
    "compared": {"requests": int, "recorded": NUM, "computed": NUM},
    "notes": list,
}
RANGE = (dict, type(None))
SETTINGS = [
    "model",
    "only_model",
    "scope",
    "token_scale",
    "cache_ttl",
    "cap_tool_output",
    "compact_at",
    "summary_tokens",
    "mode",
    "geo",
]
POLICY = [
    "swap_model",
    "match",
    "scope",
    "token_scale",
    "cache_ttl",
    "cap_tool_output",
    "compact_at",
    "summary_tokens",
    "mode",
    "geo",
]
SIDE = {"sessions": int, "requests": int, "unpriced_requests": int, "cost": NUM, "value": NUM}

SPEC = {
    "bill": {
        "group": str,
        "prices_as_of": str,
        "sessions": int,
        "lines": [LINE],
        "total": LINE,
        "import": {
            "files": int,
            "duplicate_records": int,
            "malformed_lines": int,
            "warnings": list,
        },
    },
    "whatif": {
        "group": str,
        "policy": {k: object for k in POLICY},
        "compactions": int,
        "changed_requests": int,
        "prices_as_of": str,
        "rows": [{"key": str, "recorded": LINE, "whatif": LINE}],
        "total": {"recorded": LINE, "whatif": LINE},
        "range": RANGE,
    },
    "compare": {
        "prices_as_of": str,
        "recorded": LINE,
        "scenarios": [
            {
                "name": str,
                "settings": {k: object for k in SETTINGS},
                "compactions": int,
                "total": LINE,
                "range": RANGE,
            }
        ],
    },
    "gate": {
        "metric": str,
        "unit": str,
        "limit_pct": NUM,
        "change_pct": OPT_NUM,
        "interval_pct": (list, type(None)),
        "confident": bool,
        "failed": bool,
        "too_few_sessions": bool,
        "prices_as_of": str,
        "sides": {"before": SIDE, "after": SIDE},
        "breakdown": {"by": str, "rows": [{k: NUM for k in ("before", "after", "change")}]},
    },
    "check": {
        "prices_as_of": str,
        "models": [
            {
                "model": str,
                "requests": int,
                "recorded": NUM,
                "computed": OPT_NUM,
                "gap_pct": OPT_NUM,
                "inferred_rates": (dict, type(None)),
                "fit_error_pct": OPT_NUM,
                "worst": [{"session": str, "turn": str, "recorded": NUM, "computed": NUM}],
            }
        ],
    },
}


def conforms(value, spec, path="$"):
    if isinstance(spec, dict):
        assert isinstance(value, dict), f"{path}: expected an object"
        for key, sub in spec.items():
            assert key in value, f"{path}.{key}: missing"
            conforms(value[key], sub, f"{path}.{key}")
    elif isinstance(spec, list):
        assert isinstance(value, list), f"{path}: expected a list"
        assert value, f"{path}: empty, so the test checks nothing; use richer fixtures"
        for i, item in enumerate(value):
            conforms(item, spec[0], f"{path}[{i}]")
    elif spec is not object:
        # bool is an int in Python; keep counts and flags apart.
        if spec in (int, NUM) or (isinstance(spec, tuple) and int in spec):
            assert not isinstance(value, bool), f"{path}: bool where a number belongs"
        assert isinstance(value, spec), f"{path}: {type(value).__name__}, expected {spec}"


def run(argv, capsys):
    main([*argv, "--json"])
    return json.loads(capsys.readouterr().out)


@pytest.fixture
def argv(fixtures, tmp_path):
    f = str(fixtures)
    return {
        "bill": ["bill", f],
        "whatif": ["whatif", f, "--cap-tool-output", "2k"],
        "compare": ["compare", f, "--sweep", "cache_ttl=1h"],
        "gate": ["gate", f, f, "--by", "model"],
        "check": ["check", f],
    }


@pytest.mark.parametrize("command", sorted(SPEC))
def test_output_matches_the_contract(command, argv, capsys):
    doc = run(argv[command], capsys)
    assert doc["format"] == JSON_FORMAT == 1
    assert doc["command"] == command
    assert doc["rebill_version"] == __version__
    assert list(doc)[:3] == ["format", "command", "rebill_version"]
    conforms(doc, SPEC[command])


@pytest.mark.parametrize("command", sorted(SPEC))
def test_every_pinned_field_is_documented(command):
    section = DOC.split(f"## `{command}`")[1].split("\n## ")[0]
    for key in SPEC[command]:
        assert f"`{key}`" in section, f"{command}.{key} is not in docs/json.md"


def test_line_fields_are_documented():
    section = DOC.split("## The line object")[1].split("\n## ")[0]
    for key in LINE:
        assert re.search(rf"\| `{key}` \|", section), key
