import pytest

from rebill.policies import CacheTTL, CompactAt, SwapModel, ToolOutputCap
from rebill.scenarios import Settings, build, parse_tokens


def test_parse_tokens():
    assert parse_tokens(1500) == 1500
    assert parse_tokens("4k") == 4000
    assert parse_tokens("0.5M") == 500_000
    for bad in ("many", True, -1):
        with pytest.raises(ValueError):
            parse_tokens(bad)


def test_from_mapping_accepts_dashes_and_token_strings_over_a_base():
    base = Settings(cache_ttl="1h")
    s = Settings.from_mapping({"compact-at": "60k", "model": "claude-sonnet-4-6"}, base)
    assert s == Settings(cache_ttl="1h", compact_at=60_000, model="claude-sonnet-4-6")
    with pytest.raises(ValueError, match="unknown setting 'colour'"):
        Settings.from_mapping({"colour": "red"})
    with pytest.raises(ValueError):
        Settings.from_mapping({"cache_ttl": "2h"})


def test_build_orders_the_chain():
    s = Settings(model="gpt-5", cache_ttl="5m", cap_tool_output=4000, compact_at=100_000)
    built = build(s)
    kinds = [type(p) for p in built.policy.policies]
    assert kinds == [ToolOutputCap, CompactAt, CacheTTL, SwapModel]
    assert built.compact is built.policy.policies[1] and built.swap is built.policy.policies[3]
    assert Settings().empty and not s.empty
    assert s.describe()[-1] == "gpt-5"
    assert len(s.describe(include_model=False)) == 3


POLICIES = """
[base]
cache_ttl = "5m"

[scenario.sonnet]
model = "claude-sonnet-4-6"
only-model = "claude-opus-*"

[scenario.tight]
compact_at = "60k"
cap_tool_output = 4000
"""


def test_policy_file_scenarios_start_from_base(tmp_path):
    from rebill.scenarios import load_file

    path = tmp_path / "p.toml"
    path.write_text(POLICIES)
    base, scenarios = load_file(str(path))
    assert base == Settings(cache_ttl="5m")
    assert [s.name for s in scenarios] == ["sonnet", "tight"]
    assert scenarios[0].settings.only_model == "claude-opus-*"
    assert scenarios[1].settings == Settings(
        cache_ttl="5m", compact_at=60_000, cap_tool_output=4000
    )


@pytest.mark.parametrize(
    "text, message",
    [
        ("[extra]\nx = 1\n", "unknown table"),
        ("[scenario.a]\nmodel = 'x'\nfoo = 1\n", "scenario 'a': unknown setting 'foo'"),
        ("[scenario]\na = 1\n", "must be a table"),
    ],
)
def test_policy_file_errors_name_the_problem(tmp_path, text, message):
    from rebill.scenarios import load_file

    path = tmp_path / "p.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        load_file(str(path))


def test_sweeps_cross_with_scenarios_or_base():
    from rebill.scenarios import Scenario, expand, parse_sweep

    sweep = [parse_sweep("compact-at=60k, 100k"), parse_sweep("cache_ttl=5m,1h")]
    names = [s.name for s in expand(Settings(), [], sweep)]
    assert names == [
        "compact-at=60k cache_ttl=5m",
        "compact-at=60k cache_ttl=1h",
        "compact-at=100k cache_ttl=5m",
        "compact-at=100k cache_ttl=1h",
    ]
    named = expand(Settings(), [Scenario("opus", Settings(model="claude-opus-4-5"))], sweep[:1])
    assert [s.name for s in named] == ["opus compact-at=60k", "opus compact-at=100k"]
    assert named[1].settings.model == "claude-opus-4-5"
    assert expand(Settings(), [], []) == []
    with pytest.raises(ValueError):
        parse_sweep("compact-at")


def test_cli_compare(fixtures, tmp_path, capsys):
    import json

    from rebill.cli import main

    path = tmp_path / "p.toml"
    path.write_text(POLICIES)
    argv = ["compare", str(fixtures), "--policies", str(path), "--sweep", "cache_ttl=5m,1h"]
    assert main([*argv, "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    names = [s["name"] for s in doc["scenarios"]]
    assert names == [
        "sonnet cache_ttl=5m",
        "sonnet cache_ttl=1h",
        "tight cache_ttl=5m",
        "tight cache_ttl=1h",
    ]
    assert doc["scenarios"][0]["settings"]["model"] == "claude-sonnet-4-6"
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[2].startswith("recorded") and "cheapest" in out
    assert main(["compare", str(fixtures)]) == 2
    assert "Nothing to compare" in capsys.readouterr().err
    assert main(["compare", str(fixtures), "--sweep", "model=made-up"]) == 2
