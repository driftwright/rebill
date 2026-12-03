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
