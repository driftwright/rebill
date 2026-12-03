import pytest

from rebill import Usage


def test_prompt_counts_every_input_side_bucket_once():
    u = Usage(input=10, cache_read=100, cache_writes={"5m": 20, "1h": 5}, output=7)
    assert u.cache_write == 25
    assert u.prompt == 135
    assert u.total == 142


def test_addition_merges_cache_lifetimes():
    a = Usage(input=1, cache_writes={"5m": 2})
    b = Usage(output=3, cache_writes={"5m": 4, "1h": 5}, reasoning=1)
    s = a + b
    assert s == Usage(input=1, output=3, cache_writes={"5m": 6, "1h": 5}, reasoning=1)
    assert Usage.sum([a, b, Usage()]) == s


def test_zero_cache_writes_are_dropped_and_mapping_is_read_only():
    u = Usage(cache_writes={"5m": 0, "1h": 3})
    assert dict(u.cache_writes) == {"1h": 3}
    with pytest.raises(TypeError):
        u.cache_writes["5m"] = 1  # type: ignore[index]


def test_negative_counts_are_rejected():
    with pytest.raises(ValueError):
        Usage(input=-1)
    with pytest.raises(ValueError):
        Usage(cache_writes={"5m": -2})
