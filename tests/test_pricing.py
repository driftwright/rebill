import json
from datetime import date, datetime, timezone

import pytest

from rebill import Usage
from rebill.pricing import PriceBook, normalize_model


@pytest.mark.parametrize(
    "raw",
    [
        "claude-sonnet-4-5-20250929",
        "claude-sonnet-4-5",
        "anthropic/claude-sonnet-4.5",
        "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        "claude-sonnet-4-5@20250929",
        "Claude-Sonnet-4-5[1m]",
    ],
)
def test_normalize_model_strips_provider_cloud_and_date_decorations(raw):
    assert normalize_model(raw) == "claude-sonnet-4-5"


def test_default_book_prices_sonnet_46_with_cache_lifetimes():
    book = PriceBook.default()
    usage = Usage(
        input=1_000_000,
        output=1_000_000,
        cache_read=1_000_000,
        cache_writes={"5m": 1_000_000, "1h": 1_000_000},
    )
    cost = book.cost(usage, "claude-sonnet-4-6")
    assert cost.input == pytest.approx(3)
    assert cost.output == pytest.approx(15)
    assert cost.cache_read == pytest.approx(0.3)
    assert cost.cache_write == pytest.approx(3.75 + 6)
    assert cost.notes == ()


def test_long_context_tier_is_chosen_from_the_whole_prompt():
    book = PriceBook.default()
    # 150k uncached + 60k cache read = 210k prompt: over Sonnet 4.5's 200k line.
    long = Usage(input=150_000, cache_read=60_000, output=1_000)
    short = Usage(input=150_000, cache_read=50_000, output=1_000)
    assert book.cost(long, "claude-sonnet-4-5").input == pytest.approx(150_000 * 6 / 1e6)
    assert book.cost(short, "claude-sonnet-4-5").input == pytest.approx(150_000 * 3 / 1e6)
    assert book.cost(long, "claude-sonnet-4-5").output == pytest.approx(1_000 * 22.5 / 1e6)


def test_openai_long_context_threshold_is_272k():
    book = PriceBook.default()
    assert book.cost(Usage(input=272_000), "gpt-5.4").input == pytest.approx(272_000 * 2.5 / 1e6)
    assert book.cost(Usage(input=272_001), "gpt-5.4").input == pytest.approx(272_001 * 5 / 1e6)


def test_aliases_and_unknown_models():
    book = PriceBook.default()
    u = Usage(input=1_000_000)
    assert book.cost(u, "gpt-5-codex").total == pytest.approx(book.cost(u, "gpt-5").total)
    assert book.cost(u, "some-local-model") is None
    assert "gpt-5.1" in book and "gpt-5-1" in book


def test_missing_cache_lifetime_falls_back_and_says_so():
    book = PriceBook.default()
    cost = book.cost(Usage(cache_writes={"12h": 1_000_000}), "claude-opus-4-5")
    assert cost.cache_write == pytest.approx(6.25)
    assert "12h" in cost.notes[0]


def test_periods_are_selected_by_request_date(tmp_path):
    doc = {
        "schema": 1,
        "models": {
            "m": {
                "periods": [
                    {"from": None, "tiers": [{"input": 1, "output": 1}]},
                    {"from": "2026-09-01", "tiers": [{"input": 2, "output": 2}]},
                ]
            }
        },
    }
    path = tmp_path / "p.json"
    path.write_text(json.dumps(doc))
    book = PriceBook.load(path)
    u = Usage(input=1_000_000)
    assert book.cost(u, "m", date(2026, 8, 31)).total == 1
    assert book.cost(u, "m", datetime(2026, 9, 1, tzinfo=timezone.utc)).total == 2
    assert book.cost(u, "m").total == 2


def test_merged_override_wins():
    base = PriceBook.default()
    over = PriceBook.from_dict(
        {"models": {"claude-haiku-4-5": {"periods": [{"tiers": [{"input": 9, "output": 9}]}]}}}
    )
    book = base.merged(over)
    assert book.cost(Usage(input=1_000_000), "claude-haiku-4-5").total == 9
    assert "gpt-5" in book


def test_bundled_table_is_internally_consistent():
    book = PriceBook.default()
    assert len(book) > 30
    for key in ("claude-opus-4-5", "claude-haiku-5-5", "gpt-5", "gpt-6-sol"):
        price = book.lookup(key)
        for period in price.periods:
            for tier in period.tiers:
                r = tier.rates
                assert r.cache_read <= r.input <= r.output
