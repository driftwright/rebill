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


MTOK = Usage(
    input=1_000_000, output=1_000_000, cache_read=1_000_000, cache_writes={"5m": 1_000_000}
)


def test_anthropic_fast_mode_has_its_own_rates_and_cache_multipliers_on_top():
    book = PriceBook.default()
    cost = book.cost(MTOK, "claude-opus-5-5", mode="fast")
    assert (cost.input, cost.output) == pytest.approx((8, 40))
    # Opus 5.5 reads cache at 0.05x and writes 5-minute entries at 1.25x of input.
    assert cost.cache_read == pytest.approx(0.4)
    assert cost.cache_write == pytest.approx(10)
    assert cost.notes == ()


def test_batch_and_flex_halve_every_bucket():
    book = PriceBook.default()
    standard = book.cost(MTOK, "claude-sonnet-4-6")
    batch = book.cost(MTOK, "claude-sonnet-4-6", mode="batch")
    assert batch.total == pytest.approx(standard.total / 2)
    assert batch.cache_write == pytest.approx(standard.cache_write / 2)
    gpt = Usage(input=1_000_000, output=1_000_000, cache_read=1_000_000)
    assert book.cost(gpt, "gpt-5", mode="flex").total == pytest.approx((1.25 + 10 + 0.125) / 2)


def test_openai_fast_rates_follow_the_long_context_tier():
    book = PriceBook.default()
    assert book.cost(Usage(output=1_000_000), "gpt-5", mode="fast").output == pytest.approx(20)
    long = Usage(input=300_000)
    assert book.cost(long, "gpt-6.2-sol", mode="fast").input == pytest.approx(0.3 * 8)


def test_ultrafast_price_changes_on_its_dated_period():
    book = PriceBook.default()
    u = Usage(input=100_000)  # short context
    promo = book.cost(u, "gpt-6.2-sol", date(2027, 2, 28), mode="ultrafast")
    assert promo.input == pytest.approx(0.1 * 6)
    listed = book.cost(u, "gpt-6.2-sol", date(2027, 3, 1), mode="ultrafast")
    assert listed.input == pytest.approx(0.1 * 12)
    assert book.cost(u, "gpt-6.2-sol", date(2027, 3, 1)).input == pytest.approx(0.1 * 2)


def test_us_inference_is_1_1x_and_global_is_standard():
    book = PriceBook.default()
    standard = book.cost(MTOK, "claude-opus-5-5").total
    assert book.cost(MTOK, "claude-opus-5-5", geo="us").total == pytest.approx(standard * 1.1)
    for geo in ("global", "not_available", None):
        assert book.cost(MTOK, "claude-opus-5-5", geo=geo).total == pytest.approx(standard)
    fast_us = book.cost(MTOK, "claude-opus-5-5", mode="fast", geo="us")
    assert fast_us.total == pytest.approx(
        book.cost(MTOK, "claude-opus-5-5", mode="fast").total * 1.1
    )


def test_unpriced_mode_or_geo_is_priced_at_standard_with_a_note():
    book = PriceBook.default()
    u = Usage(input=1_000_000)
    cost = book.cost(u, "claude-haiku-4-5", mode="fast")
    assert cost.input == pytest.approx(1)
    assert cost.notes == ("no fast price for claude-haiku-4-5; priced at standard",)
    eu = book.cost(u, "claude-haiku-4-5", geo="eu")
    assert eu.input == pytest.approx(1)
    assert "no eu inference price" in eu.notes[0]


def test_price_uses_the_turns_mode_and_geo():
    from rebill import Turn

    book = PriceBook.default()
    turn = Turn("t", "claude-opus-5-5", Usage(output=1_000_000), mode="fast", geo="us")
    assert book.price(turn).output == pytest.approx(44)


def test_override_tables_merge_mode_and_geo_scales():
    base = PriceBook.default()
    extra = PriceBook.from_dict({"models": {}, "geo_scales": {"anthropic": {"eu": 1.2}}})
    book = base.merged(extra)
    u = Usage(input=1_000_000)
    assert book.cost(u, "claude-opus-5-5", geo="eu").input == pytest.approx(4.8)
    assert book.cost(u, "claude-opus-5-5", geo="us").input == pytest.approx(4.4)
    assert book.cost(u, "claude-opus-5-5", mode="batch").input == pytest.approx(2)


def test_modes_cannot_redefine_standard():
    doc = {
        "models": {
            "m": {
                "periods": [
                    {
                        "tiers": [{"input": 1, "output": 1}],
                        "modes": {"standard": [{"input": 2, "output": 2}]},
                    }
                ]
            }
        }
    }
    with pytest.raises(ValueError, match="standard prices go in tiers"):
        PriceBook.from_dict(doc)


def test_pro_models_have_no_cache_discount_and_their_own_long_tier():
    book = PriceBook.default()
    for dated in ("o3-pro-2025-06-10", "openai/gpt-5.5-pro", "gpt-5-pro"):
        assert dated in book
    # No cached-input price is published for pro models, so cached tokens bill as input.
    cost = book.cost(Usage(input=1_000_000, cache_read=1_000_000), "gpt-5.2-pro")
    assert cost.input == pytest.approx(21) and cost.cache_read == pytest.approx(21)
    long = book.cost(Usage(input=300_000, output=1_000_000), "gpt-5.4-pro")
    assert long.output == pytest.approx(270)
    assert book.cost(Usage(output=1_000_000), "gpt-5-pro").output == pytest.approx(120)
    assert book.cost(Usage(output=1_000_000), "gpt-5").output == pytest.approx(10)


def test_gemini_batch_and_flex_have_their_own_published_rates():
    book = PriceBook.default()
    usage = Usage(input=1_000_000, cache_read=1_000_000, output=1_000_000)
    std = book.cost(usage, "gemini-3.1-pro-preview")
    batch = book.cost(usage, "gemini-3.1-pro-preview", mode="batch")
    assert batch.input == pytest.approx(std.input / 2)
    assert batch.output == pytest.approx(std.output / 2)
    # Google lists cached input on this model's batch tab as "same as standard".
    assert batch.cache_read == pytest.approx(std.cache_read)
    assert not batch.notes  # a listed price, not a fallback to standard
    flex = book.cost(usage, "gemini-4-neon", mode="flex")
    assert (flex.input, flex.output, flex.cache_read) == pytest.approx((1.5, 7.5, 0.075))


def test_gemini_priority_has_its_own_published_rates():
    book = PriceBook.default()
    usage = Usage(input=100_000, cache_read=100_000, output=100_000)  # under 200k: base tier
    priority = book.cost(usage, "gemini-3.1-pro-preview", mode="priority")
    got = (priority.input, priority.output, priority.cache_read)
    assert got == pytest.approx((0.36, 2.16, 0.036))
    assert not priority.notes
    long = book.cost(Usage(input=300_000), "gemini-3.1-pro-preview", mode="priority")
    assert long.input == pytest.approx(0.3 * 7.2)  # the long-context priority tier
    # Anthropic's priority tier is a capacity commitment with no list price.
    assert book.cost(usage, "claude-sonnet-4-6", mode="priority").notes


def _at(text):
    from datetime import datetime

    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def test_deepseek_off_peak_hours_are_half_price():
    from rebill import Usage

    book = PriceBook.default()
    u = Usage(input=1_000_000, output=1_000_000, cache_read=1_000_000)
    peak = book.cost(u, "deepseek-flash", _at("2026-12-04T02:00:00Z"))  # Friday
    off = book.cost(u, "deepseek-flash", _at("2026-12-04T12:00:00Z"))
    weekend = book.cost(u, "deepseek-flash", _at("2026-12-05T02:00:00Z"))  # Saturday
    holiday = book.cost(u, "deepseek-flash", _at("2026-10-02T02:00:00Z"))  # National Day
    assert peak.total == pytest.approx(0.006 + 0.3 + 1.2)
    assert off.total == pytest.approx(peak.total / 2)
    assert weekend.total == pytest.approx(off.total)
    assert holiday.total == pytest.approx(off.total)
    assert off.notes == ()


def test_deepseek_peak_window_edges_are_half_open():
    from rebill import Usage

    book = PriceBook.default()
    u = Usage(input=1_000_000)
    assert book.cost(u, "deepseek-v4-pro", _at("2026-12-04T00:59:59Z")).total == pytest.approx(0.66)
    assert book.cost(u, "deepseek-v4-pro", _at("2026-12-04T01:00:00Z")).total == pytest.approx(1.32)
    assert book.cost(u, "deepseek-v4-pro", _at("2026-12-04T04:00:00Z")).total == pytest.approx(0.66)
    assert book.cost(u, "deepseek-v4-pro", _at("2026-12-04T06:00:00Z")).total == pytest.approx(1.32)
    assert book.cost(u, "deepseek-v4-pro", _at("2026-12-04T10:00:00Z")).total == pytest.approx(0.66)


def test_deepseek_without_time_is_priced_at_peak_with_a_note():
    from rebill import Usage

    cost = PriceBook.default().cost(Usage(input=1_000_000), "deepseek-flash")
    assert cost.total == pytest.approx(0.3)
    assert cost.notes == ("no request time; deepseek-flash priced at peak",)


def test_deepseek_legacy_and_prefixed_ids_map_to_flash():
    book = PriceBook.default()
    flash = book.lookup("deepseek-flash")
    assert flash is not None
    for alias in ("deepseek-v4-flash", "deepseek-v4-flash-vision-exp", "deepseek/deepseek-flash"):
        assert book.lookup(alias) is flash
    # Routed through another provider, so billed at that provider's rates.
    assert book.lookup("mistral/deepseek-v4-1-flash-1017") is None
    assert book.lookup("zai/glm-5.3") is book.lookup("glm-5.3")
    assert book.lookup("mistral/zai-glm-5-3") is None
