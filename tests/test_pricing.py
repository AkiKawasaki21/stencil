"""Tests for the cost model.

The dollar figure is the repo's headline claim, so the properties that keep it
honest are asserted rather than assumed.
"""

from __future__ import annotations

import pytest

from stencil.pricing import (
    HEADLINE_MODEL,
    MODELS,
    PRICES_CHECKED,
    SOURCE_ANTHROPIC,
    SOURCE_OPENAI,
    addressable_saving,
    cost_gross_redundancy,
    cost_ideal_cache,
    cost_naive,
)


def test_prices_carry_a_check_date_and_sources():
    assert PRICES_CHECKED == "2026-08-23"
    assert SOURCE_ANTHROPIC.startswith("https://")
    assert SOURCE_OPENAI.startswith("https://")


def test_cache_read_is_a_tenth_of_input():
    """Both vendors price a cache hit at 0.1x base input. This is the single
    fact that makes the naive 'X% repeated = X% saved' claim wrong."""
    for name, p in MODELS.items():
        if name == "gpt-4o":  # legacy: cached input is 0.5x, not 0.1x
            continue
        assert p.cache_read == pytest.approx(p.input * 0.1, rel=0.01), name


def test_naive_cost_is_linear_in_tokens():
    assert cost_naive(1_000_000) == pytest.approx(MODELS[HEADLINE_MODEL].input)
    assert cost_naive(2_000_000) == pytest.approx(2 * cost_naive(1_000_000))


def test_no_repetition_means_no_saving():
    assert addressable_saving(1_000_000, {}) == pytest.approx(0.0)
    assert cost_ideal_cache(1_000_000, {}) == pytest.approx(cost_naive(1_000_000))


def test_widely_shared_content_saves_more_than_pairwise():
    """The reason the model is priced per document-frequency bucket.

    The same number of repeated tokens is worth far more when shared across
    400 documents than across 2: written once either way, but read 399 times
    instead of once. A model that collapses this into one aggregate figure
    overstates the saving on a corpus whose repetition sits in small families.
    """
    total, repeated = 10_000_000, 4_000_000
    pairwise = addressable_saving(total, {2: repeated})
    broad = addressable_saving(total, {400: repeated})
    assert broad > pairwise * 1.5, f"pairwise={pairwise:.2f} broad={broad:.2f}"


def test_saving_never_exceeds_naive_cost():
    total = 10_000_000
    for hist in ({2: 5_000_000}, {500: 9_999_999}, {2: 1_000, 10: 50_000, 400: 900_000}):
        s = addressable_saving(total, hist)
        assert 0 <= s <= cost_naive(total)


def test_gross_redundancy_overstates_the_real_saving():
    """The number a careless write-up would quote, and why it is not quoted."""
    total, repeated = 10_000_000, 4_000_000
    assert cost_gross_redundancy(repeated) > addressable_saving(total, {2: repeated})


def test_one_hour_window_costs_more_to_write():
    """A 1h cache write is 2x base input, so it needs two reads to break even."""
    total, hist = 10_000_000, {2: 4_000_000}
    assert cost_ideal_cache(total, hist, cache_window="1h") > cost_ideal_cache(
        total, hist, cache_window="5m"
    )


def test_openai_saves_slightly_more_than_anthropic_at_equal_headline_prices():
    """Sonnet 5 and gpt-5.6-terra both bill $2.00 input and $0.20 cached, but
    they are NOT interchangeable: Anthropic charges a 1.25x premium to WRITE a
    5-minute cache entry, while OpenAI publishes no separate write price (the
    first request simply bills at input). So OpenAI comes out marginally
    ahead, and any claim that the result is exactly model-independent is
    wrong."""
    total, hist = 10_000_000, {5: 2_000_000}
    a = addressable_saving(total, hist, "claude-sonnet-5") / cost_naive(total, "claude-sonnet-5")
    b = addressable_saving(total, hist, "gpt-5.6-terra") / cost_naive(total, "gpt-5.6-terra")
    assert b > a, "OpenAI should save more: no cache-write premium"
    assert b - a < 0.02, "but the gap should be small; only the write premium differs"
