"""Input-token prices per model, in USD per million tokens (MTok).

PRICES CHECKED: 2026-08-23, from the providers' own pricing pages.

  Anthropic: https://platform.claude.com/docs/en/about-claude/pricing
  OpenAI:    https://developers.openai.com/api/docs/pricing

Do not edit these numbers without re-checking both pages and updating the date
above. Nothing in this repo hardcodes a price anywhere else.

Two facts from those pages drive the whole cost model in this module:

  1. A cache hit costs 0.1x base input on BOTH providers. Anthropic states the
     multipliers explicitly (5m write 1.25x, 1h write 2x, read 0.1x); OpenAI's
     GPT-5.x line prices cached input at exactly 1/10 of input. So "just use
     provider prompt caching" is already a 90% discount on repeated tokens.
     That is the baseline stencil has to beat, and it is a high one.

  2. Anthropic's 1-hour cache write costs 2x base input. A 1h-cached prefix is
     a NET LOSS unless it is read at least twice inside the hour. The 5m write
     (1.25x) pays for itself after a single read.
"""

from __future__ import annotations

from dataclasses import dataclass

PRICES_CHECKED = "2026-08-23"
SOURCE_ANTHROPIC = "https://platform.claude.com/docs/en/about-claude/pricing"
SOURCE_OPENAI = "https://developers.openai.com/api/docs/pricing"

TOKENS_PER_MTOK = 1_000_000


@dataclass(frozen=True)
class ModelPrice:
    """USD per million tokens. `cache_write_*` are None where unpublished."""

    name: str
    vendor: str
    input: float
    cache_read: float
    output: float
    cache_write_5m: float | None = None
    cache_write_1h: float | None = None


MODELS: dict[str, ModelPrice] = {
    # --- Anthropic --------------------------------------------------------
    "claude-opus-5": ModelPrice("claude-opus-5", "anthropic", 5.00, 0.50, 25.00, 6.25, 10.00),
    "claude-sonnet-5": ModelPrice("claude-sonnet-5", "anthropic", 2.00, 0.20, 10.00, 2.50, 4.00),
    "claude-haiku-4.5": ModelPrice("claude-haiku-4.5", "anthropic", 1.00, 0.10, 5.00, 1.25, 2.00),
    "claude-sonnet-4.6": ModelPrice(
        "claude-sonnet-4.6", "anthropic", 3.00, 0.30, 15.00, 3.75, 6.00
    ),
    "claude-fable-5": ModelPrice("claude-fable-5", "anthropic", 10.00, 1.00, 50.00, 12.50, 20.00),
    # --- OpenAI -----------------------------------------------------------
    "gpt-5.6-sol": ModelPrice("gpt-5.6-sol", "openai", 4.00, 0.40, 20.00),
    "gpt-5.6-terra": ModelPrice("gpt-5.6-terra", "openai", 2.00, 0.20, 12.00),
    "gpt-5.6-luna": ModelPrice("gpt-5.6-luna", "openai", 0.20, 0.02, 1.20),
    "gpt-5.5": ModelPrice("gpt-5.5", "openai", 5.00, 0.50, 30.00),
    "gpt-5.4": ModelPrice("gpt-5.4", "openai", 2.50, 0.25, 15.00),
    "gpt-5": ModelPrice("gpt-5", "openai", 1.25, 0.125, 10.00),
    "gpt-5-mini": ModelPrice("gpt-5-mini", "openai", 0.25, 0.025, 2.00),
    "gpt-4o": ModelPrice("gpt-4o", "openai", 2.50, 1.25, 10.00),
}

# The README anchors its headline dollar figure to this model: the most
# realistic tier for a high-volume document-extraction pipeline, and cheap
# enough that nobody can call the number inflated by model choice.
HEADLINE_MODEL = "claude-sonnet-5"


def cost_naive(total_tokens: int, model: str = HEADLINE_MODEL) -> float:
    """Send every document in full, every time, with no caching at all.

    This is what a naive pipeline actually pays today.
    """
    return total_tokens * MODELS[model].input / TOKENS_PER_MTOK


def cost_ideal_cache(
    total_tokens: int,
    repeated_tokens: int,
    n_docs: int,
    model: str = HEADLINE_MODEL,
    cache_window: str = "5m",
) -> float:
    """The honest baseline: provider prompt caching, arranged perfectly by hand.

    Assumes the best case that caching can possibly give you — every repeated
    token is hoisted into one shared prefix, written once, and read on all
    ``n_docs - 1`` subsequent requests. Real pipelines do worse. If stencil
    cannot beat this number it has no reason to exist.
    """
    p = MODELS[model]
    write_price = p.cache_write_5m if cache_window == "5m" else p.cache_write_1h
    if write_price is None:
        # Vendor publishes no separate write price; cached input is billed
        # directly at the cache_read rate on first use.
        write_price = p.input

    prefix = repeated_tokens // n_docs if n_docs else 0
    unique_tokens = total_tokens - repeated_tokens

    write = prefix * write_price / TOKENS_PER_MTOK
    reads = prefix * max(n_docs - 1, 0) * p.cache_read / TOKENS_PER_MTOK
    unique = unique_tokens * p.input / TOKENS_PER_MTOK
    return write + reads + unique


def addressable_saving(
    total_tokens: int,
    repeated_tokens: int,
    n_docs: int,
    model: str = HEADLINE_MODEL,
    cache_window: str = "5m",
) -> float:
    """The gap between a naive pipeline and ideal provider caching.

    This is the ONLY saving stencil can honestly claim, and the claim is not
    "we beat provider caching" -- it is "provider caching already wins this
    much, and nobody actually collects it, because collecting it means
    arranging a corpus-scale shared prefix by hand."

    stencil does not go below :func:`cost_ideal_cache`. stencil IS a way of
    reaching it automatically, on a much larger mined prefix than a human
    would hand-craft. Any README sentence implying otherwise is wrong.
    """
    return cost_naive(total_tokens, model) - cost_ideal_cache(
        total_tokens, repeated_tokens, n_docs, model, cache_window
    )


def cost_gross_redundancy(repeated_tokens: int, model: str = HEADLINE_MODEL) -> float:
    """Value of the repeated tokens at base input price, ignoring caching.

    Reported for context ONLY. This is the number a careless write-up would
    quote as "the saving". Do not. It prices repeated tokens as if they were
    free to eliminate, when in reality a cache hit still costs 0.1x and the
    shared prefix still has to be written once. It can land near the true
    figure by coincidence at some corpus shapes and badly overstate it at
    others -- which is exactly why it is never the headline.
    """
    return repeated_tokens * MODELS[model].input / TOKENS_PER_MTOK
