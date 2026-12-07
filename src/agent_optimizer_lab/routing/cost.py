"""Cost bounds from a configured profile.

Reasoning tokens are recorded by the caller and are not priced again.
A missing usage field stays unknown. It is not priced as zero.
"""

from decimal import Decimal
from typing import Literal

from agent_optimizer_lab.routing.contract import CostEstimate, ModelPricing, TokenUsage

_MILLION = Decimal(1_000_000)


def estimate_cost(pricing: ModelPricing, usage: TokenUsage | None) -> CostEstimate:
    """Price one call from configured rates."""
    if usage is None:
        return _unknown()
    counts = (
        usage.input_tokens,
        usage.output_tokens,
        usage.cached_input_tokens,
        usage.cache_write_tokens,
    )
    if any(count is None or count < 0 for count in counts):
        return _unknown()
    assert usage.input_tokens is not None
    assert usage.output_tokens is not None
    assert usage.cached_input_tokens is not None
    assert usage.cache_write_tokens is not None
    classified = usage.cached_input_tokens + usage.cache_write_tokens
    if classified > usage.input_tokens:
        return _unknown()
    uncached = usage.input_tokens - classified
    low = _amount(
        pricing,
        uncached=uncached,
        cached=usage.cached_input_tokens,
        cache_write=usage.cache_write_tokens,
        output=usage.output_tokens,
        write_rate=pricing.cache_write_per_million,
    )
    high = _amount(
        pricing,
        uncached=uncached,
        cached=usage.cached_input_tokens,
        cache_write=usage.cache_write_tokens,
        output=usage.output_tokens,
        write_rate=pricing.cache_write_high,
    )
    if low is None or high is None or high < low:
        return _unknown()
    status: Literal["known", "bounded"] = "known" if low == high else "bounded"
    return CostEstimate(status=status, low_usd=low, high_usd=high)


def reserve_call(
    pricing: ModelPricing,
    *,
    input_chars: int,
    output_cap: int = 64,
) -> Decimal:
    """Reserve a conservative upper bound before a call.

    Every input token is priced at the highest configured input-side rate.
    The result is an estimate, not an invoice.
    """
    if input_chars < 0 or output_cap < 0:
        raise ValueError("reservation counts must be non-negative")
    input_rate = max(
        pricing.input_per_million,
        pricing.cached_input_per_million,
        pricing.cache_write_high,
    )
    tokens = Decimal(max(input_chars, 1))
    amount = (
        tokens * input_rate + Decimal(output_cap) * pricing.output_per_million
    ) / _MILLION
    if not amount.is_finite() or amount < 0:
        raise ValueError("reservation is not a valid cost")
    return amount


def _amount(
    pricing: ModelPricing,
    *,
    uncached: int,
    cached: int,
    cache_write: int,
    output: int,
    write_rate: Decimal,
) -> Decimal | None:
    total = (
        Decimal(uncached) * pricing.input_per_million
        + Decimal(cached) * pricing.cached_input_per_million
        + Decimal(cache_write) * write_rate
        + Decimal(output) * pricing.output_per_million
    ) / _MILLION
    if not total.is_finite() or total < 0:
        return None
    return total


def _unknown() -> CostEstimate:
    return CostEstimate(status="unknown", low_usd=None, high_usd=None)
