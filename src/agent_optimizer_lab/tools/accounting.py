"""Workflow cost estimates for H004. None stays unknown.

Rates were read on 2026-11-26 from
https://developers.openai.com/api/docs/models/gpt-6-luna and
https://developers.openai.com/api/docs/pricing.

The model page lists gpt-6-luna standard text rates of USD 0.10 input,
USD 0.01 cached input, USD 0.125 cache writes, and USD 0.50 output per
million tokens. It also says a request above 272,000 input tokens is priced
at 2x input and cache rates and 1.5x output for the whole request. The
pricing-page standard table also lists a 12-hour cache-write column at
USD 0.25 per million for short-context gpt-6-luna. The usage field
``cache_write_tokens`` does not say which column applies.

Hosted web search is listed at USD 10.00 per 1,000 calls, plus search-content
tokens at model rates. The web-search guide, read the same day, says a
``search`` action incurs that tool charge. ``open_page`` and ``find_in_page``
are separate actions and are not added as search calls. Search-content tokens
are not added again on top of ``input_tokens``, because the usage object has
no separate counter. That is an assumption, not a line on an invoice. The
pricing page gives an 8,000-token search-content block only for older mini
models. It does not publish an enforceable cap for ``gpt-6-luna``.

Estimates ignore regional, batch, flex, and fast multipliers. A missing
count stays None. It is not stored as zero. Reasoning tokens are recorded and
are not added to the output price.
"""

from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict

_CONFIG = ConfigDict(extra="forbid", frozen=True)
_MILLION = Decimal(1_000_000)
_LONG_CONTEXT_INPUTS = 272_000
INPUT_RATE = Decimal("0.10")
CACHED_INPUT_RATE = Decimal("0.01")
CACHE_WRITE_MODEL_PAGE_RATE = Decimal("0.125")
CACHE_WRITE_12H_RATE = Decimal("0.25")
OUTPUT_RATE = Decimal("0.50")
NATIVE_SEARCH_CALL_USD = Decimal("0.01")
SEARCH_CONTENT_TOKEN_ALLOWANCE = 8_000
SEARCH_CONTENT_HAS_ENFORCEABLE_UPPER_BOUND = False
PRICING_RETRIEVED_ON = "2026-11-26"
CostStatus = Literal["known", "bounded", "unknown"]


class TokenUsage(BaseModel):
    """One provider usage object. Missing fields stay unknown."""

    model_config = _CONFIG

    input_tokens: int | None
    output_tokens: int | None
    cached_input_tokens: int | None
    cache_write_tokens: int | None
    reasoning_tokens: int | None


class ModelEstimate(BaseModel):
    """Cache-aware bounds and a cache-neutral figure for one model call."""

    model_config = _CONFIG

    cache_aware_model_page_usd: Decimal | None
    cache_aware_12h_write_usd: Decimal | None
    cache_neutral_usd: Decimal | None
    status: CostStatus


def parse_usage(payload: Mapping[str, object]) -> TokenUsage | None:
    """Read Responses usage fields. A missing usage object is unknown."""
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None
    details = usage.get("input_tokens_details")
    output_details = usage.get("output_tokens_details")
    input_details = details if isinstance(details, dict) else {}
    output_map = output_details if isinstance(output_details, dict) else {}
    return TokenUsage(
        input_tokens=_count(usage.get("input_tokens")),
        output_tokens=_count(usage.get("output_tokens")),
        cached_input_tokens=_count(input_details.get("cached_tokens")),
        cache_write_tokens=_count(input_details.get("cache_write_tokens")),
        reasoning_tokens=_count(output_map.get("reasoning_tokens")),
    )


def estimate_model_cost(usage: TokenUsage | None) -> ModelEstimate:
    """Price one call. Disagreeing write windows do not become one number."""
    if usage is None:
        return _unknown()
    counts = (
        usage.input_tokens,
        usage.output_tokens,
        usage.cached_input_tokens,
        usage.cache_write_tokens,
    )
    if any(count is None for count in counts):
        return _unknown()
    assert usage.input_tokens is not None
    assert usage.output_tokens is not None
    assert usage.cached_input_tokens is not None
    assert usage.cache_write_tokens is not None
    classified = usage.cached_input_tokens + usage.cache_write_tokens
    if classified > usage.input_tokens:
        return _unknown()
    uncached = usage.input_tokens - classified
    input_scale, output_scale = _scales(usage.input_tokens)
    model_page = _tokens(
        uncached,
        usage.cached_input_tokens,
        usage.cache_write_tokens,
        usage.output_tokens,
        write_rate=CACHE_WRITE_MODEL_PAGE_RATE,
        input_scale=input_scale,
        output_scale=output_scale,
    )
    high_write = _tokens(
        uncached,
        usage.cached_input_tokens,
        usage.cache_write_tokens,
        usage.output_tokens,
        write_rate=CACHE_WRITE_12H_RATE,
        input_scale=input_scale,
        output_scale=output_scale,
    )
    neutral = (
        Decimal(usage.input_tokens) * INPUT_RATE * input_scale
        + Decimal(usage.output_tokens) * OUTPUT_RATE * output_scale
    ) / _MILLION
    if not _finite(model_page) or not _finite(high_write) or not _finite(neutral):
        return _unknown()
    status: CostStatus = "known" if model_page == high_write else "bounded"
    return ModelEstimate(
        cache_aware_model_page_usd=model_page,
        cache_aware_12h_write_usd=high_write,
        cache_neutral_usd=neutral,
        status=status,
    )


def require_positive_budget(amount: Decimal) -> Decimal:
    """Accept a finite budget strictly greater than zero.

    ``is_finite`` is checked before any comparison. Zero, negative zero,
    NaN, signaling NaN, and both infinities are rejected.
    """
    if not isinstance(amount, Decimal) or not amount.is_finite() or amount <= 0:
        raise ValueError("budget is not authorized")
    return amount


def require_nonnegative_amount(amount: Decimal) -> Decimal:
    """Accept a finite cost of zero or more. Unknown is not a number."""
    if not isinstance(amount, Decimal) or not amount.is_finite() or amount < 0:
        raise ValueError("amount is not a valid cost")
    return amount


def native_search_charge(billable_search_calls: int | None) -> Decimal | None:
    """Price observed search actions. An unknown count is not zero."""
    if billable_search_calls is None:
        return None
    if billable_search_calls < 0:
        return None
    return NATIVE_SEARCH_CALL_USD * billable_search_calls


def add_money(left: Decimal | None, right: Decimal | None) -> Decimal | None:
    """Add two known amounts. Either unknown makes the sum unknown."""
    if left is None or right is None:
        return None
    total = left + right
    if not _finite(total):
        return None
    return total


def add_counts(values: Sequence[int | None]) -> int | None:
    """Sum counts. One missing count makes the workflow total unknown."""
    if any(value is None for value in values):
        return None
    return sum(value for value in values if value is not None)


def request_reservation(
    *,
    prompt_characters: int,
    max_output_tokens: int,
    include_search_call: bool,
    search_actions: int = 1,
) -> Decimal:
    """Conservative estimate before a request is forwarded.

    The measured prompt includes the original input, any replayed reasoning
    ciphertext, and the tool result when those bytes are already in the
    request. Input tokens are ``ceil(characters / 2)``, priced at the highest
    verified cache-write rate, USD 0.25 per million. A hosted search also
    reserves ``SEARCH_CONTENT_TOKEN_ALLOWANCE`` tokens at that rate and one
    search-action charge per configured ``search_actions`` value. That
    allowance is not a provider cap:
    ``SEARCH_CONTENT_HAS_ENFORCEABLE_UPPER_BOUND`` is false. Output is reserved
    at the output cap. Above 272,000 reserved input tokens the long-context
    multipliers apply. This is not a guaranteed billing ceiling.
    """
    if prompt_characters < 0 or max_output_tokens < 0:
        raise ValueError("reservation inputs must be non-negative")
    if include_search_call and (
        isinstance(search_actions, bool)
        or not isinstance(search_actions, int)
        or search_actions < 1
    ):
        raise ValueError("search reservation count must be positive")
    reserved_input = (prompt_characters + 1) // 2
    if include_search_call:
        reserved_input += SEARCH_CONTENT_TOKEN_ALLOWANCE
    input_scale, output_scale = _scales(reserved_input)
    amount = (
        Decimal(reserved_input) * CACHE_WRITE_12H_RATE * input_scale
        + Decimal(max_output_tokens) * OUTPUT_RATE * output_scale
    ) / _MILLION
    if include_search_call:
        amount += NATIVE_SEARCH_CALL_USD * search_actions
    if not amount.is_finite() or amount < 0:
        raise ValueError("reservation is not a valid cost")
    return amount


CostVerdict = Literal["PASS", "FAIL", "INCONCLUSIVE"]


def assess_cost_interval(
    *,
    optimized_low: Decimal | None,
    optimized_high: Decimal | None,
    baseline_low: Decimal | None,
    baseline_high: Decimal | None,
    savings: Decimal,
) -> CostVerdict:
    """Compare two cost intervals at a proposed savings target ``s``.

    PASS means ``optimized_high <= baseline_low * (1 - s)``. FAIL means
    ``optimized_low > baseline_high * (1 - s)``. Every other complete or
    incomplete comparison is INCONCLUSIVE, including a missing bound. A
    negative amount, an inverted interval, an unusable savings target, or a
    zero baseline bound is rejected. A zero baseline cannot support a
    percentage comparison. The target is an argument. This function does not
    freeze one.
    """
    if (
        not isinstance(savings, Decimal)
        or not savings.is_finite()
        or savings < 0
        or savings > 1
    ):
        raise ValueError("savings target is unusable")
    bounds = (optimized_low, optimized_high, baseline_low, baseline_high)
    for bound in bounds:
        if bound is None:
            continue
        if not isinstance(bound, Decimal) or not bound.is_finite() or bound < 0:
            raise ValueError("cost interval is invalid")
    if (
        optimized_low is not None
        and optimized_high is not None
        and optimized_low > optimized_high
    ):
        raise ValueError("cost interval is invalid")
    if (
        baseline_low is not None
        and baseline_high is not None
        and baseline_low > baseline_high
    ):
        raise ValueError("cost interval is invalid")
    if (
        optimized_low is None
        or optimized_high is None
        or baseline_low is None
        or baseline_high is None
    ):
        return "INCONCLUSIVE"
    if baseline_low == 0 or baseline_high == 0:
        raise ValueError("baseline denominator is unusable")
    factor = Decimal(1) - savings
    if optimized_high <= baseline_low * factor:
        return "PASS"
    if optimized_low > baseline_high * factor:
        return "FAIL"
    return "INCONCLUSIVE"


def _scales(input_tokens: int) -> tuple[Decimal, Decimal]:
    if input_tokens > _LONG_CONTEXT_INPUTS:
        return Decimal(2), Decimal("1.5")
    return Decimal(1), Decimal(1)


def _tokens(
    uncached: int,
    cached: int,
    cache_write: int,
    output: int,
    *,
    write_rate: Decimal,
    input_scale: Decimal,
    output_scale: Decimal,
) -> Decimal:
    return (
        Decimal(uncached) * INPUT_RATE * input_scale
        + Decimal(cached) * CACHED_INPUT_RATE * input_scale
        + Decimal(cache_write) * write_rate * input_scale
        + Decimal(output) * OUTPUT_RATE * output_scale
    ) / _MILLION


def _count(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < 0:
        return None
    return value


def _decimals(values: Sequence[Decimal | None]) -> list[Decimal] | None:
    collected: list[Decimal] = []
    for value in values:
        if value is None:
            return None
        collected.append(value)
    return collected


def _finite(value: Decimal) -> bool:
    return value.is_finite() and value >= 0


def _unknown() -> ModelEstimate:
    return ModelEstimate(
        cache_aware_model_page_usd=None,
        cache_aware_12h_write_usd=None,
        cache_neutral_usd=None,
        status="unknown",
    )


def combine_model_estimates(estimates: Sequence[ModelEstimate]) -> ModelEstimate:
    """Sum call estimates. One unknown call makes the workflow unknown."""
    if not estimates or any(item.status == "unknown" for item in estimates):
        return _unknown()
    lows = _decimals([item.cache_aware_model_page_usd for item in estimates])
    highs = _decimals([item.cache_aware_12h_write_usd for item in estimates])
    neutrals = _decimals([item.cache_neutral_usd for item in estimates])
    if lows is None or highs is None or neutrals is None:
        return _unknown()
    status: CostStatus = (
        "bounded" if any(item.status == "bounded" for item in estimates) else "known"
    )
    return ModelEstimate(
        cache_aware_model_page_usd=sum(lows, Decimal(0)),
        cache_aware_12h_write_usd=sum(highs, Decimal(0)),
        cache_neutral_usd=sum(neutrals, Decimal(0)),
        status=status,
    )
