"""Provider-neutral contracts for one model-routing decision.

Profiles, prices, and requirements are configuration. A routing algorithm
reads them and does not contain a provider name or a live price.

``priced_routing_overhead_usd`` is the estimated provider charge for the
routing step itself. Local CPU time is not converted into that charge.
"""

from decimal import Decimal
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent_optimizer_lab.contracts import (
    CostUsd,
    Count,
    JsonValue,
    NonNegativeFloat,
    RequiredText,
)

_CONFIG = ConfigDict(extra="forbid", frozen=True)
RoutingStatus = Literal["selected", "abstained", "failed"]
PriceOrigin = Literal["offline-fixture", "public-documentation", "unverified"]


class ModelPricing(BaseModel):
    """Token rates in USD per million tokens.

    ``cache_write_per_million_high`` is the upper write rate when the
    configuration does not know which cache window applies. Omit it when
    the write rate is a single configured number. These fields do not
    claim to be a provider invoice.
    """

    model_config = _CONFIG

    input_per_million: CostUsd
    cached_input_per_million: CostUsd
    cache_write_per_million: CostUsd
    cache_write_per_million_high: CostUsd | None = None
    output_per_million: CostUsd
    currency: Literal["USD"] = "USD"
    price_origin: PriceOrigin

    @model_validator(mode="after")
    def _write_bounds(self) -> Self:
        high = self.cache_write_high
        if high < self.cache_write_per_million:
            raise ValueError("cache write upper rate is below the lower rate")
        return self

    @property
    def cache_write_high(self) -> Decimal:
        if self.cache_write_per_million_high is None:
            return self.cache_write_per_million
        return self.cache_write_per_million_high


class ModelCapabilities(BaseModel):
    """Capabilities declared by configuration, not inferred from a name."""

    model_config = _CONFIG

    text_input: bool
    text_output: bool
    structured_output: bool
    max_context_tokens: Count = Field(ge=1)
    tool_calling: bool
    reasoning: bool
    modalities: tuple[RequiredText, ...]

    @model_validator(mode="after")
    def _modalities_are_unique(self) -> Self:
        if len(set(self.modalities)) != len(self.modalities):
            raise ValueError("modalities must be unique")
        return self


class ModelAvailability(BaseModel):
    """Whether a configured model may be selected."""

    model_config = _CONFIG

    eligible: bool
    reason: str | None = None
    public_documentation_verified: bool = False
    account_availability_verified: bool = False


class ModelProfile(BaseModel):
    """One configured model. The identifier is an opaque string."""

    model_config = _CONFIG

    model_id: RequiredText
    provider_id: RequiredText
    capabilities: ModelCapabilities
    pricing: ModelPricing
    availability: ModelAvailability


class TaskRequirements(BaseModel):
    """Hard requirements visible on the task before execution."""

    model_config = _CONFIG

    text_input: bool = True
    text_output: bool = True
    structured_output: bool = False
    tool_calling: bool = False
    reasoning: bool = False
    modalities: tuple[RequiredText, ...] = ("text",)
    min_context_tokens: Count = 0


class TaskFeatures(BaseModel):
    """Observable counts. They are not a measure of reasoning difficulty."""

    model_config = _CONFIG

    input_chars: Count
    operation_count: Count
    constraint_count: Count
    requested_field_count: Count
    structured_output_required: bool
    insufficient_information: bool
    record_count: Count
    tool_calling_required: bool
    min_context_tokens: Count
    modalities: tuple[str, ...]


class RoutingDecision(BaseModel):
    """One routing outcome. Failure does not name a substitute model."""

    model_config = _CONFIG

    status: RoutingStatus
    selected_model_id: str | None
    eligible_model_ids: tuple[str, ...]
    policy_id: RequiredText
    policy_version: RequiredText
    reason: RequiredText
    feature_values: dict[str, JsonValue]
    priced_routing_overhead_usd: CostUsd = Decimal(0)

    @model_validator(mode="after")
    def _selection_matches_status(self) -> Self:
        if self.status == "selected" and self.selected_model_id is None:
            raise ValueError("a selected decision requires a model id")
        if self.status != "selected" and self.selected_model_id is not None:
            raise ValueError("only a selected decision names a model")
        return self


class TokenUsage(BaseModel):
    """Usage for one model call. A missing count stays unknown."""

    model_config = _CONFIG

    input_tokens: int | None
    output_tokens: int | None
    cached_input_tokens: int | None
    cache_write_tokens: int | None
    reasoning_tokens: int | None


class CostEstimate(BaseModel):
    """Inclusive cost bounds. Unknown usage has no numeric bound."""

    model_config = _CONFIG

    status: Literal["known", "bounded", "unknown"]
    low_usd: CostUsd | None
    high_usd: CostUsd | None

    @model_validator(mode="after")
    def _bounds_match_status(self) -> Self:
        if self.status == "unknown":
            if self.low_usd is not None or self.high_usd is not None:
                raise ValueError("unknown cost cannot carry a numeric bound")
            return self
        if self.low_usd is None or self.high_usd is None:
            raise ValueError("known or bounded cost requires both bounds")
        if self.high_usd < self.low_usd:
            raise ValueError("cost upper bound is below the lower bound")
        if self.status == "known" and self.low_usd != self.high_usd:
            raise ValueError("a known cost has equal bounds")
        return self


class ModelCompletion(BaseModel):
    """What one model execution returned to the router."""

    model_config = _CONFIG

    model_id: RequiredText
    output: JsonValue | None = None
    usage: TokenUsage
    latency_ms: NonNegativeFloat | None = None
