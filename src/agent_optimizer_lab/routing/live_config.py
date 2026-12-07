"""Validated H005 live model configuration and reservation preflight."""

import json
from decimal import Decimal
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent_optimizer_lab.providers.openai_responses import rendered_prompt
from agent_optimizer_lab.routing.contract import ModelProfile
from agent_optimizer_lab.routing.features import canonical_json

_CONFIG = ConfigDict(extra="forbid", frozen=True)
_MILLION = Decimal(1_000_000)
_RESERVED_CHARS_PER_TOKEN = 2


class RequestConfiguration(BaseModel):
    """Request fields shared by both selected candidates."""

    model_config = _CONFIG

    reasoning_effort: Literal["low"]
    reasoning_mode: Literal["standard"]
    service_tier: Literal["default"]
    max_output_tokens: int = Field(ge=1)
    timeout_seconds: int = Field(ge=1)
    max_retries: Literal[0]
    tools_enabled: Literal[False]
    stream: Literal[False]
    store: Literal[False]
    structured_output_enforced: Literal[False]


class LiveModelRole(BaseModel):
    model_config = _CONFIG

    role: Literal["strong", "economical"]
    profile: ModelProfile


class LiveModelConfiguration(BaseModel):
    """Publicly verified facts, with account availability kept separate."""

    model_config = _CONFIG

    configuration_id: str
    configuration_version: str
    configuration_status: Literal["public-documentation-verified"]
    account_availability_status: Literal["unverified", "verified"]
    account_availability_evidence: str | None
    provider_id: Literal["openai"]
    pricing_scope: Literal["standard-short-context"]
    pricing_verified_on: str
    pricing_sources: tuple[str, ...]
    capability_sources: tuple[str, ...]
    excluded_pricing_modes: tuple[str, ...]
    request: RequestConfiguration
    models: tuple[LiveModelRole, LiveModelRole]

    @model_validator(mode="after")
    def _roles_and_profiles(self) -> Self:
        roles = {item.role for item in self.models}
        if roles != {"strong", "economical"}:
            raise ValueError("configuration requires strong and economical roles")
        identifiers = {item.profile.model_id for item in self.models}
        if len(identifiers) != 2:
            raise ValueError("strong and economical model ids must differ")
        for item in self.models:
            profile = item.profile
            if profile.provider_id != self.provider_id:
                raise ValueError("profile provider does not match configuration")
            if profile.pricing.price_origin != "public-documentation":
                raise ValueError("live prices require public documentation provenance")
            availability = profile.availability
            if not availability.public_documentation_verified:
                raise ValueError("public model documentation is not verified")
            if (
                self.account_availability_status == "verified"
                and not availability.account_availability_verified
            ):
                raise ValueError("account availability is not verified")
        if (
            self.account_availability_status == "verified"
            and not self.account_availability_evidence
        ):
            raise ValueError("account availability evidence is required")
        if (
            self.account_availability_status == "unverified"
            and self.account_availability_evidence is not None
        ):
            raise ValueError("unverified account availability cannot claim evidence")
        return self

    def by_role(self, role: Literal["strong", "economical"]) -> LiveModelRole:
        return next(item for item in self.models if item.role == role)


def load_live_model_configuration(path: Path) -> LiveModelConfiguration:
    """Load configuration without reading credentials or contacting a provider."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return LiveModelConfiguration.model_validate(payload)


def conservative_prompt_reservation(
    *,
    task_input: object,
    prompt_template: str,
    profile: ModelProfile,
    max_output_tokens: int,
) -> Decimal:
    """Reserve chars/2 input tokens at the highest input-side price.

    The task is serialized exactly as the H005 provider executor sends it.
    This is a conservative client-side estimate, not a billing ceiling.
    """
    task_text = canonical_json(task_input)  # type: ignore[arg-type]
    prompt = rendered_prompt(prompt_template, {"text": task_text})
    if prompt is None:
        raise ValueError("provider prompt cannot be rendered")
    input_tokens = (
        len(prompt) + _RESERVED_CHARS_PER_TOKEN - 1
    ) // _RESERVED_CHARS_PER_TOKEN
    pricing = profile.pricing
    input_rate = max(
        pricing.input_per_million,
        pricing.cached_input_per_million,
        pricing.cache_write_high,
    )
    amount = (
        Decimal(input_tokens) * input_rate
        + Decimal(max_output_tokens) * pricing.output_per_million
    ) / _MILLION
    if not amount.is_finite() or amount <= 0:
        raise ValueError("reservation is not a finite positive amount")
    return amount
