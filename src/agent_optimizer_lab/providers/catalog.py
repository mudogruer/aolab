"""Versioned provider control-plane records and resource policy."""

from decimal import Decimal
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

from pydantic import (
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    field_validator,
    model_validator,
)

from agent_optimizer_lab.contracts import CostUsd, Count, RequiredText
from agent_optimizer_lab.research import PublicId, ResearchModel, Timestamp
from agent_optimizer_lab.structured import ObjectSchema

type ProviderKind = Literal["openai", "anthropic", "gemini", "mistral"]
Revision = Annotated[Count, Field(gt=0, le=2**31 - 1)]
TokenLimit = Annotated[Count, Field(gt=0, le=10_000_000)]
ModelName = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,191}$")
]


class RecordRef(ResearchModel):
    identity: PublicId
    revision: Revision


class ProviderIdentity(ResearchModel):
    """Pin every mutable provider dependency of an authorized binding."""

    provider: ProviderKind
    connection: RecordRef
    credential: RecordRef
    model: RecordRef
    pricing: RecordRef


class ProviderStrategy(ResearchModel):
    """One admitted, bounded, text-to-structured-answer request configuration."""

    identity: ProviderIdentity
    system_prompt: Annotated[RequiredText, Field(max_length=8192)]
    max_output_tokens: TokenLimit
    reasoning_effort: PublicId | None = None
    output_schema: ObjectSchema | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class ProviderTelemetry(ResearchModel):
    requested_model: ModelName
    returned_model: ModelName | None = None
    response_id: PublicId | None = None
    reasoning_tokens: Count | None = None
    cached_input_tokens: Count | None = None
    cache_write_tokens: Count | None = None
    total_tokens: Count | None = None
    cost_lower_usd: CostUsd | None = None
    cost_upper_usd: CostUsd | None = None
    usage_status: Literal["observed", "unknown", "invalid"]
    accounting_status: Literal["estimated", "reservation-retained"]
    error_code: PublicId | None = None
    # Observed HTTP status and an allowlisted provider identifier, if any.
    http_status: Annotated[int, Field(ge=100, le=599)] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    provider_error_code: (
        Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")] | None
    ) = Field(default=None, exclude_if=lambda value: value is None)


class ProviderLimits(ResearchModel):
    """Lifetime connection limits shared across projects and revisions."""

    max_requests: Revision
    max_cost_usd: CostUsd
    max_input_tokens: TokenLimit
    max_output_tokens: TokenLimit
    timeout_seconds: Annotated[Count, Field(gt=0, le=120)] = 30


class ConnectionDefinition(ResearchModel):
    ref: RecordRef
    display_name: Annotated[RequiredText, Field(max_length=150)]
    provider: ProviderKind
    authentication: Literal["api-key"] = "api-key"
    credential: RecordRef
    projects: tuple[PublicId, ...] = Field(min_length=1, max_length=100)
    allowed_models: tuple[ModelName, ...] = Field(default=(), max_length=200)
    enabled: bool = False
    limits: ProviderLimits

    @model_validator(mode="after")
    def _permissions(self) -> Self:
        if len(set(self.projects)) != len(self.projects) or len(
            set(self.allowed_models)
        ) != len(self.allowed_models):
            raise ValueError("connection permissions must be distinct")
        return self


class ConnectionRecord(ConnectionDefinition):
    created_at: Timestamp
    registered_at: Timestamp


class CredentialWrite(ResearchModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    api_key: Annotated[
        SecretStr,
        Field(min_length=1, max_length=4096, json_schema_extra={"writeOnly": True}),
    ]


class CredentialStatus(ResearchModel):
    connection_id: PublicId
    provider: ProviderKind
    ref: RecordRef
    registered_at: Timestamp
    status: Literal["registered", "superseded", "revoked", "quarantined"]


class ModelCapabilities(ResearchModel):
    max_context_tokens: TokenLimit | None = None
    max_input_tokens: TokenLimit | None = None
    max_output_tokens: TokenLimit | None = None
    modalities: tuple[Literal["text", "image", "audio", "video"], ...] | None = None
    structured_output: bool | None = None
    tools: bool | None = None
    reasoning: bool | None = None
    streaming: bool | None = None
    reasoning_configuration: tuple[PublicId, ...] | None = None
    cache_write_billing: Literal["none", "short", "tiered"] | None = None


class VerifiedSource(ResearchModel):
    source_url: Annotated[str, Field(max_length=1024)]
    verified_at: Timestamp

    @field_validator("source_url")
    @classmethod
    def _safe_reference(cls, value: str) -> str:
        url = urlsplit(value)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
            or any(ord(char) < 33 or ord(char) > 126 for char in value)
        ):
            raise ValueError("verification source requires a clean HTTPS URL")
        return value


ContextRequestContract = Literal[
    "openai-responses-stateless-text-v1",
    "openai-responses-stateless-object-v1",
    "mistral-chat-completions-stateless-text-v1",
    "mistral-chat-completions-stateless-object-v1",
]
# Request envelopes, as (text, object), that admit a context-derived input bound.
CONTEXT_REQUEST_CONTRACTS: dict[
    str, tuple[ContextRequestContract, ContextRequestContract]
] = {
    "openai": (
        "openai-responses-stateless-text-v1",
        "openai-responses-stateless-object-v1",
    ),
    "mistral": (
        "mistral-chat-completions-stateless-text-v1",
        "mistral-chat-completions-stateless-object-v1",
    ),
}


class ContextBoundVerification(VerifiedSource):
    """Owner attestation of the exact snapshot and request envelope."""

    model: ModelName
    max_context_tokens: TokenLimit
    request_contract: ContextRequestContract
    includes_input_and_output: Literal[True]
    includes_reasoning_output: Literal[True]


class ProviderModel(ResearchModel):
    """Owner-registered capabilities. Discovery does not establish support."""

    ref: RecordRef
    connection_id: PublicId
    provider: ProviderKind
    requested_model: ModelName
    returned_models: tuple[ModelName, ...] = Field(default=(), max_length=20)
    identity_type: Literal["snapshot", "alias", "unknown"] = "unknown"
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities)
    pricing: RecordRef | None = None
    verification: VerifiedSource | None = None
    context_bound: ContextBoundVerification | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    enabled: bool = False

    @model_validator(mode="after")
    def _binding(self) -> Self:
        if len(set(self.returned_models)) != len(self.returned_models):
            raise ValueError("returned model identities must be distinct")
        if self.enabled and (
            self.pricing is None
            or self.verification is None
            or not self.returned_models
            or self.identity_type == "unknown"
        ):
            raise ValueError("enabled models require verified identity and pricing")
        return self


class PriceTier(ResearchModel):
    """Prices in USD per million tokens within one context band."""

    up_to_input_tokens: TokenLimit | None
    input: CostUsd
    output: CostUsd
    cached_read: CostUsd | None = None
    cache_write_short: CostUsd | None = None
    cache_write_long: CostUsd | None = None
    reasoning: CostUsd | None = None


class PricingProfile(VerifiedSource):
    ref: RecordRef
    connection_id: PublicId
    provider: ProviderKind
    requested_model: ModelName
    expires_at: Timestamp
    service_tier: Literal["standard"] = "standard"
    currency: Literal["USD"] = "USD"
    units: Literal["per-million-tokens"] = "per-million-tokens"
    reasoning_billing: Literal["included-in-output", "separate", "unavailable"]
    tiers: tuple[PriceTier, ...] = Field(min_length=1, max_length=12)
    per_request: CostUsd = Decimal(0)
    tool_charge: CostUsd | None = None
    assumptions: Annotated[RequiredText, Field(max_length=1000)]

    @model_validator(mode="after")
    def _tiers_and_expiry(self) -> Self:
        boundaries = [item.up_to_input_tokens for item in self.tiers[:-1]]
        if (
            self.verified_at >= self.expires_at
            or self.tiers[-1].up_to_input_tokens is not None
            or any(item is None for item in boundaries)
            or boundaries != sorted(set(boundaries), key=lambda n: n or 0)
            or any(
                (item.reasoning is not None) != (self.reasoning_billing == "separate")
                for item in self.tiers
            )
        ):
            raise ValueError("invalid price bands, reasoning policy, or expiry")
        return self


class DiscoveredModel(ResearchModel):
    model_id: ModelName
    display_name: str | None = None
    max_input_tokens: TokenLimit | None = None
    max_output_tokens: TokenLimit | None = None


class ConnectionDiagnostic(ResearchModel):
    connection: RecordRef
    credential: RecordRef
    checked_at: Timestamp
    credential_decryptable: bool
    authentication_verified: bool = False
    catalogue_retrieved: bool = False
    model_access_verified: bool = False
    inference_verified: bool = False
    error_code: PublicId | None = None
    models: tuple[DiscoveredModel, ...] = ()
