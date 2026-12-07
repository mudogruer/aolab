"""Provider-specific serialization and normalized protected observations."""

import hashlib
import json
import time
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal, localcontext
from typing import Any
from urllib.parse import quote

from pydantic import TypeAdapter, ValidationError

from agent_optimizer_lab.contracts import (
    CostUsd,
    ExecutionResult,
    JsonValue,
    MetricResult,
)
from agent_optimizer_lab.control import input_digest
from agent_optimizer_lab.providers.catalog import (
    CONTEXT_REQUEST_CONTRACTS,
    ConnectionRecord,
    ModelName,
    PriceTier,
    PricingProfile,
    ProviderIdentity,
    ProviderModel,
    ProviderStrategy,
    ProviderTelemetry,
)
from agent_optimizer_lab.providers.http_transport import (
    PROVIDER_HOSTS,
    ProviderTransport,
    decode_object,
)
from agent_optimizer_lab.providers.registry import ProviderRegistry
from agent_optimizer_lab.providers.request_fields import (
    messages_fields,
    responses_fields,
)
from agent_optimizer_lab.providers.vault import CredentialIdentity, ProviderError
from agent_optimizer_lab.research import PublicId
from agent_optimizer_lab.structured import ObjectSchema

ADAPTER_ID = "provider-structured-text"
INPUT_CONTRACT = "provider-text-v1"
OUTPUT_CONTRACT = "provider-answer-v1"
OBJECT_OUTPUT_CONTRACT = "provider-object-v1"
_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}
_COST = TypeAdapter(CostUsd)
_MODEL = TypeAdapter(ModelName)
_ID = TypeAdapter(PublicId)


# Errors after which the provider may still have processed and billed the call.
UNCERTAIN_ERRORS = frozenset(
    {
        "provider-timeout",
        "provider-network-failure",
        "provider-http-failure",
        "provider-service-failure",
        "provider-invalid-response",
        "provider-response-too-large",
    }
)


def valid_input(value: JsonValue) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"text"}
        and (isinstance(text := value["text"], str) and bool(text.strip()))
    )


def valid_output(value: JsonValue) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"answer"}
        and isinstance(value["answer"], str)
    )


def valid_object_output(value: JsonValue) -> bool:
    # The bound provider separately validates the exact immutable strategy schema.
    return isinstance(value, dict) and 1 <= len(value) <= 32


def output_contract(strategy: ProviderStrategy) -> str:
    return OBJECT_OUTPUT_CONTRACT if strategy.output_schema else OUTPUT_CONTRACT


@dataclass(frozen=True)
class ProviderPlan:
    identity: ProviderIdentity
    connection: ConnectionRecord
    model: ProviderModel
    price: PricingProfile
    path: str
    body: bytes
    timeout: int
    input_limit: int
    output_limit: int
    reservation: Decimal
    output_schema: ObjectSchema | None = None

    @property
    def digest(self) -> str:
        return input_digest(
            {
                "transport": "aolab-direct-json-v1",
                "host": PROVIDER_HOSTS[self.identity.provider],
                "method": "POST",
                "path": self.path,
                "body_sha256": hashlib.sha256(self.body).hexdigest(),
                "timeout_limit": self.timeout,
            }
        )


def _wire(
    strategy: ProviderStrategy,
    model: str,
    text: str,
) -> tuple[str, dict[str, Any]]:
    provider = strategy.identity.provider
    limit = strategy.max_output_tokens
    system = strategy.system_prompt
    output_schema = (
        strategy.output_schema.json_schema() if strategy.output_schema else _SCHEMA
    )
    schema = {"name": "aolab_answer", "strict": True, "schema": output_schema}
    if provider == "openai":
        return "/v1/responses", {
            **responses_fields(
                model,
                text,
                max_output_tokens=limit,
                reasoning_effort=strategy.reasoning_effort,
                service_tier="default",
                text_format={"type": "json_schema", **schema},
            ),
            "instructions": system,
        }
    if provider == "anthropic":
        return "/v1/messages", messages_fields(
            model,
            text,
            max_tokens=limit,
            system=system,
            output_schema=output_schema,
        )
    if provider == "gemini":
        if not model.replace("-", "").replace(".", "").replace("_", "").isalnum():
            raise ProviderError("provider-model-identity-invalid")
        return "/v1beta/models/" + quote(model, safe="") + ":generateContent", {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": text}]}],
            "generationConfig": {
                "candidateCount": 1,
                "maxOutputTokens": limit,
                "responseMimeType": "application/json",
                "responseJsonSchema": output_schema,
            },
        }
    return "/v1/chat/completions", {
        "model": model,
        "stream": False,
        "max_tokens": limit,
        "n": 1,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": text},
        ],
        "response_format": {"type": "json_schema", "json_schema": schema},
    }


def _bill(
    rate: Decimal, out: Decimal, price: PricingProfile, input_: int, output: int
) -> Decimal:
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        return _COST.validate_python(
            price.per_request + (rate * input_ + out * output) / Decimal(1_000_000)
        )


def prepare(
    configured: tuple[ConnectionRecord, ProviderModel, PricingProfile],
    strategy: ProviderStrategy,
    value: JsonValue,
) -> ProviderPlan:
    connection, model, price = configured
    caps = model.capabilities
    if (
        model.identity_type != "snapshot"
        or caps.structured_output is not True
        or caps.modalities is None
        or "text" not in caps.modalities
        or caps.max_output_tokens is None
        or caps.max_context_tokens is None
        or strategy.max_output_tokens
        > min(caps.max_output_tokens, connection.limits.max_output_tokens)
    ):
        raise ProviderError("provider-capability-unverified")
    if (
        price.reasoning_billing == "separate"
        or (caps.reasoning is not False and connection.provider != "openai")
        or (
            caps.reasoning is not False
            and price.reasoning_billing != "included-in-output"
        )
        or (
            strategy.reasoning_effort is not None
            and (
                connection.provider != "openai"
                or caps.reasoning is not True
                or strategy.reasoning_effort not in (caps.reasoning_configuration or ())
            )
        )
    ):
        raise ProviderError("provider-reasoning-unbounded")
    if caps.cache_write_billing is None or any(
        tier.cached_read is None
        or (
            caps.cache_write_billing in {"short", "tiered"}
            and tier.cache_write_short is None
        )
        or (caps.cache_write_billing == "tiered" and tier.cache_write_long is None)
        for tier in price.tiers
    ):
        raise ProviderError("provider-cache-pricing-unverified")
    if not isinstance(value, dict) or not isinstance(text := value.get("text"), str):
        raise ProviderError("provider-invalid-input")
    output = strategy.max_output_tokens
    input_limit = caps.max_input_tokens
    context_bound = input_limit is None
    if input_limit is None:
        # This request uses one stateless text input and no billable tools.
        # Require owner attestation of this snapshot's combined bound. Mistral
        # models reach this point only without reasoning (checked above).
        contracts = CONTEXT_REQUEST_CONTRACTS.get(connection.provider)
        if (
            contracts is None
            or model.provider != connection.provider
            or strategy.identity.provider != connection.provider
            or model.verification is None
            or model.context_bound is None
            or model.context_bound.request_contract
            != contracts[1 if strategy.output_schema else 0]
            or model.context_bound.model != model.requested_model
            or model.context_bound.max_context_tokens != caps.max_context_tokens
            or model.returned_models != (model.requested_model,)
            or (
                connection.provider == "openai"
                and (
                    strategy.reasoning_effort != "none"
                    or output < 16  # Responses API minimum.
                )
            )
        ):
            raise ProviderError("provider-capability-unverified")
        if not valid_input(value):
            raise ProviderError("provider-invalid-input")
        if output >= caps.max_context_tokens:
            # The combined bound must leave room for at least one input token.
            raise ProviderError("provider-context-bound-unavailable")
        # Conservative: reserve the whole combined context as input, then add
        # the requested output, although input + output cannot exceed it.
        input_limit = caps.max_context_tokens
    elif input_limit + output > caps.max_context_tokens:
        raise ProviderError("provider-context-bound-unavailable")
    if input_limit > connection.limits.max_input_tokens:
        raise ProviderError("provider-context-bound-unavailable")
    path, fields = _wire(strategy, model.requested_model, text)
    if context_bound and connection.provider == "openai":
        fields["truncation"] = "disabled"
    try:
        body = json.dumps(
            fields,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (UnicodeError, ValueError):
        raise ProviderError("provider-payload-invalid") from None
    if len(body) > 65_536:
        raise ProviderError("provider-payload-limit")
    input_price = max(
        rate
        for tier in price.tiers
        for rate in (
            tier.input,
            tier.cached_read,
            tier.cache_write_short,
            tier.cache_write_long,
        )
        if rate is not None
    )
    reservation = _bill(
        input_price,
        max(tier.output for tier in price.tiers),
        price,
        input_limit,
        output,
    )
    return ProviderPlan(
        strategy.identity,
        connection,
        model,
        price,
        path,
        body,
        connection.limits.timeout_seconds,
        input_limit,
        output,
        reservation,
        strategy.output_schema,
    )


def _count(data: dict[str, Any], name: str) -> int | None:
    value = data.get(name)
    if value is None:
        return None
    if type(value) is not int or not 0 <= value <= 100_000_000:
        raise ValueError("invalid usage")
    return value


def _object(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key)
    return value if isinstance(value, dict) else {}


@dataclass(frozen=True)
class Usage:
    input: int | None
    output: int | None
    cached: int | None = None
    written: int | None = None
    reasoning: int | None = None
    total: int | None = None
    short: int | None = None
    long: int | None = None


def _usage(plan: ProviderPlan, reply: dict[str, Any]) -> Usage:
    provider = plan.identity.provider
    data = _object(reply, "usageMetadata" if provider == "gemini" else "usage")
    if provider == "openai":
        details = _object(data, "input_tokens_details")
        return Usage(
            _count(data, "input_tokens"),
            _count(data, "output_tokens"),
            _count(details, "cached_tokens"),
            _count(details, "cache_write_tokens"),
            _count(_object(data, "output_tokens_details"), "reasoning_tokens"),
            _count(data, "total_tokens"),
        )
    if provider == "anthropic":
        uncached = _count(data, "input_tokens")
        cached = _count(data, "cache_read_input_tokens")
        written = _count(data, "cache_creation_input_tokens")
        creation = _object(data, "cache_creation")
        total_input = (
            uncached + cached + written
            if uncached is not None and cached is not None and written is not None
            else None
        )
        return Usage(
            total_input,
            _count(data, "output_tokens"),
            cached,
            written,
            short=_count(creation, "ephemeral_5m_input_tokens"),
            long=_count(creation, "ephemeral_1h_input_tokens"),
        )
    if provider == "gemini":
        output = _count(data, "candidatesTokenCount")
        thoughts = _count(data, "thoughtsTokenCount")
        return Usage(
            _count(data, "promptTokenCount"),
            output if output is None else output + (thoughts or 0),
            _count(data, "cachedContentTokenCount"),
            reasoning=thoughts,
            total=_count(data, "totalTokenCount"),
        )
    return Usage(
        _count(data, "prompt_tokens"),
        _count(data, "completion_tokens"),
        _count(_object(data, "prompt_tokens_details"), "cached_tokens"),
        reasoning=_count(
            _object(data, "completion_tokens_details"), "reasoning_tokens"
        ),
        total=_count(data, "total_tokens"),
    )


def _measured(plan: ProviderPlan, usage: Usage) -> Decimal | None:
    context_limit = plan.model.capabilities.max_context_tokens
    if usage.input is None or usage.output is None:
        if plan.model.capabilities.max_input_tokens is None and (
            (usage.input or 0) > plan.input_limit
            or (usage.output or 0) > plan.output_limit
            or (context_limit is not None and (usage.total or 0) > context_limit)
        ):
            raise ValueError("usage contradicts bounds")
        return None
    if (
        usage.input > plan.input_limit
        or usage.output > plan.output_limit
        or (context_limit is not None and usage.input + usage.output > context_limit)
        or (usage.reasoning or 0) > usage.output
        or (usage.total is not None and usage.total != usage.input + usage.output)
        or (usage.cached or 0) + (usage.written or 0) > usage.input
        or (plan.model.capabilities.reasoning is False and bool(usage.reasoning))
        or (
            plan.model.capabilities.cache_write_billing == "none"
            and bool(usage.written)
        )
    ):
        raise ValueError("usage contradicts bounds")
    tier: PriceTier = next(
        tier
        for tier in plan.price.tiers
        if tier.up_to_input_tokens is None or usage.input <= tier.up_to_input_tokens
    )
    if (usage.cached is None and tier.cached_read is not None) or (
        usage.written is None
        and (tier.cache_write_short is not None or tier.cache_write_long is not None)
    ):
        return None
    cached = usage.cached or 0
    written = usage.written or 0
    if cached and tier.cached_read is None:
        return None
    short, long = usage.short or 0, usage.long or 0
    if written and plan.identity.provider == "openai" and tier.cache_write_long is None:
        short = written
    if (
        written != short + long
        or (short and tier.cache_write_short is None)
        or (long and tier.cache_write_long is None)
    ):
        return None
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        total = (
            tier.input * (usage.input - cached - written)
            + (tier.cached_read or Decimal(0)) * cached
            + (tier.cache_write_short or Decimal(0)) * short
            + (tier.cache_write_long or Decimal(0)) * long
            + tier.output * usage.output
        )
        return _COST.validate_python(
            plan.price.per_request + total / Decimal(1_000_000)
        )


def _parts(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ProviderError("provider-invalid-response")
    return value


def _text(parts: list[dict[str, Any]], key: str) -> str:
    if not parts or any(not isinstance(item.get(key), str) for item in parts):
        raise ProviderError("provider-invalid-response")
    return "".join(item[key] for item in parts)


def _answer(plan: ProviderPlan, reply: dict[str, Any]) -> JsonValue:
    provider = plan.identity.provider
    if provider == "openai":
        if reply.get("status") != "completed":
            raise ProviderError("provider-incomplete-output")
        output = _parts(reply.get("output"))
        if any(item.get("type") not in {"message", "reasoning"} for item in output):
            raise ProviderError("provider-unsupported-output")
        blocks = [
            block
            for item in output
            if item.get("type") == "message"
            for block in _parts(item.get("content"))
        ]
        if any(block.get("type") == "refusal" for block in blocks):
            raise ProviderError("provider-refusal")
        raw = _text(
            [block for block in blocks if block.get("type") == "output_text"], "text"
        )
    elif provider == "anthropic":
        if reply.get("stop_reason") == "refusal":
            raise ProviderError("provider-refusal")
        if reply.get("stop_reason") != "end_turn":
            raise ProviderError("provider-incomplete-output")
        content = _parts(reply.get("content"))
        if any(block.get("type") != "text" for block in content):
            raise ProviderError("provider-unsupported-output")
        raw = _text(content, "text")
    elif provider == "gemini":
        if _object(reply, "promptFeedback").get("blockReason"):
            raise ProviderError("provider-safety-block")
        candidates = _parts(reply.get("candidates"))
        if len(candidates) != 1:
            raise ProviderError("provider-invalid-response")
        reason = candidates[0].get("finishReason")
        if reason in {"SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT"}:
            raise ProviderError("provider-safety-block")
        if reason != "STOP":
            raise ProviderError("provider-incomplete-output")
        raw = _text(
            [
                part
                for part in _parts(_object(candidates[0], "content").get("parts"))
                if not part.get("thought")
            ],
            "text",
        )
    else:
        choices = _parts(reply.get("choices"))
        if len(choices) != 1:
            raise ProviderError("provider-invalid-response")
        message = _object(choices[0], "message")
        if message.get("tool_calls"):
            raise ProviderError("provider-unsupported-output")
        if message.get("refusal"):
            raise ProviderError("provider-refusal")
        if choices[0].get("finish_reason") != "stop":
            raise ProviderError("provider-incomplete-output")
        raw = _text([message], "content")
    try:
        answer = decode_object(raw)
    except ProviderError:
        raise ProviderError("provider-output-contract-failed") from None
    if not (
        plan.output_schema.accepts(answer)
        if plan.output_schema
        else valid_output(answer)
    ):
        raise ProviderError("provider-output-contract-failed")
    return answer


class BoundProvider:
    """One short-lived backend for a prepared and admitted request."""

    def __init__(
        self,
        plan: ProviderPlan,
        registry: ProviderRegistry,
        transport: ProviderTransport,
    ) -> None:
        self._plan = plan
        self._transport = transport
        self._secret = registry.resolve_credential(
            CredentialIdentity(
                plan.identity.connection.identity,
                plan.identity.provider,
                plan.identity.credential,
            )
        )
        self.telemetry: ProviderTelemetry | None = None

    def execute(
        self, *, case_id: str, input_data: JsonValue, timeout_seconds: float
    ) -> ExecutionResult:
        plan = self._plan
        started = time.monotonic()
        output = None
        error = None
        response_id = None
        returned_model = None
        usage = Usage(None, None)
        estimate = None
        invalid = False
        status = None
        detail = None
        try:
            reply = self._transport(
                plan.identity.provider,
                "POST",
                plan.path,
                plan.body,
                self._secret,
                timeout_seconds,
            )
            identity = reply.get(
                "modelVersion" if plan.identity.provider == "gemini" else "model"
            )
            returned_model = self._metadata(identity, _MODEL)
            response_id = self._metadata(
                reply.get("responseId" if plan.identity.provider == "gemini" else "id"),
                _ID,
            )
            if returned_model not in plan.model.returned_models:
                raise ProviderError("provider-model-identity-mismatch")
            try:
                usage = _usage(plan, reply)
                estimate = _measured(plan, usage)
            except (ValueError, ValidationError):
                invalid = True
                raise ProviderError("provider-usage-invalid") from None
            output = _answer(plan, reply)
            if self._secret in str(output):
                raise ProviderError("provider-output-refused")
        except ProviderError as exc:
            error = exc.code
            status = exc.status
            detail = (
                exc.detail if exc.detail and self._secret not in exc.detail else None
            )
            output = None
        finally:
            self._secret = ""
        self.telemetry = ProviderTelemetry(
            requested_model=plan.model.requested_model,
            returned_model=returned_model,
            response_id=response_id,
            reasoning_tokens=usage.reasoning,
            cached_input_tokens=usage.cached,
            cache_write_tokens=usage.written,
            total_tokens=usage.total
            if usage.total is not None
            else (
                usage.input + usage.output
                if usage.input is not None and usage.output is not None
                else None
            ),
            cost_lower_usd=estimate,
            cost_upper_usd=estimate,
            usage_status="invalid"
            if invalid
            else "observed"
            if estimate is not None
            else "unknown",
            accounting_status="estimated"
            if estimate is not None
            else "reservation-retained",
            error_code=error,
            http_status=status,
            provider_error_code=detail,
        )
        return ExecutionResult(
            case_id=case_id,
            # "timeout" marks an outcome the gateway must treat as uncertain:
            # the provider may have processed the request.
            status="timeout"
            if error in UNCERTAIN_ERRORS
            else "error"
            if error
            else "success",
            output=output,
            metrics=MetricResult(
                latency_ms=(time.monotonic() - started) * 1000,
                input_tokens=usage.input,
                output_tokens=usage.output,
                cost_usd=estimate,
                model_calls=1,
                tool_calls=0,
            ),
            error_message=error,
        )

    def _metadata(self, field: object, schema: TypeAdapter[str]) -> str | None:
        if not isinstance(field, str) or self._secret in field:
            return None
        try:
            return schema.validate_python(field)
        except ValidationError:
            return None
