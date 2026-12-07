"""Synchronous Anthropic Messages adapter for one pinned, single-turn model.

Supports standard-tier, global inference with text and optional native JSON
output. Streaming, multimodal input, tools, continuations, and thinking are
outside this adapter's capabilities. The configured model must support the
requested output format and accept explicitly disabled thinking. The adapter
does not choose a model or authorize a call. The optional SDK factory requires
an explicit key and disables retries. Injected clients must also make one
attempt per call and enforce the requested timeout.

The usage contract uses Anthropic API revision 2026-10-21. Input usage sums
uncached tokens, cache reads, and cache writes. Thinking is included in output
usage. Accounting uses caller-supplied standard-tier prices and records the
upper USD estimate in core metrics. Missing or incompatible billing evidence
leaves cost unknown. Detailed diagnostics contain counts and model identity.
"""

import json
import math
import os
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Annotated, Protocol, Self, cast

from pydantic import Field, TypeAdapter, ValidationError, model_validator

from agent_optimizer_lab.contracts import (
    Count,
    ExecutionResult,
    ExecutionStatus,
    JsonData,
    JsonValue,
    MetricResult,
    NonNegativeFloat,
)
from agent_optimizer_lab.providers.request_fields import messages_fields
from agent_optimizer_lab.research import PublicId, ResearchModel, _add_reservation
from agent_optimizer_lab.routing.contract import CostEstimate, ModelPricing, TokenUsage
from agent_optimizer_lab.routing.cost import estimate_cost

API_VERSION = "2026-10-21"
_API_URL = "https://api.anthropic.com"
_JSON = TypeAdapter[JsonValue](JsonData)
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_UNKNOWN_COST = CostEstimate(status="unknown", low_usd=None, high_usd=None)


class MessagesResource(Protocol):
    def create(self, **kwargs: object) -> object: ...


class MessagesClient(Protocol):
    @property
    def messages(self) -> MessagesResource: ...


class AnthropicMessagesSettings(ResearchModel):
    model: PublicId
    max_output_tokens: Annotated[Count, Field(gt=0)]
    timeout_seconds: Annotated[NonNegativeFloat, Field(gt=0)] = 30.0
    system: str | None = None
    output_schema: dict[str, JsonData] | None = None
    pricing: ModelPricing | None = None
    require_tools: bool = False
    require_reasoning: bool = False

    @model_validator(mode="after")
    def _supported_capabilities(self) -> Self:
        if self.require_tools or self.require_reasoning:
            raise ValueError(
                "Anthropic Messages adapter supports text without tools or thinking"
            )
        if (
            self.output_schema is not None
            and self.output_schema.get("type") != "object"
        ):
            raise ValueError("Anthropic structured output requires an object schema")
        return self


@dataclass(frozen=True, slots=True)
class AnthropicCallDiagnostic:
    requested_model: str
    returned_model: str | None
    usage: TokenUsage | None
    cache_creation_5m_tokens: int | None
    cache_creation_1h_tokens: int | None
    cost: CostEstimate


class AnthropicMessagesAdapter:
    def __init__(
        self,
        *,
        client: MessagesClient,
        settings: AnthropicMessagesSettings,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._client = client
        self._settings = AnthropicMessagesSettings.model_validate(settings)
        self._clock = clock

    @classmethod
    def from_api_key(cls, *, api_key: str, settings: AnthropicMessagesSettings) -> Self:
        """Build the optional SDK client from a caller-supplied credential."""
        if not api_key or any(not 33 <= ord(char) <= 126 for char in api_key):
            raise ValueError("An explicit Anthropic API key is required.")
        if "ANTHROPIC_CUSTOM_HEADERS" in os.environ:
            raise ValueError("Ambient Anthropic request headers are unsupported.")
        from anthropic import Anthropic, DefaultHttpxClient

        settings = AnthropicMessagesSettings.model_validate(settings)
        client = Anthropic(
            api_key=api_key,
            webhook_key="",
            base_url=_API_URL,
            timeout=settings.timeout_seconds,
            max_retries=0,
            open_telemetry=False,
            http_client=DefaultHttpxClient(trust_env=False, follow_redirects=False),
        )
        return cls(client=cast(MessagesClient, client), settings=settings)

    def execute(
        self,
        *,
        case_id: str,
        input_data: JsonValue,
        timeout_seconds: float | None = None,
    ) -> ExecutionResult:
        result, _ = self.execute_with_diagnostic(
            case_id=case_id, input_data=input_data, timeout_seconds=timeout_seconds
        )
        return result

    def execute_with_diagnostic(
        self,
        *,
        case_id: str,
        input_data: JsonValue,
        timeout_seconds: float | None = None,
    ) -> tuple[ExecutionResult, AnthropicCallDiagnostic]:
        """Run one call and return usage metadata without retaining response bodies."""
        settings = self._settings
        text = input_data.get("text") if isinstance(input_data, dict) else input_data
        empty = AnthropicCallDiagnostic(
            settings.model, None, None, None, None, _UNKNOWN_COST
        )
        if not isinstance(text, str) or not text.strip():
            return _error(
                case_id,
                "error",
                "anthropic-message-text-required",
                MetricResult(model_calls=0, tool_calls=0),
            ), empty
        timeout = settings.timeout_seconds
        if timeout_seconds is not None:
            if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
                return _error(
                    case_id,
                    "timeout",
                    "anthropic-deadline-expired",
                    MetricResult(model_calls=0, tool_calls=0),
                ), empty
            timeout = min(timeout, timeout_seconds)

        payload: dict[str, object] = {
            **messages_fields(
                settings.model,
                text,
                max_tokens=settings.max_output_tokens,
                system=settings.system,
                output_schema=None
                if settings.output_schema is None
                else _JSON.validate_python(settings.output_schema),
            ),
            "extra_headers": {"anthropic-version": API_VERSION},
            "timeout": timeout,
        }

        started = self._clock()
        try:
            response = self._client.messages.create(**payload)
        except Exception as exc:
            failure = _request_failure(exc)
            if failure is None:
                raise
            status, code = failure
            metrics = MetricResult(
                latency_ms=self._elapsed(started), model_calls=1, tool_calls=0
            )
            return _error(case_id, status, code, metrics), empty

        returned = _field(response, "model")
        returned_model = (
            returned
            if isinstance(returned, str) and _MODEL_ID.fullmatch(returned)
            else None
        )
        elapsed = self._elapsed(started)
        usage = _field(response, "usage")
        diagnostic = _diagnostic(settings, returned_model, usage)
        server_tools = _field(usage, "server_tool_use")
        metrics = MetricResult(
            latency_ms=elapsed,
            input_tokens=diagnostic.usage.input_tokens if diagnostic.usage else None,
            output_tokens=diagnostic.usage.output_tokens if diagnostic.usage else None,
            model_calls=1,
            tool_calls=_tool_calls(server_tools),
            cost_usd=diagnostic.cost.high_usd,
        )
        if returned_model != settings.model:
            return _error(
                case_id, "error", "anthropic-model-mismatch", metrics
            ), diagnostic
        if server_tools is not None:
            return _error(
                case_id, "error", "anthropic-unexpected-tool-usage", metrics
            ), diagnostic
        body, failure_code = _output(response, settings.output_schema is not None)
        if failure_code is not None:
            return _error(case_id, "error", failure_code, metrics), diagnostic
        return ExecutionResult(
            case_id=case_id, status="success", output=body, metrics=metrics
        ), diagnostic

    def _elapsed(self, started: float) -> float:
        return max(0.0, self._clock() - started) * 1000


def _field(value: object, key: str) -> object:
    return value.get(key) if isinstance(value, Mapping) else getattr(value, key, None)


def _count(value: object, key: str) -> int | None:
    raw = _field(value, key)
    return raw if type(raw) is int and raw >= 0 else None


def _tool_calls(raw: object) -> int | None:
    if raw is None:
        return 0
    fetches = _count(raw, "web_fetch_requests")
    searches = _count(raw, "web_search_requests")
    if fetches is None or searches is None:
        return None
    return fetches + searches


def _diagnostic(
    settings: AnthropicMessagesSettings, model: str | None, raw: object
) -> AnthropicCallDiagnostic:
    if raw is None:
        return AnthropicCallDiagnostic(
            settings.model, model, None, None, None, _UNKNOWN_COST
        )

    uncached = _count(raw, "input_tokens")
    read = _count(raw, "cache_read_input_tokens")
    write = _count(raw, "cache_creation_input_tokens")
    output = _count(raw, "output_tokens")
    thinking = _count(_field(raw, "output_tokens_details"), "thinking_tokens")
    ttl = _field(raw, "cache_creation")
    five_minute = _count(ttl, "ephemeral_5m_input_tokens")
    one_hour = _count(ttl, "ephemeral_1h_input_tokens")
    total = (
        uncached + read + write
        if uncached is not None and read is not None and write is not None
        else None
    )
    usage = TokenUsage(
        input_tokens=total,
        output_tokens=output,
        cached_input_tokens=read,
        cache_write_tokens=write,
        reasoning_tokens=thinking
        if output is not None and thinking is not None and thinking <= output
        else None,
    )
    cost = _cost(settings, model, raw, usage, five_minute, one_hour)
    return AnthropicCallDiagnostic(
        settings.model, model, usage, five_minute, one_hour, cost
    )


def _cost(
    settings: AnthropicMessagesSettings,
    model: str | None,
    raw: object,
    usage: TokenUsage,
    five_minute: int | None,
    one_hour: int | None,
) -> CostEstimate:
    pricing = settings.pricing
    if (
        pricing is None
        or pricing.price_origin == "unverified"
        or model != settings.model
        or _field(raw, "service_tier") not in (None, "standard")
        or _field(raw, "inference_geo") not in (None, "global")
        or _field(raw, "speed") not in (None, "standard")
        or _field(raw, "server_tool_use") is not None
    ):
        return _UNKNOWN_COST
    if _field(raw, "cache_creation") is not None and (
        five_minute is None
        or one_hour is None
        or five_minute + one_hour != usage.cache_write_tokens
    ):
        return _UNKNOWN_COST
    if not usage.cache_write_tokens:
        return estimate_cost(pricing, usage)
    if one_hour is None:
        if pricing.cache_write_per_million_high is None:
            return _UNKNOWN_COST
        return estimate_cost(pricing, usage)
    if one_hour and pricing.cache_write_per_million_high is None:
        return _UNKNOWN_COST

    return _split_cache_cost(pricing, usage, one_hour)


def _split_cache_cost(
    pricing: ModelPricing, usage: TokenUsage, one_hour: int
) -> CostEstimate:
    input_tokens = usage.input_tokens
    write_tokens = usage.cache_write_tokens
    if input_tokens is None or write_tokens is None:
        return _UNKNOWN_COST
    cache_write_5m = usage.model_copy(
        update={
            "input_tokens": input_tokens - one_hour,
            "cache_write_tokens": write_tokens - one_hour,
        }
    )
    short_pricing = pricing.model_copy(update={"cache_write_per_million_high": None})
    short_cost = estimate_cost(short_pricing, cache_write_5m)
    if short_cost.high_usd is None:
        return _UNKNOWN_COST
    long_cost = estimate_cost(
        short_pricing.model_copy(
            update={"cache_write_per_million": pricing.cache_write_high}
        ),
        TokenUsage(
            input_tokens=one_hour,
            output_tokens=0,
            cached_input_tokens=0,
            cache_write_tokens=one_hour,
            reasoning_tokens=None,
        ),
    )
    if long_cost.high_usd is None:
        return _UNKNOWN_COST
    total = _add_reservation(short_cost.high_usd, long_cost.high_usd)
    return CostEstimate(status="known", low_usd=total, high_usd=total)


def _output(response: object, structured: bool) -> tuple[JsonValue, str | None]:
    stop = _field(response, "stop_reason")
    if stop != "end_turn":
        if stop == "max_tokens":
            return None, "anthropic-output-truncated"
        if stop == "refusal":
            return None, "anthropic-output-refused"
        if stop in ("tool_use", "pause_turn"):
            return None, "anthropic-unsupported-continuation"
        return None, "anthropic-incomplete-response"

    blocks = _field(response, "content")
    if not isinstance(blocks, (list, tuple)) or not blocks:
        return None, "anthropic-invalid-content"
    texts = []
    for block in blocks:
        text = _field(block, "text")
        if _field(block, "type") != "text" or not isinstance(text, str):
            return None, "anthropic-invalid-content"
        texts.append(text)
    joined = "".join(texts)
    if not structured:
        return joined, None
    try:
        parsed = _JSON.validate_python(
            json.loads(joined, object_pairs_hook=_json_object)
        )
    except (ValidationError, ValueError, RecursionError):
        return None, "anthropic-invalid-json"
    if not isinstance(parsed, dict):
        return None, "anthropic-invalid-json"
    return parsed, None


def _json_object(items: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    output = dict(items)
    if len(output) != len(items):
        raise ValueError("structured response contains duplicate JSON properties")
    return output


def _request_failure(exc: Exception) -> tuple[ExecutionStatus, str] | None:
    if isinstance(exc, TimeoutError):
        return "timeout", "anthropic-request-timeout"
    if isinstance(exc, OSError):
        return "error", "anthropic-connection-error"
    if type(exc).__module__.partition(".")[0] != "anthropic":
        return None

    from anthropic import APIConnectionError, APIError, APIStatusError, APITimeoutError

    if isinstance(exc, APITimeoutError):
        return "timeout", "anthropic-request-timeout"
    if isinstance(exc, APIConnectionError):
        return "error", "anthropic-connection-error"
    if isinstance(exc, APIStatusError):
        code = {
            400: "anthropic-invalid-request",
            401: "anthropic-authentication-error",
            403: "anthropic-permission-error",
            429: "anthropic-rate-limit",
            529: "anthropic-overloaded",
        }.get(exc.status_code, "anthropic-api-error")
        return "error", code
    if isinstance(exc, APIError):
        return "error", "anthropic-api-error"
    return None


def _error(
    case_id: str, status: ExecutionStatus, code: str, metrics: MetricResult
) -> ExecutionResult:
    return ExecutionResult(
        case_id=case_id, status=status, metrics=metrics, error_message=code
    )
