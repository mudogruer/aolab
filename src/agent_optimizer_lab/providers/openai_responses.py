"""OpenAI Responses API adapter.

This module is the provider boundary. The benchmark runner, evaluator,
metrics, and comparison code do not import it.

``cost_usd`` on ``ExecutionResult`` is an estimate from the rate card below,
not an OpenAI invoice. Standard GPT-6 Luna rates were read from
``https://developers.openai.com/api/docs/models/gpt-6-luna`` on 2026-11-25:

- uncached input: USD 0.10 per million tokens
- cached input: USD 0.01 per million tokens
- cache write: USD 0.125 per million tokens
- output: USD 0.50 per million tokens

``cached_tokens`` and ``cache_write_tokens`` are treated as disjoint subsets
of ``input_tokens``. Uncached input is ``input_tokens - cached_tokens -
cache_write_tokens`` and is the only input billed at the uncached rate.
Reasoning tokens are a subset of output tokens and are not added again.
A missing count stays unknown. It is not stored as zero. The estimate is
``known`` only when the requested and returned models are both
``gpt-6-luna`` and the input, output, cached, and cache-write counts are
present and consistent. Otherwise the estimate is ``unknown`` when the
provider sent no usage object, and ``incomplete`` when some usage arrived
but the rate card cannot be applied. ``usage_integrity`` separately records
whether the raw counts are known, unknown, or invalid. It does not change
that H001 estimate.

``MetricResult`` stores input tokens, output tokens, latency, the known
estimate, and call counts. The remaining provider readings are kept on
``OpenAICallDiagnostic`` and are not written into core traces.
"""

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal, Protocol, cast

import openai

from agent_optimizer_lab.contracts import (
    ExecutionResult,
    ExecutionStatus,
    JsonValue,
    MetricResult,
)
from agent_optimizer_lab.providers.request_fields import responses_fields

PROPOSED_H001_MODEL = "gpt-6-luna"
_MILLION = Decimal(1_000_000)
_LUNA_RATES = {
    "input": Decimal("0.10"),
    "cached_input": Decimal("0.01"),
    "cache_write": Decimal("0.125"),
    "output": Decimal("0.50"),
}
_INPUT_CHARS_PER_RESERVED_TOKEN = 2
_TEXT_PLACEHOLDER = "{{text}}"
MAX_RETRIES = 0


class _ResponsesResource(Protocol):
    def create(self, **kwargs: object) -> object: ...


class _OpenAIClient(Protocol):
    @property
    def responses(self) -> _ResponsesResource: ...


class _ClientFactory(Protocol):
    def __call__(
        self,
        *,
        api_key: str,
        timeout: float,
        max_retries: int,
    ) -> _OpenAIClient: ...


@dataclass(frozen=True, slots=True)
class OpenAIResponsesSettings:
    """Execution settings shared by every case this adapter runs.

    Baseline and candidate arms should use the same settings object and
    differ only by the prompt text supplied to the adapter. ``reasoning_effort``
    is omitted from the request when it is ``None``, because not every model
    accepts a reasoning setting.
    """

    model: str
    timeout_seconds: float = 60.0
    max_output_tokens: int | None = None
    reasoning_effort: str | None = None
    service_tier: str | None = None
    text_format: dict[str, object] | None = None


@dataclass(frozen=True, slots=True)
class OpenAICallDiagnostic:
    """Provider readings that the core execution contract does not store.

    Missing values stay ``None``. ``cost_status`` is ``known``, ``unknown``,
    or ``incomplete``. ``json_syntax_valid`` and ``json_object`` describe the
    model text. They are not an exact-match verdict and they are not the
    execution status.
    """

    case_id: str
    raw_text: str | None
    parsed_output: JsonValue | None
    json_syntax_valid: bool | None
    json_object: bool | None
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    cached_input_tokens: int | None
    cache_write_tokens: int | None
    reasoning_tokens: int | None
    latency_ms: float | None
    requested_model: str
    returned_model: str | None
    response_id: str | None
    estimated_cost_usd: Decimal | None
    cost_status: str
    execution_status: str
    usage_integrity: Literal["known", "unknown", "invalid"] = "unknown"


class MissingCredentialsError(ValueError):
    """Raised when ``OPENAI_API_KEY`` is missing or blank.

    The message does not contain a credential value.
    """


class OpenAIResponsesAdapter:
    """Call the OpenAI Responses API for one benchmark case."""

    def __init__(
        self,
        *,
        client: _OpenAIClient,
        settings: OpenAIResponsesSettings,
        instructions: str,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._client = client
        self._settings = settings
        self._instructions = instructions
        self._clock = clock
        self.diagnostics: list[OpenAICallDiagnostic] = []

    @classmethod
    def from_environment(
        cls,
        *,
        settings: OpenAIResponsesSettings,
        instructions: str,
        client_factory: _ClientFactory | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> "OpenAIResponsesAdapter":
        """Build a client from ``OPENAI_API_KEY``.

        The key is passed only to the client factory. The real SDK client is
        not created at import time, and it is not created when a factory is
        supplied.
        """
        api_key = os.environ.get("OPENAI_API_KEY")
        if api_key is None or api_key.strip() == "":
            raise MissingCredentialsError("OPENAI_API_KEY is not set")
        factory = client_factory if client_factory is not None else _default_client
        client = factory(
            api_key=api_key,
            timeout=settings.timeout_seconds,
            max_retries=MAX_RETRIES,
        )
        return cls(
            client=client,
            settings=settings,
            instructions=instructions,
            clock=clock,
        )

    def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
        """Run one case. ``expected_output`` is not an argument and is not sent."""
        recorded = len(self.diagnostics)
        try:
            return self._execute(case_id=case_id, input_data=input_data)
        finally:
            if len(self.diagnostics) == recorded:
                self.diagnostics.append(
                    unknown_call_diagnostic(case_id, self._settings.model)
                )

    def _execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
        message = _message_text(input_data)
        if message is None:
            return self._finish(
                _result(case_id, "error", "openai adapter requires message text")
            )
        if _TEXT_PLACEHOLDER not in self._instructions:
            return self._finish(
                _result(
                    case_id,
                    "error",
                    "openai adapter prompt is missing {{text}}",
                )
            )
        prompt = self._instructions.replace(_TEXT_PLACEHOLDER, message)
        started = self._clock()
        try:
            response = self._client.responses.create(**_request(self._settings, prompt))
        except openai.APIError as exc:
            status, failure = _sdk_failure(exc)
            return self._finish(
                _failed_call(case_id, status, failure, started, self._clock)
            )
        result, diagnostic = _from_response(
            case_id,
            self._settings.model,
            response,
            started,
            self._clock,
        )
        self.diagnostics.append(diagnostic)
        return result

    def _finish(self, result: ExecutionResult) -> ExecutionResult:
        self.diagnostics.append(
            _diagnostic(
                case_id=result.case_id,
                raw_text=None,
                requested_model=self._settings.model,
                returned_model=None,
                response_id=None,
                usage=None,
                latency_ms=result.metrics.latency_ms,
                execution_status=result.status,
            )
        )
        return result


def _default_client(*, api_key: str, timeout: float, max_retries: int) -> _OpenAIClient:
    from agent_optimizer_lab.tools.http_transport import external_io_blocked

    if external_io_blocked():
        raise RuntimeError("real provider dispatch is blocked during tests")
    return cast(
        _OpenAIClient,
        openai.OpenAI(api_key=api_key, timeout=timeout, max_retries=max_retries),
    )


def build_responses_request(
    settings: OpenAIResponsesSettings, prompt: str
) -> dict[str, object]:
    """Return the exact Responses ``create`` fields for one prompt.

    The result is the adapter payload, including transport timeout and service
    tier. It is not an HTTP body and it does not include credentials.
    """
    return _request(settings, prompt)


def _request(settings: OpenAIResponsesSettings, prompt: str) -> dict[str, object]:
    return {
        **responses_fields(
            settings.model,
            prompt,
            max_output_tokens=settings.max_output_tokens,
            reasoning_effort=settings.reasoning_effort,
            service_tier=settings.service_tier,
            text_format=settings.text_format,
        ),
        "timeout": settings.timeout_seconds,
    }


def unknown_call_diagnostic(case_id: str, requested_model: str) -> OpenAICallDiagnostic:
    """A diagnostic with every provider reading left unknown."""
    return OpenAICallDiagnostic(
        case_id=case_id,
        raw_text=None,
        parsed_output=None,
        json_syntax_valid=None,
        json_object=None,
        input_tokens=None,
        output_tokens=None,
        total_tokens=None,
        cached_input_tokens=None,
        cache_write_tokens=None,
        reasoning_tokens=None,
        latency_ms=None,
        requested_model=requested_model,
        returned_model=None,
        response_id=None,
        estimated_cost_usd=None,
        cost_status="unknown",
        execution_status="error",
    )


def rendered_prompt(instructions: str, input_data: JsonValue) -> str | None:
    """Return the provider input, or ``None`` when the case has no message text."""
    message = _message_text(input_data)
    if message is None or _TEXT_PLACEHOLDER not in instructions:
        return None
    return instructions.replace(_TEXT_PLACEHOLDER, message)


def conservative_request_reservation(*, prompt: str, max_output_tokens: int) -> Decimal:
    """Upper estimate for one Responses request.

    Input tokens are reserved as ``ceil(characters / 2)``, which is larger
    than a typical English tokenization. Every reserved input token uses the
    cache-write rate, the highest published GPT-6 Luna input rate. Output is
    reserved at ``max_output_tokens`` and the output rate. Reasoning tokens
    are assumed to fit inside that output cap. This is not a provider hold
    and not an invoice.
    """
    if max_output_tokens < 0:
        raise ValueError("max_output_tokens must be non-negative")
    input_tokens = (len(prompt) + _INPUT_CHARS_PER_RESERVED_TOKEN - 1) // (
        _INPUT_CHARS_PER_RESERVED_TOKEN
    )
    amount = (
        Decimal(input_tokens) * _LUNA_RATES["cache_write"]
        + Decimal(max_output_tokens) * _LUNA_RATES["output"]
    ) / _MILLION
    return amount


def _sdk_failure(exc: openai.APIError) -> tuple[ExecutionStatus, str]:
    if isinstance(exc, openai.APITimeoutError):
        return "timeout", "openai request timed out"
    if isinstance(exc, openai.APIConnectionError):
        return "error", "openai connection failed"
    if isinstance(exc, openai.AuthenticationError):
        return "error", "openai authentication failed"
    if isinstance(exc, openai.PermissionDeniedError):
        return "error", "openai permission denied"
    if isinstance(exc, openai.RateLimitError):
        return "error", "openai rate limit"
    if isinstance(exc, openai.BadRequestError):
        return "error", "openai invalid request"
    if isinstance(exc, openai.InternalServerError):
        return "error", "openai server error"
    if isinstance(exc, openai.APIStatusError) and exc.status_code >= 500:
        return "error", "openai server error"
    return "error", "openai request failed"


def _message_text(input_data: JsonValue) -> str | None:
    if isinstance(input_data, str):
        return input_data
    if isinstance(input_data, dict):
        text = input_data.get("text")
        if isinstance(text, str):
            return text
    return None


def _failed_call(
    case_id: str,
    status: ExecutionStatus,
    message: str,
    started: float,
    clock: Callable[[], float],
) -> ExecutionResult:
    return _result(
        case_id,
        status,
        message,
        metrics=MetricResult(latency_ms=_elapsed_ms(started, clock), model_calls=1),
    )


def _from_response(
    case_id: str,
    requested_model: str,
    response: object,
    started: float,
    clock: Callable[[], float],
) -> tuple[ExecutionResult, OpenAICallDiagnostic]:
    usage, usage_integrity = _inspect_usage(response)
    returned_model = _string_attr(response, "model")
    cost, cost_status = _estimate_cost(requested_model, returned_model, usage)
    latency_ms = _elapsed_ms(started, clock)
    metrics = MetricResult(
        latency_ms=latency_ms,
        input_tokens=None if usage is None else usage.input_tokens,
        output_tokens=None if usage is None else usage.output_tokens,
        cost_usd=cost,
        tool_calls=_tool_calls(response),
        model_calls=1,
    )
    status = _string_attr(response, "status")
    refusal = _refusal_text(response)
    text = _output_text(response)
    raw_text = refusal if refusal is not None else (None if text == "" else text)
    if refusal is not None:
        result = _result(
            case_id,
            "error",
            "openai model refused",
            output=refusal,
            metrics=metrics,
        )
    elif status == "completed" and text == "":
        result = _result(
            case_id,
            "error",
            "openai response was empty",
            metrics=metrics,
        )
    elif status == "completed":
        result = _result(
            case_id,
            "success",
            None,
            output=_completed_output(text),
            metrics=metrics,
        )
    elif status == "incomplete":
        result = _result(
            case_id,
            "error",
            "openai response was incomplete",
            output=None if text == "" else _completed_output(text),
            metrics=metrics,
        )
    elif status == "failed":
        result = _result(
            case_id,
            "error",
            "openai response failed",
            output=None if text == "" else text,
            metrics=metrics,
        )
    else:
        result = _result(
            case_id,
            "error",
            "openai response had an unexpected shape",
            metrics=metrics,
        )
    diagnostic = _diagnostic(
        case_id=case_id,
        raw_text=raw_text,
        requested_model=requested_model,
        returned_model=returned_model,
        response_id=_string_attr(response, "id"),
        usage=usage,
        latency_ms=latency_ms,
        execution_status=result.status,
        cost=cost,
        cost_status=cost_status,
        usage_integrity=usage_integrity,
    )
    return result, diagnostic


def _completed_output(text: str) -> JsonValue:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return text
    if isinstance(parsed, dict):
        return cast(JsonValue, parsed)
    return text


@dataclass(frozen=True, slots=True)
class _UsageCounts:
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    cached_input_tokens: int | None
    cache_write_tokens: int | None
    reasoning_tokens: int | None


def _inspect_usage(
    response: object,
) -> tuple[_UsageCounts | None, Literal["known", "unknown", "invalid"]]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None, "unknown"
    input_details = getattr(usage, "input_tokens_details", None)
    output_details = getattr(usage, "output_tokens_details", None)
    raw = {
        "input_tokens": getattr(usage, "input_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
        "cached_input_tokens": None
        if input_details is None
        else getattr(input_details, "cached_tokens", None),
        "cache_write_tokens": None
        if input_details is None
        else getattr(input_details, "cache_write_tokens", None),
        "reasoning_tokens": None
        if output_details is None
        else getattr(output_details, "reasoning_tokens", None),
    }
    return (
        _UsageCounts(
            input_tokens=_count(raw["input_tokens"]),
            output_tokens=_count(raw["output_tokens"]),
            total_tokens=_count(raw["total_tokens"]),
            cached_input_tokens=_count(raw["cached_input_tokens"]),
            cache_write_tokens=_count(raw["cache_write_tokens"]),
            reasoning_tokens=_count(raw["reasoning_tokens"]),
        ),
        _usage_integrity(raw),
    )


def _usage_integrity(
    raw: dict[str, object],
) -> Literal["known", "unknown", "invalid"]:
    states = {name: _count_state(value) for name, value in raw.items()}
    if any(state in {"malformed", "negative"} for state in states.values()):
        return "invalid"
    required = (
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "cached_input_tokens",
        "cache_write_tokens",
        "reasoning_tokens",
    )
    if any(states[name] != "present" for name in required):
        return "unknown"
    input_tokens = cast(int, raw["input_tokens"])
    output_tokens = cast(int, raw["output_tokens"])
    total_tokens = cast(int, raw["total_tokens"])
    cached = cast(int, raw["cached_input_tokens"])
    written = cast(int, raw["cache_write_tokens"])
    reasoning = cast(int, raw["reasoning_tokens"])
    if cached + written > input_tokens or reasoning > output_tokens:
        return "invalid"
    if total_tokens != input_tokens + output_tokens:
        return "invalid"
    return "known"


def _count_state(value: object) -> str:
    if value is None:
        return "missing"
    if isinstance(value, bool) or not isinstance(value, int):
        return "malformed"
    if value < 0:
        return "negative"
    return "present"


def _estimate_cost(
    requested_model: str,
    returned_model: str | None,
    usage: _UsageCounts | None,
) -> tuple[Decimal | None, str]:
    if usage is None:
        return None, "unknown"
    counts = (
        usage.input_tokens,
        usage.output_tokens,
        usage.cached_input_tokens,
        usage.cache_write_tokens,
    )
    if (
        returned_model != requested_model
        or requested_model != PROPOSED_H001_MODEL
        or any(count is None for count in counts)
    ):
        return None, "incomplete"
    assert usage.input_tokens is not None
    assert usage.output_tokens is not None
    assert usage.cached_input_tokens is not None
    assert usage.cache_write_tokens is not None
    classified = usage.cached_input_tokens + usage.cache_write_tokens
    if classified > usage.input_tokens:
        return None, "incomplete"
    uncached = usage.input_tokens - classified
    total = (
        Decimal(uncached) * _LUNA_RATES["input"]
        + Decimal(usage.cached_input_tokens) * _LUNA_RATES["cached_input"]
        + Decimal(usage.cache_write_tokens) * _LUNA_RATES["cache_write"]
        + Decimal(usage.output_tokens) * _LUNA_RATES["output"]
    ) / _MILLION
    if not total.is_finite() or total < 0:
        return None, "incomplete"
    return total, "known"


def _json_shape(
    raw_text: str | None,
) -> tuple[bool | None, bool | None, JsonValue | None]:
    if raw_text is None:
        return None, None, None
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        return False, False, None
    if isinstance(parsed, dict):
        return True, True, cast(JsonValue, parsed)
    return True, False, None


def _diagnostic(
    *,
    case_id: str,
    raw_text: str | None,
    requested_model: str,
    returned_model: str | None,
    response_id: str | None,
    usage: _UsageCounts | None,
    latency_ms: float | None,
    execution_status: str,
    cost: Decimal | None = None,
    cost_status: str | None = None,
    usage_integrity: Literal["known", "unknown", "invalid"] = "unknown",
) -> OpenAICallDiagnostic:
    syntax_valid, is_object, parsed = _json_shape(raw_text)
    if cost_status is None:
        cost, cost_status = _estimate_cost(requested_model, returned_model, usage)
    return OpenAICallDiagnostic(
        case_id=case_id,
        raw_text=raw_text,
        parsed_output=parsed,
        json_syntax_valid=syntax_valid,
        json_object=is_object,
        input_tokens=None if usage is None else usage.input_tokens,
        output_tokens=None if usage is None else usage.output_tokens,
        total_tokens=None if usage is None else usage.total_tokens,
        cached_input_tokens=None if usage is None else usage.cached_input_tokens,
        cache_write_tokens=None if usage is None else usage.cache_write_tokens,
        reasoning_tokens=None if usage is None else usage.reasoning_tokens,
        latency_ms=latency_ms,
        requested_model=requested_model,
        returned_model=returned_model,
        response_id=response_id,
        estimated_cost_usd=cost,
        cost_status=cost_status,
        execution_status=execution_status,
        usage_integrity=usage_integrity,
    )


_NON_TOOL_ITEMS = frozenset({"message", "reasoning"})


def _tool_calls(response: object) -> int | None:
    output = getattr(response, "output", None)
    if not isinstance(output, list):
        return None
    calls = 0
    for item in output:
        kind = _item_type(item)
        if kind is None:
            return None
        if kind not in _NON_TOOL_ITEMS:
            calls += 1
    return calls


def _refusal_text(response: object) -> str | None:
    output = getattr(response, "output", None)
    if not isinstance(output, list):
        return None
    parts: list[str] = []
    for item in output:
        content = getattr(item, "content", None)
        if not isinstance(content, list):
            continue
        for block in content:
            if _item_type(block) != "refusal":
                continue
            text = getattr(block, "refusal", None)
            if isinstance(text, str) and text != "":
                parts.append(text)
    if not parts:
        return None
    return "\n".join(parts)


def _output_text(response: object) -> str:
    text = getattr(response, "output_text", None)
    if isinstance(text, str):
        return text
    return ""


def _item_type(item: object) -> str | None:
    kind = getattr(item, "type", None)
    if isinstance(kind, str):
        return kind
    return None


def _string_attr(item: object, name: str) -> str | None:
    value = getattr(item, name, None)
    if isinstance(value, str):
        return value
    return None


def _count(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _elapsed_ms(started: float, clock: Callable[[], float]) -> float:
    return (clock() - started) * 1000


def _result(
    case_id: str,
    status: ExecutionStatus,
    message: str | None,
    *,
    output: JsonValue = None,
    metrics: MetricResult | None = None,
) -> ExecutionResult:
    return ExecutionResult(
        case_id=case_id,
        status=status,
        output=output,
        metrics=metrics if metrics is not None else MetricResult(),
        error_message=message,
    )
