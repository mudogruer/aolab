"""Offline tests for the OpenAI Responses adapter.

The client is a double. These tests do not call the network or read a real key.
"""

from collections.abc import Sequence
from decimal import Decimal
from types import SimpleNamespace

import httpx2
import openai
import pytest

from agent_optimizer_lab import BenchmarkRunner, ExactMatchEvaluator
from agent_optimizer_lab.contracts import BenchmarkCase
from agent_optimizer_lab.providers.openai_responses import (
    PROPOSED_H001_MODEL,
    OpenAIResponsesAdapter,
    OpenAIResponsesSettings,
)

INSTRUCTIONS = "Extract.\n\nMessage:\n{{text}}"


class _Responses:
    def __init__(self, result: object = None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.kwargs: dict[str, object] | None = None
        self.history: list[dict[str, object]] = []
        self.calls = 0

    def create(self, **kwargs: object) -> object:
        self.calls += 1
        self.kwargs = kwargs
        self.history.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.result


class _Client:
    def __init__(self, responses: _Responses) -> None:
        self.responses = responses


def _sequence(*values: float) -> object:
    stream = iter(values)

    def clock() -> float:
        return next(stream)

    return clock


def _usage(
    *,
    input_tokens: int = 10,
    output_tokens: int = 4,
    cached_tokens: int = 2,
    cache_write_tokens: int | None = 0,
    reasoning_tokens: int = 3,
) -> SimpleNamespace:
    details: dict[str, int] = {"cached_tokens": cached_tokens}
    if cache_write_tokens is not None:
        details["cache_write_tokens"] = cache_write_tokens
    return SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        input_tokens_details=SimpleNamespace(**details),
        output_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens),
    )


_MISSING = object()


def _response(
    *,
    text: str = '{"item_code": "QB-17"}',
    status: str = "completed",
    model: str = PROPOSED_H001_MODEL,
    usage: object = _MISSING,
    output: Sequence[object] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id="resp_test",
        model=model,
        status=status,
        output_text=text,
        output=[] if output is None else list(output),
        usage=_usage() if usage is _MISSING else usage,
    )


def _adapter(
    responses: _Responses,
    *,
    model: str = PROPOSED_H001_MODEL,
    max_output_tokens: int | None = None,
    clock: object | None = None,
) -> OpenAIResponsesAdapter:
    return OpenAIResponsesAdapter(
        client=_Client(responses),
        settings=OpenAIResponsesSettings(
            model=model,
            timeout_seconds=60.0,
            max_output_tokens=max_output_tokens,
        ),
        instructions=INSTRUCTIONS,
        clock=clock if clock is not None else _sequence(10.0, 10.25),  # type: ignore[arg-type]
    )


def _http_status(
    status: int,
    cls: type[openai.APIStatusError],
) -> openai.APIStatusError:
    request = httpx2.Request("POST", "https://example.invalid/responses")
    response = httpx2.Response(status, request=request)
    return cls("secret-token", response=response, body={"api_key": "secret-token"})


def _request() -> httpx2.Request:
    return httpx2.Request("POST", "https://example.invalid/responses")


def test_successful_response_maps_usage_cost_and_latency() -> None:
    responses = _Responses(_response())
    adapter = _adapter(responses)
    result = adapter.execute(
        case_id="case-1",
        input_data={"text": "Move item code QB-17."},
    )

    assert result.status == "success"
    assert result.output == {"item_code": "QB-17"}
    assert result.error_message is None
    assert result.metrics.input_tokens == 10
    assert result.metrics.output_tokens == 4
    assert result.metrics.model_calls == 1
    assert result.metrics.tool_calls == 0
    assert result.metrics.latency_ms == 250.0
    assert result.metrics.cost_usd == Decimal("0.00000282")
    assert responses.kwargs is not None
    assert responses.kwargs["model"] == PROPOSED_H001_MODEL
    assert responses.kwargs["store"] is False
    assert responses.kwargs["stream"] is False
    assert responses.kwargs["tools"] == []
    assert responses.kwargs["timeout"] == 60.0
    assert "max_output_tokens" not in responses.kwargs
    assert responses.kwargs["input"] == "Extract.\n\nMessage:\nMove item code QB-17."
    assert "reasoning" not in responses.kwargs
    diagnostic = adapter.diagnostics[0]
    assert diagnostic.raw_text == '{"item_code": "QB-17"}'
    assert diagnostic.parsed_output == {"item_code": "QB-17"}
    assert diagnostic.json_syntax_valid is True
    assert diagnostic.json_object is True
    assert diagnostic.total_tokens == 14
    assert diagnostic.cached_input_tokens == 2
    assert diagnostic.cache_write_tokens == 0
    assert diagnostic.reasoning_tokens == 3
    assert diagnostic.requested_model == PROPOSED_H001_MODEL
    assert diagnostic.returned_model == PROPOSED_H001_MODEL
    assert diagnostic.response_id == "resp_test"
    assert diagnostic.estimated_cost_usd == Decimal("0.00000282")
    assert diagnostic.cost_status == "known"
    assert diagnostic.execution_status == "success"


def test_model_and_output_limit_are_configurable() -> None:
    responses = _Responses(_response(model="other-model"))
    result = _adapter(responses, model="other-model", max_output_tokens=128).execute(
        case_id="case-1",
        input_data={"text": "hello"},
    )

    assert responses.kwargs is not None
    assert responses.kwargs["model"] == "other-model"
    assert responses.kwargs["max_output_tokens"] == 128
    assert result.metrics.cost_usd is None
    assert result.metrics.input_tokens == 10


def test_expected_output_is_not_sent() -> None:
    responses = _Responses(_response(text="not json"))
    case = BenchmarkCase(
        case_id="case-1",
        input={"text": "Move item code QB-17.", "note": "keep"},
        expected_output={"item_code": "HIDDEN-ANSWER"},
    )
    result = BenchmarkRunner(_adapter(responses), ExactMatchEvaluator()).run_case(case)

    assert responses.kwargs is not None
    sent = responses.kwargs["input"]
    assert isinstance(sent, str)
    assert "HIDDEN-ANSWER" not in sent
    assert "expected_output" not in sent
    assert "keep" not in sent
    assert result.execution.status == "success"
    assert result.execution.output == "not json"
    assert result.evaluation is not None
    assert result.evaluation.passed is False


def test_reasoning_items_are_not_counted_as_tool_calls() -> None:
    output = [
        SimpleNamespace(type="reasoning"),
        SimpleNamespace(type="message"),
    ]
    responses = _Responses(_response(output=output))
    result = _adapter(responses).execute(case_id="case-1", input_data={"text": "hello"})

    assert result.metrics.tool_calls == 0

    tool_output = [SimpleNamespace(type="function_call")]
    tool_result = _adapter(_Responses(_response(output=tool_output))).execute(
        case_id="case-1",
        input_data={"text": "hello"},
    )
    assert tool_result.metrics.tool_calls == 1


def test_missing_usage_is_unknown_not_zero() -> None:
    responses = _Responses(_response(usage=None))
    adapter = _adapter(responses)
    result = adapter.execute(case_id="case-1", input_data={"text": "hello"})

    assert result.metrics.input_tokens is None
    assert result.metrics.output_tokens is None
    assert result.metrics.cost_usd is None
    assert adapter.diagnostics[0].cost_status == "unknown"
    assert adapter.diagnostics[0].total_tokens is None
    assert adapter.diagnostics[0].cached_input_tokens is None
    assert adapter.diagnostics[0].cache_write_tokens is None
    assert adapter.diagnostics[0].reasoning_tokens is None


def test_cached_tokens_are_not_added_to_input_or_reasoning_to_output() -> None:
    usage = _usage(reasoning_tokens=99, cached_tokens=0)
    responses = _Responses(_response(usage=usage))
    result = _adapter(responses).execute(case_id="case-1", input_data={"text": "hello"})

    assert result.metrics.input_tokens == 10
    assert result.metrics.output_tokens == 4
    assert result.metrics.cost_usd == (
        Decimal(10) * Decimal("0.10") + Decimal(4) * Decimal("0.50")
    ) / Decimal(1_000_000)


def test_missing_cached_tokens_leave_cost_unknown() -> None:
    usage = SimpleNamespace(input_tokens=10, output_tokens=4, input_tokens_details=None)
    responses = _Responses(_response(usage=usage))
    result = _adapter(responses).execute(case_id="case-1", input_data={"text": "hello"})

    assert result.metrics.input_tokens == 10
    assert result.metrics.output_tokens == 4
    assert result.metrics.cost_usd is None


def test_cache_write_tokens_have_their_own_rate() -> None:
    usage = _usage(cached_tokens=2, cache_write_tokens=4)
    responses = _Responses(_response(usage=usage))
    adapter = _adapter(responses)
    result = adapter.execute(case_id="case-1", input_data={"text": "hello"})

    expected = (
        Decimal(4) * Decimal("0.10")
        + Decimal(2) * Decimal("0.01")
        + Decimal(4) * Decimal("0.125")
        + Decimal(4) * Decimal("0.50")
    ) / Decimal(1_000_000)
    assert result.metrics.input_tokens == 10
    assert result.metrics.output_tokens == 4
    assert result.metrics.cost_usd == expected
    assert adapter.diagnostics[0].cache_write_tokens == 4
    assert adapter.diagnostics[0].reasoning_tokens == 3


def test_missing_cache_write_leaves_the_estimate_incomplete() -> None:
    usage = _usage(cache_write_tokens=None)
    responses = _Responses(_response(usage=usage))
    adapter = _adapter(responses)
    result = adapter.execute(case_id="case-1", input_data={"text": "hello"})

    assert result.metrics.input_tokens == 10
    assert result.metrics.cost_usd is None
    assert adapter.diagnostics[0].cache_write_tokens is None
    assert adapter.diagnostics[0].cost_status == "incomplete"


def test_reasoning_effort_is_sent_only_when_configured() -> None:
    responses = _Responses(_response())
    settings = OpenAIResponsesSettings(
        model=PROPOSED_H001_MODEL,
        timeout_seconds=60.0,
        max_output_tokens=512,
        reasoning_effort="none",
    )
    first = OpenAIResponsesAdapter(
        client=_Client(responses),
        settings=settings,
        instructions=INSTRUCTIONS,
        clock=_sequence(1.0, 1.1),  # type: ignore[arg-type]
    )
    second = OpenAIResponsesAdapter(
        client=_Client(responses),
        settings=settings,
        instructions="Other.\n{{text}}",
        clock=_sequence(2.0, 2.1),  # type: ignore[arg-type]
    )
    first.execute(case_id="case-1", input_data={"text": "one"})
    second.execute(case_id="case-1", input_data={"text": "two"})

    assert len(responses.history) == 2
    first_request = dict(responses.history[0])
    second_request = dict(responses.history[1])
    assert first_request.pop("input") == "Extract.\n\nMessage:\none"
    assert second_request.pop("input") == "Other.\n{{text}}".replace("{{text}}", "two")
    assert first_request == second_request
    assert first_request["reasoning"] == {"effort": "none"}
    assert first_request["max_output_tokens"] == 512
    assert first_request["model"] == PROPOSED_H001_MODEL
    assert first_request["timeout"] == 60.0
    assert first_request["store"] is False
    assert first_request["stream"] is False
    assert first_request["tools"] == []


@pytest.mark.parametrize("model_id", ["gpt-6.2-sol", "gpt-6-luna"])
def test_standard_service_tier_is_explicit_when_configured(model_id: str) -> None:
    responses = _Responses(_response(model=model_id))
    adapter = OpenAIResponsesAdapter(
        client=_Client(responses),
        settings=OpenAIResponsesSettings(
            model=model_id,
            timeout_seconds=60.0,
            max_output_tokens=2048,
            reasoning_effort="low",
            service_tier="default",
        ),
        instructions=INSTRUCTIONS,
        clock=_sequence(1.0, 1.1),  # type: ignore[arg-type]
    )
    adapter.execute(case_id="case-1", input_data={"text": "visible task"})

    assert responses.kwargs == {
        "model": model_id,
        "input": "Extract.\n\nMessage:\nvisible task",
        "store": False,
        "stream": False,
        "tools": [],
        "timeout": 60.0,
        "max_output_tokens": 2048,
        "reasoning": {"effort": "low"},
        "service_tier": "default",
    }


def test_malformed_json_stays_an_extraction_failure() -> None:
    responses = _Responses(_response(text="not json"))
    adapter = _adapter(responses)
    case = BenchmarkCase(
        case_id="case-1",
        input={"text": "hello"},
        expected_output={"item_code": "QB-17"},
    )
    result = BenchmarkRunner(adapter, ExactMatchEvaluator()).run_case(case)
    diagnostic = adapter.diagnostics[0]

    assert result.execution.status == "success"
    assert result.execution.output == "not json"
    assert result.evaluation is not None
    assert result.evaluation.passed is False
    assert diagnostic.json_syntax_valid is False
    assert diagnostic.json_object is False
    assert diagnostic.parsed_output is None
    assert diagnostic.raw_text == "not json"


def test_json_array_is_valid_syntax_and_not_an_object() -> None:
    responses = _Responses(_response(text="[1]"))
    adapter = _adapter(responses)
    result = adapter.execute(case_id="case-1", input_data={"text": "hello"})

    assert result.status == "success"
    assert result.output == "[1]"
    assert adapter.diagnostics[0].json_syntax_valid is True
    assert adapter.diagnostics[0].json_object is False


def test_empty_incomplete_refusal_and_unexpected_responses() -> None:
    empty = _adapter(_Responses(_response(text=""))).execute(
        case_id="case-1",
        input_data={"text": "hello"},
    )
    incomplete = _adapter(
        _Responses(_response(status="incomplete", text="partial"))
    ).execute(case_id="case-1", input_data={"text": "hello"})
    refusal = _adapter(
        _Responses(
            _response(
                text="",
                output=[
                    SimpleNamespace(
                        type="message",
                        content=[SimpleNamespace(type="refusal", refusal="no")],
                    )
                ],
            )
        )
    ).execute(case_id="case-1", input_data={"text": "hello"})
    unexpected = _adapter(_Responses(_response(status="queued"))).execute(
        case_id="case-1",
        input_data={"text": "hello"},
    )

    assert empty.status == "error"
    assert empty.error_message == "openai response was empty"
    assert empty.output is None
    assert empty.metrics.input_tokens == 10
    assert incomplete.status == "error"
    assert incomplete.error_message == "openai response was incomplete"
    assert incomplete.output == "partial"
    assert incomplete.metrics.output_tokens == 4
    assert refusal.status == "error"
    assert refusal.error_message == "openai model refused"
    assert refusal.output == "no"
    assert unexpected.status == "error"
    assert unexpected.error_message == "openai response had an unexpected shape"


def test_provider_errors_are_sanitized() -> None:
    request = _request()
    cases = (
        (openai.APITimeoutError(request), "timeout", "openai request timed out"),
        (
            openai.APIConnectionError(message="secret-token", request=request),
            "error",
            "openai connection failed",
        ),
        (
            _http_status(401, openai.AuthenticationError),
            "error",
            "openai authentication failed",
        ),
        (
            _http_status(403, openai.PermissionDeniedError),
            "error",
            "openai permission denied",
        ),
        (_http_status(429, openai.RateLimitError), "error", "openai rate limit"),
        (_http_status(400, openai.BadRequestError), "error", "openai invalid request"),
        (_http_status(500, openai.InternalServerError), "error", "openai server error"),
    )
    for error, status, message in cases:
        result = _adapter(_Responses(error=error)).execute(
            case_id="case-1",
            input_data={"text": "hello"},
        )
        assert result.status == status
        assert result.error_message == message
        assert result.metrics.model_calls == 1
        assert result.metrics.latency_ms == 250.0
        assert "secret-token" not in (result.error_message or "")


def test_missing_text_does_not_call_the_provider() -> None:
    responses = _Responses(_response())
    result = _adapter(responses).execute(
        case_id="case-1",
        input_data={"expected_output": {"item_code": "HIDDEN-ANSWER"}},
    )

    assert responses.calls == 0
    assert result.status == "error"
    assert result.error_message == "openai adapter requires message text"


def test_credentials_are_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = OpenAIResponsesSettings(model=PROPOSED_H001_MODEL)
    with pytest.raises(ValueError, match="OPENAI_API_KEY is not set"):
        OpenAIResponsesAdapter.from_environment(
            settings=settings,
            instructions=INSTRUCTIONS,
        )

    seen: dict[str, object] = {}

    def factory(*, api_key: str, timeout: float, max_retries: int) -> _Client:
        seen["api_key"] = api_key
        seen["timeout"] = timeout
        seen["max_retries"] = max_retries
        return _Client(_Responses(_response()))

    monkeypatch.setenv("OPENAI_API_KEY", "secret-token")
    adapter = OpenAIResponsesAdapter.from_environment(
        settings=settings,
        instructions=INSTRUCTIONS,
        client_factory=factory,
    )
    result = adapter.execute(case_id="case-1", input_data={"text": "hello"})

    assert seen == {"api_key": "secret-token", "timeout": 60.0, "max_retries": 0}
    assert "secret-token" not in str(result.output)
    assert result.metrics.cost_usd == Decimal("0.00000282")


def test_unexpected_exception_records_an_unknown_diagnostic_for_that_call() -> None:
    responses = _Responses(_response())
    adapter = _adapter(responses, clock=_sequence(1.0, 2.0, 3.0, 4.0))
    first = adapter.execute(case_id="case-1", input_data={"text": "hello"})
    responses.error = RuntimeError("secret-runtime")

    with pytest.raises(RuntimeError, match="secret-runtime"):
        adapter.execute(case_id="case-2", input_data={"text": "next"})

    assert first.status == "success"
    assert adapter.diagnostics[0].response_id == "resp_test"
    assert adapter.diagnostics[0].case_id == "case-1"
    assert len(adapter.diagnostics) == 2
    assert adapter.diagnostics[1].case_id == "case-2"
    assert adapter.diagnostics[1].response_id is None
    assert adapter.diagnostics[1].input_tokens is None
    assert adapter.diagnostics[1].estimated_cost_usd is None
    assert adapter.diagnostics[1].cost_status == "unknown"
    assert adapter.diagnostics[1].returned_model is None


def test_usage_integrity_distinguishes_zero_from_malformed_counts() -> None:
    zeros = SimpleNamespace(
        input_tokens=0,
        output_tokens=0,
        total_tokens=0,
        input_tokens_details=SimpleNamespace(cached_tokens=0, cache_write_tokens=0),
        output_tokens_details=SimpleNamespace(reasoning_tokens=0),
    )
    known = _adapter(_Responses(_response(usage=zeros)))
    known.execute(case_id="case-1", input_data={"text": "hello"})
    assert known.diagnostics[0].usage_integrity == "known"
    assert known.diagnostics[0].estimated_cost_usd == Decimal(0)

    negative = _response()
    negative.usage.input_tokens = -5
    invalid = _adapter(_Responses(negative))
    invalid.execute(case_id="case-1", input_data={"text": "hello"})
    assert invalid.diagnostics[0].usage_integrity == "invalid"
    assert invalid.diagnostics[0].input_tokens is None

    contradictory = SimpleNamespace(
        input_tokens=10,
        output_tokens=4,
        total_tokens=99,
        input_tokens_details=SimpleNamespace(cached_tokens=2, cache_write_tokens=0),
        output_tokens_details=SimpleNamespace(reasoning_tokens=9),
    )
    rejected = _adapter(_Responses(_response(usage=contradictory)))
    rejected.execute(case_id="case-1", input_data={"text": "hello"})
    assert rejected.diagnostics[0].usage_integrity == "invalid"
    assert rejected.diagnostics[0].reasoning_tokens == 9
    assert rejected.diagnostics[0].cost_status == "known"


def test_core_modules_do_not_import_the_provider_sdk() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "src" / "agent_optimizer_lab"
    for path in root.glob("*.py"):
        assert "openai" not in path.read_text(encoding="utf-8").lower()
