"""Anthropic Messages contracts exercised without network or provider credentials."""

import json
from decimal import Decimal
from typing import Any

import httpx2
import pytest

from agent_optimizer_lab.adapters import AgentAdapter
from agent_optimizer_lab.providers.anthropic_messages import (
    API_VERSION,
    AnthropicMessagesAdapter,
    AnthropicMessagesSettings,
)
from agent_optimizer_lab.routing.contract import ModelPricing

_MODEL = "fixture-claude-version"
_RATES = ModelPricing(
    input_per_million="3",
    cached_input_per_million="0.30",
    cache_write_per_million="3.75",
    cache_write_per_million_high="6",
    output_per_million="15",
    price_origin="offline-fixture",
)
_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


class _Messages:
    def __init__(self, response: object, failure: Exception | None = None) -> None:
        self.response = response
        self.failure = failure
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        if self.failure is not None:
            raise self.failure
        return self.response


class _Client:
    def __init__(self, messages: _Messages) -> None:
        self.messages = messages


def _response(
    *, text: str = '{"answer":"rowan"}', model: str = _MODEL, stop: str = "end_turn"
) -> dict[str, Any]:
    return {
        "id": "msg_fixture",
        "role": "assistant",
        "type": "message",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 14,
            "output_tokens": 6,
            "output_tokens_details": {"thinking_tokens": 1},
            "cache_read_input_tokens": 5,
            "cache_creation_input_tokens": 7,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 3,
                "ephemeral_1h_input_tokens": 4,
            },
            "inference_geo": "global",
            "service_tier": "standard",
        },
    }


def _settings(**kwargs: Any) -> AnthropicMessagesSettings:
    return AnthropicMessagesSettings(
        model=_MODEL,
        max_output_tokens=50,
        timeout_seconds=10.0,
        pricing=_RATES,
        **kwargs,
    )


def _adapter(messages: _Messages, **settings: Any) -> AnthropicMessagesAdapter:
    ticks = iter((2.0, 2.25))
    return AnthropicMessagesAdapter(
        client=_Client(messages),
        settings=_settings(**settings),
        clock=lambda: next(ticks),
    )


def test_structured_result_maps_exact_cache_ttl_and_reasoning_counts() -> None:
    messages = _Messages(_response())
    result, diagnostic = _adapter(
        messages, system="Classify the document.", output_schema=_SCHEMA
    ).execute_with_diagnostic(
        case_id="baseline", input_data={"text": "Fictional input"}, timeout_seconds=4.0
    )

    assert result.status == "success"
    assert result.output == {"answer": "rowan"}
    assert result.metrics.latency_ms == 250.0
    assert result.metrics.cost_usd == Decimal("0.00016875")
    assert result.metrics.input_tokens == 26
    assert result.metrics.output_tokens == 6
    assert result.metrics.tool_calls == 0
    assert diagnostic.returned_model == _MODEL
    assert diagnostic.usage is not None
    assert diagnostic.usage.reasoning_tokens == 1
    assert diagnostic.usage.cached_input_tokens == 5
    assert diagnostic.usage.cache_write_tokens == 7
    assert diagnostic.cache_creation_5m_tokens == 3
    assert diagnostic.cache_creation_1h_tokens == 4
    assert diagnostic.cost.status == "known"
    assert messages.calls == [
        {
            "model": _MODEL,
            "max_tokens": 50,
            "messages": [{"role": "user", "content": "Fictional input"}],
            "thinking": {"type": "disabled"},
            "stream": False,
            "service_tier": "standard_only",
            "inference_geo": "global",
            "extra_headers": {"anthropic-version": API_VERSION},
            "timeout": 4.0,
            "system": "Classify the document.",
            "output_config": {"format": {"type": "json_schema", "schema": _SCHEMA}},
        }
    ]


def test_adapter_protocol_preserves_plain_text_and_never_sends_gold() -> None:
    messages = _Messages(_response(text='{"answer":"rowan"}'))
    adapter: AgentAdapter = _adapter(messages)
    result = adapter.execute(
        case_id="fixture", input_data={"text": "Rowan", "answer": "private-fixture"}
    )
    assert result.output == '{"answer":"rowan"}'
    assert messages.calls[0]["messages"] == [{"role": "user", "content": "Rowan"}]
    assert messages.calls[0]["timeout"] == 10.0
    assert "output_config" not in messages.calls[0]


def test_missing_ttl_uses_bounded_cost_and_reserves_the_high_estimate() -> None:
    response = _response()
    del response["usage"]["cache_creation"]
    result, diagnostic = _adapter(_Messages(response)).execute_with_diagnostic(
        case_id="fixture", input_data="fixture input"
    )
    assert result.status == "success"
    assert diagnostic.cost.status == "bounded"
    assert diagnostic.cost.low_usd == Decimal("0.00015975")
    assert diagnostic.cost.high_usd == Decimal("0.0001755")
    assert result.metrics.cost_usd == diagnostic.cost.high_usd


@pytest.mark.parametrize(
    ("field", "value", "input_tokens"),
    [
        ("cache_read_input_tokens", None, None),
        ("cache_creation_input_tokens", True, None),
        ("cache_creation", {"ephemeral_5m_input_tokens": 1}, 26),
        ("output_tokens", -1, 26),
        ("service_tier", "priority", 26),
        ("inference_geo", "us", 26),
        ("speed", "fast", 26),
    ],
)
def test_unknown_or_inconsistent_usage_is_never_priced_as_zero(
    field: str, value: object, input_tokens: int | None
) -> None:
    response = _response()
    response["usage"][field] = value
    result, diagnostic = _adapter(_Messages(response)).execute_with_diagnostic(
        case_id="fixture", input_data="fixture input"
    )
    assert result.status == "success"
    assert result.metrics.input_tokens == input_tokens
    assert result.metrics.cost_usd is None
    assert diagnostic.cost.status == "unknown"


@pytest.mark.parametrize(
    ("stop", "text", "code"),
    [
        ("max_tokens", "incomplete", "anthropic-output-truncated"),
        ("refusal", "fixture refusal", "anthropic-output-refused"),
        ("tool_use", "fixture", "anthropic-unsupported-continuation"),
        ("end_turn", "[]", "anthropic-invalid-json"),
        ("end_turn", '{"answer":"a","answer":"b"}', "anthropic-invalid-json"),
    ],
)
def test_incomplete_or_ambiguous_structured_output_is_rejected(
    stop: str, text: str, code: str
) -> None:
    messages = _Messages(_response(stop=stop, text=text))
    result = _adapter(messages, output_schema=_SCHEMA).execute(
        case_id="fixture", input_data="fixture input"
    )
    assert result.status == "error"
    assert result.error_message == code
    assert result.output is None
    assert result.metrics.model_calls == 1


def test_changed_model_and_unexpected_server_tools_fail_closed() -> None:
    result = _adapter(_Messages(_response(model="different-model"))).execute(
        case_id="fixture", input_data="fixture input"
    )
    assert result.error_message == "anthropic-model-mismatch"
    assert result.metrics.input_tokens == 26
    assert result.metrics.cost_usd is None

    response = _response()
    response["usage"]["server_tool_use"] = {
        "web_fetch_requests": 2,
        "web_search_requests": 1,
    }
    result = _adapter(_Messages(response)).execute(
        case_id="fixture", input_data="fixture input"
    )
    assert result.error_message == "anthropic-unexpected-tool-usage"
    assert result.metrics.tool_calls == 3
    assert result.metrics.cost_usd is None


def test_timeout_before_dispatch_makes_no_call() -> None:
    messages = _Messages(_response())
    result = _adapter(messages).execute(
        case_id="fixture", input_data="fixture input", timeout_seconds=0.0
    )
    assert result.status == "timeout"
    assert result.metrics.model_calls == 0
    assert messages.calls == []


@pytest.mark.parametrize(
    ("failure", "status", "code"),
    [
        (TimeoutError("private timeout"), "timeout", "anthropic-request-timeout"),
        (ConnectionError("private connection"), "error", "anthropic-connection-error"),
    ],
)
def test_transport_failures_report_one_attempt_without_error_body(
    failure: Exception, status: str, code: str
) -> None:
    messages = _Messages(None, failure=failure)
    result = _adapter(messages).execute(case_id="fixture", input_data="fixture input")
    assert len(messages.calls) == 1
    assert result.status == status
    assert result.error_message == code
    assert result.metrics.model_calls == 1
    assert result.metrics.cost_usd is None


@pytest.mark.parametrize(
    "settings", [{"require_tools": True}, {"require_reasoning": True}]
)
def test_unsupported_requirements_refuse_configuration(
    settings: dict[str, bool],
) -> None:
    with pytest.raises(ValueError, match="without tools or thinking"):
        _settings(**settings)


def test_sdk_factory_dispatches_one_mock_request_and_redacts_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    anthropic = pytest.importorskip("anthropic")
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://wrong-origin.invalid")
    calls: list[httpx2.Request] = []

    def send(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx2.Response(200, json=_response())
        return httpx2.Response(
            429,
            headers={"Retry-After": "0"},
            json={"type": "error", "error": {"message": "private body"}},
        )

    with httpx2.Client(transport=httpx2.MockTransport(send), trust_env=False) as client:
        monkeypatch.setattr(anthropic, "DefaultHttpxClient", lambda **options: client)
        adapter = AnthropicMessagesAdapter.from_api_key(
            api_key="offline-fixture-key", settings=_settings(output_schema=_SCHEMA)
        )
        success = adapter.execute(case_id="one", input_data="fixture input")
        limited = adapter.execute(case_id="two", input_data="other fixture")
    assert success.status == "success"
    assert len(calls) == 2
    request = calls[0]
    assert str(request.url) == "https://api.anthropic.com/v1/messages"
    assert request.headers["anthropic-version"] == API_VERSION
    assert request.headers["authorization"] == "Bearer offline-fixture-key"
    assert json.loads(request.content)["output_config"]["format"]["schema"] == _SCHEMA
    assert limited.error_message == "anthropic-rate-limit"
    assert limited.metrics.model_calls == 1


def test_factory_rejects_ambient_request_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "x-api-key: fixture-override")
    with pytest.raises(ValueError, match="Ambient Anthropic request headers"):
        AnthropicMessagesAdapter.from_api_key(
            api_key="offline-fixture-key", settings=_settings()
        )
