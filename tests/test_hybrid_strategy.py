"""Offline tests for the hybrid execution adapter.

The fallback is a local stub. These tests do not call a provider and do not
report an experimental optimization result.
"""

from collections.abc import Callable
from decimal import Decimal

from agent_optimizer_lab.contracts import (
    BenchmarkCase,
    ExecutionResult,
    ExecutionTrace,
    JsonValue,
    MetricResult,
    TraceEvent,
)
from agent_optimizer_lab.evaluators import ExactMatchEvaluator
from agent_optimizer_lab.runner import BenchmarkRunner
from agent_optimizer_lab.strategies.contract import StrategyAttempt
from agent_optimizer_lab.strategies.hybrid import HybridExecutionAdapter
from agent_optimizer_lab.strategies.inventory_extraction import (
    InventoryExtractionStrategy,
)


class _Strategy:
    def __init__(self, attempt: StrategyAttempt | Exception) -> None:
        self.attempt_value = attempt
        self.seen: list[JsonValue] = []

    @property
    def strategy_id(self) -> str:
        return "test-strategy"

    def attempt(self, *, input_data: JsonValue) -> StrategyAttempt:
        self.seen.append(input_data)
        if isinstance(input_data, dict):
            input_data["mutated"] = True
        if isinstance(self.attempt_value, Exception):
            raise self.attempt_value
        return self.attempt_value


class _Fallback:
    def __init__(self, result: ExecutionResult) -> None:
        self.result = result
        self.calls: list[tuple[str, JsonValue]] = []

    def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
        self.calls.append((case_id, input_data))
        return self.result


def _clock(*ticks: float) -> Callable[[], float]:
    stream = iter(ticks)
    return lambda: next(stream)


def _result(
    status: str = "success",
    *,
    output: JsonValue | None = None,
    message: str | None = None,
    metrics: MetricResult | None = None,
    trace: ExecutionTrace | None = None,
) -> ExecutionResult:
    return ExecutionResult(
        case_id="case-1",
        status=status,  # type: ignore[arg-type]
        output=output,
        error_message=message,
        metrics=metrics
        if metrics is not None
        else MetricResult(
            latency_ms=5,
            input_tokens=11,
            output_tokens=4,
            cost_usd=Decimal("0.25"),
            tool_calls=2,
            model_calls=1,
        ),
        trace=trace,
    )


def _adapter(
    attempt: StrategyAttempt | Exception,
    fallback: _Fallback,
    *ticks: float,
) -> tuple[HybridExecutionAdapter, _Strategy]:
    strategy = _Strategy(attempt)
    return (
        HybridExecutionAdapter(
            strategy=strategy,
            fallback=fallback,
            clock=_clock(*ticks),
        ),
        strategy,
    )


def test_resolved_input_does_not_call_the_fallback() -> None:
    payload: dict[str, JsonValue] = {"text": "Move item code ZX-15."}
    original = {"text": "Move item code ZX-15."}
    fallback = _Fallback(_result())
    adapter, strategy = _adapter(
        StrategyAttempt(
            strategy_id="test-strategy",
            outcome="resolved",
            reason="complete",
            output={"value": 1},
        ),
        fallback,
        0.0,
        0.004,
    )

    result = adapter.execute(case_id="case-1", input_data=payload)

    assert fallback.calls == []
    assert result.status == "success"
    assert result.output == {"value": 1}
    assert result.metrics.model_calls == 0
    assert result.metrics.input_tokens == 0
    assert result.metrics.output_tokens == 0
    assert result.metrics.cost_usd == 0
    assert result.metrics.tool_calls == 0
    assert result.metrics.latency_ms == 4
    assert payload == original
    assert strategy.seen[0]["text"] == "Move item code ZX-15."
    assert "mutated" not in payload
    assert result.trace is not None
    assert [event.status for event in result.trace.events] == [
        "resolved",
        "deterministic",
        "0",
    ]


def test_abstention_calls_the_fallback_once_with_the_original_input() -> None:
    payload: dict[str, JsonValue] = {"text": "unclear", "note": "keep"}
    fallback = _Fallback(
        _result(
            trace=ExecutionTrace(
                events=(
                    TraceEvent(
                        sequence=1,
                        event_type="provider",
                        name="response",
                        status="success",
                    ),
                )
            )
        )
    )
    adapter, _strategy = _adapter(
        StrategyAttempt(
            strategy_id="test-strategy",
            outcome="abstained",
            reason="unsupported-grammar",
        ),
        fallback,
        0.0,
        0.002,
        0.002,
        0.010,
    )

    result = adapter.execute(case_id="case-1", input_data=payload)

    assert len(fallback.calls) == 1
    assert fallback.calls[0][0] == "case-1"
    assert fallback.calls[0][1] == payload
    assert fallback.calls[0][1] is not payload
    assert "mutated" not in fallback.calls[0][1]
    assert result.status == "success"
    assert result.metrics.input_tokens == 11
    assert result.metrics.output_tokens == 4
    assert result.metrics.cost_usd == Decimal("0.25")
    assert result.metrics.tool_calls == 2
    assert result.metrics.model_calls == 1
    assert result.metrics.latency_ms == 10
    assert result.trace is not None
    statuses = [event.status for event in result.trace.events]
    assert statuses[:3] == ["abstained", "fallback", "1"]
    assert result.trace.events[2].duration_ms == 8
    assert result.trace.events[3].event_type == "provider"
    assert result.trace.events[3].sequence == 4
    assert "note" in payload
    assert payload["note"] == "keep"


def test_unknown_fallback_usage_stays_unknown() -> None:
    fallback = _Fallback(_result(metrics=MetricResult(latency_ms=None, model_calls=1)))
    adapter, _strategy = _adapter(
        StrategyAttempt(
            strategy_id="test-strategy",
            outcome="abstained",
            reason="unsupported-grammar",
        ),
        fallback,
        1.0,
        1.001,
        1.001,
        1.005,
    )

    result = adapter.execute(case_id="case-1", input_data={"text": "unclear"})

    assert result.metrics.input_tokens is None
    assert result.metrics.output_tokens is None
    assert result.metrics.cost_usd is None
    assert result.metrics.tool_calls is None
    assert result.metrics.model_calls == 1
    assert result.metrics.latency_ms is not None
    assert abs(result.metrics.latency_ms - 5) < 1e-6


def test_strategy_exception_is_an_execution_error_without_fallback() -> None:
    fallback = _Fallback(_result())
    adapter, _strategy = _adapter(
        RuntimeError("secret-strategy-text"),
        fallback,
        0.0,
        0.003,
    )

    result = adapter.execute(case_id="case-1", input_data={"text": "value"})

    assert fallback.calls == []
    assert result.status == "error"
    assert result.error_message == "optimization strategy failed"
    assert result.metrics.input_tokens is None
    assert result.metrics.cost_usd is None
    assert result.trace is not None
    assert result.trace.events[1].name == "unexpected-strategy-failure"
    assert result.trace.events[1].status == "error"
    assert "secret-strategy-text" not in str(result)


def test_strategy_error_outcome_does_not_call_the_fallback() -> None:
    fallback = _Fallback(_result())
    adapter, _strategy = _adapter(
        StrategyAttempt(
            strategy_id="test-strategy",
            outcome="error",
            reason="internal-failure",
        ),
        fallback,
        0.0,
        0.001,
    )

    result = adapter.execute(case_id="case-1", input_data="value")

    assert fallback.calls == []
    assert result.status == "error"
    assert result.trace is not None
    assert result.trace.events[1].name == "internal-failure"


def test_partial_strategy_output_is_not_sent_to_the_fallback() -> None:
    fallback = _Fallback(_result())
    adapter, _strategy = _adapter(
        StrategyAttempt(
            strategy_id="test-strategy",
            outcome="abstained",
            reason="unsupported-grammar",
            output={"item_code": "ZX-15"},
        ),
        fallback,
        0.0,
        0.001,
    )

    result = adapter.execute(case_id="case-1", input_data={"text": "unclear"})

    assert fallback.calls == []
    assert result.status == "error"
    assert result.trace is not None
    assert result.trace.events[1].name == "partial-output-rejected"


def test_fallback_timeout_and_error_are_preserved() -> None:
    timeout = _Fallback(
        _result(status="timeout", message="adapter timed out", output=None)
    )
    adapter, _strategy = _adapter(
        StrategyAttempt(
            strategy_id="test-strategy",
            outcome="abstained",
            reason="unsupported-grammar",
        ),
        timeout,
        0.0,
        0.0,
        0.0,
        0.001,
    )
    timed = adapter.execute(case_id="case-1", input_data={"text": "unclear"})
    assert timed.status == "timeout"
    assert timed.error_message == "adapter timed out"

    failed = _Fallback(
        _result(status="error", message="adapter execution failed", output=None)
    )
    adapter, _strategy = _adapter(
        StrategyAttempt(
            strategy_id="test-strategy",
            outcome="abstained",
            reason="unsupported-grammar",
        ),
        failed,
        0.0,
        0.0,
        0.0,
        0.001,
    )
    errored = adapter.execute(case_id="case-1", input_data={"text": "unclear"})
    assert errored.status == "error"
    assert errored.error_message == "adapter execution failed"


def test_runner_mixes_one_deterministic_case_and_one_fallback_case() -> None:
    fallback = _Fallback(
        ExecutionResult(
            case_id="fallback-case",
            status="success",
            output={
                "item_code": None,
                "quantity": None,
                "warehouse": None,
                "reference": None,
                "delivery_date": None,
            },
            metrics=MetricResult(
                latency_ms=1,
                input_tokens=20,
                output_tokens=6,
                cost_usd=Decimal("0.02"),
                tool_calls=0,
                model_calls=1,
            ),
        )
    )
    adapter = HybridExecutionAdapter(
        strategy=InventoryExtractionStrategy(),
        fallback=fallback,
    )
    cases = (
        BenchmarkCase(
            case_id="deterministic-case",
            input={"text": 'Move item code ZX-15 to warehouse "North Dock".'},
            expected_output={
                "item_code": "ZX-15",
                "quantity": None,
                "warehouse": "North Dock",
                "reference": None,
                "delivery_date": None,
            },
        ),
        BenchmarkCase(
            case_id="fallback-case",
            input={"text": "Please decide this later."},
            expected_output={
                "item_code": None,
                "quantity": None,
                "warehouse": None,
                "reference": None,
                "delivery_date": None,
            },
        ),
    )

    results = BenchmarkRunner(adapter, ExactMatchEvaluator()).run(cases)

    passed = [
        item.evaluation is not None and item.evaluation.passed for item in results
    ]
    assert passed == [True, True]
    assert results[0].execution.metrics.model_calls == 0
    assert results[0].execution.metrics.input_tokens == 0
    assert results[0].execution.metrics.output_tokens == 0
    assert results[0].execution.metrics.cost_usd == 0
    assert results[1].execution.metrics.model_calls == 1
    assert results[1].execution.metrics.input_tokens == 20
    assert results[1].execution.metrics.cost_usd == Decimal("0.02")
    assert len(fallback.calls) == 1
    assert fallback.calls[0][0] == "fallback-case"
    assert results[0].execution.trace is not None
    assert results[0].execution.trace.events[1].status == "deterministic"
    assert results[1].execution.trace is not None
    assert results[1].execution.trace.events[1].status == "fallback"


class _ObjectStrategy:
    def __init__(self, value: object) -> None:
        self.value = value

    @property
    def strategy_id(self) -> str:
        return "test-strategy"

    def attempt(self, *, input_data: JsonValue) -> StrategyAttempt:
        del input_data
        return self.value  # type: ignore[return-value]


class _RaisingFallback:
    def __init__(self, error: Exception) -> None:
        self.error = error
        self.calls: list[JsonValue] = []

    def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
        del case_id
        self.calls.append(input_data)
        raise self.error


def _abstaining(reason: str = "unsupported-grammar") -> StrategyAttempt:
    return StrategyAttempt(
        strategy_id="test-strategy",
        outcome="abstained",
        reason=reason,
    )


def test_invalid_strategy_attempts_fail_without_calling_the_fallback() -> None:
    missing = StrategyAttempt(
        strategy_id="test-strategy",
        outcome="resolved",
        reason="complete",
        output=None,
    )
    errored = StrategyAttempt(
        strategy_id="test-strategy",
        outcome="error",
        reason="internal-failure",
        output={"item_code": "ZX-15"},
    )
    unknown = StrategyAttempt(
        strategy_id="test-strategy",
        outcome="abstained",
        reason="unsupported-grammar",
    )
    unknown.outcome = "maybe"  # type: ignore[assignment]
    blank_reason = StrategyAttempt(
        strategy_id="test-strategy",
        outcome="abstained",
        reason="   ",
    )
    blank_id = StrategyAttempt(
        strategy_id="   ",
        outcome="abstained",
        reason="unsupported-grammar",
    )
    cases = (
        (missing, "resolved-output-missing"),
        (errored, "partial-output-rejected"),
        (unknown, "invalid-strategy-outcome"),
        (blank_reason, "invalid-strategy-reason"),
        (blank_id, "invalid-strategy-identifier"),
    )
    for attempt, reason in cases:
        fallback = _Fallback(_result())
        adapter, _strategy = _adapter(attempt, fallback, 0.0, 0.001)
        result = adapter.execute(case_id="case-1", input_data={"text": "value"})
        assert fallback.calls == []
        assert result.status == "error"
        assert result.error_message == "optimization strategy failed"
        assert result.metrics.input_tokens is None
        assert result.metrics.model_calls is None
        assert result.trace is not None
        assert result.trace.events[1].name == reason
        assert result.trace.events[2].status == "0"

    fallback = _Fallback(_result())
    adapter = HybridExecutionAdapter(
        strategy=_ObjectStrategy({"not": "an attempt"}),
        fallback=fallback,
        clock=_clock(0.0, 0.001),
    )
    rejected = adapter.execute(case_id="case-1", input_data={"text": "value"})
    assert fallback.calls == []
    assert rejected.trace is not None
    assert rejected.trace.events[1].name == "invalid-strategy-attempt"


def test_non_json_resolved_output_fails_closed() -> None:
    fallback = _Fallback(_result())
    adapter, _strategy = _adapter(
        StrategyAttempt(
            strategy_id="test-strategy",
            outcome="resolved",
            reason="complete",
            output={"reading": float("nan")},
        ),
        fallback,
        0.0,
        0.001,
    )

    result = adapter.execute(case_id="case-1", input_data={"text": "value"})

    assert fallback.calls == []
    assert result.status == "error"
    assert result.output is None
    assert result.metrics.cost_usd is None
    assert result.trace is not None
    assert result.trace.events[1].name == "resolved-output-invalid"


def test_nested_copies_stop_strategy_and_fallback_mutation() -> None:
    payload: dict[str, JsonValue] = {
        "text": "unclear",
        "meta": {"flag": False, "items": ["a"]},
    }
    original = {
        "text": "unclear",
        "meta": {"flag": False, "items": ["a"]},
    }

    class _NestedStrategy:
        @property
        def strategy_id(self) -> str:
            return "test-strategy"

        def attempt(self, *, input_data: JsonValue) -> StrategyAttempt:
            assert isinstance(input_data, dict)
            meta = input_data["meta"]
            assert isinstance(meta, dict)
            items = meta["items"]
            assert isinstance(items, list)
            meta["flag"] = True
            items.append("strategy")
            return _abstaining()

    class _NestedFallback:
        def __init__(self) -> None:
            self.seen: JsonValue | None = None

        def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
            del case_id
            assert isinstance(input_data, dict)
            meta = input_data["meta"]
            assert isinstance(meta, dict)
            items = meta["items"]
            assert isinstance(items, list)
            self.seen = {
                "text": input_data["text"],
                "meta": {"flag": meta["flag"], "items": list(items)},
            }
            meta["flag"] = True
            items.append("fallback")
            return _result(output={"kept": True})

    fallback = _NestedFallback()
    adapter = HybridExecutionAdapter(
        strategy=_NestedStrategy(),
        fallback=fallback,
        clock=_clock(0.0, 0.001, 0.001, 0.002),
    )

    result = adapter.execute(case_id="case-1", input_data=payload)

    assert payload == original
    assert fallback.seen is not None
    assert fallback.seen == original
    assert result.output == {"kept": True}


def test_raised_fallback_timeout_and_exception_keep_unknown_usage() -> None:
    timeout = _RaisingFallback(TimeoutError("secret-timeout-detail"))
    adapter = HybridExecutionAdapter(
        strategy=_ObjectStrategy(_abstaining()),
        fallback=timeout,
        clock=_clock(0.0, 0.001, 0.001, 0.004),
    )
    timed = adapter.execute(case_id="case-1", input_data={"text": "unclear"})
    assert len(timeout.calls) == 1
    assert timed.status == "timeout"
    assert timed.error_message == "adapter timed out"
    assert timed.metrics.input_tokens is None
    assert timed.metrics.output_tokens is None
    assert timed.metrics.cost_usd is None
    assert timed.metrics.model_calls is None
    assert timed.metrics.tool_calls is None
    assert timed.trace is not None
    assert timed.trace.events[2].status == "1"
    assert "secret-timeout-detail" not in str(timed)

    failed = _RaisingFallback(RuntimeError("secret-fallback-detail"))
    adapter = HybridExecutionAdapter(
        strategy=_ObjectStrategy(_abstaining()),
        fallback=failed,
        clock=_clock(0.0, 0.001, 0.001, 0.004),
    )
    errored = adapter.execute(case_id="case-1", input_data={"text": "unclear"})
    assert len(failed.calls) == 1
    assert errored.status == "error"
    assert errored.error_message == "fallback execution failed"
    assert errored.metrics.model_calls is None
    assert errored.metrics.cost_usd is None
    assert errored.trace is not None
    assert errored.trace.events[2].status == "1"
    assert "secret-fallback-detail" not in str(errored)


def test_mismatched_fallback_case_id_fails_closed() -> None:
    fallback = _Fallback(
        _result(
            output={"item_code": "ZX-15"},
            trace=ExecutionTrace(
                events=(
                    TraceEvent(
                        sequence=7,
                        event_type="provider",
                        name="response",
                        duration_ms=2,
                        status="success",
                    ),
                )
            ),
        )
    )
    fallback.result = ExecutionResult(
        case_id="other-case",
        status="success",
        output={"item_code": "ZX-15"},
        metrics=fallback.result.metrics,
        trace=fallback.result.trace,
    )
    adapter, _strategy = _adapter(_abstaining(), fallback, 0.0, 0.001, 0.001, 0.003)

    result = adapter.execute(case_id="case-1", input_data={"text": "unclear"})

    assert len(fallback.calls) == 1
    assert result.case_id == "case-1"
    assert result.status == "error"
    assert result.output is None
    assert result.error_message == "adapter returned a mismatched case_id"
    assert result.metrics.input_tokens == 11
    assert result.metrics.model_calls == 1
    assert result.trace is not None
    assert result.trace.events[2].status == "1"
    assert result.trace.events[3].name == "response"
    assert result.trace.events[3].sequence == 4


def test_unknown_model_calls_stay_unknown_after_one_fallback_invocation() -> None:
    fallback = _Fallback(_result(metrics=MetricResult()))
    adapter, _strategy = _adapter(_abstaining(), fallback, 0.0, 0.0, 0.0, 0.002)

    result = adapter.execute(case_id="case-1", input_data={"text": "unclear"})

    assert result.metrics.model_calls is None
    assert result.metrics.input_tokens is None
    assert result.metrics.cost_usd is None
    assert result.trace is not None
    assert result.trace.events[2].status == "1"
    assert result.trace.events[1].status == "fallback"


def test_fallback_trace_events_keep_their_fields() -> None:
    fallback = _Fallback(
        _result(
            trace=ExecutionTrace(
                events=(
                    TraceEvent(
                        sequence=4,
                        event_type="provider",
                        name="response",
                        duration_ms=3,
                        status="success",
                    ),
                    TraceEvent(
                        sequence=9,
                        event_type="provider",
                        name="tool",
                        duration_ms=6,
                        status="ok",
                    ),
                )
            )
        )
    )
    adapter, _strategy = _adapter(_abstaining(), fallback, 0.0, 0.001, 0.001, 0.005)

    result = adapter.execute(case_id="case-1", input_data={"text": "unclear"})

    assert result.trace is not None
    copied = result.trace.events[3:]
    assert [(event.sequence, event.event_type, event.name) for event in copied] == [
        (4, "provider", "response"),
        (5, "provider", "tool"),
    ]
    assert copied[0].duration_ms == 3
    assert copied[0].status == "success"
    assert copied[1].duration_ms == 6
    assert copied[1].status == "ok"
