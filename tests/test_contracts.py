"""Tests for the v0.1 evaluation data contracts."""

import json
from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from agent_optimizer_lab.contracts import (
    BenchmarkCase,
    EvaluationResult,
    ExecutionResult,
    ExecutionTrace,
    MetricResult,
    TraceEvent,
)

_CASE = {
    "case_id": "case-1",
    "input": {"label": "sample-input"},
    "expected_output": "sample-output",
}


def test_benchmark_case_accepts_json_values() -> None:
    case = BenchmarkCase(
        case_id=" case-1 ",
        input={"flags": [True, None], "count": 2, "ratio": 0.5},
        expected_output=["sample-output", {"ok": False}],
    )

    assert case.case_id == "case-1"
    assert case.input == {"flags": [True, None], "count": 2, "ratio": 0.5}
    assert case.expected_output == ["sample-output", {"ok": False}]


def test_benchmark_case_rejects_blank_id_and_non_json_values() -> None:
    with pytest.raises(ValidationError):
        BenchmarkCase(
            case_id="  ",
            input="sample-input",
            expected_output="sample-output",
        )
    with pytest.raises(ValidationError):
        BenchmarkCase(
            case_id="case-1",
            input=object(),
            expected_output="sample-output",
        )
    with pytest.raises(ValidationError):
        BenchmarkCase(case_id="case-1", input={"n": float("nan")}, expected_output=1)
    with pytest.raises(ValidationError):
        BenchmarkCase(
            case_id="case-1",
            input={"n": float("inf")},
            expected_output=1,
        )


def test_metric_result_distinguishes_zero_from_missing() -> None:
    missing = MetricResult()
    measured = MetricResult(
        latency_ms=0,
        input_tokens=0,
        output_tokens=0,
        cost_usd=Decimal("0"),
        tool_calls=0,
        model_calls=0,
    )

    assert missing.input_tokens is None
    assert missing.cost_usd is None
    assert missing.latency_ms is None
    assert measured.input_tokens == 0
    assert measured.cost_usd == Decimal("0")
    assert measured.latency_ms == 0.0
    assert missing.model_dump(mode="json")["tool_calls"] is None
    assert measured.model_dump(mode="json")["tool_calls"] == 0


@pytest.mark.parametrize(
    "payload",
    [
        {"input_tokens": -1},
        {"output_tokens": 1.5},
        {"tool_calls": True},
        {"model_calls": "1"},
        {"latency_ms": -0.1},
        {"latency_ms": float("nan")},
        {"latency_ms": float("inf")},
        {"latency_ms": "10"},
        {"cost_usd": -1},
        {"cost_usd": float("nan")},
        {"cost_usd": 0.1},
        {"cost_usd": "nope"},
    ],
)
def test_metric_result_rejects_invalid_measurements(payload: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        MetricResult.model_validate(payload)


def test_trace_event_keeps_event_types_open() -> None:
    event = TraceEvent(
        sequence=0,
        event_type=" tool.call ",
        name=" search ",
        duration_ms=None,
        status=None,
    )

    assert event.event_type == "tool.call"
    assert event.name == "search"
    assert event.duration_ms is None
    assert "reasoning" not in TraceEvent.model_fields
    assert "credentials" not in TraceEvent.model_fields
    assert "payload" not in TraceEvent.model_fields


def test_trace_event_rejects_blank_text_and_bad_duration() -> None:
    with pytest.raises(ValidationError):
        TraceEvent(sequence=0, event_type=" ", name="search")
    with pytest.raises(ValidationError):
        TraceEvent(sequence=0, event_type="tool", name=" ")
    with pytest.raises(ValidationError):
        TraceEvent(sequence=-1, event_type="tool", name="search")
    with pytest.raises(ValidationError):
        TraceEvent(sequence=True, event_type="tool", name="search")
    with pytest.raises(ValidationError):
        TraceEvent(
            sequence=0, event_type="tool", name="search", duration_ms=float("nan")
        )
    with pytest.raises(ValidationError):
        TraceEvent(sequence=0, event_type="tool", name="search", status=" ")


def test_empty_trace_is_valid() -> None:
    trace = ExecutionTrace()

    assert trace.events == ()


def test_trace_requires_strictly_increasing_sequences() -> None:
    ExecutionTrace(
        events=[
            TraceEvent(sequence=0, event_type="start", name="run"),
            TraceEvent(sequence=2, event_type="tool", name="search"),
        ]
    )
    with pytest.raises(ValidationError):
        ExecutionTrace(
            events=[
                TraceEvent(sequence=1, event_type="start", name="run"),
                TraceEvent(sequence=1, event_type="tool", name="search"),
            ]
        )
    with pytest.raises(ValidationError):
        ExecutionTrace(
            events=[
                TraceEvent(sequence=2, event_type="start", name="run"),
                TraceEvent(sequence=1, event_type="tool", name="search"),
            ]
        )


def test_successful_execution_has_no_error_message() -> None:
    result = ExecutionResult(
        case_id="case-1",
        status="success",
        output={"answer": "sample-output"},
        metrics=MetricResult(input_tokens=0),
        trace=ExecutionTrace(),
    )

    assert result.error_message is None
    assert result.status == "success"
    assert not hasattr(result, "passed")


@pytest.mark.parametrize("status", ["error", "timeout"])
def test_failed_execution_requires_an_error_message(status: str) -> None:
    result = ExecutionResult(
        case_id="case-1",
        status=status,  # type: ignore[arg-type]
        output=None,
        metrics=MetricResult(),
        error_message=" upstream failed ",
    )

    assert result.error_message == "upstream failed"
    with pytest.raises(ValidationError):
        ExecutionResult(
            case_id="case-1",
            status=status,  # type: ignore[arg-type]
            metrics=MetricResult(),
        )
    with pytest.raises(ValidationError):
        ExecutionResult(
            case_id="case-1",
            status=status,  # type: ignore[arg-type]
            metrics=MetricResult(),
            error_message=" ",
        )


def test_success_rejects_an_error_message() -> None:
    with pytest.raises(ValidationError):
        ExecutionResult(
            case_id="case-1",
            status="success",
            metrics=MetricResult(),
            error_message="should not be here",
        )


def test_execution_result_rejects_unknown_status() -> None:
    with pytest.raises(ValidationError):
        ExecutionResult.model_validate(
            {
                "case_id": "case-1",
                "status": "passed",
                "metrics": {},
            }
        )


def test_evaluation_keeps_verdict_and_score_independent() -> None:
    low_score_pass = EvaluationResult(case_id="case-1", passed=True, score=0)
    high_score_fail = EvaluationResult(
        case_id="case-1",
        passed=False,
        score=1,
        reason=" missing required field ",
    )
    unscored = EvaluationResult(case_id="case-1", passed=True)

    assert low_score_pass.passed is True
    assert low_score_pass.score == 0.0
    assert high_score_fail.passed is False
    assert high_score_fail.score == 1.0
    assert high_score_fail.reason == "missing required field"
    assert unscored.score is None


@pytest.mark.parametrize(
    "payload",
    [
        {"case_id": "case-1", "passed": 1},
        {"case_id": "case-1", "passed": "true"},
        {"case_id": "case-1", "passed": True, "score": 1.1},
        {"case_id": "case-1", "passed": True, "score": -0.01},
        {"case_id": "case-1", "passed": True, "score": float("nan")},
        {"case_id": " ", "passed": True},
    ],
)
def test_evaluation_result_rejects_invalid_verdicts(payload: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        EvaluationResult.model_validate(payload)


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (BenchmarkCase, {**_CASE, "notes": "hidden"}),
        (MetricResult, {"input_tokens": 1, "budget": 1}),
        (
            TraceEvent,
            {"sequence": 0, "event_type": "tool", "name": "search", "secret": "x"},
        ),
        (ExecutionTrace, {"events": [], "raw_prompt": "hidden"}),
        (
            ExecutionResult,
            {
                "case_id": "case-1",
                "status": "success",
                "metrics": {},
                "passed": True,
            },
        ),
        (EvaluationResult, {"case_id": "case-1", "passed": True, "metrics": {}}),
    ],
)
def test_models_reject_unknown_fields(
    model: type[Any], payload: dict[str, Any]
) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(payload)


def test_models_round_trip_through_json() -> None:
    execution = ExecutionResult(
        case_id="case-1",
        status="timeout",
        output={"partial": [1, "sample-output", None]},
        metrics=MetricResult(
            latency_ms=12,
            input_tokens=3,
            cost_usd=Decimal("0.10"),
        ),
        trace=ExecutionTrace(
            events=[TraceEvent(sequence=0, event_type="model", name="respond")]
        ),
        error_message="timed out",
    )
    evaluation = EvaluationResult(case_id="case-1", passed=False, score=0.25)
    case = BenchmarkCase.model_validate(_CASE)

    for model in (execution, evaluation, case):
        restored = type(model).model_validate_json(model.model_dump_json())
        assert restored == model

    cost = json.loads(execution.model_dump_json())["metrics"]["cost_usd"]
    assert cost == "0.10"
    assert execution.model_dump()["metrics"]["cost_usd"] == Decimal("0.10")
    assert isinstance(execution.trace, ExecutionTrace)
    payload = json.loads(execution.model_dump_json())
    assert isinstance(payload["trace"]["events"], list)


def test_contract_fields_cannot_be_reassigned() -> None:
    metric = MetricResult(input_tokens=1)
    evaluation = EvaluationResult(case_id="case-1", passed=False)

    with pytest.raises(ValidationError):
        metric.input_tokens = 2
    with pytest.raises(ValidationError):
        evaluation.passed = True


def test_trace_events_cannot_be_appended_or_reordered() -> None:
    trace = ExecutionTrace(
        events=[
            {"sequence": 0, "event_type": "start", "name": "run"},
            {"sequence": 1, "event_type": "tool", "name": "lookup"},
        ]
    )

    assert isinstance(trace.events, tuple)
    with pytest.raises(AttributeError):
        trace.events.append(  # type: ignore[attr-defined]
            TraceEvent(sequence=2, event_type="stop", name="finish")
        )
    with pytest.raises(TypeError):
        trace.events[0] = trace.events[1]


def test_nested_trace_event_cannot_be_reassigned() -> None:
    trace = ExecutionTrace(
        events=(TraceEvent(sequence=0, event_type="start", name="run"),)
    )

    with pytest.raises(ValidationError):
        trace.events[0].name = "other"


def test_invalid_nested_json_mutation_fails_revalidation() -> None:
    case = BenchmarkCase(
        case_id="case-1",
        input={"value": 1},
        expected_output=["sample-output"],
    )

    assert isinstance(case.input, dict)
    case.input["value"] = float("nan")
    with pytest.raises(ValidationError):
        BenchmarkCase.model_validate(case)


def test_failed_evaluation_may_omit_score() -> None:
    result = EvaluationResult(case_id="case-1", passed=False)

    assert result.passed is False
    assert result.score is None


@pytest.mark.parametrize(
    "cost",
    [Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity"), "NaN", "Infinity"],
)
def test_non_finite_decimal_costs_are_rejected(cost: Decimal | str) -> None:
    with pytest.raises(ValidationError):
        MetricResult(cost_usd=cost)


@pytest.mark.parametrize(
    "payload",
    [
        [float("nan")],
        {"nested": [float("-inf")]},
        {"nested": {"value": float("inf")}},
    ],
)
def test_nested_non_finite_json_values_are_rejected(payload: object) -> None:
    with pytest.raises(ValidationError):
        BenchmarkCase(
            case_id="case-1",
            input=payload,
            expected_output="sample-output",
        )


def test_extremely_large_measurements_are_rejected() -> None:
    huge = 10**10_000

    with pytest.raises(ValidationError):
        MetricResult(latency_ms=huge)
    with pytest.raises(ValidationError):
        TraceEvent(sequence=0, event_type="start", name="run", duration_ms=huge)
    with pytest.raises(ValidationError):
        EvaluationResult(case_id="case-1", passed=True, score=huge)
