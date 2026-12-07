"""End-to-end tests for the sequential benchmark runner.

Doubles are synthetic. These tests do not call a network or an external service.
"""

from typing import cast

import pytest
from pydantic import ValidationError

import agent_optimizer_lab
from agent_optimizer_lab import BenchmarkRunner, CaseRunResult, ExactMatchEvaluator
from agent_optimizer_lab.contracts import (
    BenchmarkCase,
    EvaluationResult,
    ExecutionResult,
    ExecutionTrace,
    JsonValue,
    MetricResult,
    TraceEvent,
)
from agent_optimizer_lab.runner import BenchmarkRunner as RunnerType


class RecordingAdapter:
    """Returns a successful execution and records the call arguments."""

    def __init__(self, output: JsonValue | None = "sample-output") -> None:
        self.output = output
        self.calls: list[dict[str, JsonValue | str]] = []

    def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
        """Record the agent-facing arguments and return a successful run."""
        self.calls.append({"case_id": case_id, "input_data": input_data})
        return ExecutionResult(
            case_id=case_id,
            status="success",
            output=self.output,
            metrics=MetricResult(latency_ms=4, input_tokens=2, model_calls=1),
            trace=ExecutionTrace(
                events=(TraceEvent(sequence=0, event_type="model", name="respond"),)
            ),
        )


class StatusAdapter:
    """Returns an execution status chosen by the test."""

    def __init__(self, status: str) -> None:
        self.status = status
        self.calls = 0

    def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
        """Count the call and return the configured unsuccessful status."""
        del input_data
        self.calls += 1
        return ExecutionResult(
            case_id=case_id,
            status=self.status,  # type: ignore[arg-type]
            output="sample-output",
            metrics=MetricResult(input_tokens=7),
            trace=ExecutionTrace(
                events=(TraceEvent(sequence=0, event_type="stop", name="halt"),)
            ),
            error_message="adapter supplied failure",
        )


class RaisingAdapter:
    """Raises one exception and records that it was called."""

    def __init__(self, error: BaseException) -> None:
        self.error = error
        self.calls = 0

    def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
        """Record the call, then raise."""
        del case_id, input_data
        self.calls += 1
        raise self.error


class SequenceAdapter:
    """Returns a different behavior for each case, in call order."""

    def __init__(self, behaviors: list[object]) -> None:
        self.behaviors = behaviors
        self.calls = 0

    def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
        """Dispatch the next scripted behavior."""
        del input_data
        behavior = self.behaviors[self.calls]
        self.calls += 1
        if isinstance(behavior, BaseException):
            raise behavior
        if behavior == "bad-type":
            return "not-a-result"  # type: ignore[return-value]
        if behavior == "bad-id":
            return ExecutionResult(
                case_id="other-case",
                status="success",
                output="sample-output",
                metrics=MetricResult(input_tokens=9),
            )
        if behavior == "poison":
            result = ExecutionResult(
                case_id=case_id,
                status="success",
                output={"label": "sample-output"},
                metrics=MetricResult(input_tokens=3),
            )
            if isinstance(result.output, dict):
                result.output["label"] = float("nan")
            return result
        if behavior == "cycle":
            result = ExecutionResult(
                case_id=case_id,
                status="success",
                output={"label": "sample-output"},
                metrics=MetricResult(input_tokens=3),
            )
            if isinstance(result.output, dict):
                result.output["self"] = result.output
            return result
        return ExecutionResult(
            case_id=case_id,
            status="success",
            output=cast(JsonValue, behavior),
            metrics=MetricResult(input_tokens=1),
        )


class MutatingAdapter:
    """Changes the input object it receives."""

    def __init__(self, output: JsonValue | None = None) -> None:
        self.output: JsonValue = (
            {"label": "sample-output"} if output is None else output
        )
        self.received: JsonValue | None = None

    def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
        """Mutate a dict input, then return a valid execution."""
        self.received = input_data
        _mark(input_data, "changed-by-adapter")
        return ExecutionResult(
            case_id=case_id,
            status="success",
            output=self.output,
            metrics=MetricResult(),
        )


class CountingEvaluator:
    """Counts evaluations and can script failures."""

    def __init__(self, behavior: object = "match") -> None:
        self.behavior = behavior
        self.calls = 0
        self.seen_input: JsonValue | None = None
        self.seen_output: JsonValue | None = None

    def evaluate(
        self,
        *,
        case: BenchmarkCase,
        execution: ExecutionResult,
    ) -> EvaluationResult:
        """Return or raise according to the scripted behavior."""
        behavior = self.behavior
        if isinstance(behavior, list):
            behavior = behavior[self.calls]
        self.calls += 1
        self.seen_input = case.input
        self.seen_output = execution.output
        if isinstance(behavior, BaseException):
            raise behavior
        if behavior == "bad-type":
            return "not-a-verdict"  # type: ignore[return-value]
        if behavior == "bad-id":
            return EvaluationResult(
                case_id="other-case",
                passed=True,
                score=1.0,
                reason="wrong case",
            )
        if behavior == "bad-construct":
            return EvaluationResult.model_construct(
                case_id=" ",
                passed=True,
                score=1.0,
                reason="constructed",
            )
        if behavior == "mutate":
            _mark(case.input, "changed-by-evaluator")
            _mark(execution.output, "changed-by-evaluator")
            return EvaluationResult(
                case_id=case.case_id,
                passed=True,
                score=1.0,
                reason="mutated copies",
            )
        return EvaluationResult(
            case_id=case.case_id,
            passed=execution.output == case.expected_output,
            score=1.0 if execution.output == case.expected_output else 0.0,
            reason="synthetic verdict",
        )


def _mark(value: JsonValue, marker: str) -> None:
    if not isinstance(value, dict):
        return
    if "label" in value:
        value["label"] = marker
    nested = value.get("nested")
    if isinstance(nested, dict):
        nested["label"] = marker
        items = nested.get("items")
        if isinstance(items, list) and items:
            items[0] = marker


def _case(expected: JsonValue, case_id: str = "case-1") -> BenchmarkCase:
    return BenchmarkCase(
        case_id=case_id,
        input={"label": "sample-input"},
        expected_output=expected,
    )


def _unknown(metrics: MetricResult) -> bool:
    return (
        metrics.latency_ms is None
        and metrics.input_tokens is None
        and metrics.output_tokens is None
        and metrics.cost_usd is None
        and metrics.tool_calls is None
        and metrics.model_calls is None
    )


def test_successful_case_is_executed_and_evaluated() -> None:
    adapter = RecordingAdapter("sample-output")
    runner = BenchmarkRunner(adapter, ExactMatchEvaluator())

    result = runner.run_case(_case("sample-output"))

    assert result.execution.status == "success"
    assert result.execution.metrics.input_tokens == 2
    assert result.execution.trace is not None
    assert result.execution.trace.events[0].name == "respond"
    assert result.evaluation is not None
    assert result.evaluation.passed is True
    assert result.evaluation.score == 1.0
    assert result.evaluation_error is None


def test_incorrect_answer_fails_evaluation() -> None:
    runner = BenchmarkRunner(RecordingAdapter("other-output"), ExactMatchEvaluator())

    result = runner.run_case(_case("sample-output"))

    assert result.execution.status == "success"
    assert result.evaluation is not None
    assert result.evaluation.passed is False
    assert result.evaluation.score == 0.0


def test_cases_run_in_order_and_empty_batch_returns_empty_tuple() -> None:
    adapter = RecordingAdapter()
    runner = BenchmarkRunner(adapter, ExactMatchEvaluator())
    cases = (
        _case("one", "case-1"),
        _case("two", "case-2"),
        _case("three", "case-3"),
    )

    results = runner.run(cases)

    assert runner.run(()) == ()
    assert [result.execution.case_id for result in results] == [
        "case-1",
        "case-2",
        "case-3",
    ]
    assert [call["case_id"] for call in adapter.calls] == [
        "case-1",
        "case-2",
        "case-3",
    ]


def test_duplicate_ids_are_rejected_before_execution() -> None:
    adapter = RecordingAdapter()
    runner = BenchmarkRunner(adapter, ExactMatchEvaluator())

    with pytest.raises(ValueError, match="duplicate case_id in benchmark batch"):
        runner.run((_case("sample-output", "case-1"), _case("other", "case-1")))

    assert adapter.calls == []


def test_invalid_cases_are_rejected_before_execution() -> None:
    adapter = RecordingAdapter()
    runner = BenchmarkRunner(adapter, ExactMatchEvaluator())
    invalid = BenchmarkCase.model_construct(
        case_id=" ",
        input={"label": "sample-input"},
        expected_output="sample-output",
    )

    with pytest.raises(ValidationError):
        runner.run((_case("sample-output"), invalid))

    assert adapter.calls == []


def test_adapter_receives_case_id_and_input_only() -> None:
    adapter = RecordingAdapter()
    case = _case("sample-output")
    runner = BenchmarkRunner(adapter, ExactMatchEvaluator())

    runner.run_case(case)

    assert adapter.calls == [
        {"case_id": "case-1", "input_data": {"label": "sample-input"}}
    ]
    assert "expected_output" not in adapter.calls[0]


def test_adapter_exceptions_become_execution_results() -> None:
    timeout_adapter = RaisingAdapter(TimeoutError("secret-timeout"))
    error_adapter = RaisingAdapter(RuntimeError("secret-token"))

    timed_out = BenchmarkRunner(timeout_adapter, CountingEvaluator()).run_case(
        _case("sample-output")
    )
    failed = BenchmarkRunner(error_adapter, CountingEvaluator()).run_case(
        _case("sample-output")
    )

    assert timed_out.execution.status == "timeout"
    assert timed_out.execution.error_message == "adapter timed out"
    assert "secret-timeout" not in (timed_out.execution.error_message or "")
    assert _unknown(timed_out.execution.metrics)
    assert timed_out.evaluation is None
    assert failed.execution.status == "error"
    assert failed.execution.error_message == "adapter execution failed"
    assert "secret-token" not in (failed.execution.error_message or "")
    assert failed.evaluation is None


def test_keyboard_interrupt_is_not_caught() -> None:
    runner = BenchmarkRunner(
        RaisingAdapter(KeyboardInterrupt()),
        CountingEvaluator(),
    )

    with pytest.raises(KeyboardInterrupt):
        runner.run_case(_case("sample-output"))


def test_system_exit_is_not_caught() -> None:
    runner = BenchmarkRunner(RaisingAdapter(SystemExit(1)), CountingEvaluator())

    with pytest.raises(SystemExit):
        runner.run_case(_case("sample-output"))


def test_adapter_returned_error_and_timeout_skip_evaluation() -> None:
    evaluator = CountingEvaluator()
    for status in ("error", "timeout"):
        result = BenchmarkRunner(StatusAdapter(status), evaluator).run_case(
            _case("sample-output")
        )
        assert result.execution.status == status
        assert result.execution.metrics.input_tokens == 7
        assert result.execution.trace is not None
        assert result.evaluation is None
        assert result.evaluation_error is None
    assert evaluator.calls == 0


def test_invalid_adapter_results_become_execution_errors() -> None:
    evaluator = CountingEvaluator()
    adapter = SequenceAdapter(["bad-type", "bad-id", "poison"])
    runner = BenchmarkRunner(adapter, evaluator)
    cases = (
        _case("sample-output", "case-1"),
        _case("sample-output", "case-2"),
        _case({"label": "sample-output"}, "case-3"),
    )

    results = runner.run(cases)

    assert [result.execution.error_message for result in results] == [
        "adapter returned an invalid execution result",
        "adapter returned a mismatched case_id",
        "adapter returned an invalid execution result",
    ]
    assert [result.execution.case_id for result in results] == [
        case.case_id for case in cases
    ]
    assert all(_unknown(result.execution.metrics) for result in results)
    assert all(result.evaluation is None for result in results)
    assert evaluator.calls == 0


def test_evaluator_failures_preserve_the_execution() -> None:
    adapter = RecordingAdapter("sample-output")
    for behavior, message in (
        (RuntimeError("secret-evaluator"), "evaluator failed"),
        ("bad-type", "evaluator returned an invalid result"),
        ("bad-id", "evaluator returned a mismatched case_id"),
    ):
        result = BenchmarkRunner(adapter, CountingEvaluator(behavior)).run_case(
            _case("sample-output")
        )
        assert result.execution.status == "success"
        assert result.execution.metrics.input_tokens == 2
        assert result.execution.trace is not None
        assert result.evaluation is None
        assert result.evaluation_error == message
        assert "secret-evaluator" not in (result.evaluation_error or "")


def test_batch_continues_after_per_case_failures() -> None:
    adapter = SequenceAdapter(
        [RuntimeError("secret-token"), "sample-output", "bad-type"]
    )
    evaluator = CountingEvaluator(RuntimeError("secret-evaluator"))
    runner = BenchmarkRunner(adapter, evaluator)

    results = runner.run(
        (
            _case("sample-output", "case-1"),
            _case("sample-output", "case-2"),
            _case("sample-output", "case-3"),
        )
    )

    assert results[0].execution.status == "error"
    assert results[0].evaluation is None
    assert results[1].execution.status == "success"
    assert results[1].evaluation is None
    assert results[1].evaluation_error == "evaluator failed"
    assert results[1].execution.metrics.input_tokens == 1
    assert results[2].execution.status == "error"
    assert "secret-token" not in (results[0].execution.error_message or "")
    assert evaluator.calls == 1


def test_component_mutations_do_not_change_runner_snapshots() -> None:
    case = _case({"label": "sample-output"})
    before = case.model_dump()
    adapter = MutatingAdapter()
    runner = BenchmarkRunner(adapter, CountingEvaluator("mutate"))

    result = runner.run_case(case)

    assert case.model_dump() == before
    assert adapter.received is not case.input
    assert result.execution.output == {"label": "sample-output"}
    assert case.input == {"label": "sample-input"}


def test_nested_json_mutations_stay_on_the_copies() -> None:
    case = BenchmarkCase(
        case_id="case-1",
        input={"nested": {"label": "sample-input", "items": ["keep"]}},
        expected_output={"nested": {"label": "sample-output", "items": ["keep"]}},
    )
    output = cast(
        JsonValue,
        {"nested": {"label": "sample-output", "items": ["keep"]}},
    )
    adapter = MutatingAdapter(output)
    evaluator = CountingEvaluator("mutate")
    runner = BenchmarkRunner(adapter, evaluator)

    result = runner.run_case(case)

    assert case.input == {"nested": {"label": "sample-input", "items": ["keep"]}}
    assert result.execution.output == output
    assert isinstance(adapter.received, dict)
    assert isinstance(case.input, dict)
    received_nested = adapter.received["nested"]
    case_nested = case.input["nested"]
    assert isinstance(received_nested, dict)
    assert isinstance(case_nested, dict)
    assert adapter.received is not case.input
    assert received_nested is not case_nested
    assert received_nested["items"] is not case_nested["items"]
    assert evaluator.seen_output is not result.execution.output
    assert isinstance(evaluator.seen_output, dict)
    seen_nested = evaluator.seen_output["nested"]
    assert isinstance(seen_nested, dict)
    assert seen_nested["label"] == "changed-by-evaluator"
    assert isinstance(result.execution.output, dict)
    kept_nested = result.execution.output["nested"]
    assert isinstance(kept_nested, dict)
    assert kept_nested["items"] == ["keep"]


def test_malformed_component_results_do_not_stop_the_batch() -> None:
    adapter = SequenceAdapter(["cycle", "sample-output", "sample-output"])
    evaluator = CountingEvaluator(["bad-construct", "match"])
    runner = BenchmarkRunner(adapter, evaluator)

    results = runner.run(
        (
            _case({"label": "sample-output"}, "case-1"),
            _case("sample-output", "case-2"),
            _case("sample-output", "case-3"),
        )
    )

    assert results[0].execution.status == "error"
    assert results[0].execution.case_id == "case-1"
    assert (
        results[0].execution.error_message
        == "adapter returned an invalid execution result"
    )
    assert _unknown(results[0].execution.metrics)
    assert results[0].evaluation is None
    assert results[0].evaluation_error is None
    assert results[1].execution.status == "success"
    assert results[1].execution.metrics.input_tokens == 1
    assert results[1].evaluation is None
    assert results[1].evaluation_error == "evaluator returned an invalid result"
    assert results[2].evaluation is not None
    assert results[2].evaluation.passed is True
    assert evaluator.calls == 2


def test_case_run_result_invariants_and_json_round_trip() -> None:
    execution = ExecutionResult(
        case_id="case-1",
        status="success",
        output="sample-output",
        metrics=MetricResult(),
    )
    evaluation = EvaluationResult(
        case_id="case-1",
        passed=True,
        score=1.0,
        reason="output matches expected output",
    )
    result = CaseRunResult(execution=execution, evaluation=evaluation)
    restored = CaseRunResult.model_validate_json(result.model_dump_json())

    assert restored == result
    with pytest.raises(ValidationError):
        CaseRunResult(execution=execution)
    with pytest.raises(ValidationError):
        CaseRunResult(
            execution=execution,
            evaluation=evaluation,
            evaluation_error="also failed",
        )
    failed = ExecutionResult(
        case_id="case-1",
        status="error",
        metrics=MetricResult(),
        error_message="adapter execution failed",
    )
    with pytest.raises(ValidationError):
        CaseRunResult(execution=failed, evaluation=evaluation)
    with pytest.raises(ValidationError):
        CaseRunResult(execution=failed, evaluation_error="evaluator failed")
    with pytest.raises(ValidationError):
        CaseRunResult(
            execution=execution,
            evaluation=EvaluationResult(
                case_id="other-case",
                passed=False,
                score=0.0,
                reason="wrong case",
            ),
        )
    with pytest.raises(ValidationError):
        CaseRunResult(execution=execution, evaluation_error=" ")


def test_runner_and_case_run_result_are_exported() -> None:
    assert agent_optimizer_lab.BenchmarkRunner is BenchmarkRunner
    assert agent_optimizer_lab.BenchmarkRunner is RunnerType
    assert agent_optimizer_lab.CaseRunResult is CaseRunResult
    assert "BenchmarkRunner" in agent_optimizer_lab.__all__
    assert "CaseRunResult" in agent_optimizer_lab.__all__
