"""Tests for deterministic benchmark aggregation.

Fixtures are synthetic. These tests do not call a network or an external service.
"""

from decimal import Context, Decimal, localcontext

import pytest
from pydantic import ValidationError

import agent_optimizer_lab
from agent_optimizer_lab import BenchmarkSummary, summarize
from agent_optimizer_lab.contracts import (
    CaseRunResult,
    CostMetricAggregate,
    CountMetricAggregate,
    EvaluationResult,
    ExecutionResult,
    FloatMetricAggregate,
    JsonValue,
    MetricResult,
)


def _result(
    case_id: str,
    *,
    status: str = "success",
    passed: bool | None = True,
    evaluation_error: str | None = None,
    latency: float | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cost: Decimal | None = None,
    tool_calls: int | None = None,
    model_calls: int | None = None,
    output: JsonValue = "sample-output",
) -> CaseRunResult:
    execution = ExecutionResult(
        case_id=case_id,
        status=status,  # type: ignore[arg-type]
        output=None if status != "success" else output,
        metrics=MetricResult(
            latency_ms=latency,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            tool_calls=tool_calls,
            model_calls=model_calls,
        ),
        error_message=None if status == "success" else "synthetic failure",
    )
    if status != "success":
        return CaseRunResult(execution=execution)
    if evaluation_error is not None:
        return CaseRunResult(execution=execution, evaluation_error=evaluation_error)
    return CaseRunResult(
        execution=execution,
        evaluation=EvaluationResult(
            case_id=case_id,
            passed=bool(passed),
            score=1.0 if passed else 0.0,
            reason="synthetic verdict",
        ),
    )


def test_all_pass_and_all_fail_benchmarks() -> None:
    passed = summarize(
        (
            _result("case-1", input_tokens=1, cost=Decimal("0.10")),
            _result("case-2", input_tokens=3, cost=Decimal("0.20")),
        )
    )
    failed = summarize(
        (
            _result("case-1", passed=False),
            _result("case-2", passed=False),
        )
    )

    assert passed.total_cases == 2
    assert passed.passed_cases == 2
    assert passed.failed_evaluations == 0
    assert passed.overall_pass_rate == 1.0
    assert passed.evaluated_pass_rate == 1.0
    assert passed.evaluation_coverage == 1.0
    assert passed.input_tokens.observed_sum == 4
    assert isinstance(passed.input_tokens.observed_sum, int)
    assert passed.cost_usd.observed_sum == Decimal("0.30")
    assert passed.cost_usd.observed_mean == Decimal("0.15")
    assert isinstance(passed.cost_usd.observed_sum, Decimal)
    assert failed.overall_pass_rate == 0.0
    assert failed.evaluated_pass_rate == 0.0
    assert failed.failed_evaluations == 2


def test_mixed_outcomes_keep_failed_verdicts_distinct_from_evaluator_errors() -> None:
    summary = summarize(
        (
            _result("pass", passed=True, input_tokens=1),
            _result("fail", passed=False, input_tokens=2),
            _result("eval-error", evaluation_error="evaluator failed", input_tokens=4),
            _result("exec-error", status="error", input_tokens=8),
            _result("timeout", status="timeout", latency=5.0),
        )
    )

    assert summary.total_cases == 5
    assert summary.successful_executions == 3
    assert summary.execution_errors == 1
    assert summary.execution_timeouts == 1
    assert summary.evaluated_cases == 2
    assert summary.evaluation_errors == 1
    assert summary.passed_cases == 1
    assert summary.failed_evaluations == 1
    assert summary.overall_pass_rate == 1 / 5
    assert summary.evaluated_pass_rate == 1 / 2
    assert summary.evaluation_coverage == 2 / 5
    assert summary.input_tokens.observed_sum == 15
    assert summary.input_tokens.measured_cases == 4
    assert summary.input_tokens.unknown_cases == 1
    assert summary.latency_ms.observed_sum == 5.0
    assert summary.latency_ms.measured_cases == 1


def test_empty_benchmark_has_undefined_rates_and_coverage() -> None:
    summary = summarize(())

    assert summary.total_cases == 0
    assert summary.overall_pass_rate is None
    assert summary.evaluated_pass_rate is None
    assert summary.evaluation_coverage is None
    assert summary.latency_ms.observed_sum is None
    assert summary.latency_ms.observed_mean is None
    assert summary.latency_ms.coverage is None
    assert summary.cost_usd.coverage is None
    assert summary.input_tokens.measured_cases == 0
    assert summary.input_tokens.unknown_cases == 0


def test_measured_zero_is_distinct_from_unknown() -> None:
    summary = summarize(
        (
            _result("measured-zero", latency=0.0, input_tokens=0, cost=Decimal(0)),
            _result("unknown"),
        )
    )

    assert summary.latency_ms.observed_sum == 0.0
    assert summary.latency_ms.observed_mean == 0.0
    assert summary.latency_ms.measured_cases == 1
    assert summary.latency_ms.unknown_cases == 1
    assert summary.latency_ms.coverage == 0.5
    assert summary.input_tokens.observed_sum == 0
    assert summary.cost_usd.observed_sum == Decimal(0)
    assert summary.output_tokens.observed_sum is None
    assert summary.output_tokens.coverage == 0.0


def test_complete_coverage_uses_every_case() -> None:
    summary = summarize(
        (
            _result("case-1", model_calls=2),
            _result("case-2", model_calls=4),
        )
    )

    assert summary.model_calls.coverage == 1.0
    assert summary.model_calls.unknown_cases == 0
    assert summary.model_calls.observed_sum == 6
    assert summary.model_calls.observed_mean == 3.0


def test_duplicate_and_invalid_results_are_rejected() -> None:
    invalid = CaseRunResult.model_construct(
        execution=ExecutionResult(
            case_id="case-1",
            status="success",
            metrics=MetricResult(),
        )
    )

    with pytest.raises(ValueError, match="duplicate case_id"):
        summarize((_result("case-1"), _result("case-1")))
    with pytest.raises(ValidationError):
        summarize((invalid,))


def test_summary_rejects_inconsistent_counts_and_non_finite_values() -> None:
    summary = summarize(())
    with pytest.raises(ValidationError):
        BenchmarkSummary.model_validate(summary.model_copy(update={"passed_cases": 1}))
    with pytest.raises(ValidationError):
        FloatMetricAggregate(
            observed_sum=float("nan"),
            observed_mean=None,
            measured_cases=0,
            unknown_cases=0,
        )


def test_summary_json_round_trip_preserves_decimal_cost() -> None:
    summary = summarize(
        (_result("case-1", cost=Decimal("0.10"), input_tokens=2, latency=4.0),)
    )
    restored = BenchmarkSummary.model_validate_json(summary.model_dump_json())

    assert restored == summary
    assert restored.cost_usd.observed_sum == Decimal("0.10")
    assert isinstance(restored.cost_usd.observed_mean, Decimal)
    payload = summary.model_dump_json()
    assert '"0.10"' in payload


def test_summarize_does_not_mutate_inputs() -> None:
    output: dict[str, JsonValue] = {"label": "sample-output"}
    results = [_result("case-1", output=output, input_tokens=2)]
    before = results[0].model_dump()

    summary = summarize(results)

    assert results[0].model_dump() == before
    output["label"] = "changed-after-summary"
    assert summary.passed_cases == 1
    assert summary.input_tokens.observed_sum == 2


def test_standalone_aggregate_checks_its_own_coverage() -> None:
    FloatMetricAggregate(
        observed_sum=0.0,
        observed_mean=0.0,
        measured_cases=1,
        unknown_cases=1,
        coverage=0.5,
    )
    CountMetricAggregate(
        observed_sum=0,
        observed_mean=0.0,
        measured_cases=1,
        unknown_cases=1,
        coverage=0.5,
    )
    CostMetricAggregate(
        observed_sum=Decimal(0),
        observed_mean=Decimal(0),
        measured_cases=1,
        unknown_cases=1,
        coverage=0.5,
    )
    for model in (FloatMetricAggregate, CountMetricAggregate, CostMetricAggregate):
        model(measured_cases=0, unknown_cases=0, coverage=None)
        model(measured_cases=0, unknown_cases=2, coverage=0.0)
        with pytest.raises(ValidationError):
            model(measured_cases=0, unknown_cases=0, coverage=0.0)
    with pytest.raises(ValidationError):
        FloatMetricAggregate(
            observed_sum=0.0,
            observed_mean=0.0,
            measured_cases=1,
            unknown_cases=1,
            coverage=1.0,
        )
    with pytest.raises(ValidationError):
        CountMetricAggregate(
            observed_sum=0,
            observed_mean=0.0,
            measured_cases=1,
            unknown_cases=1,
            coverage=1.0,
        )
    with pytest.raises(ValidationError):
        CostMetricAggregate(
            observed_sum=Decimal(0),
            observed_mean=Decimal(0),
            measured_cases=1,
            unknown_cases=1,
            coverage=1.0,
        )


def test_invalid_and_cyclic_results_are_rejected() -> None:
    invalid = CaseRunResult.model_construct(
        execution=ExecutionResult(
            case_id="case-1",
            status="success",
            metrics=MetricResult(),
        )
    )
    cyclic = _result("case-2", output={"label": "sample-output"})
    assert isinstance(cyclic.execution.output, dict)
    cyclic.execution.output["self"] = cyclic.execution.output

    with pytest.raises(ValidationError):
        summarize((invalid, _result("case-2")))
    with pytest.raises(ValidationError):
        summarize((_result("case-1"), cyclic))


def test_money_ignores_the_caller_decimal_context() -> None:
    expected_mean = Decimal(3) / Decimal(2)
    with localcontext(Context(prec=1)):
        summary = summarize(
            (
                _result("case-1", cost=Decimal(1)),
                _result("case-2", cost=Decimal(2)),
            )
        )
        restored = BenchmarkSummary.model_validate(summary)

    assert summary.cost_usd.observed_sum == Decimal(3)
    assert summary.cost_usd.observed_mean == expected_mean
    assert isinstance(summary.cost_usd.observed_mean, Decimal)
    assert restored.cost_usd.observed_mean == expected_mean


def test_non_finite_latency_sum_is_rejected() -> None:
    with pytest.raises(ValidationError):
        summarize(
            (
                _result("case-1", latency=1e308),
                _result("case-2", latency=1e308),
            )
        )


def test_summary_is_exported() -> None:
    assert agent_optimizer_lab.summarize is summarize
    assert agent_optimizer_lab.BenchmarkSummary is BenchmarkSummary
    assert "summarize" in agent_optimizer_lab.__all__
    assert "BenchmarkSummary" in agent_optimizer_lab.__all__
