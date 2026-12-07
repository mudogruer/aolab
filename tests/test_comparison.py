"""Tests for baseline and candidate comparison.

Fixtures are synthetic. These tests do not call a network or an external service.
"""

from decimal import Context, Decimal, localcontext

import pytest
from pydantic import ValidationError

import agent_optimizer_lab
from agent_optimizer_lab import ComparisonReport, compare
from agent_optimizer_lab.contracts import (
    CaseRunResult,
    CostMetricDifference,
    EvaluationResult,
    ExecutionResult,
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
    cost: Decimal | None = None,
    tool_calls: int | None = None,
    output: JsonValue = "sample-output",
) -> CaseRunResult:
    execution = ExecutionResult(
        case_id=case_id,
        status=status,  # type: ignore[arg-type]
        output=None if status != "success" else output,
        metrics=MetricResult(
            latency_ms=latency,
            input_tokens=input_tokens,
            cost_usd=cost,
            tool_calls=tool_calls,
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


def test_compare_aligns_case_ids_and_reports_absolute_differences() -> None:
    baseline = (
        _result(
            "case-b",
            passed=False,
            input_tokens=2,
            cost=Decimal("0.20"),
            latency=20.0,
        ),
        _result(
            "case-a",
            passed=True,
            input_tokens=1,
            cost=Decimal("0.10"),
            latency=10.0,
        ),
    )
    candidate = (
        _result(
            "case-a",
            passed=True,
            input_tokens=3,
            cost=Decimal("0.40"),
            latency=40.0,
        ),
        _result(
            "case-b",
            passed=True,
            input_tokens=3,
            cost=Decimal("0.20"),
            latency=20.0,
        ),
    )

    report = compare(baseline, candidate)

    assert [item.case_id for item in report.verdict_transitions] == ["case-a", "case-b"]
    assert report.overall_pass_rate_difference == 0.5
    assert report.execution_error_difference == 0
    assert report.execution_timeout_difference == 0
    assert report.resources.latency_ms.absolute_difference == 30.0
    assert report.resources.latency_ms.relative_change == 1.0
    assert report.resources.input_tokens.absolute_difference == 3
    assert report.resources.input_tokens.relative_change == 1.0
    assert report.resources.cost_usd.absolute_difference == Decimal("0.30")
    assert report.resources.cost_usd.relative_change == Decimal(1)
    assert isinstance(report.resources.cost_usd.absolute_difference, Decimal)
    assert "winner" not in ComparisonReport.model_fields
    timeouts = compare(
        (_result("case-1", status="timeout", input_tokens=1),),
        (_result("case-1", input_tokens=1),),
    )
    assert timeouts.execution_timeout_difference == -1
    assert timeouts.execution_error_difference == 0


def test_verdict_transitions_keep_unavailable_distinct_from_fail() -> None:
    baseline = (
        _result("pass-pass", passed=True, input_tokens=1),
        _result("pass-fail", passed=True, input_tokens=1),
        _result("fail-pass", passed=False, input_tokens=1),
        _result("fail-fail", passed=False, input_tokens=1),
        _result("missing-pass", status="error", input_tokens=1),
        _result("pass-missing", passed=True, input_tokens=1),
    )
    candidate = (
        _result("pass-pass", passed=True, input_tokens=1),
        _result("pass-fail", passed=False, input_tokens=1),
        _result("fail-pass", passed=True, input_tokens=1),
        _result("fail-fail", passed=False, input_tokens=1),
        _result("missing-pass", passed=True, input_tokens=1),
        _result("pass-missing", evaluation_error="evaluator failed", input_tokens=1),
    )

    report = compare(baseline, candidate)
    states = {
        item.case_id: (item.baseline, item.candidate)
        for item in report.verdict_transitions
    }

    assert states == {
        "fail-fail": ("fail", "fail"),
        "fail-pass": ("fail", "pass"),
        "missing-pass": ("unavailable", "pass"),
        "pass-fail": ("pass", "fail"),
        "pass-missing": ("pass", "unavailable"),
        "pass-pass": ("pass", "pass"),
    }
    assert len(report.verdict_transitions) == 6
    assert report.baseline.failed_evaluations == 2
    assert report.candidate.evaluation_errors == 1
    assert report.execution_error_difference == -1


def test_zero_baseline_and_incomplete_coverage_omit_differences() -> None:
    baseline = (
        _result("case-1", tool_calls=0, latency=10.0, input_tokens=1),
        _result("case-2", tool_calls=0, latency=None, input_tokens=1),
    )
    candidate = (
        _result("case-1", tool_calls=4, latency=30.0, input_tokens=None),
        _result("case-2", tool_calls=0, latency=None, input_tokens=1),
    )

    report = compare(baseline, candidate)

    assert report.resources.tool_calls.absolute_difference == 4
    assert report.resources.tool_calls.relative_change is None
    assert report.resources.latency_ms.absolute_difference is None
    assert report.resources.latency_ms.relative_change is None
    assert report.resources.input_tokens.absolute_difference is None
    assert report.baseline.latency_ms.coverage == 0.5
    assert report.candidate.input_tokens.coverage == 0.5
    assert report.baseline.tool_calls.coverage == 1.0


def test_empty_comparison_has_undefined_pass_rate_difference() -> None:
    report = compare((), ())

    assert report.baseline.total_cases == 0
    assert report.candidate.total_cases == 0
    assert report.overall_pass_rate_difference is None
    assert report.execution_error_difference == 0
    assert report.execution_timeout_difference == 0
    assert report.verdict_transitions == ()
    assert report.resources.cost_usd.absolute_difference is None


def test_mismatched_and_duplicate_case_sets_are_rejected() -> None:
    baseline = (_result("case-1"), _result("case-2"))

    with pytest.raises(ValueError, match="case sets do not match"):
        compare(baseline, (_result("case-1"),))
    with pytest.raises(ValueError, match="case sets do not match"):
        compare(baseline, (_result("case-1"), _result("case-3")))
    with pytest.raises(ValueError, match="duplicate case_id"):
        compare((_result("case-1"), _result("case-1")), baseline)


def test_report_rejects_inconsistent_differences() -> None:
    report = compare(
        (_result("case-1", input_tokens=1),),
        (_result("case-1", input_tokens=2),),
    )

    with pytest.raises(ValidationError):
        ComparisonReport.model_validate(
            report.model_copy(update={"execution_error_difference": 4})
        )


def test_report_json_round_trip_preserves_decimal_differences() -> None:
    report = compare(
        (_result("case-1", cost=Decimal("0.10"), input_tokens=2),),
        (_result("case-1", cost=Decimal("0.40"), input_tokens=2),),
    )
    restored = ComparisonReport.model_validate_json(report.model_dump_json())

    assert restored == report
    assert restored.resources.cost_usd.absolute_difference == Decimal("0.30")
    assert restored.resources.cost_usd.relative_change == Decimal(3)
    assert isinstance(restored.resources.cost_usd.relative_change, Decimal)


def test_compare_does_not_mutate_inputs() -> None:
    output: dict[str, JsonValue] = {"label": "sample-output"}
    baseline = [_result("case-1", output=output, input_tokens=1)]
    candidate = [_result("case-1", input_tokens=2)]
    before = baseline[0].model_dump()

    report = compare(baseline, candidate)

    assert baseline[0].model_dump() == before
    output["label"] = "changed-after-compare"
    assert report.resources.input_tokens.absolute_difference == 1


def test_partial_cost_coverage_does_not_produce_a_cost_difference() -> None:
    report = compare(
        (
            _result("case-1", cost=Decimal("10")),
            _result("case-2", cost=Decimal("10")),
        ),
        (
            _result("case-1", cost=Decimal("0.01")),
            _result("case-2"),
        ),
    )

    assert report.candidate.cost_usd.observed_sum == Decimal("0.01")
    assert report.candidate.cost_usd.coverage == 0.5
    assert report.resources.cost_usd.absolute_difference is None
    assert report.resources.cost_usd.relative_change is None


def test_money_comparison_ignores_the_caller_decimal_context() -> None:
    expected_relative = (Decimal(2) - Decimal(3)) / Decimal(3)
    with localcontext(Context(prec=1)):
        report = compare(
            (
                _result("case-1", cost=Decimal(1)),
                _result("case-2", cost=Decimal(2)),
            ),
            (
                _result("case-1", cost=Decimal(1)),
                _result("case-2", cost=Decimal(1)),
            ),
        )
        restored = ComparisonReport.model_validate(report)

    assert report.resources.cost_usd.absolute_difference == Decimal(-1)
    assert report.resources.cost_usd.relative_change == expected_relative
    assert isinstance(report.resources.cost_usd.relative_change, Decimal)
    assert restored.resources.cost_usd.relative_change == expected_relative


def test_inconsistent_resource_difference_is_rejected() -> None:
    report = compare(
        (_result("case-1", cost=Decimal(1)),),
        (_result("case-1", cost=Decimal(2)),),
    )
    resources = report.resources.model_copy(
        update={
            "cost_usd": CostMetricDifference(absolute_difference=Decimal("999")),
        }
    )

    with pytest.raises(ValidationError):
        ComparisonReport.model_validate(
            report.model_copy(update={"resources": resources})
        )


def test_comparison_is_exported() -> None:
    assert agent_optimizer_lab.compare is compare
    assert agent_optimizer_lab.ComparisonReport is ComparisonReport
    assert "compare" in agent_optimizer_lab.__all__
    assert "ComparisonReport" in agent_optimizer_lab.__all__
