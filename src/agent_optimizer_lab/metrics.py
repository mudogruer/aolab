"""Aggregate finished benchmark results.

``summarize`` reads ``CaseRunResult`` values. It does not call an agent, score
a case, or fill an unknown measurement with zero. An observed sum includes
only the cases that reported that measurement, including unsuccessful
executions. It is not a complete benchmark total when coverage is partial.

Monetary sums and means use a fixed 28-significant-digit decimal context
with half-even rounding. Division can round. The caller's decimal context is
not used, and monetary values are not converted to float. Overflow does not
become an infinite measurement.
"""

import copy
from collections.abc import Sequence
from decimal import Decimal

from agent_optimizer_lab.contracts import (
    BenchmarkSummary,
    CaseRunResult,
    CostMetricAggregate,
    CountMetricAggregate,
    FloatMetricAggregate,
    _money_divide,
    _money_sum,
)


def summarize(results: Sequence[CaseRunResult]) -> BenchmarkSummary:
    """Count outcomes and observed resource measurements.

    An empty sequence is a valid benchmark with undefined rates and coverage.
    Duplicate case ids and invalid results raise before a summary is returned.
    """
    prepared = _prepare_results(results)
    total = len(prepared)
    successful = sum(item.execution.status == "success" for item in prepared)
    errors = sum(item.execution.status == "error" for item in prepared)
    timeouts = sum(item.execution.status == "timeout" for item in prepared)
    evaluated = sum(item.evaluation is not None for item in prepared)
    evaluation_errors = sum(item.evaluation_error is not None for item in prepared)
    passed = sum(
        item.evaluation is not None and item.evaluation.passed for item in prepared
    )
    failed = sum(
        item.evaluation is not None and not item.evaluation.passed for item in prepared
    )
    return BenchmarkSummary(
        total_cases=total,
        successful_executions=successful,
        execution_errors=errors,
        execution_timeouts=timeouts,
        evaluated_cases=evaluated,
        evaluation_errors=evaluation_errors,
        passed_cases=passed,
        failed_evaluations=failed,
        overall_pass_rate=_rate(passed, total),
        evaluated_pass_rate=_rate(passed, evaluated),
        evaluation_coverage=_rate(evaluated, total),
        latency_ms=_float_aggregate(
            [item.execution.metrics.latency_ms for item in prepared],
            total,
        ),
        input_tokens=_count_aggregate(
            [item.execution.metrics.input_tokens for item in prepared],
            total,
        ),
        output_tokens=_count_aggregate(
            [item.execution.metrics.output_tokens for item in prepared],
            total,
        ),
        cost_usd=_cost_aggregate(
            [item.execution.metrics.cost_usd for item in prepared],
            total,
        ),
        tool_calls=_count_aggregate(
            [item.execution.metrics.tool_calls for item in prepared],
            total,
        ),
        model_calls=_count_aggregate(
            [item.execution.metrics.model_calls for item in prepared],
            total,
        ),
    )


def _prepare_results(results: Sequence[CaseRunResult]) -> tuple[CaseRunResult, ...]:
    prepared: list[CaseRunResult] = []
    seen: set[str] = set()
    for result in results:
        checked = CaseRunResult.model_validate(result)
        validated = CaseRunResult.model_validate(copy.deepcopy(checked.model_dump()))
        case_id = validated.execution.case_id
        if case_id in seen:
            raise ValueError("duplicate case_id in benchmark results")
        seen.add(case_id)
        prepared.append(validated)
    return tuple(prepared)


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _coverage(measured: int, total: int) -> float | None:
    if total == 0:
        return None
    return measured / total


def _float_aggregate(values: list[float | None], total: int) -> FloatMetricAggregate:
    measured = [value for value in values if value is not None]
    count = len(measured)
    observed_sum = None if count == 0 else sum(measured)
    observed_mean = None if observed_sum is None else observed_sum / count
    return FloatMetricAggregate(
        observed_sum=observed_sum,
        observed_mean=observed_mean,
        measured_cases=count,
        unknown_cases=total - count,
        coverage=_coverage(count, total),
    )


def _count_aggregate(values: list[int | None], total: int) -> CountMetricAggregate:
    measured = [value for value in values if value is not None]
    count = len(measured)
    observed_sum = None if count == 0 else sum(measured)
    observed_mean = None if observed_sum is None else observed_sum / count
    return CountMetricAggregate(
        observed_sum=observed_sum,
        observed_mean=observed_mean,
        measured_cases=count,
        unknown_cases=total - count,
        coverage=_coverage(count, total),
    )


def _cost_aggregate(values: list[Decimal | None], total: int) -> CostMetricAggregate:
    measured = [value for value in values if value is not None]
    count = len(measured)
    if count == 0:
        observed_sum = None
        observed_mean = None
    else:
        observed_sum = _money_sum(measured)
        observed_mean = _money_divide(observed_sum, Decimal(count))
    return CostMetricAggregate(
        observed_sum=observed_sum,
        observed_mean=observed_mean,
        measured_cases=count,
        unknown_cases=total - count,
        coverage=_coverage(count, total),
    )
