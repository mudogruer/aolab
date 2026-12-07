"""Compare a baseline benchmark with a candidate benchmark.

``compare`` aligns finished results by case id and reports differences. It
does not decide which candidate to promote, and it does not compute a
composite score.

Matching case ids do not prove that the inputs, expected outputs, evaluator
configuration, or execution conditions were the same. Supplying identical
benchmark definitions and evaluation conditions is the caller's
responsibility.

Resource differences are calculated only when both runs measured that metric
on every case. A partial observed sum is left in each summary and is not
treated as a complete total. Relative change is ``(candidate - baseline) /
baseline``. It is ``None`` when the baseline sum is zero or the difference
itself is unavailable.

Monetary differences use the same 28-significant-digit decimal context as
aggregation. Division can round. Results are not rounded for presentation,
are not converted to float, and do not follow the caller's decimal context.
"""

from collections.abc import Sequence
from decimal import Decimal

from agent_optimizer_lab.contracts import (
    CaseRunResult,
    CaseVerdictTransition,
    ComparisonReport,
    CostMetricAggregate,
    CostMetricDifference,
    CountMetricAggregate,
    CountMetricDifference,
    FloatMetricAggregate,
    FloatMetricDifference,
    ResourceComparison,
    VerdictLabel,
    _money_divide,
    _money_subtract,
)
from agent_optimizer_lab.metrics import _prepare_results, summarize


def compare(
    baseline: Sequence[CaseRunResult],
    candidate: Sequence[CaseRunResult],
) -> ComparisonReport:
    """Return candidate-minus-baseline differences for two aligned runs.

    Case order may differ. Duplicate ids, invalid results, and case sets that
    are not identical raise before a report is returned.
    """
    baseline_results = _prepare_results(baseline)
    candidate_results = _prepare_results(candidate)
    baseline_ids = {item.execution.case_id for item in baseline_results}
    candidate_ids = {item.execution.case_id for item in candidate_results}
    if baseline_ids != candidate_ids:
        raise ValueError("baseline and candidate case sets do not match")
    baseline_by_id = {item.execution.case_id: item for item in baseline_results}
    candidate_by_id = {item.execution.case_id: item for item in candidate_results}
    baseline_summary = summarize(baseline_results)
    candidate_summary = summarize(candidate_results)
    transitions = tuple(
        CaseVerdictTransition(
            case_id=case_id,
            baseline=_verdict(baseline_by_id[case_id]),
            candidate=_verdict(candidate_by_id[case_id]),
        )
        for case_id in sorted(baseline_ids)
    )
    base_rate = baseline_summary.overall_pass_rate
    candidate_rate = candidate_summary.overall_pass_rate
    rate_difference = (
        None
        if base_rate is None or candidate_rate is None
        else (candidate_rate - base_rate)
    )
    return ComparisonReport(
        baseline=baseline_summary,
        candidate=candidate_summary,
        overall_pass_rate_difference=rate_difference,
        execution_error_difference=(
            candidate_summary.execution_errors - baseline_summary.execution_errors
        ),
        execution_timeout_difference=(
            candidate_summary.execution_timeouts - baseline_summary.execution_timeouts
        ),
        verdict_transitions=transitions,
        resources=ResourceComparison(
            latency_ms=_float_difference(
                baseline_summary.latency_ms,
                candidate_summary.latency_ms,
                baseline_summary.total_cases,
            ),
            input_tokens=_count_difference(
                baseline_summary.input_tokens,
                candidate_summary.input_tokens,
                baseline_summary.total_cases,
            ),
            output_tokens=_count_difference(
                baseline_summary.output_tokens,
                candidate_summary.output_tokens,
                baseline_summary.total_cases,
            ),
            cost_usd=_cost_difference(
                baseline_summary.cost_usd,
                candidate_summary.cost_usd,
                baseline_summary.total_cases,
            ),
            tool_calls=_count_difference(
                baseline_summary.tool_calls,
                candidate_summary.tool_calls,
                baseline_summary.total_cases,
            ),
            model_calls=_count_difference(
                baseline_summary.model_calls,
                candidate_summary.model_calls,
                baseline_summary.total_cases,
            ),
        ),
    )


def _verdict(result: CaseRunResult) -> VerdictLabel:
    if result.evaluation is None:
        return "unavailable"
    if result.evaluation.passed:
        return "pass"
    return "fail"


def _covered(total: int, measured: int) -> bool:
    return total > 0 and measured == total


def _float_difference(
    baseline: FloatMetricAggregate,
    candidate: FloatMetricAggregate,
    total: int,
) -> FloatMetricDifference:
    if not (
        _covered(total, baseline.measured_cases)
        and _covered(total, candidate.measured_cases)
    ):
        return FloatMetricDifference()
    baseline_sum = baseline.observed_sum
    candidate_sum = candidate.observed_sum
    if baseline_sum is None or candidate_sum is None:
        return FloatMetricDifference()
    absolute = candidate_sum - baseline_sum
    relative = None if baseline_sum == 0 else absolute / baseline_sum
    return FloatMetricDifference(
        absolute_difference=absolute,
        relative_change=relative,
    )


def _count_difference(
    baseline: CountMetricAggregate,
    candidate: CountMetricAggregate,
    total: int,
) -> CountMetricDifference:
    if not (
        _covered(total, baseline.measured_cases)
        and _covered(total, candidate.measured_cases)
    ):
        return CountMetricDifference()
    baseline_sum = baseline.observed_sum
    candidate_sum = candidate.observed_sum
    if baseline_sum is None or candidate_sum is None:
        return CountMetricDifference()
    absolute = candidate_sum - baseline_sum
    relative = None if baseline_sum == 0 else absolute / baseline_sum
    return CountMetricDifference(
        absolute_difference=absolute,
        relative_change=relative,
    )


def _cost_difference(
    baseline: CostMetricAggregate,
    candidate: CostMetricAggregate,
    total: int,
) -> CostMetricDifference:
    if not (
        _covered(total, baseline.measured_cases)
        and _covered(total, candidate.measured_cases)
    ):
        return CostMetricDifference()
    baseline_sum = baseline.observed_sum
    candidate_sum = candidate.observed_sum
    if baseline_sum is None or candidate_sum is None:
        return CostMetricDifference()
    absolute = _money_subtract(candidate_sum, baseline_sum)
    relative: Decimal | None = (
        None if baseline_sum == 0 else _money_divide(absolute, baseline_sum)
    )
    return CostMetricDifference(
        absolute_difference=absolute,
        relative_change=relative,
    )
