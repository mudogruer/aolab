"""Validated data contracts for the v0.1 evaluation core.

These models check and serialize data. They do not call agents, score work,
or store experiments. Summary and comparison models describe aggregated
measurements and differences. ``metrics.py`` and ``comparison.py`` compute them.

Responsibilities stay separate:

- ``BenchmarkCase`` is the task, including the evaluator-owned expected output.
- ``MetricResult`` is resource consumption.
- ``TraceEvent`` and ``ExecutionTrace`` are observable execution events.
- ``ExecutionResult`` is what the agent run did.
- ``EvaluationResult`` is an independent verdict. Execution success is not a pass.

Missing measurements are ``None``. A stored zero means the measurement was
taken and the value was zero.

The models reject unknown fields, are frozen, and revalidate nested model
instances. Freezing stops field reassignment. It does not deeply freeze nested
JSON dictionaries or lists. Mutating those objects in place is possible; a later
``model_validate`` call rejects the result when the mutated value is invalid.

``model_construct()`` and ``model_copy(update=...)`` skip validation. They are
not trusted construction paths at a future execution boundary.
"""

import math
from collections.abc import Iterable
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    model_validator,
)

type JsonValue = (
    None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]
)

ExecutionStatus = Literal["success", "error", "timeout"]
_CONTRACT_CONFIG = ConfigDict(
    extra="forbid",
    frozen=True,
    revalidate_instances="always",
)


def _required_text(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("must be a string")
    stripped = value.strip()
    if stripped == "":
        raise ValueError("must not be empty or whitespace")
    return stripped


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    return _required_text(value)


def _strict_count(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("must be an integer")
    if value < 0:
        raise ValueError("must be non-negative")
    return value


def _strict_bool(value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError("must be a boolean")
    return value


def _finite_number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError("numeric measurement is too large") from exc
    if not math.isfinite(number):
        raise ValueError("must be finite")
    return number


def _non_negative_cost(value: object) -> Decimal:
    if isinstance(value, bool | float):
        raise ValueError("cost_usd must be a Decimal, integer, or decimal string")
    if isinstance(value, Decimal):
        cost = value
    elif isinstance(value, int):
        cost = Decimal(value)
    elif isinstance(value, str):
        try:
            cost = Decimal(value.strip())
        except InvalidOperation as exc:
            raise ValueError("cost_usd must be a decimal string") from exc
    else:
        raise ValueError("cost_usd must be a Decimal, integer, or decimal string")
    if not cost.is_finite() or cost < 0:
        raise ValueError("cost_usd must be a non-negative finite decimal")
    return cost


def _json_cost(value: Decimal) -> str:
    return str(value)


def _signed_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("must be an integer")
    return value


def _signed_decimal(value: object) -> Decimal:
    if isinstance(value, bool | float):
        raise ValueError("must be a Decimal, integer, or decimal string")
    if isinstance(value, Decimal):
        amount = value
    elif isinstance(value, int):
        amount = Decimal(value)
    elif isinstance(value, str):
        try:
            amount = Decimal(value.strip())
        except InvalidOperation as exc:
            raise ValueError("must be a decimal string") from exc
    else:
        raise ValueError("must be a Decimal, integer, or decimal string")
    if not amount.is_finite():
        raise ValueError("must be a finite decimal")
    return amount


def _check_observation_pair(
    measured_cases: int,
    observed_sum: object,
    observed_mean: object,
) -> None:
    if measured_cases == 0:
        if observed_sum is not None or observed_mean is not None:
            raise ValueError("unmeasured metric cannot include an observed value")
        return
    if observed_sum is None or observed_mean is None:
        raise ValueError("measured metric requires an observed sum and mean")
    if isinstance(observed_sum, Decimal):
        expected: Decimal | float = _money_divide(observed_sum, Decimal(measured_cases))
    elif isinstance(observed_sum, int | float) and not isinstance(observed_sum, bool):
        expected = observed_sum / measured_cases
    else:
        raise ValueError("observed sum has an unsupported type")
    if observed_mean != expected:
        raise ValueError(
            "observed mean must equal the observed sum over measured cases"
        )


def _check_coverage(
    total_cases: int,
    measured_cases: int,
    unknown_cases: int,
    coverage: float | None,
) -> None:
    if measured_cases + unknown_cases != total_cases:
        raise ValueError("measured and unknown cases must add up to total cases")
    if total_cases == 0:
        if coverage is not None:
            raise ValueError("coverage is undefined for an empty benchmark")
        return
    if coverage != measured_cases / total_cases:
        raise ValueError("coverage must equal measured cases divided by total cases")


def _check_aggregate(
    measured_cases: int,
    unknown_cases: int,
    coverage: float | None,
    observed_sum: object,
    observed_mean: object,
) -> None:
    _check_observation_pair(measured_cases, observed_sum, observed_mean)
    _check_coverage(
        measured_cases + unknown_cases,
        measured_cases,
        unknown_cases,
        coverage,
    )


def _check_rate(
    actual: float | None,
    numerator: int,
    denominator: int,
    message: str,
) -> None:
    expected = None if denominator == 0 else numerator / denominator
    if actual != expected:
        raise ValueError(message)


def _money_context() -> Context:
    """Return a fixed context for monetary arithmetic.

    Precision is 28 significant digits with half-even rounding. Division can
    round. This is not arbitrary precision, and it does not follow the
    caller's active decimal context. Overflow and invalid operations raise.
    """
    return Context(
        prec=28,
        rounding=ROUND_HALF_EVEN,
        Emin=-999999,
        Emax=999999,
        traps=[InvalidOperation, DivisionByZero, Overflow],
    )


def _finite_money(value: Decimal) -> Decimal:
    if not value.is_finite():
        raise ValueError("monetary result is not finite")
    return value


def _money_sum(values: Iterable[Decimal]) -> Decimal:
    try:
        with localcontext(_money_context()):
            total = Decimal(0)
            for value in values:
                total += value
    except (InvalidOperation, DivisionByZero, Overflow) as exc:
        raise ValueError("monetary result is not finite") from exc
    return _finite_money(total)


def _money_subtract(left: Decimal, right: Decimal) -> Decimal:
    try:
        with localcontext(_money_context()):
            result = left - right
    except (InvalidOperation, DivisionByZero, Overflow) as exc:
        raise ValueError("monetary result is not finite") from exc
    return _finite_money(result)


def _money_divide(numerator: Decimal, denominator: Decimal) -> Decimal:
    try:
        with localcontext(_money_context()):
            result = numerator / denominator
    except (InvalidOperation, DivisionByZero, Overflow) as exc:
        raise ValueError("monetary result is not finite") from exc
    return _finite_money(result)


def _json_value(value: object) -> JsonValue:
    return _json_node(value, set())


def _json_node(value: object, seen: set[int]) -> JsonValue:
    if value is None or isinstance(value, str | bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("JSON numbers must be finite")
        return value
    if isinstance(value, list | dict):
        marker = id(value)
        if marker in seen:
            raise ValueError("JSON value contains a cycle")
        seen.add(marker)
        try:
            if isinstance(value, list):
                return [_json_node(item, seen) for item in value]
            parsed: dict[str, JsonValue] = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise ValueError("JSON object keys must be strings")
                parsed[key] = _json_node(item, seen)
            return parsed
        finally:
            seen.remove(marker)
    raise ValueError("value is not JSON-compatible")


RequiredText = Annotated[str, BeforeValidator(_required_text)]
OptionalText = Annotated[str | None, BeforeValidator(_optional_text)]
Count = Annotated[int, BeforeValidator(_strict_count)]
StrictBool = Annotated[bool, BeforeValidator(_strict_bool)]
FiniteFloat = Annotated[float, BeforeValidator(_finite_number)]
NonNegativeFloat = Annotated[FiniteFloat, Field(ge=0)]
UnitScore = Annotated[FiniteFloat, Field(ge=0, le=1)]
CostUsd = Annotated[
    Decimal,
    BeforeValidator(_non_negative_cost),
    PlainSerializer(_json_cost, return_type=str, when_used="json"),
]
JsonData = Annotated[JsonValue, BeforeValidator(_json_value)]
SignedInt = Annotated[int, BeforeValidator(_signed_int)]
SignedDecimal = Annotated[
    Decimal,
    BeforeValidator(_signed_decimal),
    PlainSerializer(_json_cost, return_type=str, when_used="json"),
]
VerdictLabel = Literal["pass", "fail", "unavailable"]


class BenchmarkCase(BaseModel):
    """One benchmark task.

    ``expected_output`` belongs to the evaluator. A future agent invocation
    may receive ``input`` and must not receive ``expected_output``.
    """

    model_config = _CONTRACT_CONFIG

    case_id: RequiredText
    input: JsonData
    expected_output: JsonData


class MetricResult(BaseModel):
    """Resource consumption for one execution.

    Leave unknown measurements as ``None``. Do not substitute zero.
    """

    model_config = _CONTRACT_CONFIG

    latency_ms: NonNegativeFloat | None = None
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    cost_usd: CostUsd | None = None
    tool_calls: Count | None = None
    model_calls: Count | None = None


class TraceEvent(BaseModel):
    """One observable execution event.

    ``event_type`` is an open string so new observations can be recorded
    without a package change. Events do not carry hidden reasoning, raw
    credentials, or sensitive payloads; this model has no fields for them.
    """

    model_config = _CONTRACT_CONFIG

    sequence: Count
    event_type: RequiredText
    name: RequiredText
    duration_ms: NonNegativeFloat | None = None
    status: OptionalText = None


class ExecutionTrace(BaseModel):
    """Ordered observable events for one execution.

    ``events`` is a tuple. JSON arrays are accepted and serialized back as
    arrays. Sequence numbers are unique and strictly increasing in that order.
    An empty event collection is a valid trace.
    """

    model_config = _CONTRACT_CONFIG

    events: tuple[TraceEvent, ...] = ()

    @model_validator(mode="after")
    def _sequence_is_strictly_increasing(self) -> Self:
        sequences = [event.sequence for event in self.events]
        for previous, current in zip(sequences, sequences[1:], strict=False):
            if current <= previous:
                raise ValueError(
                    "event sequence numbers must be unique and strictly increasing"
                )
        return self


class ExecutionResult(BaseModel):
    """Outcome of an agent execution.

    ``status="success"`` means the run finished. It does not mean the
    evaluator accepted the output.
    """

    model_config = _CONTRACT_CONFIG

    case_id: RequiredText
    status: ExecutionStatus
    output: JsonData | None = None
    metrics: MetricResult
    trace: ExecutionTrace | None = None
    error_message: OptionalText = None

    @model_validator(mode="after")
    def _error_message_matches_status(self) -> Self:
        if self.status == "success" and self.error_message is not None:
            raise ValueError("successful executions must not contain an error message")
        if self.status != "success" and self.error_message is None:
            raise ValueError("failed or timed-out executions require an error message")
        return self


class EvaluationResult(BaseModel):
    """Independent evaluation of one case.

    ``passed`` and ``score`` are separate. This package does not define a
    score that means pass. Evaluators supply their own acceptance criteria.
    """

    model_config = _CONTRACT_CONFIG

    case_id: RequiredText
    passed: StrictBool
    score: UnitScore | None = None
    reason: OptionalText = None


class CaseRunResult(BaseModel):
    """One benchmark case after execution and, when required, evaluation.

    Metrics stay on ``execution.metrics``. A successful execution has either
    an evaluation or an evaluation error. An unsuccessful execution has
    neither, because the evaluator is not called.
    """

    model_config = _CONTRACT_CONFIG

    execution: ExecutionResult
    evaluation: EvaluationResult | None = None
    evaluation_error: OptionalText = None

    @model_validator(mode="after")
    def _check_evaluation_invariants(self) -> Self:
        if (
            self.evaluation is not None
            and self.evaluation.case_id != self.execution.case_id
        ):
            raise ValueError("evaluation case_id must match execution case_id")
        has_evaluation = self.evaluation is not None
        has_error = self.evaluation_error is not None
        if self.execution.status == "success":
            if has_evaluation == has_error:
                raise ValueError(
                    "successful execution requires an evaluation or an evaluation error"
                )
        elif has_evaluation or has_error:
            raise ValueError("unsuccessful execution cannot include evaluation data")
        return self


class FloatMetricAggregate(BaseModel):
    """Observed sum and mean for one finite measurement.

    ``observed_sum`` includes only measured cases. It is not a complete
    benchmark total when ``unknown_cases`` is greater than zero. Coverage is
    measured cases divided by measured plus unknown cases, and it is ``None``
    when both counts are zero.
    """

    model_config = _CONTRACT_CONFIG

    observed_sum: NonNegativeFloat | None = None
    observed_mean: NonNegativeFloat | None = None
    measured_cases: Count
    unknown_cases: Count
    coverage: UnitScore | None = None

    @model_validator(mode="after")
    def _observations_match(self) -> Self:
        _check_aggregate(
            self.measured_cases,
            self.unknown_cases,
            self.coverage,
            self.observed_sum,
            self.observed_mean,
        )
        return self


class CountMetricAggregate(BaseModel):
    """Observed sum and mean for one integer count measurement.

    The sum stays an integer. The mean is the sum divided by the measured
    case count. Unknown measurements are omitted, not replaced with zero.
    Coverage is measured cases divided by measured plus unknown cases, and it
    is ``None`` when both counts are zero.
    """

    model_config = _CONTRACT_CONFIG

    observed_sum: Count | None = None
    observed_mean: NonNegativeFloat | None = None
    measured_cases: Count
    unknown_cases: Count
    coverage: UnitScore | None = None

    @model_validator(mode="after")
    def _observations_match(self) -> Self:
        _check_aggregate(
            self.measured_cases,
            self.unknown_cases,
            self.coverage,
            self.observed_sum,
            self.observed_mean,
        )
        return self


class CostMetricAggregate(BaseModel):
    """Observed sum and mean for ``cost_usd``.

    Both values stay ``Decimal``. A missing cost is omitted. A measured zero
    is a real observation. Means use a fixed 28-digit decimal context, so a
    caller's decimal precision does not change them. Division can round.
    """

    model_config = _CONTRACT_CONFIG

    observed_sum: CostUsd | None = None
    observed_mean: CostUsd | None = None
    measured_cases: Count
    unknown_cases: Count
    coverage: UnitScore | None = None

    @model_validator(mode="after")
    def _observations_match(self) -> Self:
        _check_aggregate(
            self.measured_cases,
            self.unknown_cases,
            self.coverage,
            self.observed_sum,
            self.observed_mean,
        )
        return self


class BenchmarkSummary(BaseModel):
    """Counts, rates, and observed resource measurements for one benchmark.

    Overall pass rate uses every case as the denominator, including execution
    errors and timeouts. Evaluated-only pass rate uses cases that produced a
    verdict. A failed verdict is not an evaluator execution error. Undefined
    rates and coverage are ``None``.
    """

    model_config = _CONTRACT_CONFIG

    total_cases: Count
    successful_executions: Count
    execution_errors: Count
    execution_timeouts: Count
    evaluated_cases: Count
    evaluation_errors: Count
    passed_cases: Count
    failed_evaluations: Count
    overall_pass_rate: UnitScore | None = None
    evaluated_pass_rate: UnitScore | None = None
    evaluation_coverage: UnitScore | None = None
    latency_ms: FloatMetricAggregate
    input_tokens: CountMetricAggregate
    output_tokens: CountMetricAggregate
    cost_usd: CostMetricAggregate
    tool_calls: CountMetricAggregate
    model_calls: CountMetricAggregate

    @model_validator(mode="after")
    def _counts_and_rates_match(self) -> Self:
        if (
            self.successful_executions + self.execution_errors + self.execution_timeouts
            != self.total_cases
        ):
            raise ValueError("execution counts must add up to total cases")
        if self.evaluated_cases + self.evaluation_errors != self.successful_executions:
            raise ValueError(
                "successful executions must be evaluated or record an error"
            )
        if self.passed_cases + self.failed_evaluations != self.evaluated_cases:
            raise ValueError("evaluated cases must pass or fail")
        _check_rate(
            self.overall_pass_rate,
            self.passed_cases,
            self.total_cases,
            "overall pass rate must equal passed cases divided by total cases",
        )
        _check_rate(
            self.evaluated_pass_rate,
            self.passed_cases,
            self.evaluated_cases,
            "evaluated pass rate must equal passed cases divided by evaluated cases",
        )
        _check_rate(
            self.evaluation_coverage,
            self.evaluated_cases,
            self.total_cases,
            "evaluation coverage must equal evaluated cases divided by total cases",
        )
        for aggregate in (
            self.latency_ms,
            self.input_tokens,
            self.output_tokens,
            self.cost_usd,
            self.tool_calls,
            self.model_calls,
        ):
            _check_coverage(
                self.total_cases,
                aggregate.measured_cases,
                aggregate.unknown_cases,
                aggregate.coverage,
            )
        return self


class CaseVerdictTransition(BaseModel):
    """One case's verdicts in the baseline and candidate runs.

    ``unavailable`` means no verdict was produced. It is not a failed verdict.
    """

    model_config = _CONTRACT_CONFIG

    case_id: RequiredText
    baseline: VerdictLabel
    candidate: VerdictLabel


class FloatMetricDifference(BaseModel):
    """Candidate-minus-baseline difference for a finite measurement."""

    model_config = _CONTRACT_CONFIG

    absolute_difference: FiniteFloat | None = None
    relative_change: FiniteFloat | None = None

    @model_validator(mode="after")
    def _relative_requires_absolute(self) -> Self:
        if self.absolute_difference is None and self.relative_change is not None:
            raise ValueError("relative change requires an absolute difference")
        return self


class CountMetricDifference(BaseModel):
    """Candidate-minus-baseline difference for an integer measurement."""

    model_config = _CONTRACT_CONFIG

    absolute_difference: SignedInt | None = None
    relative_change: FiniteFloat | None = None

    @model_validator(mode="after")
    def _relative_requires_absolute(self) -> Self:
        if self.absolute_difference is None and self.relative_change is not None:
            raise ValueError("relative change requires an absolute difference")
        return self


class CostMetricDifference(BaseModel):
    """Candidate-minus-baseline difference for ``cost_usd``.

    Absolute and relative values stay ``Decimal``.
    """

    model_config = _CONTRACT_CONFIG

    absolute_difference: SignedDecimal | None = None
    relative_change: SignedDecimal | None = None

    @model_validator(mode="after")
    def _relative_requires_absolute(self) -> Self:
        if self.absolute_difference is None and self.relative_change is not None:
            raise ValueError("relative change requires an absolute difference")
        return self


class ResourceComparison(BaseModel):
    """Resource differences that are defined only for complete coverage."""

    model_config = _CONTRACT_CONFIG

    latency_ms: FloatMetricDifference
    input_tokens: CountMetricDifference
    output_tokens: CountMetricDifference
    cost_usd: CostMetricDifference
    tool_calls: CountMetricDifference
    model_calls: CountMetricDifference


def _complete(total_cases: int, measured_cases: int) -> bool:
    return total_cases > 0 and measured_cases == total_cases


def _check_numeric_difference(
    *,
    total_cases: int,
    baseline_measured: int,
    candidate_measured: int,
    baseline_sum: int | float | Decimal | None,
    candidate_sum: int | float | Decimal | None,
    absolute: int | float | Decimal | None,
    relative: int | float | Decimal | None,
) -> None:
    complete = _complete(total_cases, baseline_measured) and _complete(
        total_cases,
        candidate_measured,
    )
    if not complete:
        if absolute is not None or relative is not None:
            raise ValueError("incomplete measurements cannot be differenced")
        return
    if baseline_sum is None or candidate_sum is None:
        raise ValueError("complete measurements require observed sums")
    if isinstance(baseline_sum, Decimal) and isinstance(candidate_sum, Decimal):
        decimal_absolute = _money_subtract(candidate_sum, baseline_sum)
        decimal_relative = (
            None if baseline_sum == 0 else _money_divide(decimal_absolute, baseline_sum)
        )
        if absolute != decimal_absolute or relative != decimal_relative:
            raise ValueError("resource difference does not match the observed sums")
        return
    if (
        isinstance(baseline_sum, bool)
        or isinstance(candidate_sum, bool)
        or not isinstance(baseline_sum, int | float)
        or not isinstance(candidate_sum, int | float)
    ):
        raise ValueError("resource sums have unsupported types")
    number_absolute = candidate_sum - baseline_sum
    number_relative = None if baseline_sum == 0 else number_absolute / baseline_sum
    if absolute != number_absolute or relative != number_relative:
        raise ValueError("resource difference does not match the observed sums")


def _verdict_counts(
    transitions: tuple[CaseVerdictTransition, ...],
    side: str,
) -> tuple[int, int, int]:
    passed = failed = unavailable = 0
    for item in transitions:
        state = item.baseline if side == "baseline" else item.candidate
        if state == "pass":
            passed += 1
        elif state == "fail":
            failed += 1
        else:
            unavailable += 1
    return passed, failed, unavailable


class ComparisonReport(BaseModel):
    """Differences between a baseline run and a candidate run.

    Differences use candidate minus baseline. The report does not name a
    winner or compute a composite score. Matching case ids do not prove that
    the benchmark inputs, expected outputs, evaluator, or execution conditions
    were the same.
    """

    model_config = _CONTRACT_CONFIG

    baseline: BenchmarkSummary
    candidate: BenchmarkSummary
    overall_pass_rate_difference: FiniteFloat | None = None
    execution_error_difference: SignedInt
    execution_timeout_difference: SignedInt
    verdict_transitions: tuple[CaseVerdictTransition, ...]
    resources: ResourceComparison

    @model_validator(mode="after")
    def _differences_match_summaries(self) -> Self:
        if self.baseline.total_cases != self.candidate.total_cases:
            raise ValueError("summaries must contain the same number of cases")
        if len(self.verdict_transitions) != self.baseline.total_cases:
            raise ValueError("verdict transitions must include every case")
        identifiers = [item.case_id for item in self.verdict_transitions]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("verdict transitions must use unique case ids")
        base_rate = self.baseline.overall_pass_rate
        candidate_rate = self.candidate.overall_pass_rate
        if base_rate is None or candidate_rate is None:
            expected_rate = None
        else:
            expected_rate = candidate_rate - base_rate
        if self.overall_pass_rate_difference != expected_rate:
            raise ValueError(
                "overall pass-rate difference must be candidate minus baseline"
            )
        if self.execution_error_difference != (
            self.candidate.execution_errors - self.baseline.execution_errors
        ):
            raise ValueError(
                "execution-error difference must be candidate minus baseline"
            )
        if self.execution_timeout_difference != (
            self.candidate.execution_timeouts - self.baseline.execution_timeouts
        ):
            raise ValueError("timeout difference must be candidate minus baseline")
        for side, summary in (
            ("baseline", self.baseline),
            ("candidate", self.candidate),
        ):
            passed, failed, unavailable = _verdict_counts(
                self.verdict_transitions,
                side,
            )
            if passed != summary.passed_cases or failed != summary.failed_evaluations:
                raise ValueError(
                    "verdict transitions must match summary verdict counts"
                )
            if unavailable != summary.total_cases - summary.evaluated_cases:
                raise ValueError(
                    "unavailable verdicts must match cases without a verdict"
                )
        pairs = (
            (
                self.baseline.latency_ms,
                self.candidate.latency_ms,
                self.resources.latency_ms,
            ),
            (
                self.baseline.input_tokens,
                self.candidate.input_tokens,
                self.resources.input_tokens,
            ),
            (
                self.baseline.output_tokens,
                self.candidate.output_tokens,
                self.resources.output_tokens,
            ),
            (
                self.baseline.cost_usd,
                self.candidate.cost_usd,
                self.resources.cost_usd,
            ),
            (
                self.baseline.tool_calls,
                self.candidate.tool_calls,
                self.resources.tool_calls,
            ),
            (
                self.baseline.model_calls,
                self.candidate.model_calls,
                self.resources.model_calls,
            ),
        )
        for baseline_metric, candidate_metric, difference in pairs:
            _check_numeric_difference(
                total_cases=self.baseline.total_cases,
                baseline_measured=baseline_metric.measured_cases,
                candidate_measured=candidate_metric.measured_cases,
                baseline_sum=baseline_metric.observed_sum,
                candidate_sum=candidate_metric.observed_sum,
                absolute=difference.absolute_difference,
                relative=difference.relative_change,
            )
        return self
