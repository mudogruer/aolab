"""Versioned aggregate and paired evidence for classification comparisons."""

import math
from collections import Counter
from decimal import ROUND_CEILING
from typing import TYPE_CHECKING, Literal

from agent_optimizer_lab.contracts import CostUsd, Count, _money_sum
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel
from agent_optimizer_lab.runtime.ledger import RuntimeUsage
from agent_optimizer_lab.service.comparative import (
    ComparisonObservation,
    ComparisonPlan,
    Method,
    SearchResources,
    fingerprint,
)
from agent_optimizer_lab.service.provider_optimization import EvidenceKind

if TYPE_CHECKING:
    from agent_optimizer_lab.service.provider_studies import DevelopmentCase


class ClassMetrics(ResearchModel):
    label: PublicId
    precision: float
    recall: float
    f1: float


class ArmMetrics(ResearchModel):
    arm_id: PublicId
    method: Method
    origin: Literal["registered-baseline", "managed-optimizer", "owner-attested"]
    planned: Count
    settled: Count
    coverage: float
    accuracy: float | None
    macro_precision: float | None
    macro_recall: float | None
    macro_f1: float | None
    per_class: tuple[ClassMetrics, ...]
    # Rows follow the frozen taxonomy. Final column is invalid/missing output.
    confusion: tuple[tuple[Count, ...], ...]
    invalid_label_rate: float | None
    reliability: float | None
    execution_failure_rate: float | None
    input_tokens: Count | None
    output_tokens: Count | None
    total_tokens: Count | None
    cached_input_tokens: Count | None
    cache_write_tokens: Count | None
    reasoning_tokens: Count | None
    cost_usd: CostUsd | None
    cost_per_request_usd: CostUsd | None
    optimization_overhead_usd: CostUsd | None
    median_ms: float | None
    p95_ms: float | None


class PairedAccuracy(ResearchModel):
    arm_id: PublicId
    pairs: Count
    baseline_only: Count
    finalist_only: Count
    both_correct: Count
    both_wrong: Count
    difference: float | None
    interval_95: tuple[float, float] | None
    mcnemar_exact_p: float | None
    mcnemar_holm_p: float | None = None
    break_even_requests: Count | None


class PairedObservation(ResearchModel):
    case_id: PublicId
    arm_id: PublicId
    repetition: Count
    observation: ComparisonObservation


class ComparisonReport(ResearchModel):
    format_version: Literal[1, 2] = 1
    plan_sha256: Digest
    evidence: EvidenceKind
    labels: tuple[PublicId, ...]
    non_inferiority_margin: float
    complete: bool
    planned_reservation_usd: CostUsd
    ledger_usage: RuntimeUsage
    arms: tuple[ArmMetrics, ...]
    paired: tuple[PairedAccuracy, ...]
    observations: tuple[PairedObservation, ...]
    statistical_status: Literal["descriptive", "incomplete"] = "descriptive"

    @property
    def digest(self) -> str:
        return fingerprint(self)


def _total(values: list[int | None], complete: bool) -> int | None:
    observed = [value for value in values if value is not None]
    return sum(observed) if complete and len(observed) == len(values) else None


def _percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    rank = (len(values) - 1) * probability
    low, high = math.floor(rank), math.ceil(rank)
    return values[low] + (values[high] - values[low]) * (rank - low)


def _arm(
    plan: ComparisonPlan,
    arm_id: str,
    planned: int,
    rows: dict[tuple[str, int], ComparisonObservation],
    cases: dict[str, "DevelopmentCase"],
    search_used: SearchResources,
) -> ArmMetrics:
    frozen = next(
        value for value in plan.finalists if value.provenance.arm_id == arm_id
    )
    finalist = frozen.provenance
    values = list(rows.values())
    counts = Counter(
        (cases[case].expected_answer, row.predicted) for (case, _), row in rows.items()
    )
    labels = plan.draft.labels
    matrix = tuple(
        tuple(counts[truth, prediction] for prediction in (*labels, None))
        for truth in labels
    )
    classes = []
    for index, label in enumerate(labels):
        correct = matrix[index][index]
        predicted = sum(row[index] for row in matrix)
        actual = sum(matrix[index])
        precision = correct / predicted if predicted else 0
        recall = correct / actual if actual else 0
        classes.append(
            ClassMetrics(
                label=label,
                precision=precision,
                recall=recall,
                f1=2 * correct / (predicted + actual) if predicted + actual else 0,
            )
        )
    n = len(values)
    complete = n == planned
    costs = [row.receipt.cost_usd for row in values if row.receipt.cost_usd is not None]
    cost = _money_sum(costs) if complete and len(costs) == planned else None
    latencies = sorted(
        row.receipt.latency_ms for row in values if row.receipt.latency_ms is not None
    )
    return ArmMetrics(
        arm_id=arm_id,
        method=finalist.method,
        origin=frozen.origin,
        planned=planned,
        settled=n,
        coverage=n / planned,
        accuracy=sum(row.receipt.passed is True for row in values) / planned
        if complete
        else None,
        macro_precision=sum(row.precision for row in classes) / len(labels)
        if complete
        else None,
        macro_recall=sum(row.recall for row in classes) / len(labels)
        if complete
        else None,
        macro_f1=sum(row.f1 for row in classes) / len(labels) if complete else None,
        per_class=tuple(classes) if complete else (),
        confusion=matrix,
        invalid_label_rate=sum(row.invalid_label for row in values) / planned
        if complete
        else None,
        reliability=sum(row.predicted is not None for row in values) / planned
        if complete
        else None,
        execution_failure_rate=sum(row.receipt.status == "failed" for row in values)
        / planned
        if complete
        else None,
        input_tokens=_total([row.input_tokens for row in values], complete),
        output_tokens=_total([row.output_tokens for row in values], complete),
        total_tokens=_total([row.receipt.total_tokens for row in values], complete),
        cached_input_tokens=_total(
            [row.cached_input_tokens for row in values], complete
        ),
        cache_write_tokens=_total([row.cache_write_tokens for row in values], complete),
        reasoning_tokens=_total([row.reasoning_tokens for row in values], complete),
        cost_usd=cost,
        cost_per_request_usd=cost / planned if cost is not None else None,
        optimization_overhead_usd=search_used.settled_usd
        if search_used.uncertain_usd == 0
        and (
            search_used.unsettled_cost_requests == 0
            or (
                frozen.origin != "managed-optimizer"
                and search_used.unsettled_cost_requests is None
            )
        )
        else None,
        median_ms=_percentile(latencies, 0.5)
        if complete and len(latencies) == planned
        else None,
        p95_ms=_percentile(latencies, 0.95)
        if complete and len(latencies) == planned
        else None,
    )


def _wilson(hits: int, n: int) -> tuple[float, float]:
    z = 1.959963984540054
    p = hits / n
    center = p + z**2 / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    denominator = 1 + z**2 / n
    return (center - half) / denominator, (center + half) / denominator


def _paired_interval(a: int, b: int, c: int, d: int) -> tuple[float, float]:
    # Newcombe method 10 with positive association continuity correction.
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = _wilson(a + b, n)
    l2, u2 = _wilson(a + c, n)
    denominator = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    cross = a * d - b * c
    association = (
        (max(cross - n / 2, 0) if cross > 0 else cross) / denominator
        if denominator
        else 0
    )
    lower = math.sqrt(
        max(
            0, (p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * association * (p1 - l1) * (u2 - p2)
        )
    )
    upper = math.sqrt(
        max(
            0, (u1 - p1) ** 2 + (p2 - l2) ** 2 - 2 * association * (u1 - p1) * (p2 - l2)
        )
    )
    return max(-1, p1 - p2 - lower), min(1, p1 - p2 + upper)


def _pair(
    base: dict[tuple[str, int], ComparisonObservation],
    candidate: dict[tuple[str, int], ComparisonObservation],
    base_arm: ArmMetrics,
    arm: ArmMetrics,
    *,
    infer: bool,
) -> PairedAccuracy:
    cells = Counter(
        (base[key].receipt.passed is True, candidate[key].receipt.passed is True)
        for key in base.keys() & candidate.keys()
    )
    a, b, c, d = (
        cells[True, True],
        cells[False, True],
        cells[True, False],
        cells[False, False],
    )
    n, discordant = a + b + c + d, b + c
    p = min(
        1.0,
        2 * sum(math.comb(discordant, i) for i in range(min(b, c) + 1)) / 2**discordant,
    )
    overhead = arm.optimization_overhead_usd
    base_cost, candidate_cost = base_arm.cost_per_request_usd, arm.cost_per_request_usd
    savings = (
        base_cost - candidate_cost
        if base_cost is not None and candidate_cost is not None
        else None
    )
    return PairedAccuracy(
        arm_id=arm.arm_id,
        pairs=n,
        baseline_only=c,
        finalist_only=b,
        both_correct=a,
        both_wrong=d,
        difference=(b - c) / n if n else None,
        interval_95=_paired_interval(a, b, c, d) if n and infer else None,
        mcnemar_exact_p=p if n and infer else None,
        break_even_requests=int(
            (overhead / savings).to_integral_value(rounding=ROUND_CEILING)
        )
        if overhead is not None and savings is not None and savings > 0
        else None,
    )


def _adjust_p_values(pairs: tuple[PairedAccuracy, ...]) -> tuple[PairedAccuracy, ...]:
    observed = sorted(
        (pair.mcnemar_exact_p, pair.arm_id)
        for pair in pairs
        if pair.mcnemar_exact_p is not None
    )
    adjusted = {}
    running = 0.0
    for rank, (p, arm_id) in enumerate(observed):
        running = max(running, min(1.0, p * (len(observed) - rank)))
        adjusted[arm_id] = running
    return tuple(
        pair.model_copy(update={"mcnemar_holm_p": adjusted.get(pair.arm_id)})
        for pair in pairs
    )


def build_report(
    plan: ComparisonPlan,
    cases: dict[str, "DevelopmentCase"],
    observations: dict[str, ComparisonObservation],
    usage: RuntimeUsage,
    search_resources: dict[str, SearchResources],
) -> ComparisonReport:
    groups: dict[str, dict[tuple[str, int], ComparisonObservation]] = {
        arm.provenance.arm_id: {} for arm in plan.finalists
    }
    ordered = []
    for step in plan.attempts:
        row = observations.get(step.intent.request_id)
        if row is not None:
            ordered.append(
                PairedObservation(
                    case_id=step.case_id,
                    arm_id=step.arm_id,
                    repetition=step.repetition,
                    observation=row,
                )
            )
            if row.receipt.status in {"executed", "failed"}:
                groups[step.arm_id][step.case_id, step.repetition] = row
    per_arm = len(cases) * plan.draft.repetitions
    arms = tuple(
        _arm(plan, arm_id, per_arm, rows, cases, search_resources[arm_id])
        for arm_id, rows in groups.items()
    )
    complete = all(arm.settled == arm.planned for arm in arms)
    baseline = next(arm for arm in arms if arm.method == "baseline")
    pairs = tuple(
        _pair(
            groups[baseline.arm_id],
            groups[arm.arm_id],
            baseline,
            arm,
            infer=complete and plan.draft.repetitions == 1,
        )
        for arm in arms
        if arm.method != "baseline"
    )
    return ComparisonReport(
        format_version=2,
        plan_sha256=plan.digest,
        evidence=plan.evidence,
        labels=plan.draft.labels,
        non_inferiority_margin=plan.draft.non_inferiority_margin,
        complete=complete,
        planned_reservation_usd=plan.reservation_usd,
        ledger_usage=usage,
        arms=arms,
        observations=tuple(ordered),
        paired=_adjust_p_values(pairs),
        statistical_status="descriptive" if complete else "incomplete",
    )
