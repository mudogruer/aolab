"""Advisory selection over independently evaluated, complete measurements."""

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal, NamedTuple

from pydantic import StrictBool

from agent_optimizer_lab.contracts import CostUsd, Count, NonNegativeFloat, UnitScore
from agent_optimizer_lab.research import Digest, ResearchModel

type SelectionProfile = Literal[
    "quality-first",
    "balanced",
    "cost-constrained",
    "latency-constrained",
    "token-constrained",
]
type SelectionAction = Literal["recommend", "preserve-baseline", "abstain"]
type SelectionReason = Literal[
    "policy-improvement",
    "baseline-policy-failure",
    "no-policy-improvement",
    "baseline-evidence-unavailable",
    "no-eligible-configuration",
    "comparison-evidence-incomplete",
]
type RejectionReason = Literal[
    "conflicting-measurements",
    "missing-evidence",
    "missing-quality",
    "missing-resource-measurements",
    "missing-reliability",
    "missing-safety-verdict",
    "quality-below-minimum",
    "reliability-below-minimum",
    "safety-gate-failed",
    "cost-limit-exceeded",
    "latency-limit-exceeded",
    "token-limit-exceeded",
    "dominated",
    "no-policy-improvement",
    "baseline-evidence-unavailable",
    "lower-policy-priority",
]


class CandidateMeasurement(ResearchModel):
    """Allowlisted evidence for a candidate evaluated on the same workload."""

    candidate_id: Digest
    evidence_refs: tuple[Digest, ...] = ()
    quality: UnitScore | None = None
    cost_usd: CostUsd | None = None
    latency_ms: NonNegativeFloat | None = None
    total_tokens: Count | None = None
    reliability: UnitScore | None = None
    safety_passed: StrictBool | None = None


class SelectionPolicy(ResearchModel):
    """Hard eligibility gates and a ranking policy for eligible candidates.

    Balanced requires a Pareto improvement over an eligible baseline.
    The other profiles rank lexicographically by their named metric first.
    All profiles break candidate ties by quality, reliability, cost, latency,
    tokens, then candidate ID, omitting any metric already used as primary.
    """

    profile: SelectionProfile = "balanced"
    min_quality: UnitScore
    min_reliability: UnitScore
    max_cost_usd: CostUsd | None = None
    max_latency_ms: NonNegativeFloat | None = None
    max_total_tokens: Count | None = None


class CandidateRejection(ResearchModel):
    candidate_id: Digest
    reasons: tuple[RejectionReason, ...]
    evidence_refs: tuple[Digest, ...]


class CandidateSelection(ResearchModel):
    """A report over measured configurations, with no activation authority."""

    action: SelectionAction
    candidate_id: Digest | None
    reason: SelectionReason
    pareto_ids: tuple[Digest, ...]
    rejected: tuple[CandidateRejection, ...]
    evidence_refs: tuple[Digest, ...]
    limitations: tuple[Literal["advisory-only"], ...] = ("advisory-only",)


class _Objectives(NamedTuple):
    negative_quality: float
    negative_reliability: float
    cost_usd: Decimal
    latency_ms: float
    total_tokens: int


@dataclass(frozen=True)
class _Assessment:
    evidence_refs: tuple[str, ...]
    reasons: tuple[RejectionReason, ...]
    objectives: _Objectives | None = None
    evidence_available: bool = False


def _assess(
    measurements: list[CandidateMeasurement], policy: SelectionPolicy
) -> _Assessment:
    references = tuple(
        sorted({ref for row in measurements for ref in row.evidence_refs})
    )
    distinct_values = {
        (
            row.quality,
            row.reliability,
            row.cost_usd,
            row.latency_ms,
            row.total_tokens,
            row.safety_passed,
        )
        for row in measurements
    }
    if len(distinct_values) != 1:
        return _Assessment(references, ("conflicting-measurements",))

    (quality, reliability, cost, latency, tokens, safe) = distinct_values.pop()
    missing: list[RejectionReason] = []
    if not references:
        missing.append("missing-evidence")
    if quality is None:
        missing.append("missing-quality")
    if reliability is None:
        missing.append("missing-reliability")
    if cost is None or latency is None or tokens is None:
        missing.append("missing-resource-measurements")
    if safe is None:
        missing.append("missing-safety-verdict")

    failed: list[RejectionReason] = []
    if quality is not None and quality < policy.min_quality:
        failed.append("quality-below-minimum")
    if reliability is not None and reliability < policy.min_reliability:
        failed.append("reliability-below-minimum")
    if safe is False:
        failed.append("safety-gate-failed")
    if (
        cost is not None
        and policy.max_cost_usd is not None
        and cost > policy.max_cost_usd
    ):
        failed.append("cost-limit-exceeded")
    if (
        latency is not None
        and policy.max_latency_ms is not None
        and latency > policy.max_latency_ms
    ):
        failed.append("latency-limit-exceeded")
    if (
        tokens is not None
        and policy.max_total_tokens is not None
        and tokens > policy.max_total_tokens
    ):
        failed.append("token-limit-exceeded")
    if missing or failed:
        return _Assessment(
            references, tuple(missing + failed), evidence_available=not missing
        )

    assert quality is not None and reliability is not None
    assert cost is not None and latency is not None and tokens is not None
    return _Assessment(
        references,
        (),
        _Objectives(-quality, -reliability, cost, latency, tokens),
        evidence_available=True,
    )


def _dominates(left: _Objectives, right: _Objectives) -> bool:
    return (
        left != right
        and left.negative_quality <= right.negative_quality
        and left.negative_reliability <= right.negative_reliability
        and left.cost_usd <= right.cost_usd
        and left.latency_ms <= right.latency_ms
        and left.total_tokens <= right.total_tokens
    )


def _priority(
    values: _Objectives, profile: SelectionProfile
) -> tuple[int | float | Decimal, ...]:
    quality, reliability, cost, latency, tokens = values
    if profile == "cost-constrained":
        return cost, quality, reliability, latency, tokens
    if profile == "latency-constrained":
        return latency, quality, reliability, cost, tokens
    if profile == "token-constrained":
        return tokens, quality, reliability, cost, latency
    return values


def _improves(
    candidate: _Objectives, baseline: _Objectives, profile: SelectionProfile
) -> bool:
    if profile == "balanced":
        return _dominates(candidate, baseline)
    return _priority(candidate, profile) < _priority(baseline, profile)


def select_candidate(
    baseline: CandidateMeasurement,
    alternatives: tuple[CandidateMeasurement, ...],
    policy: SelectionPolicy,
) -> CandidateSelection:
    """Compare complete measurements and explain every excluded configuration.

    Equal measurements for one identity can share evidence. A disagreement
    for that identity needs a trusted aggregate before it can be compared.
    A complete baseline that fails policy may be replaced by an eligible
    candidate. When baseline evidence is incomplete or conflicting, abstain.
    """
    policy = SelectionPolicy.model_validate(policy)
    groups: dict[str, list[CandidateMeasurement]] = defaultdict(list)
    for measurement in (baseline, *alternatives):
        checked = CandidateMeasurement.model_validate(measurement)
        groups[checked.candidate_id].append(checked)

    assessments = {
        candidate_id: _assess(groups[candidate_id], policy)
        for candidate_id in sorted(groups)
    }
    eligible = {
        candidate_id: assessment.objectives
        for candidate_id, assessment in assessments.items()
        if assessment.objectives is not None
    }
    ordered = sorted(
        eligible,
        key=lambda candidate_id: (
            _priority(eligible[candidate_id], policy.profile),
            candidate_id,
        ),
    )
    pareto_ids = tuple(
        candidate_id
        for candidate_id in ordered
        if not any(
            _dominates(other, eligible[candidate_id]) for other in eligible.values()
        )
    )
    baseline_id = baseline.candidate_id
    baseline_assessment = assessments[baseline_id]
    baseline_values = baseline_assessment.objectives
    improving = tuple(
        candidate_id
        for candidate_id in pareto_ids
        if candidate_id != baseline_id
        and (
            baseline_values is None
            or _improves(eligible[candidate_id], baseline_values, policy.profile)
        )
    )

    action: SelectionAction
    reason: SelectionReason
    selected: str | None = None
    if not baseline_assessment.evidence_available:
        action, reason = "abstain", "baseline-evidence-unavailable"
    elif improving:
        selected = improving[0]
        action = "recommend"
        reason = (
            "policy-improvement"
            if baseline_values is not None
            else "baseline-policy-failure"
        )
    elif baseline_values is not None:
        selected = baseline_id
        action, reason = "preserve-baseline", "no-policy-improvement"
    else:
        action, reason = "abstain", "no-eligible-configuration"

    rejected: list[CandidateRejection] = []
    for candidate_id, assessment in assessments.items():
        if candidate_id == selected:
            continue
        reasons = assessment.reasons
        if not reasons and candidate_id != baseline_id:
            if candidate_id not in pareto_ids:
                reasons = ("dominated",)
            elif not baseline_assessment.evidence_available:
                reasons = ("baseline-evidence-unavailable",)
            elif candidate_id not in improving:
                reasons = ("no-policy-improvement",)
            else:
                reasons = ("lower-policy-priority",)
        if reasons:
            rejected.append(
                CandidateRejection(
                    candidate_id=candidate_id,
                    reasons=reasons,
                    evidence_refs=assessment.evidence_refs,
                )
            )
    references = set(baseline_assessment.evidence_refs)
    if selected is not None:
        references.update(assessments[selected].evidence_refs)
    return CandidateSelection(
        action=action,
        candidate_id=selected,
        reason=reason,
        pareto_ids=pareto_ids,
        rejected=tuple(rejected),
        evidence_refs=tuple(sorted(references)),
    )
