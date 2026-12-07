"""Proposed H005 acceptance arithmetic.

Thresholds stay proposed until a later task freezes them. A mock or dry
run can compute a preview. The preview does not bind the experiment.

The retrospective oracle reads paired baseline outcomes after scoring.
It is a diagnostic. It is not a routing policy.
"""

import math
import random
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent_optimizer_lab.contracts import CostUsd

_CONFIG = ConfigDict(extra="forbid", frozen=True)
PreviewStatus = Literal["PASS", "FAIL", "INCONCLUSIVE"]
GateStatus = Literal["pass", "fail", "inconclusive"]
_PAIRS = (
    ("A", "B"),
    ("A", "C"),
    ("A", "D"),
    ("B", "C"),
    ("B", "D"),
    ("C", "D"),
)


class AcceptanceThresholds(BaseModel):
    """Proposed gates. ``thresholds_frozen`` false means they are not binding."""

    model_config = _CONFIG

    experiment_id: str
    proposal_version: str
    protocol_scope: Literal["development-proposal", "held-out-evaluation"] = (
        "development-proposal"
    )
    thresholds_frozen: bool
    owner_approved: bool
    minimum_exact_match: CostUsd = Field(gt=0, le=1)
    max_accuracy_drop: CostUsd = Field(ge=0, le=1)
    cost_reduction_factor: CostUsd = Field(gt=0, lt=1)
    paired_regression_factor: CostUsd = Field(ge=0, le=1)
    require_quality_above_economical_baseline: bool
    require_positive_matched_allocation_lift: bool = False
    require_mixed_allocation: bool
    require_complete_evidence: bool = False
    required_cases: int | None = Field(default=None, ge=1)
    required_repetitions: int | None = Field(default=None, ge=1)
    required_observations_per_arm: int | None = Field(default=None, ge=1)
    maximum_provider_attempts: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _held_out_schedule_is_consistent(self) -> Self:
        if self.protocol_scope != "held-out-evaluation":
            return self
        if (
            self.required_cases is None
            or self.required_repetitions is None
            or self.required_observations_per_arm is None
            or self.maximum_provider_attempts is None
        ):
            raise ValueError("held-out protocol requires a complete schedule")
        if (
            self.required_cases * self.required_repetitions
            != self.required_observations_per_arm
            or self.required_observations_per_arm * 4 != self.maximum_provider_attempts
        ):
            raise ValueError("held-out protocol schedule is inconsistent")
        if (
            not self.thresholds_frozen
            or not self.owner_approved
            or not self.require_positive_matched_allocation_lift
            or not self.require_complete_evidence
        ):
            raise ValueError("held-out protocol is not fully frozen")
        return self


@dataclass(frozen=True)
class ScoredObservation:
    """One scheduled observation after local scoring."""

    arm: str
    case_id: str
    repetition: int
    passed: bool | None
    selected_model_id: str | None
    routing_status: str
    routing_reason: str
    provider_attempts: int
    cost_low: Decimal | None
    cost_high: Decimal | None
    input_tokens: int | None
    output_tokens: int | None
    cached_input_tokens: int | None
    cache_write_tokens: int | None
    reasoning_tokens: int | None
    latency_ms: float | None
    routing_latency_ms: float | None
    feature_latency_ms: float | None
    capability_violation: bool
    category: str | None
    answer_sha256: str | None
    execution_status: str
    outcome: str = "unspecified"
    provenance_valid: bool | None = None


def nearest_rank_p95(values: list[float]) -> float | None:
    """Nearest rank. The rank is ``ceil(0.95 * n)`` on the sorted values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def median(values: list[float]) -> float | None:
    """Midpoint of the two central values when the count is even."""
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def summarize(
    records: tuple[ScoredObservation, ...],
    *,
    strong_model_id: str,
    economical_model_id: str,
) -> dict[str, object]:
    """Aggregate arms, paired comparisons, and the retrospective oracle."""
    arms = tuple(dict.fromkeys(record.arm for record in records))
    by_arm = {
        arm: _arm_summary(
            tuple(record for record in records if record.arm == arm),
            strong_model_id=strong_model_id,
            economical_model_id=economical_model_id,
        )
        for arm in arms
    }
    return {
        "arms": by_arm,
        "comparisons": [
            _comparison(records, left, right)
            for left, right in _PAIRS
            if left in by_arm and right in by_arm
        ],
        "retrospective_oracle": retrospective_oracle(
            records,
            strong_model_id=strong_model_id,
            economical_model_id=economical_model_id,
        ),
    }


def proposal_preview(
    records: tuple[ScoredObservation, ...],
    thresholds: AcceptanceThresholds,
    *,
    strong_model_id: str,
    economical_model_id: str,
    real_experiment: bool,
    evidence_scope: Literal["development", "held-out-evaluation"] = "development",
) -> dict[str, object]:
    """Apply the proposed gates. A non-real run stays officially inconclusive."""
    summary = summarize(
        records,
        strong_model_id=strong_model_id,
        economical_model_id=economical_model_id,
    )
    arms = summary["arms"]
    assert isinstance(arms, dict)
    previews = []
    for arm in ("C", "D"):
        previews.append(
            _arm_preview(
                arm,
                arms.get(arm),
                arms.get("A"),
                arms.get("B"),
                records,
                thresholds,
                strong_model_id=strong_model_id,
                economical_model_id=economical_model_id,
            )
        )
    if any(item["status"] == "PASS" for item in previews):
        preview_status: PreviewStatus = "PASS"
        reason = "a routed arm meets the proposed gates"
    elif any(item["status"] == "INCONCLUSIVE" for item in previews):
        preview_status = "INCONCLUSIVE"
        reason = "a routed arm has incomplete evidence"
    else:
        preview_status = "FAIL"
        reason = "no routed arm meets the proposed gates"
    binding = (
        real_experiment
        and evidence_scope == "held-out-evaluation"
        and thresholds.protocol_scope == "held-out-evaluation"
        and thresholds.thresholds_frozen
        and thresholds.owner_approved
    )
    official: PreviewStatus = preview_status if binding else "INCONCLUSIVE"
    if binding:
        official_reason = reason
    elif not real_experiment:
        official_reason = "offline execution is not experimental evidence"
    elif evidence_scope != "held-out-evaluation":
        official_reason = "development evidence cannot bind the held-out protocol"
    else:
        official_reason = "acceptance thresholds are not frozen and owner-approved"
    return {
        "thresholds_frozen": thresholds.thresholds_frozen,
        "owner_approved": thresholds.owner_approved,
        "protocol_scope": thresholds.protocol_scope,
        "evidence_scope": evidence_scope,
        "binds_experiment": binding,
        "proposal_status": preview_status,
        "proposal_reason": reason,
        "official_decision": official,
        "official_reason": official_reason,
        "arms": previews,
    }


def retrospective_oracle(
    records: tuple[ScoredObservation, ...],
    *,
    strong_model_id: str,
    economical_model_id: str,
) -> dict[str, object]:
    """Pick the cheaper baseline that was correct, after the scores exist.

    This uses evaluation outcomes. It must not be installed as a policy.
    """
    grouped: dict[tuple[str, int], dict[str, ScoredObservation]] = {}
    for record in records:
        grouped.setdefault((record.case_id, record.repetition), {})[record.arm] = record
    strong = 0
    economical = 0
    correct = 0
    for pair in grouped.values():
        baseline_a = pair.get("A")
        baseline_b = pair.get("B")
        if baseline_a is None or baseline_b is None:
            continue
        if baseline_b.passed is True:
            economical += 1
            correct += 1
        elif baseline_a.passed is True:
            strong += 1
            correct += 1
        else:
            economical += 1
    return {
        "diagnostic_only": True,
        "deployable": False,
        "uses_evaluation_outcomes": True,
        "slots": len(grouped),
        "strong_selections": strong,
        "economical_selections": economical,
        "correct_slots": correct,
        "strong_model_id": strong_model_id,
        "economical_model_id": economical_model_id,
    }


def _arm_summary(
    records: tuple[ScoredObservation, ...],
    *,
    strong_model_id: str,
    economical_model_id: str,
) -> dict[str, object]:
    total = len(records)
    correct = sum(1 for record in records if record.passed is True)
    scored = sum(1 for record in records if record.passed is not None)
    strong = sum(1 for record in records if record.selected_model_id == strong_model_id)
    economical = sum(
        1 for record in records if record.selected_model_id == economical_model_id
    )
    latencies = [
        record.latency_ms for record in records if record.latency_ms is not None
    ]
    routing = [
        record.routing_latency_ms
        for record in records
        if record.routing_latency_ms is not None
    ]
    features = [
        record.feature_latency_ms
        for record in records
        if record.feature_latency_ms is not None
    ]
    return {
        "observations": total,
        "scored_observations": scored,
        "correct": correct,
        "exact_match_rate": _rate(correct, total),
        "provider_attempts": sum(record.provider_attempts for record in records),
        "routing_failures": sum(
            1
            for record in records
            if record.routing_status == "failed" and not record.capability_violation
        ),
        "routing_abstentions": sum(
            1 for record in records if record.routing_status == "abstained"
        ),
        "successful_executions": sum(
            1 for record in records if record.outcome == "success"
        ),
        "provider_failures": sum(
            1 for record in records if record.outcome == "provider_failed"
        ),
        "model_identity_mismatches": sum(
            1 for record in records if record.outcome == "identity_mismatch"
        ),
        "capability_violations": sum(
            1 for record in records if record.capability_violation
        ),
        "strong_selections": strong,
        "economical_selections": economical,
        "strong_selection_rate": _rate(strong, total),
        "economical_selection_rate": _rate(economical, total),
        "input_tokens": _sum_optional(record.input_tokens for record in records),
        "output_tokens": _sum_optional(record.output_tokens for record in records),
        "cached_input_tokens": _sum_optional(
            record.cached_input_tokens for record in records
        ),
        "cache_write_tokens": _sum_optional(
            record.cache_write_tokens for record in records
        ),
        "reasoning_tokens": _sum_optional(
            record.reasoning_tokens for record in records
        ),
        "cost_low_usd": _sum_decimal(record.cost_low for record in records),
        "cost_high_usd": _sum_decimal(record.cost_high for record in records),
        "mean_latency_ms": _mean(latencies),
        "median_latency_ms": median(latencies),
        "p95_latency_ms": nearest_rank_p95(latencies),
        "p95_convention": "nearest-rank ceil(0.95 * n), 1-based, on ascending values",
        "mean_routing_latency_ms": _mean(routing),
        "mean_feature_latency_ms": _mean(features),
        "by_category": _by_category(records),
        "by_model": _by_model(records),
        "reasons": dict(_counts(record.routing_reason for record in records)),
    }


def _arm_preview(
    arm: str,
    arm_summary: object,
    baseline: object,
    economical: object,
    records: tuple[ScoredObservation, ...],
    thresholds: AcceptanceThresholds,
    *,
    strong_model_id: str,
    economical_model_id: str,
) -> dict[str, object]:
    gates: dict[str, dict[str, str]] = {}
    reasons: list[str] = []

    def gate(name: str, status: GateStatus, detail: str) -> None:
        gates[name] = {"status": status, "detail": detail}
        if status != "pass":
            reasons.append(detail)

    if (
        not isinstance(arm_summary, dict)
        or not isinstance(baseline, dict)
        or not isinstance(economical, dict)
    ):
        gate("evidence_completeness", "inconclusive", "a required baseline is missing")
        return {
            "arm": arm,
            "status": "INCONCLUSIVE",
            "reasons": reasons,
            "gates": gates,
        }

    rows = tuple(record for record in records if record.arm == arm)
    correct = _as_int(arm_summary["correct"])
    total = _as_int(arm_summary["observations"])
    baseline_correct = _as_int(baseline["correct"])
    economical_correct = _as_int(economical["correct"])

    evidence_issues: list[str] = []
    expected = thresholds.required_observations_per_arm
    if expected is not None and any(
        _as_int(summary["observations"]) != expected
        for summary in (arm_summary, baseline, economical)
    ):
        evidence_issues.append("the required observation count is not present")
    if any(
        summary["scored_observations"] != summary["observations"]
        for summary in (arm_summary, baseline, economical)
    ):
        evidence_issues.append("a required score is missing")
    if thresholds.require_complete_evidence:
        if any(not _mandatory_record_evidence(record) for record in rows):
            evidence_issues.append("mandatory execution telemetry is incomplete")
        if any(record.provenance_valid is not True for record in rows):
            evidence_issues.append("mandatory provenance is incomplete")
    if evidence_issues:
        gate(
            "evidence_completeness",
            "inconclusive",
            "; ".join(dict.fromkeys(evidence_issues)),
        )
    else:
        gate("evidence_completeness", "pass", "mandatory evidence is complete")

    if total == 0:
        gate("absolute_accuracy", "inconclusive", "the routed arm has no observations")
    elif Decimal(correct) / Decimal(total) < thresholds.minimum_exact_match:
        gate("absolute_accuracy", "fail", "exact match is below the frozen floor")
    else:
        gate("absolute_accuracy", "pass", "exact match meets the frozen floor")

    if total == 0:
        gate(
            "strong_baseline_degradation",
            "inconclusive",
            "strong-baseline degradation cannot be calculated",
        )
    elif (
        Decimal(baseline_correct - correct) / Decimal(total)
        > thresholds.max_accuracy_drop
    ):
        gate(
            "strong_baseline_degradation",
            "fail",
            "accuracy drop versus the strong baseline exceeds the frozen limit",
        )
    else:
        gate(
            "strong_baseline_degradation",
            "pass",
            "accuracy drop versus the strong baseline is within the frozen limit",
        )

    aligned = _aligned(records, "A", arm)
    complete_pairs = tuple(
        pair
        for pair in aligned
        if pair[0].passed is not None and pair[1].passed is not None
    )
    if len(complete_pairs) != total:
        gate(
            "paired_regressions",
            "inconclusive",
            "paired regression evidence is incomplete",
        )
    else:
        regressions = sum(
            1
            for left, right in complete_pairs
            if left.passed is True and right.passed is not True
        )
        limit = _floor_product(thresholds.paired_regression_factor, len(complete_pairs))
        if regressions > limit:
            gate(
                "paired_regressions",
                "fail",
                "paired regressions exceed the frozen limit",
            )
        else:
            gate(
                "paired_regressions",
                "pass",
                "paired regressions are within the frozen limit",
            )

    if (
        arm_summary["cost_low_usd"] is None
        or arm_summary["cost_high_usd"] is None
        or baseline["cost_low_usd"] is None
        or baseline["cost_high_usd"] is None
    ):
        gate("cost_reduction", "inconclusive", "provider cost is unknown")
    else:
        cost_reason = _cost_gate(arm_summary, baseline, thresholds)
        if cost_reason == "unknown":
            gate(
                "cost_reduction",
                "inconclusive",
                "cost bounds do not decide the frozen reduction",
            )
        elif cost_reason is not None:
            gate("cost_reduction", "fail", cost_reason)
        else:
            gate("cost_reduction", "pass", "provider cost meets the frozen reduction")

    if thresholds.require_mixed_allocation:
        strong_rate = arm_summary["strong_selection_rate"]
        if strong_rate in {0.0, 1.0}:
            gate(
                "mixed_allocation",
                "fail",
                "allocation matches a single baseline",
            )
        else:
            gate("mixed_allocation", "pass", "both models were selected")
    else:
        gate("mixed_allocation", "pass", "mixed allocation is not required")

    if (
        thresholds.require_quality_above_economical_baseline
        and correct <= economical_correct
    ):
        gate(
            "economical_baseline_quality",
            "fail",
            "quality does not exceed the economical baseline",
        )
    else:
        gate(
            "economical_baseline_quality",
            "pass",
            "quality exceeds the economical baseline",
        )

    matched = _matched_arm(
        records,
        arm,
        strong_model_id=strong_model_id,
        economical_model_id=economical_model_id,
        draws=1,
        seed=20261127,
    )
    if matched.get("incomplete_pairs") or matched.get("complete_pairs") != total:
        gate(
            "matched_allocation_lift",
            "inconclusive",
            "matched-allocation evidence is incomplete",
        )
    elif thresholds.require_positive_matched_allocation_lift:
        lift = matched.get("lift_numerator")
        if not isinstance(lift, int):
            gate(
                "matched_allocation_lift",
                "inconclusive",
                "matched-allocation lift is unavailable",
            )
        elif lift <= 0:
            gate(
                "matched_allocation_lift",
                "fail",
                "matched-allocation routing lift is not strictly positive",
            )
        else:
            gate(
                "matched_allocation_lift",
                "pass",
                "matched-allocation routing lift is strictly positive",
            )
    else:
        gate(
            "matched_allocation_lift",
            "pass",
            "positive matched-allocation lift is not required",
        )

    hard = _hard_failure_reasons(records, arm)
    if hard:
        gate("routing_integrity", "fail", "; ".join(hard))
    else:
        gate(
            "routing_integrity",
            "pass",
            "routing and provider execution have no hard failures",
        )

    statuses = {item["status"] for item in gates.values()}
    if "inconclusive" in statuses:
        status: PreviewStatus = "INCONCLUSIVE"
    elif "fail" in statuses:
        status = "FAIL"
    else:
        status = "PASS"
        reasons.append("frozen gates are met")
    return {"arm": arm, "status": status, "reasons": reasons, "gates": gates}


def _hard_failure_reasons(
    records: tuple[ScoredObservation, ...],
    arm: str,
) -> list[str]:
    rows = tuple(record for record in records if record.arm == arm)
    reasons: list[str] = []
    if any(record.capability_violation for record in rows):
        reasons.append("a capability violation was recorded")
    if any(
        record.routing_status == "failed" and not record.capability_violation
        for record in rows
    ):
        reasons.append("a routing decision failed")
    if any(record.routing_status == "abstained" for record in rows):
        reasons.append("a routing decision abstained")
    if any(record.outcome == "provider_failed" for record in rows):
        reasons.append("a provider execution failed")
    if any(record.outcome == "identity_mismatch" for record in rows):
        reasons.append("a model identity mismatch was recorded")
    if any(record.provider_attempts > 1 for record in rows):
        reasons.append("a provider-attempt limit was exceeded")
    if any(record.outcome == "routing_failed" for record in rows):
        reasons.append("a routed observation did not execute")
    return reasons


def _mandatory_record_evidence(record: ScoredObservation) -> bool:
    return (
        record.passed is not None
        and record.provider_attempts == 1
        and record.execution_status == "success"
        and record.outcome == "success"
        and record.selected_model_id is not None
        and record.input_tokens is not None
        and record.output_tokens is not None
        and record.cached_input_tokens is not None
        and record.cache_write_tokens is not None
        and record.reasoning_tokens is not None
        and record.latency_ms is not None
        and record.routing_latency_ms is not None
        and record.feature_latency_ms is not None
        and record.answer_sha256 is not None
        and record.category is not None
    )


def matched_allocation_diagnostic(
    records: tuple[ScoredObservation, ...],
    *,
    strong_model_id: str,
    economical_model_id: str,
    draws: int = 2000,
    seed: int = 20261127,
) -> dict[str, object]:
    """Compare C and D with a random assignment that uses the same model counts.

    The closed form is for one uniform subset of size k among n complete
    observation slots:

    E[correct] = sum(B) + (k / n) * sum(A - B)

    A seeded permutation additionally assigns one model to each case and
    reuses it for every repetition of that case. This diagnostic is not a
    routing policy and does not bind acceptance.
    """
    return {
        "diagnostic_only": True,
        "deployable": False,
        "binds_acceptance": False,
        "seed": seed,
        "draws": draws,
        "assumption": (
            "uniform subset of the observed strong-assignment count; "
            "case-level draws keep one model across repetitions"
        ),
        "future_gate": (
            "A positive difference from this expectation is a candidate "
            "routing-skill gate. It is not part of the current proposal."
        ),
        "arms": {
            arm: _matched_arm(
                records,
                arm,
                strong_model_id=strong_model_id,
                economical_model_id=economical_model_id,
                draws=draws,
                seed=seed,
            )
            for arm in ("C", "D")
        },
    }


def _matched_arm(
    records: tuple[ScoredObservation, ...],
    arm: str,
    *,
    strong_model_id: str,
    economical_model_id: str,
    draws: int,
    seed: int,
) -> dict[str, object]:
    grouped: dict[tuple[str, int], dict[str, ScoredObservation]] = {}
    for record in records:
        grouped.setdefault((record.case_id, record.repetition), {})[record.arm] = record
    complete: list[dict[str, ScoredObservation]] = []
    incomplete: list[str] = []
    for key in sorted(grouped):
        arms = grouped[key]
        if (
            "A" in arms
            and "B" in arms
            and arm in arms
            and arms["A"].passed is not None
            and arms["B"].passed is not None
            and arms[arm].passed is not None
        ):
            complete.append(arms)
        elif arm in arms:
            incomplete.append(f"{key[0]}#r{key[1]}")
    if not complete:
        return {
            "complete_pairs": 0,
            "incomplete_pairs": incomplete,
            "expectation": None,
        }
    strong_flags = [slot[arm].selected_model_id == strong_model_id for slot in complete]
    k = sum(1 for flag in strong_flags if flag)
    n = len(complete)
    b_sum = sum(1 for slot in complete if slot["B"].passed is True)
    advantage = sum(
        (1 if slot["A"].passed is True else 0) - (1 if slot["B"].passed is True else 0)
        for slot in complete
    )
    expectation = b_sum + (k / n) * advantage
    routed_correct = sum(1 for slot in complete if slot[arm].passed is True)
    expectation_numerator = b_sum * n + k * advantage
    lift_numerator = routed_correct * n - expectation_numerator
    baseline_replay = sum(
        1
        for slot, flag in zip(complete, strong_flags, strict=True)
        if (flag and slot["A"].passed is True)
        or ((not flag) and slot["B"].passed is True)
    )
    cost = _expected_baseline_cost(complete, k)
    case_draw = _case_level_draw(
        complete,
        arm=arm,
        strong_model_id=strong_model_id,
        economical_model_id=economical_model_id,
        draws=draws,
        seed=seed,
    )
    return {
        "complete_pairs": n,
        "incomplete_pairs": incomplete,
        "strong_assignments": k,
        "economical_assignments": n - k,
        "routed_correct": routed_correct,
        "baseline_replay_correct": baseline_replay,
        "random_expectation": expectation,
        "difference_from_expectation": routed_correct - expectation,
        "random_expectation_numerator": expectation_numerator,
        "random_expectation_denominator": n,
        "lift_numerator": lift_numerator,
        "lift_denominator": n,
        "observation_permutation": _permutation_summary(
            complete,
            k=k,
            actual=routed_correct,
            draws=draws,
            seed=seed,
            strong_model_id=strong_model_id,
        ),
        "case_level": case_draw,
        "estimated_random_cost": cost,
    }


def _expected_baseline_cost(
    complete: list[dict[str, ScoredObservation]],
    k: int,
) -> dict[str, object]:
    n = len(complete)
    if any(
        slot["A"].cost_low is None or slot["B"].cost_low is None for slot in complete
    ):
        return {
            "estimated": True,
            "not_an_invoice": True,
            "status": "unknown",
            "usd": None,
            "source": "baseline observations",
        }
    strong_total = sum((slot["A"].cost_low or Decimal(0)) for slot in complete)
    economical_total = sum((slot["B"].cost_low or Decimal(0)) for slot in complete)
    expected = (Decimal(k) / Decimal(n)) * strong_total + (
        Decimal(n - k) / Decimal(n)
    ) * economical_total
    return {
        "estimated": True,
        "not_an_invoice": True,
        "status": "estimated_from_baseline_observations",
        "usd": str(expected),
        "source": "paired baseline cost_low observations",
        "cache_assumption": "uses each baseline observation's recorded cost",
    }


def _permutation_summary(
    complete: list[dict[str, ScoredObservation]],
    *,
    k: int,
    actual: int,
    draws: int,
    seed: int,
    strong_model_id: str,
) -> dict[str, object]:
    del strong_model_id
    scores = _draw_scores(complete, k=k, draws=draws, seed=seed, by_case=False)
    return _draw_report(scores, actual=actual, draws=draws, seed=seed)


def _case_level_draw(
    complete: list[dict[str, ScoredObservation]],
    *,
    arm: str,
    strong_model_id: str,
    economical_model_id: str,
    draws: int,
    seed: int,
) -> dict[str, object]:
    del economical_model_id
    by_case: dict[str, list[dict[str, ScoredObservation]]] = {}
    for slot in complete:
        by_case.setdefault(slot[arm].case_id, []).append(slot)
    mixed = sorted(
        case_id
        for case_id, slots in by_case.items()
        if len({item[arm].selected_model_id == strong_model_id for item in slots}) > 1
    )
    consistent = [case_id for case_id in sorted(by_case) if case_id not in mixed]
    units = [by_case[case_id] for case_id in consistent]
    k_cases = sum(
        1
        for slots in units
        if all(slot[arm].selected_model_id == strong_model_id for slot in slots)
    )
    actual = sum(1 for slots in units for slot in slots if slot[arm].passed is True)
    scores = _draw_case_scores(units, k_cases=k_cases, draws=draws, seed=seed)
    report = _draw_report(scores, actual=actual, draws=draws, seed=seed)
    report["cases"] = len(units)
    report["strong_cases"] = k_cases
    report["mixed_repetition_cases"] = mixed
    report["grouping"] = "one model assignment is reused for every repetition"
    return report


def _draw_scores(
    complete: list[dict[str, ScoredObservation]],
    *,
    k: int,
    draws: int,
    seed: int,
    by_case: bool,
) -> list[int]:
    del by_case
    n = len(complete)
    if k < 0 or k > n or draws < 1:
        return []
    generator = random.Random(seed)
    scores: list[int] = []
    for _ in range(draws):
        chosen = set(generator.sample(range(n), k)) if k else set()
        correct = 0
        for index, slot in enumerate(complete):
            passed = slot["A"].passed if index in chosen else slot["B"].passed
            if passed is True:
                correct += 1
        scores.append(correct)
    return scores


def _draw_case_scores(
    units: list[list[dict[str, ScoredObservation]]],
    *,
    k_cases: int,
    draws: int,
    seed: int,
) -> list[int]:
    n = len(units)
    if k_cases < 0 or k_cases > n or draws < 1:
        return []
    generator = random.Random(seed)
    scores: list[int] = []
    for _ in range(draws):
        chosen = set(generator.sample(range(n), k_cases)) if k_cases else set()
        correct = 0
        for index, slots in enumerate(units):
            for slot in slots:
                passed = slot["A"].passed if index in chosen else slot["B"].passed
                if passed is True:
                    correct += 1
        scores.append(correct)
    return scores


def _draw_report(
    scores: list[int],
    *,
    actual: int,
    draws: int,
    seed: int,
) -> dict[str, object]:
    if not scores:
        return {"draws": 0, "seed": seed, "actual": actual}
    ordered = sorted(scores)
    rank = sum(1 for score in scores if score <= actual)
    return {
        "draws": draws,
        "seed": seed,
        "actual": actual,
        "mean": sum(scores) / len(scores),
        "p95": nearest_rank_p95([float(score) for score in ordered]),
        "fraction_at_or_below_actual": rank / len(scores),
    }


def _cost_gate(
    arm_summary: dict[str, object],
    baseline: dict[str, object],
    thresholds: AcceptanceThresholds,
) -> str | None:
    arm_low = _as_decimal(arm_summary["cost_low_usd"])
    arm_high = _as_decimal(arm_summary["cost_high_usd"])
    base_low = _as_decimal(baseline["cost_low_usd"])
    base_high = _as_decimal(baseline["cost_high_usd"])
    if arm_high <= base_low * thresholds.cost_reduction_factor:
        return None
    if arm_low > base_high * thresholds.cost_reduction_factor:
        return "provider cost misses the proposed reduction"
    return "unknown"


def _comparison(
    records: tuple[ScoredObservation, ...],
    left: str,
    right: str,
) -> dict[str, object]:
    pairs = _aligned(records, left, right)
    both = only_left = only_right = neither = 0
    for left_row, right_row in pairs:
        if left_row.passed is True and right_row.passed is True:
            both += 1
        elif left_row.passed is True:
            only_left += 1
        elif right_row.passed is True:
            only_right += 1
        else:
            neither += 1
    return {
        "left": left,
        "right": right,
        "paired_slots": len(pairs),
        "both_correct": both,
        "only_left_correct": only_left,
        "only_right_correct": only_right,
        "neither_correct": neither,
        "regressions_of_right": only_left,
        "improvements_of_right": only_right,
    }


def _regressions(
    records: tuple[ScoredObservation, ...],
    *,
    baseline_arm: str,
    other_arm: str,
) -> int:
    return sum(
        1
        for left, right in _aligned(records, baseline_arm, other_arm)
        if left.passed is True and right.passed is not True
    )


def _aligned(
    records: tuple[ScoredObservation, ...],
    left: str,
    right: str,
) -> list[tuple[ScoredObservation, ScoredObservation]]:
    grouped: dict[tuple[str, int], dict[str, ScoredObservation]] = {}
    for record in records:
        grouped.setdefault((record.case_id, record.repetition), {})[record.arm] = record
    pairs: list[tuple[ScoredObservation, ScoredObservation]] = []
    for arms in grouped.values():
        if left in arms and right in arms:
            pairs.append((arms[left], arms[right]))
    return pairs


def _by_category(records: tuple[ScoredObservation, ...]) -> dict[str, dict[str, int]]:
    found: dict[str, dict[str, int]] = {}
    for record in records:
        label = record.category or "unlabeled"
        bucket = found.setdefault(label, {"correct": 0, "observations": 0})
        bucket["observations"] += 1
        if record.passed is True:
            bucket["correct"] += 1
    return found


def _by_model(records: tuple[ScoredObservation, ...]) -> dict[str, dict[str, int]]:
    found: dict[str, dict[str, int]] = {}
    for record in records:
        label = record.selected_model_id or "none"
        bucket = found.setdefault(label, {"correct": 0, "observations": 0})
        bucket["observations"] += 1
        if record.passed is True:
            bucket["correct"] += 1
    return found


def _counts(values: Iterable[str]) -> list[tuple[str, int]]:
    found: dict[str, int] = {}
    for value in values:
        found[value] = found.get(value, 0) + 1
    return sorted(found.items())


def _sum_optional(values: Iterable[int | None]) -> int | None:
    total = 0
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        total += value
    return total


def _sum_decimal(values: Iterable[Decimal | None]) -> Decimal | None:
    total = Decimal(0)
    for value in values:
        if not isinstance(value, Decimal):
            return None
        total += value
    return total


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _floor_product(factor: Decimal, count: int) -> int:
    return int((factor * count).to_integral_value(rounding=ROUND_FLOOR))


def _as_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("expected an integer summary")
    return value


def _as_decimal(value: object) -> Decimal:
    if not isinstance(value, Decimal):
        raise ValueError("expected a decimal summary")
    return value
