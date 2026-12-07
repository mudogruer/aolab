"""Eligibility, uncertainty, and deterministic policy selection."""

from hashlib import sha256

import pytest
from pydantic import ValidationError

from agent_optimizer_lab.optimization.selection import (
    CandidateMeasurement,
    CandidateSelection,
    SelectionPolicy,
    SelectionProfile,
    select_candidate,
)


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _measurement(name: str, **overrides: object) -> CandidateMeasurement:
    return CandidateMeasurement.model_validate(
        {
            "candidate_id": _digest(name),
            "evidence_refs": (_digest(f"evidence-{name}"),),
            "quality": 0.9,
            "reliability": 1.0,
            "cost_usd": "2",
            "latency_ms": 25,
            "total_tokens": 300,
            "safety_passed": True,
        }
        | overrides
    )


def _policy(**overrides: object) -> SelectionPolicy:
    return SelectionPolicy.model_validate(
        {"min_quality": 0.88, "min_reliability": 0.95} | overrides
    )


def test_hard_gates_and_complete_evidence_precede_resource_ranking() -> None:
    baseline = _measurement("baseline")
    winner = _measurement("winner", cost_usd="1.5", latency_ms=15, total_tokens=180)
    unsafe = _measurement("unsafe", cost_usd="0", safety_passed=False)
    costly = _measurement("costly", quality=1, cost_usd="3.5")
    unreliable = _measurement("unreliable", cost_usd="0", reliability=0.9)
    unknown = _measurement(
        "unknown", quality=None, total_tokens=None, safety_passed=None, cost_usd="0"
    )
    without_evidence = _measurement("no-evidence", evidence_refs=(), cost_usd="0")
    regressions = _measurement(
        "regressions", quality=0.8, cost_usd="0", latency_ms=40, total_tokens=400
    )
    alternatives = (
        unsafe,
        unknown,
        winner,
        regressions,
        without_evidence,
        costly,
        unreliable,
    )
    policy = _policy(max_cost_usd="3", max_latency_ms=30, max_total_tokens=350)
    result = select_candidate(baseline, alternatives, policy)

    assert result == select_candidate(baseline, alternatives[::-1], policy)
    assert result == CandidateSelection.model_validate_json(result.model_dump_json())
    assert result.action == "recommend"
    assert result.reason == "policy-improvement"
    assert result.candidate_id == winner.candidate_id
    assert result.pareto_ids == (winner.candidate_id,)
    assert set(result.evidence_refs) == {*baseline.evidence_refs, *winner.evidence_refs}
    assert {row.candidate_id: row.reasons for row in result.rejected} == {
        unsafe.candidate_id: ("safety-gate-failed",),
        unknown.candidate_id: (
            "missing-quality",
            "missing-resource-measurements",
            "missing-safety-verdict",
        ),
        regressions.candidate_id: (
            "quality-below-minimum",
            "latency-limit-exceeded",
            "token-limit-exceeded",
        ),
        without_evidence.candidate_id: ("missing-evidence",),
        costly.candidate_id: ("cost-limit-exceeded",),
        unreliable.candidate_id: ("reliability-below-minimum",),
    }


@pytest.mark.parametrize(
    ("profile", "winner"),
    [
        ("quality-first", "accurate"),
        ("cost-constrained", "cheap"),
        ("latency-constrained", "fast"),
        ("balanced", "baseline"),
    ],
)
def test_profiles_make_explicit_tradeoffs(
    profile: SelectionProfile, winner: str
) -> None:
    baseline = _measurement("baseline")
    alternatives = (
        _measurement("accurate", quality=0.98, cost_usd="2.5"),
        _measurement("cheap", cost_usd="1", latency_ms=40, quality=0.89),
        _measurement("fast", cost_usd="3", latency_ms=8),
    )
    result = select_candidate(baseline, alternatives, _policy(profile=profile))

    assert result.candidate_id == _digest(winner)
    assert result.action == (
        "preserve-baseline" if winner == "baseline" else "recommend"
    )
    assert set(result.pareto_ids) == {
        baseline.candidate_id,
        *(row.candidate_id for row in alternatives),
    }


def test_dominated_rows_and_equal_alternatives_get_deterministic_explanations() -> None:
    baseline = _measurement("baseline")
    left = _measurement("left", cost_usd="1")
    right = _measurement("right", cost_usd="1")
    worse = _measurement("worse", cost_usd="3")

    result = select_candidate(baseline, (right, worse, left), _policy())
    assert result.pareto_ids == tuple(sorted((left.candidate_id, right.candidate_id)))
    assert result.candidate_id == result.pareto_ids[0]
    assert {row.candidate_id: row.reasons for row in result.rejected} == {
        result.pareto_ids[1]: ("lower-policy-priority",),
        worse.candidate_id: ("dominated",),
    }

    same = _measurement("same")
    equivalent = select_candidate(baseline, (same,), _policy())
    assert equivalent.action == "preserve-baseline"
    assert equivalent.candidate_id == baseline.candidate_id
    assert equivalent.rejected[0].reasons == ("no-policy-improvement",)


def test_conflicts_cannot_be_ranked_and_agreement_retains_both_refs() -> None:
    baseline = _measurement("baseline")
    one = _measurement("one", cost_usd="0.1")
    conflicting = _measurement(
        "one", cost_usd="0.2", evidence_refs=(_digest("contradiction"),)
    )
    other = _measurement("other", cost_usd="1")
    corroborating = _measurement(
        "other", cost_usd="1.0", evidence_refs=(_digest("corroboration"),)
    )

    result = select_candidate(
        baseline, (one, other, conflicting, corroborating), _policy()
    )

    assert result.candidate_id == other.candidate_id
    assert set(result.evidence_refs) == {
        *baseline.evidence_refs,
        *other.evidence_refs,
        *corroborating.evidence_refs,
    }
    assert result.rejected[0].candidate_id == one.candidate_id
    assert result.rejected[0].reasons == ("conflicting-measurements",)
    assert set(result.rejected[0].evidence_refs) == {
        *one.evidence_refs,
        *conflicting.evidence_refs,
    }


def test_baseline_without_complete_evidence_abstains() -> None:
    baseline = _measurement("baseline", cost_usd=None)
    eligible = _measurement("eligible", cost_usd="0")
    result = select_candidate(baseline, (eligible,), _policy())

    assert result.action == "abstain"
    assert result.reason == "baseline-evidence-unavailable"
    assert result.candidate_id is None
    assert result.pareto_ids == (eligible.candidate_id,)
    assert {row.candidate_id: row.reasons for row in result.rejected} == {
        baseline.candidate_id: ("missing-resource-measurements",),
        eligible.candidate_id: ("baseline-evidence-unavailable",),
    }


def test_measured_baseline_failure_allows_eligible_recommendation_or_abstention() -> (
    None
):
    baseline = _measurement("baseline", safety_passed=False)
    eligible = _measurement("eligible", cost_usd="3", latency_ms=40)
    result = select_candidate(baseline, (eligible,), _policy())
    assert (result.action, result.reason, result.candidate_id) == (
        "recommend",
        "baseline-policy-failure",
        eligible.candidate_id,
    )
    assert result.rejected[0].candidate_id == baseline.candidate_id
    assert result.rejected[0].reasons == ("safety-gate-failed",)

    none = select_candidate(baseline, (), _policy())
    assert (none.action, none.reason, none.candidate_id) == (
        "abstain",
        "no-eligible-configuration",
        None,
    )


def test_invalid_instances_are_revalidated_at_selection() -> None:
    baseline = _measurement("baseline")
    candidate = _measurement("candidate").model_copy(update={"safety_passed": 1})
    with pytest.raises(ValidationError, match="safety_passed"):
        select_candidate(baseline, (candidate,), _policy())
    with pytest.raises(ValidationError, match="candidate_id"):
        select_candidate(
            baseline.model_copy(update={"candidate_id": "unexpected"}), (), _policy()
        )
    with pytest.raises(ValidationError, match="min_quality"):
        select_candidate(
            baseline, (), _policy().model_copy(update={"min_quality": None})
        )
