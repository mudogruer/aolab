from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from agent_optimizer_lab.contracts import (
    CaseRunResult,
    EvaluationResult,
    ExecutionResult,
    MetricResult,
)
from agent_optimizer_lab.memory import EvidenceScope
from agent_optimizer_lab.optimization.diagnosis import (
    DevelopmentTestProposal,
    DiagnosisLimits,
    DiagnosticFact,
    diagnose_case,
    diagnose_observation,
    propose_development_tests,
)
from agent_optimizer_lab.research.lifecycle import EvidenceTarget, StrategyIdentity
from agent_optimizer_lab.research.replay import (
    Alternative,
    Corpus,
    CorpusCustody,
    Observation,
    Opportunity,
)

_AT = datetime(2026, 7, 1, tzinfo=UTC)
_CASE = "private-case-id"


def _run(metrics: MetricResult, *, output: str = "private-output") -> CaseRunResult:
    return CaseRunResult(
        execution=ExecutionResult(
            case_id=_CASE, status="success", output=output, metrics=metrics
        ),
        evaluation=EvaluationResult(
            case_id=_CASE, passed=False, score=0.25, reason="private-evaluation-reason"
        ),
    )


def test_independent_verdict_and_limits_keep_missing_and_zero_distinct() -> None:
    diagnostics = diagnose_case(
        _run(
            MetricResult(model_calls=2, tool_calls=0, input_tokens=12, cost_usd="0.1")
        ),
        split="development",
        limits=DiagnosisLimits(
            min_quality=0.5,
            max_model_calls=1,
            max_tool_calls=0,
            max_input_tokens=10,
            max_latency_ms=1.0,
            max_cost_usd="0.099999999999999999999",
        ),
    )
    by_category = {item.category: item for item in diagnostics}
    assert set(by_category) == {
        "evaluator-rejected-output",
        "quality-below-floor",
        "excessive-model-calls",
        "excessive-token-consumption",
        "cost-above-limit",
        "incomplete-telemetry",
    }
    assert by_category["quality-below-floor"].observed == 0.25
    assert by_category["excessive-model-calls"].observed == 2
    assert by_category["cost-above-limit"].observed == Decimal("0.1")
    assert by_category["cost-above-limit"].limit == Decimal("0.099999999999999999999")
    missing = by_category["incomplete-telemetry"]
    assert (missing.metric, missing.observed, missing.limit, missing.certainty) == (
        "latency_ms",
        None,
        1.0,
        "uncertain",
    )


def test_case_projections_exclude_protected_contents_even_from_identity() -> None:
    limits = DiagnosisLimits()
    first = diagnose_case(_run(MetricResult()), split="development", limits=limits)
    second = diagnose_case(
        _run(MetricResult(), output="other-private-output"),
        split="development",
        limits=limits,
    )
    assert first == second
    [diagnosis] = first
    assert "private" not in diagnosis.model_dump_json()
    assert diagnosis.basis == "evaluator-verdict"
    timed_out = CaseRunResult(
        execution=ExecutionResult(
            case_id=_CASE,
            status="timeout",
            error_message="private-provider-message",
            metrics=MetricResult(),
        )
    )
    [failure] = diagnose_case(timed_out, split="development", limits=limits)
    assert failure.category == "execution-failure"
    assert "private" not in failure.model_dump_json()


def test_typed_independent_checks_preserve_conflict_and_uncertainty() -> None:
    facts = (
        DiagnosticFact(
            category="context-evidence-loss",
            evidence_sha256="b" * 64,
            outcome="present",
        ),
        DiagnosticFact(
            category="context-evidence-loss", evidence_sha256="a" * 64, outcome="absent"
        ),
        DiagnosticFact(
            category="uncertain-billing", evidence_sha256="c" * 64, outcome="uncertain"
        ),
        DiagnosticFact(
            category="provider-incompatibility",
            evidence_sha256="d" * 64,
            outcome="absent",
        ),
        DiagnosticFact(
            category="cache-related-cost-regression",
            evidence_sha256="e" * 64,
            outcome="present",
        ),
    )
    run = _run(MetricResult())
    diagnostics = diagnose_case(
        run, split="development", limits=DiagnosisLimits(), facts=facts
    )
    assert (
        diagnose_case(
            run, split="development", limits=DiagnosisLimits(), facts=facts[::-1]
        )
        == diagnostics
    )
    by_category = {item.category: item for item in diagnostics}
    assert "provider-incompatibility" not in by_category
    assert by_category["cache-related-cost-regression"].certainty == "observed"
    assert by_category["context-evidence-loss"].certainty == "conflicting"
    assert by_category["context-evidence-loss"].supporting_sha256 == (
        "a" * 64,
        "b" * 64,
    )
    assert by_category["uncertain-billing"].certainty == "uncertain"
    proposals = propose_development_tests(diagnostics, max_proposals=10)
    assert {proposal.category for proposal in proposals} == {
        "cache-related-cost-regression",
        "evaluator-rejected-output",
        "uncertain-billing",
    }
    assert "e" * 64 in proposals[0].evidence_sha256


def _corpus() -> tuple[Corpus, StrategyIdentity]:
    strategy = StrategyIdentity(
        strategy_id="candidate", version="v1", configuration_sha256="a" * 64
    )
    target = EvidenceTarget(
        strategy=strategy,
        scope=EvidenceScope(
            task_family="fixture",
            dataset_id="fixture",
            dataset_revision="v1",
            dataset_sha256="b" * 64,
            scope="offline",
            configuration_sha256="a" * 64,
        ),
        evaluator_sha256="c" * 64,
    )
    return (
        Corpus(
            study_id="fixture",
            source="synthetic",
            opportunities=(
                Opportunity(
                    opportunity_id="held-out-fixture",
                    case_sha256="d" * 64,
                    split="held-out",
                    decision_at=_AT,
                    alternatives=(Alternative(target=target, reserved_cost_usd="0"),),
                ),
            ),
            observations=(
                Observation(
                    opportunity_id="held-out-fixture",
                    action=strategy,
                    source="synthetic",
                    observed_at=_AT + timedelta(hours=1),
                    available_at=_AT + timedelta(hours=2),
                    quality=0.25,
                ),
            ),
        ),
        strategy,
    )


def test_replay_custody_requires_matching_release_and_keeps_held_out_separate() -> None:
    corpus, action = _corpus()
    custody = CorpusCustody(corpus)

    def check(corpus: Corpus, at: datetime) -> tuple[object, ...]:
        return diagnose_observation(
            corpus,
            custody=custody,
            opportunity_id="held-out-fixture",
            action=action,
            at=at,
            limits=DiagnosisLimits(min_quality=0.5),
        )

    released = _AT + timedelta(hours=2)
    assert check(corpus, _AT + timedelta(hours=1)) == ()
    with pytest.raises(ValueError, match="differs from the host source manifest"):
        check(corpus.model_copy(update={"observations": ()}), released)
    diagnoses = diagnose_observation(
        corpus,
        custody=custody,
        opportunity_id="held-out-fixture",
        action=action,
        at=released,
        limits=DiagnosisLimits(min_quality=0.5),
    )
    [diagnosis] = diagnoses
    assert diagnosis.evidence_sha256 == corpus.observations[0].digest
    assert diagnosis.source == "synthetic"
    assert diagnosis.split == "held-out"
    assert propose_development_tests(diagnoses, max_proposals=2) == ()


def test_development_proposals_are_bounded_distinct_and_stable() -> None:
    limits = DiagnosisLimits(max_model_calls=1)
    first = diagnose_case(
        _run(MetricResult(model_calls=2)), split="development", limits=limits
    )
    second = diagnose_case(
        _run(MetricResult(model_calls=3)), split="development", limits=limits
    )
    held_out = diagnose_case(
        _run(MetricResult(model_calls=4)), split="held-out", limits=limits
    )
    items = (*first, *second, *first, *held_out)
    [proposed] = propose_development_tests(items, max_proposals=1)
    assert propose_development_tests(items[::-1], max_proposals=1) == (proposed,)
    assert proposed.independent_validation is False
    assert proposed.split == "development"
    assert len(proposed.evidence_sha256) == 2
    assert held_out[0].evidence_sha256 not in proposed.evidence_sha256
    assert propose_development_tests(items, max_proposals=0) == ()
    [next_proposal] = propose_development_tests(
        items, max_proposals=1, existing=(proposed,)
    )
    assert next_proposal.proposal_sha256 != proposed.proposal_sha256
    assert "private" not in proposed.model_dump_json()
    with pytest.raises(ValueError, match="registered category"):
        DevelopmentTestProposal.model_validate(
            proposed.model_copy(update={"objective": "private data"})
        )
