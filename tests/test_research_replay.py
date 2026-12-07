"""Regression tests for offline replay, H007 and H008 research protocols."""

import hashlib
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent_optimizer_lab.memory import (
    EvidenceSignal,
    ExperimentRecord,
    SQLiteExperimentMemory,
)
from agent_optimizer_lab.research.demo import (
    ECONOMICAL,
    EXPLORATORY,
    FRESHNESS,
    LIMITS,
    STANDARD,
    START,
    FixedPolicy,
    corpus_fixture,
    demonstrate,
    main,
    study_fixture,
)
from agent_optimizer_lab.research.h007 import EpisodePlan, run_h007
from agent_optimizer_lab.research.h008 import DecisionStudyPlan, run_h008, score_advice
from agent_optimizer_lab.research.lifecycle import (
    EvidenceEntry,
    History,
    IntegrityCheck,
    Receipt,
    StudyMembership,
)
from agent_optimizer_lab.research.replay import (
    Corpus,
    CorpusCustody,
    Decision,
    Observation,
    Opportunity,
    ReplayPlan,
    compare_policies,
)
from agent_optimizer_lab.research.retrieval import EvidenceCustody, record_ref


@pytest.mark.parametrize(
    ("candidate", "observed", "missing", "abstained"),
    [
        (STANDARD, 4, 0, 0),
        (EXPLORATORY, 0, 1, 3),
    ],
)
def test_replay_pairs_only_observed_choices(candidate, observed, missing, abstained):
    corpus = corpus_fixture()
    plan = ReplayPlan(
        baseline_id="A-v1", candidate_id="B-v1", split="held-out", constraints=LIMITS
    )
    result = compare_policies(
        corpus,
        plan,
        baseline=FixedPolicy(ECONOMICAL.action),
        candidate=FixedPolicy(candidate.action),
    )
    assert len(result.baseline) == len(result.candidate) == 4
    assert result.paired_observed == result.paired_quality_observed == observed
    assert result.candidate_summary.missing_outcomes == missing
    assert result.candidate_summary.abstentions == abstained
    if missing:
        assert result.paired_mean_quality_delta is None
        assert result.candidate[1].observation is None
        assert result.candidate[1].status == "unavailable"
        assert result.candidate_summary.observed_cost_usd is None
        assert result.assessment == "partially-observed"
    else:
        assert result.assessment == "fully-observed-paired"
        assert result.paired_cost_delta_usd == Decimal("0.8")
        assert result.paired_mean_latency_delta_ms == 15
        assert result.paired_model_call_delta == 0
    assert result.corpus_sha256 == corpus.digest


def test_zero_metrics_survive_without_imputing_missing_fields():
    corpus = corpus_fixture()
    rows = tuple(
        row.model_copy(
            update={
                "quality": 0.0,
                "usage": row.usage.model_copy(
                    update={
                        "latency_ms": None,
                        "cost_usd": Decimal(0),
                        "model_calls": 0,
                    }
                ),
            }
        )
        if row.action == STANDARD.action
        else row
        for row in corpus.observations
    )
    corpus = corpus.model_copy(update={"observations": rows})
    result = compare_policies(
        corpus,
        ReplayPlan(
            baseline_id="A", candidate_id="B", split="held-out", constraints=LIMITS
        ),
        baseline=FixedPolicy(ECONOMICAL.action),
        candidate=FixedPolicy(STANDARD.action),
    )
    assert result.paired_observed == 4
    assert result.assessment == "partially-observed"
    assert (
        result.paired_latency_observed == 0
        and result.paired_mean_latency_delta_ms is None
    )
    assert result.paired_cost_delta_usd == Decimal("-0.8")
    assert result.candidate_summary.mean_quality == 0
    assert result.candidate_summary.observed_model_calls == 0
    assert result.candidate_summary.floor_violations == 4
    assert result.candidate_summary.observed_cost_usd == Decimal(0)


@pytest.mark.parametrize("fault", ["duplicate", "provenance", "unoffered", "early"])
def test_replay_rejects_duplicate_cross_source_and_incompatible_rows(fault):
    corpus = corpus_fixture()
    row = corpus.observations[0]
    update = {
        "duplicate": {},
        "provenance": {"source": "recorded", "run_sha256": "a" * 64},
        "unoffered": {"action": EXPLORATORY.action},
        "early": {"observed_at": corpus.opportunities[0].decision_at},
    }[fault]
    with pytest.raises(ValidationError, match="incompatible, duplicate or premature"):
        Corpus.model_validate(
            corpus.model_copy(
                update={
                    "observations": (
                        *corpus.observations,
                        row.model_copy(update=update),
                    ),
                }
            )
        )
    with pytest.raises(ValidationError, match="raw run provenance"):
        Observation.model_validate(row.model_copy(update={"source": "recorded"}))


def test_replay_refuses_policy_selection_outside_visible_matched_allocation():
    class OutsidePolicy:
        def choose(self, opportunity):
            assert all(
                option.action != STANDARD.action for option in opportunity.alternatives
            )
            return Decision(action=STANDARD.action)

    corpus = corpus_fixture()
    plan = ReplayPlan(
        baseline_id="A",
        candidate_id="B",
        split="held-out",
        constraints=LIMITS.model_copy(update={"max_cost_usd": "0.3"}),
    )
    with pytest.raises(ValueError, match="outside the matched allocation"):
        compare_policies(
            corpus,
            plan,
            baseline=FixedPolicy(ECONOMICAL.action),
            candidate=OutsidePolicy(),
        )


def _episode():
    return EpisodePlan(
        split="held-out",
        constraints=LIMITS,
        freshness=FRESHNESS,
        budget_usd=Decimal("1"),
        max_experiments=3,
    )


def _study():
    return DecisionStudyPlan(
        split="held-out",
        standard=STANDARD.action,
        economical=ECONOMICAL.action,
        constraints=LIMITS,
        freshness=FRESHNESS,
    )


def test_h007_feedback_is_chronological_selected_and_arm_local(bound_study):
    corpus, feedback, custody, evidence_custody = bound_study
    inputs = {
        "feedback": feedback,
        "custody": custody,
        "evidence_custody": evidence_custody,
    }
    result = run_h007(corpus, _episode(), **inputs)
    arms = {arm.arm: arm for arm in result.arms}
    aware = arms["lifecycle"]
    assert [step.result.opportunity_id for step in aware.steps] == [
        "first",
        "second",
        "third",
        "fourth",
    ]
    assert not aware.steps[0].exposure and not aware.steps[1].exposure
    assert not aware.steps[0].exposure_sources and not aware.steps[1].exposure_sources
    assert {ref.experiment_id for ref in aware.steps[2].exposure} == {
        "first-economical",
        "second-economical",
    }
    assert aware.steps[2].result.decision.action == STANDARD.action
    assert aware.steps[2].result.status == "observed"
    third = next(
        case for case in corpus.opportunities if case.opportunity_id == "third"
    )
    assert {
        source.membership.opportunity_id for source in aware.steps[2].exposure_sources
    } == {
        "first",
        "second",
    }
    assert all(
        source.membership.split == "held-out"
        and source.available_at <= third.decision_at
        for source in aware.steps[2].exposure_sources
    )
    assert aware.steps[-1].result.status == "abstained"
    assert all(
        step.reserved_usd <= _episode().budget_usd
        for arm in result.arms
        for step in arm.steps
    )
    assert all(
        arm.summary.selections <= _episode().max_experiments for arm in result.arms
    )
    assert all(not step.exposure for step in arms["memoryless"].steps)
    assert arms["memoryless"].avoidable_failures == 2
    assert arms["memoryless"].repeated_failed_choices == 1
    assert all(not step.exposure for step in arms["positive-only"].steps)
    assert run_h007(corpus, _episode(), **inputs) == result


@pytest.fixture
def bound_study(tmp_path):
    corpus = corpus_fixture()
    feedback, evidence_custody = study_fixture(corpus, tmp_path / "study.sqlite")
    return corpus, feedback, CorpusCustody(corpus), evidence_custody


def test_h007_rejects_held_out_seed_and_premature_feedback(bound_study):
    corpus, feedback, custody, evidence_custody = bound_study
    authority = {"custody": custody, "evidence_custody": evidence_custody}
    held_out = next(item for item in feedback if item.opportunity_id == "first")
    with pytest.raises(ValueError, match="evaluated or held-out split"):
        run_h007(
            corpus, _episode(), seed=History(entries=(held_out.entry,)), **authority
        )
    early = held_out.entry.receipt.model_copy(
        update={
            "available_at": held_out.entry.receipt.observed_at,
            "checks": (),
        }
    )
    bad = held_out.model_copy(
        update={"entry": held_out.entry.model_copy(update={"receipt": early})}
    )
    with pytest.raises(ValueError, match="host release register"):
        run_h007(corpus, _episode(), feedback=(bad,), **authority)
    development = run_h007(
        corpus,
        _episode().model_copy(update={"split": "development"}),
        feedback=feedback,
        **authority,
    )
    assert all(
        step.result.opportunity_id.startswith("dev-")
        for arm in development.arms
        for step in arm.steps
    )


def test_h008_exposes_ceiling_floor_missing_oracle_and_unnecessary_routing(bound_study):
    corpus, feedback, custody, evidence_custody = bound_study
    seed = History(
        entries=tuple(
            item.entry for item in feedback if item.opportunity_id == "dev-one"
        )
    )
    study = run_h008(
        corpus,
        _study(),
        history=seed,
        custody=custody,
        evidence_custody=evidence_custody,
    )
    diagnostics = {item.opportunity_id: item for item in study.retrospective_oracle}
    assert diagnostics["second"].status == "unavailable"
    assert diagnostics["second"].best_quality is None
    assert diagnostics["second"].cheapest is None
    assert diagnostics["third"].cheapest == ECONOMICAL.action
    assert diagnostics["fourth"].status == "no-feasible-action"
    assert diagnostics["first"].cheapest == STANDARD.action
    arms = {arm.arm: arm for arm in study.arms}
    for arm_name in ("fixed-economical", "evidence-driven", "lifecycle-aware"):
        assert arms[arm_name].results[2].decision.action == ECONOMICAL.action
    assert arms["fixed-standard"].diagnostics.unnecessary_expensive_choices == 1
    assert arms["fixed-economical"].diagnostics.quality_regret_assessed == 2
    assert arms["fixed-economical"].summary.floor_violations == 3
    assert arms["fixed-standard"].summary.p95_latency_ms == 30.0
    assert arms["fixed-standard"].summary.observed_model_calls == 4


def test_h008_scores_advisory_promotions_without_treating_unknowns_as_incorrect():
    @dataclass(frozen=True)
    class Advice:
        def choose(self, opportunity: Opportunity) -> Decision:
            return Decision(
                action=EXPLORATORY.action
                if opportunity.opportunity_id == "second"
                else ECONOMICAL.action,
                proposes_promotion=True,
            )

    corpus = corpus_fixture()
    diagnostics = score_advice(corpus, _study(), Advice())
    assert diagnostics.promotion_recommendations == 4
    assert diagnostics.incorrect_promotions == 2
    assert diagnostics.promotions_unavailable == 1


def test_demo_exports_reproducible_synthetic_json_and_never_overwrites(tmp_path: Path):
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    assert main(["--output", str(first)]) == main(["--output", str(second)]) == 0
    assert first.read_bytes() == second.read_bytes()
    artifact = demonstrate()
    assert (
        artifact.source
        == artifact.replay.source
        == artifact.simulator.source
        == "synthetic"
    )
    assert [hit.signal.outcome for hit in artifact.retrieval.related] == [
        "FAIL",
        "PASS",
        "PASS",
    ]
    assert artifact.replay.candidate_summary.missing_outcomes == 1
    assert {
        candidate.candidate_id for candidate in artifact.simulator.pareto_front
    } == {"compact", "full"}
    with pytest.raises(FileExistsError):
        main(["--output", str(first)])


def _alternate_registration(
    tmp_path, original, *, signal_update=None, receipt_update=None
):
    """Test the cross-check against a mistaken release registered by a host."""
    ref = original.entry.receipt.ref
    record = SQLiteExperimentMemory(tmp_path / "study.sqlite").get(
        ref.experiment_id, ref.version
    )
    assert record is not None
    record = ExperimentRecord.model_validate(
        {**record.model_dump(), **(signal_update or {})}
    )
    receipt = original.entry.receipt.model_copy(
        update={"ref": record_ref(record), **(receipt_update or {})},
    )
    memory = SQLiteExperimentMemory(tmp_path / "wrong-register.sqlite")
    memory.insert(record)
    changed = original.model_copy(
        update={
            "entry": EvidenceEntry(
                receipt=receipt, signal=EvidenceSignal.from_record(record)
            ),
        }
    )
    return changed, EvidenceCustody(memory, receipts=(receipt,))


def test_task047_forged_feedback_cannot_change_the_h007_choice(bound_study):
    corpus, feedback, custody, evidence_custody = bound_study
    honest = run_h007(
        corpus,
        _episode(),
        feedback=feedback,
        custody=custody,
        evidence_custody=evidence_custody,
    )
    lifecycle = next(arm for arm in honest.arms if arm.arm == "lifecycle")
    assert lifecycle.steps[2].result.decision.action == STANDARD.action
    altered = tuple(
        item.model_copy(
            update={
                "entry": item.entry.model_copy(
                    update={
                        "signal": item.entry.signal.model_copy(
                            update={"outcome": "PASS"}
                        ),
                    }
                )
            }
        )
        if item.opportunity_id in {"first", "second"}
        and item.entry.signal.strategy_id == ECONOMICAL.action.strategy_id
        else item
        for item in feedback
    )
    with pytest.raises(ValueError, match="authoritative record"):
        run_h007(
            corpus,
            _episode(),
            feedback=altered,
            custody=custody,
            evidence_custody=evidence_custody,
        )
    with pytest.raises(ValueError, match="requires host custody"):
        run_h007(corpus, _episode(), feedback=feedback, custody=custody)


@pytest.mark.parametrize(
    "field", ["outcome", "cost_usd", "mean_latency_ms", "quality_lower_bound"]
)
def test_matching_feedback_identity_does_not_override_the_observed_result(
    bound_study, tmp_path, field
):
    corpus, feedback, custody, _ = bound_study
    item = next(
        x
        for x in feedback
        if x.opportunity_id == "first" and x.entry.signal.outcome == "FAIL"
    )
    if field == "outcome":
        update = {"outcome": "PASS"}
    elif field == "quality_lower_bound":
        item = next(
            x
            for x in feedback
            if x.opportunity_id == "first" and x.entry.signal.outcome == "PASS"
        )
        update = {"metrics": {**item.entry.signal.metrics.model_dump(), field: 0.99}}
    else:
        update = {"metrics": {**item.entry.signal.metrics.model_dump(), field: 0}}
    wrong, wrong_authority = _alternate_registration(
        tmp_path, item, signal_update=update
    )
    assert wrong.entry.receipt.membership == item.entry.receipt.membership
    with pytest.raises(ValueError, match="outcome or measurements differ"):
        run_h007(
            corpus,
            _episode(),
            feedback=(wrong,),
            custody=custody,
            evidence_custody=wrong_authority,
        )


@pytest.mark.parametrize(
    "attack",
    ["held-out", "missing", "relabelled", "backdated", "copied-row", "unobserved"],
)
def test_task047_both_studies_refuse_seed_with_untrustworthy_split_membership(
    bound_study,
    tmp_path,
    attack,
):
    corpus, feedback, custody, authority = bound_study
    original = next(
        item
        for item in feedback
        if item.opportunity_id == "first"
        and item.entry.signal.strategy_id == "economical"
    )
    candidate = original
    member = original.entry.receipt.membership
    assert member is not None
    reason = "evaluated or held-out split"
    if attack == "missing":
        candidate, authority = _alternate_registration(
            tmp_path,
            original,
            receipt_update={"membership": None},
        )
        reason = "unambiguous study membership"
    elif attack == "relabelled":
        candidate, authority = _alternate_registration(
            tmp_path,
            original,
            receipt_update={
                "membership": member.model_copy(
                    update={"split": "development"},
                )
            },
        )
        reason = "source split or case"
    elif attack == "backdated":
        date = START - timedelta(days=1)
        candidate, authority = _alternate_registration(
            tmp_path,
            original,
            signal_update={"observed_on": date.date()},
            receipt_update={"observed_at": date, "available_at": date, "checks": ()},
        )
        reason = "exact, chronologically available"
    elif attack == "copied-row":
        dev = next(
            case for case in corpus.opportunities if case.opportunity_id == "dev-one"
        )
        candidate, authority = _alternate_registration(
            tmp_path,
            original,
            receipt_update={
                "membership": member.model_copy(
                    update={
                        "split": dev.split,
                        "opportunity_id": dev.opportunity_id,
                        "case_sha256": dev.case_sha256,
                    },
                )
            },
        )
        reason = "exact, chronologically available"
    elif attack == "unobserved":
        second = next(
            case for case in corpus.opportunities if case.opportunity_id == "second"
        )
        absent = EXPLORATORY.target
        candidate, authority = _alternate_registration(
            tmp_path,
            original,
            signal_update={
                "scope": absent.scope,
                "strategy_id": absent.strategy.strategy_id,
            },
            receipt_update={
                "membership": member.model_copy(
                    update={
                        "opportunity_id": second.opportunity_id,
                        "case_sha256": second.case_sha256,
                    }
                )
            },
        )
        reason = "exact, chronologically available"
    seed = History(entries=(candidate.entry,))
    with pytest.raises(ValueError, match=reason):
        run_h007(
            corpus, _episode(), seed=seed, custody=custody, evidence_custody=authority
        )
    with pytest.raises(ValueError, match=reason):
        run_h008(
            corpus, _study(), history=seed, custody=custody, evidence_custody=authority
        )


def test_source_manifest_rejects_opportunity_aliases_and_split_edits(bound_study):
    corpus, feedback, custody, evidence_custody = bound_study
    held_out = next(
        case for case in corpus.opportunities if case.opportunity_id == "first"
    )
    alias = held_out.model_copy(
        update={"opportunity_id": "aliased", "split": "development"}
    )
    with pytest.raises(ValidationError, match="duplicate case identity"):
        Corpus.model_validate(
            corpus.model_copy(
                update={"opportunities": (*corpus.opportunities, alias)},
            )
        )
    changed = corpus.model_copy(
        update={
            "opportunities": tuple(
                case.model_copy(update={"split": "development"})
                if case == held_out
                else case
                for case in corpus.opportunities
            ),
        }
    )
    with pytest.raises(ValueError, match="host source manifest"):
        run_h007(
            changed,
            _episode(),
            feedback=feedback,
            custody=custody,
            evidence_custody=evidence_custody,
        )
    with pytest.raises(ValueError, match="host source manifest"):
        run_h008(changed, _study(), custody=custody)


def test_legitimate_development_seed_remains_available_in_both_studies(bound_study):
    corpus, feedback, custody, evidence_custody = bound_study
    item = next(
        x
        for x in feedback
        if x.opportunity_id == "dev-one" and x.entry.signal.strategy_id == "standard"
    )
    seed = History(entries=(item.entry,))
    authority = {"custody": custody, "evidence_custody": evidence_custody}
    episode = run_h007(corpus, _episode(), seed=seed, **authority)
    result = run_h008(corpus, _study(), history=seed, **authority)
    selected = next(arm for arm in episode.arms if arm.arm == "lifecycle").steps[0]
    assert selected.result.decision.action == STANDARD.action
    assert selected.exposure == (item.entry.receipt.ref,)
    assert selected.exposure_sources[0].membership == item.entry.receipt.membership
    arm = next(arm for arm in result.arms if arm.arm == "lifecycle-aware")
    assert arm.results[0].decision.action == STANDARD.action
    assert arm.exposure_sources[0] == selected.exposure_sources
    for run, plan, inputs in (
        (run_h007, _episode(), {"seed": seed}),
        (run_h008, _study(), {"history": seed}),
    ):
        with pytest.raises(ValueError, match="evaluated or held-out split"):
            run(
                corpus,
                plan.model_copy(update={"split": "development"}),
                **inputs,
                **authority,
            )


def _recorded_fixture(tmp_path):
    synthetic = corpus_fixture()
    raw = tmp_path / "test-run.bin"
    raw.write_bytes(b"stand-in raw run bytes for a custody contract test")
    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    recorded = Corpus.model_validate(
        synthetic.model_copy(
            update={
                "source": "recorded",
                "observations": tuple(
                    row.model_copy(update={"source": "recorded", "run_sha256": digest})
                    for row in synthetic.observations
                ),
            }
        )
    )
    return recorded, raw, digest


def test_recorded_replay_requires_an_independent_manifest_and_original_bytes(tmp_path):
    recorded, raw, digest = _recorded_fixture(tmp_path)
    with pytest.raises(ValueError, match="host corpus custody"):
        run_h008(recorded, _study())
    with pytest.raises(ValueError, match="original runs"):
        run_h008(recorded, _study(), custody=CorpusCustody(recorded))
    custody = CorpusCustody(recorded, run_paths={digest: raw})
    assert run_h008(recorded, _study(), custody=custody).source == "recorded"
    raw.write_bytes(b"substituted bytes")
    with pytest.raises(ValueError, match="digest differs"):
        run_h008(recorded, _study(), custody=custody)


def test_recorded_seed_binds_the_memory_record_to_the_exact_original_run(tmp_path):
    # Stand-in unit data exercises the recorded contracts without real research claims.
    corpus, raw, digest = _recorded_fixture(tmp_path)
    case = next(
        case for case in corpus.opportunities if case.opportunity_id == "dev-one"
    )
    row = next(
        row
        for row in corpus.observations
        if row.opportunity_id == case.opportunity_id and row.action == STANDARD.action
    )
    custody = CorpusCustody(corpus, run_paths={digest: raw})
    registered = SQLiteExperimentMemory(tmp_path / "registered.sqlite")
    for version, record_run in enumerate((digest, "f" * 64), start=1):
        record = ExperimentRecord.model_validate(
            {
                "experiment_id": "custody-contract-unit",
                "version": version,
                "observed_on": row.observed_at.date(),
                "hypothesis": "Stand-in for the recorded custody contract.",
                "scope": STANDARD.target.scope,
                "strategy_id": STANDARD.action.strategy_id,
                "strategy_version": STANDARD.action.version,
                "baseline_strategy_id": ECONOMICAL.action.strategy_id,
                "evaluation_protocol_id": "fixture-evaluator",
                "evaluation_protocol_sha256": STANDARD.target.evaluator_sha256,
                "metrics": {
                    "evaluated": 1,
                    "passed": 1,
                    "cost_usd": row.usage.cost_usd,
                    "mean_latency_ms": row.usage.latency_ms,
                },
                "outcome": "PASS",
                "source": "empirical",
                "strength": "limited",
                "owner_approval": "approved",
                "artifacts": [
                    {
                        "artifact_id": "run",
                        "role": "run",
                        "sha256": record_run,
                        "availability": "verified",
                    }
                ],
            }
        )
        receipt = Receipt(
            ref=record_ref(record),
            observed_at=row.observed_at,
            available_at=row.available_at,
            checks=(IntegrityCheck(checked_at=row.available_at, status="verified"),),
            membership=StudyMembership(
                study_id=corpus.study_id,
                split=case.split,
                opportunity_id=case.opportunity_id,
                case_sha256=case.case_sha256,
                observation_sha256=row.digest,
                run_sha256=digest,
            ),
        )
        registered.insert(record)
        evidence_custody = EvidenceCustody(
            registered,
            receipts=(receipt,),
            artifact_paths={receipt.ref: {"run": raw}},
        )
        seed = History(
            entries=(
                EvidenceEntry(
                    receipt=receipt, signal=EvidenceSignal.from_record(record)
                ),
            )
        )
        if version == 1:
            result = run_h008(
                corpus,
                _study(),
                history=seed,
                custody=custody,
                evidence_custody=evidence_custody,
            )
            arm = next(arm for arm in result.arms if arm.arm == "lifecycle-aware")
            assert arm.results[0].decision.action == STANDARD.action
            assert arm.exposure_sources[0][0].membership.run_sha256 == digest
        else:
            with pytest.raises(ValueError, match="study run differs"):
                run_h008(
                    corpus,
                    _study(),
                    history=seed,
                    custody=custody,
                    evidence_custody=evidence_custody,
                )


def _fixed_pair(study):
    return next(
        p
        for p in study.paired_comparisons
        if p.baseline == "fixed-standard" and p.candidate == "fixed-economical"
    )


def test_h008_emits_all_policy_pairs_and_counts_ceiling_ties_and_floor_transitions():
    study = run_h008(corpus_fixture(), _study())
    assert len({(p.baseline, p.candidate) for p in study.paired_comparisons}) == 10
    pair = _fixed_pair(study)
    assert (
        pair.shared_opportunities
        == pair.paired_observed
        == pair.paired_quality_observed
        == 4
    )
    assert (pair.quality_improvements, pair.quality_regressions, pair.quality_ties) == (
        1,
        2,
        1,
    )
    assert (pair.floor_improvements, pair.floor_regressions) == (0, 2)
    assert pair.paired_mean_quality_delta == pytest.approx(-0.2625)
    assert (
        pair.paired_cost_observed
        == pair.paired_latency_observed
        == pair.paired_calls_observed
        == 4
    )
    assert pair.paired_cost_delta_usd == Decimal("-0.8")
    assert pair.paired_mean_latency_delta_ms == -15
    assert pair.paired_model_call_delta == 0
    assert pair.assessment == "fully-observed-paired"


def test_h008_keeps_metric_coverage_zero_measurements_and_missing_outcomes_distinct():
    corpus = corpus_fixture()
    opportunities = tuple(
        case.model_copy(update={"alternatives": (ECONOMICAL,)})
        if case.opportunity_id == "fourth"
        else case
        for case in corpus.opportunities
    )
    observations = []
    for row in corpus.observations:
        slot = (row.opportunity_id, row.action)
        if slot in {("first", ECONOMICAL.action), ("fourth", STANDARD.action)}:
            continue
        if slot == ("second", STANDARD.action):
            row = row.model_copy(
                update={
                    "quality": None,
                    "usage": row.usage.model_copy(
                        update={
                            "latency_ms": None,
                            "model_calls": None,
                        },
                    ),
                }
            )
        if slot == ("third", ECONOMICAL.action):
            row = row.model_copy(
                update={
                    "quality": 0,
                    "usage": row.usage.model_copy(
                        update={"cost_usd": "0", "latency_ms": 0, "model_calls": 0},
                    ),
                }
            )
        observations.append(row)
    study = run_h008(
        corpus.model_copy(
            update={
                "opportunities": opportunities,
                "observations": tuple(observations),
            },
        ),
        _study(),
    )
    pair = _fixed_pair(study)
    assert (pair.shared_opportunities, pair.paired_observed) == (4, 2)
    assert (pair.baseline_abstentions, pair.candidate_abstentions) == (1, 0)
    assert (pair.baseline_unavailable, pair.candidate_unavailable) == (0, 1)
    assert pair.paired_quality_observed == 1
    assert pair.paired_cost_observed == 2
    assert pair.paired_latency_observed == pair.paired_calls_observed == 1
    assert pair.paired_mean_quality_delta == pytest.approx(-0.95)
    assert pair.paired_cost_delta_usd == Decimal("-0.6")
    assert pair.paired_mean_latency_delta_ms == -30
    assert pair.paired_model_call_delta == -1
    assert pair.assessment == "partially-observed"
