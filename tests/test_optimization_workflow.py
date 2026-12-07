import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from agent_optimizer_lab.contracts import ExecutionResult, JsonValue, MetricResult
from agent_optimizer_lab.optimization.candidates import (
    CandidateProposal,
    GenerationContext,
)
from agent_optimizer_lab.optimization.demo import (
    _demo,
    _FixtureGenerator,
    _LocalAdapter,
    main,
)
from agent_optimizer_lab.optimization.workflow import (
    CaseObservation,
    InterruptedOptimizationError,
    OptimizationLimits,
)


class _RecordingGenerator(_FixtureGenerator):
    def __init__(self) -> None:
        self.contexts: list[GenerationContext] = []

    def generate(
        self, context: GenerationContext, *, limit: int
    ) -> tuple[CandidateProposal, ...]:
        self.contexts.append(context)
        return super().generate(context, limit=limit)


class _NeverGenerate:
    def generate(
        self, context: GenerationContext, *, limit: int
    ) -> tuple[CandidateProposal, ...]:
        pytest.fail("the run must not generate candidates")


def test_two_generations_store_positive_and_negative_evidence(tmp_path: Path) -> None:
    demo = _demo(tmp_path, "two-generations")
    generator = _RecordingGenerator()

    report = demo.run(generator)

    assert report.selection.action == "recommend"
    assert report.generations == 2
    assert report.stop_reason == "generation-limit"
    assert report.resources.attempts == report.resources.model_calls == 8
    assert report.resources.tool_calls == 0
    assert report.resources.cost_usd == Decimal("0.008")
    selected = next(
        row.candidate
        for row in report.evaluations
        if row.candidate.candidate_id == report.selection.candidate_id
    )
    assert selected.strategy_id == "minimal"
    first, second = generator.contexts
    assert first.parent_strategy_id == "standard"
    assert "cost-above-limit" in first.diagnosis_categories
    assert second.parent_strategy_id == "compact"
    assert second.parent_candidate_id
    assert second.evidence_refs
    for experiment_id, version in second.evidence_refs:
        record = demo.memory.get(experiment_id, version)
        assert record is not None and record.source == "synthetic"
    records = {record.strategy_id: record for record in demo.memory.find()}
    assert records["compact"].outcome == "PASS"
    assert records["over-pruned"].outcome == "FAIL"
    assert records["minimal"].outcome == "PASS"
    assert {item.reason for item in report.rejections} >= {
        "duplicate-configuration",
        "unknown-configuration",
    }
    assert report.development_tests
    assert all(
        proposal.split == "development" and not proposal.independent_validation
        for proposal in report.development_tests
    )
    assert '"expected_output"' not in report.model_dump_json()
    assert '"normalized"' not in report.model_dump_json()
    snapshot = demo.journal.get(demo.plan.run_id)
    assert snapshot is not None and snapshot.status == "finished"
    assert len(snapshot.attempts) == 8
    assert all(attempt.status == "settled" for attempt in snapshot.attempts)
    assert '"expected_output"' not in snapshot.model_dump_json()


def test_resume_completed_report_without_dispatch(tmp_path: Path) -> None:
    original = _demo(tmp_path, "replay")
    completed = original.run()
    snapshot = original.journal.get(original.plan.run_id)
    evidence = original.memory.find()
    restarted = _demo(tmp_path, "replay")

    replayed = restarted.run(_NeverGenerate())

    assert replayed == completed
    assert restarted.journal.get(restarted.plan.run_id) == snapshot
    assert restarted.memory.find() == evidence


def test_refuses_cost_reservation_before_dispatch(tmp_path: Path) -> None:
    demo = _demo(tmp_path, "budget")
    limits = OptimizationLimits.model_validate(
        {**demo.plan.limits.model_dump(), "max_cost_usd": Decimal("0.0009")}
    )
    demo = replace(demo, plan=demo.plan.model_copy(update={"limits": limits}))

    report = demo.run(_NeverGenerate())

    assert report.selection.action == "abstain"
    assert report.stop_reason == "budget-exhausted"
    assert report.resources.attempts == 0
    snapshot = demo.journal.get(demo.plan.run_id)
    assert snapshot is not None and not snapshot.attempts


@pytest.mark.parametrize(
    ("limit", "reason"),
    [("max_attempts", "attempt-limit"), ("max_model_calls", "model-call-limit")],
)
def test_stops_before_exceeding_dispatch_caps(
    tmp_path: Path,
    limit: str,
    reason: str,
) -> None:
    demo = _demo(tmp_path, "dispatch-cap")
    limits = OptimizationLimits.model_validate(
        {**demo.plan.limits.model_dump(), limit: 1}
    )
    demo = replace(demo, plan=demo.plan.model_copy(update={"limits": limits}))

    report = demo.run(_NeverGenerate())

    assert report.stop_reason == reason
    assert report.baseline.completed_cases == 1
    assert report.selection.action == "abstain"
    assert report.resources.attempts == 1
    snapshot = demo.journal.get(demo.plan.run_id)
    assert snapshot is not None and len(snapshot.attempts) == 1


def test_partial_observations_leave_suite_metrics_unknown(tmp_path: Path) -> None:
    demo = _demo(tmp_path, "partial-suite")
    limits = OptimizationLimits.model_validate(
        {**demo.plan.limits.model_dump(), "max_cost_usd": Decimal("0.001")}
    )
    demo = replace(demo, plan=demo.plan.model_copy(update={"limits": limits}))

    report = demo.run(_NeverGenerate())

    assert report.stop_reason == "budget-exhausted"
    assert report.baseline.evidence_id is not None
    record = demo.memory.get(report.baseline.evidence_id, 1)
    assert record is not None and record.outcome == "INCONCLUSIVE"
    assert record.metrics.evaluated == record.metrics.passed == 1
    assert record.metrics.cost_usd is None
    assert record.metrics.input_tokens is None
    assert record.metrics.output_tokens is None
    assert record.metrics.mean_latency_ms is None
    snapshot = demo.journal.get(demo.plan.run_id)
    assert snapshot is not None and len(snapshot.attempts) == 1
    observation = CaseObservation.model_validate(snapshot.attempts[0].observation)
    assert observation.metrics.cost_usd is not None
    assert observation.metrics.input_tokens is not None
    assert observation.metrics.latency_ms is not None


def test_cancellation_precedes_dispatch(tmp_path: Path) -> None:
    demo = _demo(tmp_path, "cancelled")

    report = demo.run(_NeverGenerate(), cancelled=lambda: True)

    assert report.stop_reason == "cancelled"
    snapshot = demo.journal.get(demo.plan.run_id)
    assert snapshot is not None and not snapshot.attempts


class _StopDispatch(BaseException):
    pass


class _InterruptedAdapter(_LocalAdapter):
    def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
        raise _StopDispatch


def test_interrupted_attempt_remains_pending_without_redispatch(tmp_path: Path) -> None:
    demo = _demo(tmp_path, "interrupted")
    baseline, *others = demo.strategies
    demo = replace(
        demo, strategies=(replace(baseline, executor=_InterruptedAdapter()), *others)
    )

    with pytest.raises(_StopDispatch):
        demo.run(_NeverGenerate())

    restarted = _demo(tmp_path, "interrupted")
    snapshot = restarted.journal.get(demo.plan.run_id)
    assert snapshot is not None and snapshot.status == "active"
    assert len(snapshot.attempts) == 1
    attempt = snapshot.attempts[0]
    assert attempt.status == "pending" and attempt.observation is None
    assert attempt.reservation_usd == Decimal("0.001")
    with pytest.raises(InterruptedOptimizationError):
        restarted.run(_NeverGenerate())
    assert restarted.journal.get(demo.plan.run_id) == snapshot
    assert restarted.memory.find() == ()


class _MissingTelemetry(_LocalAdapter):
    def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
        result = super().execute(case_id=case_id, input_data=input_data)
        metrics = MetricResult.model_validate(
            {**result.metrics.model_dump(), "input_tokens": None}
        )
        return result.model_copy(update={"metrics": metrics})


def test_missing_baseline_telemetry_abstains(tmp_path: Path) -> None:
    demo = _demo(tmp_path, "missing-telemetry")
    baseline, *others = demo.strategies
    demo = replace(
        demo, strategies=(replace(baseline, executor=_MissingTelemetry()), *others)
    )

    report = demo.run()

    assert report.selection.action == "abstain"
    assert report.selection.reason == "baseline-evidence-unavailable"
    assert "missing-resource-measurements" in {
        reason for row in report.selection.rejected for reason in row.reasons
    }


def test_case_gold_is_bound_before_dispatch(tmp_path: Path) -> None:
    demo = _demo(tmp_path, "changed-gold")
    first, second = demo.cases
    changed = first.model_copy(update={"expected_output": {"normalized": "changed"}})

    with pytest.raises(ValueError, match="bound dataset digest"):
        replace(demo, cases=(changed, second)).run(_NeverGenerate())

    assert demo.journal.get(demo.plan.run_id) is None


def test_held_out_scope_is_refused_even_if_control_policy_allows_it(
    tmp_path: Path,
) -> None:
    demo = _demo(tmp_path, "held-out")
    task = demo.plan.task.model_copy(update={"scope": "held-out"})
    demo = replace(
        demo,
        plan=demo.plan.model_copy(update={"task": task}),
        policy=demo.policy.model_copy(update={"scopes": frozenset({"held-out"})}),
    )

    with pytest.raises(ValueError, match="requires the development scope"):
        demo.run(_NeverGenerate())

    assert demo.journal.get(demo.plan.run_id) is None
    assert demo.memory.find() == ()


class _MalformedGenerator:
    def generate(
        self, context: GenerationContext, *, limit: int
    ) -> tuple[CandidateProposal, ...]:
        return (
            CandidateProposal.model_construct(
                strategy_id="compact", generator_id="invalid", hypothesis=""
            ),
        )


def test_unvalidated_candidate_cannot_dispatch(tmp_path: Path) -> None:
    demo = _demo(tmp_path, "malformed")

    report = demo.run(_MalformedGenerator())

    assert report.rejections[0].reason == "invalid-proposal"
    assert report.evaluations == ()
    assert report.resources.attempts == len(demo.cases)


def test_cli_prints_the_same_report_after_reopening_state(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--state-dir", str(tmp_path), "--run-id", "demo-exercise"]
    assert main(args) == 0
    first = json.loads(capsys.readouterr().out)
    assert main(args) == 0
    second = json.loads(capsys.readouterr().out)

    assert first == second
    assert first["selection"]["action"] == "recommend"
