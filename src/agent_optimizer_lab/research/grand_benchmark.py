"""Plan and verify paired benchmark runs without contacting inference providers."""

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal, Self

from pydantic import Field, TypeAdapter, ValidationError, model_validator

from agent_optimizer_lab.comparison import compare
from agent_optimizer_lab.contracts import (
    BenchmarkCase,
    CaseRunResult,
    ComparisonReport,
    CostUsd,
    Count,
    EvaluationResult,
    ExecutionResult,
    JsonValue,
    MetricResult,
    UnitScore,
)
from agent_optimizer_lab.control import input_digest
from agent_optimizer_lab.datasets.catalog import (
    BenchmarkManifest,
    BenchmarkRegistry,
    BenchmarkVerification,
    default_benchmark_registry,
)
from agent_optimizer_lab.evaluators import ExactMatchEvaluator
from agent_optimizer_lab.optimization.journal import (
    JournalRun,
    OptimizationJournalError,
    SQLiteOptimizationJournal,
)
from agent_optimizer_lab.research import (
    Digest,
    PublicId,
    ResearchModel,
    _add_reservation,
)
from agent_optimizer_lab.research.lifecycle import StrategyIdentity
from agent_optimizer_lab.research.replay import (
    Corpus,
    CorpusCustody,
    Observation,
    Playback,
    Split,
)
from agent_optimizer_lab.runner import BenchmarkRunner
from agent_optimizer_lab.workflow import exact_match_policy_digest

type Lane = Literal["synthetic", "retrospective", "prospective"]
type PositiveCount = Annotated[Count, Field(gt=0)]
type Role = Literal["standard", "economical", "candidate"]


class CaseIdentity(ResearchModel):
    case_id: PublicId
    task_family: PublicId
    case_sha256: Digest


class Arm(ResearchModel):
    """One immutable model, configuration and per-case resource quote."""

    role: Role
    strategy: StrategyIdentity
    provider_id: PublicId
    model_id: PublicId
    max_input_tokens: Count
    max_output_tokens: Count
    max_model_calls: Count
    max_tool_calls: Count
    reservation_usd: CostUsd | None
    price_card_sha256: Digest | None = None

    @property
    def arm_id(self) -> str:
        return self.strategy.strategy_id

    @model_validator(mode="after")
    def _identity(self) -> Self:
        TypeAdapter(PublicId).validate_python(self.arm_id)
        return self


class Acceptance(ResearchModel):
    min_quality: UnitScore = 0.8
    max_regressions: Count = 0
    min_cost_reduction: UnitScore = 0.05


class Reservation(ResearchModel):
    observations: Count
    model_calls: Count
    tool_calls: Count
    input_tokens: Count
    output_tokens: Count
    cost_usd: CostUsd | None


class ScheduleRow(ResearchModel):
    index: PositiveCount
    case_id: PublicId
    arm_id: PublicId

    @property
    def attempt_id(self) -> str:
        identity = f"{self.index}.{self.case_id}.{self.arm_id}"
        if len(identity) <= 128:
            return identity
        return f"{self.index}.{input_digest([self.case_id, self.arm_id])}"


class GrandPlan(ResearchModel):
    """Pinned data, arms, acceptance criteria and deterministic paired order."""

    version: Literal[1] = 1
    lane: Lane
    source_sha256: Digest
    evaluator_sha256: Digest
    cases: tuple[CaseIdentity, ...] = Field(min_length=1, max_length=1_000)
    arms: tuple[Arm, ...] = Field(min_length=3, max_length=12)
    acceptance: Acceptance = Field(default_factory=Acceptance)
    max_observations: PositiveCount = 12_000
    max_cost_usd: CostUsd | None = None
    manifest: BenchmarkManifest | None = None
    verification: BenchmarkVerification | None = None
    replay_split: Split | None = None

    @model_validator(mode="after")
    def _validate_protocol(self) -> Self:
        if len({case.case_id for case in self.cases}) != len(self.cases):
            raise ValueError("case IDs must be distinct")
        if len({arm.arm_id for arm in self.arms}) != len(self.arms):
            raise ValueError("arm IDs must be distinct")
        roles = tuple(arm.role for arm in self.arms)
        if (
            roles.count("standard") != 1
            or roles.count("economical") != 1
            or "candidate" not in roles
        ):
            raise ValueError("the matrix needs standard, economical and candidate arms")
        if (self.lane == "retrospective") != (self.replay_split is not None):
            raise ValueError("recorded replay requires an exact split")
        if self.lane != "prospective":
            if self.manifest is not None or self.verification is not None:
                raise ValueError(
                    "public acquisition metadata belongs to prospective planning"
                )
        elif (
            self.manifest is None
            or self.manifest.source_kind != "public"
            or self.manifest.digest != self.source_sha256
            or any(case.task_family != self.manifest.task_family for case in self.cases)
            or self.verification is None
            or self.verification.manifest_sha256 != self.source_sha256
            or self.verification.dataset_id != self.manifest.dataset_id
            or self.verification.version != self.manifest.version
            or self.verification.source_kind != self.manifest.source_kind
        ):
            raise ValueError("prospective planning requires the bound public manifest")
        reservation = self.reservation
        if reservation.observations > self.max_observations:
            raise ValueError("paired schedule exceeds observation cap")
        if (
            reservation.cost_usd is not None
            and self.max_cost_usd is not None
            and reservation.cost_usd > self.max_cost_usd
        ):
            raise ValueError("paired schedule exceeds the reserved cost cap")
        return self

    @property
    def digest(self) -> str:
        return input_digest(self.model_dump(mode="json"))

    @property
    def schedule(self) -> tuple[ScheduleRow, ...]:
        rows: list[ScheduleRow] = []
        for index, case in enumerate(self.cases):
            offset = index % len(self.arms)
            for arm in self.arms[offset:] + self.arms[:offset]:
                rows.append(
                    ScheduleRow(
                        index=len(rows) + 1, case_id=case.case_id, arm_id=arm.arm_id
                    )
                )
        return tuple(rows)

    @property
    def reservation(self) -> Reservation:
        costs = tuple(arm.reservation_usd for arm in self.arms)
        total = Decimal(0)
        known_cost = all(cost is not None for cost in costs)
        if known_cost:
            for _ in self.cases:
                for cost in costs:
                    assert cost is not None
                    total = _add_reservation(total, cost)
        count = len(self.cases)
        return Reservation(
            observations=count * len(self.arms),
            model_calls=count * sum(arm.max_model_calls for arm in self.arms),
            tool_calls=count * sum(arm.max_tool_calls for arm in self.arms),
            input_tokens=count * sum(arm.max_input_tokens for arm in self.arms),
            output_tokens=count * sum(arm.max_output_tokens for arm in self.arms),
            cost_usd=total if known_cost else None,
        )


class AuthorizationProposal(ResearchModel):
    """A planning record that grants no authority."""

    status: Literal["proposal-only"] = "proposal-only"
    plan_sha256: Digest
    reservation: Reservation
    prerequisites: tuple[PublicId, ...]


def propose_authorization(plan: GrandPlan) -> AuthorizationProposal:
    plan = GrandPlan.model_validate(plan)
    if plan.lane != "prospective":
        raise ValueError("an owner research proposal requires a prospective plan")
    assert plan.manifest is not None and plan.verification is not None
    missing = [
        "explicit-owner-authorization",
        "schedule-deadline",
        "sample-rights-review",
        "custodian-file-and-sample-reverification",
        "owner-price-card-review",
    ]
    if plan.manifest.transmission == "blocked":
        missing.append("transmission-blocked")
    if plan.verification.status != "verified":
        missing.append("manifest-bytes-unverified")
    if any(
        arm.reservation_usd is None or arm.price_card_sha256 is None
        for arm in plan.arms
    ):
        missing.append("pricing-unverified")
    if plan.max_cost_usd is None:
        missing.append("cost-cap-unset")
    return AuthorizationProposal(
        plan_sha256=plan.digest,
        reservation=plan.reservation,
        prerequisites=tuple(missing),
    )


def plan_prospective(
    registry: BenchmarkRegistry,
    dataset_id: str,
    version: str,
    *,
    files: Mapping[str, Path],
    cases: tuple[CaseIdentity, ...],
    arms: tuple[Arm, ...],
    evaluator_sha256: str,
    max_cost_usd: Decimal | None = None,
    acceptance: Acceptance | None = None,
    max_observations: int = 12_000,
) -> GrandPlan:
    manifest = registry.get(dataset_id, version)
    return GrandPlan(
        lane="prospective",
        source_sha256=manifest.digest,
        evaluator_sha256=evaluator_sha256,
        cases=cases,
        arms=arms,
        acceptance=acceptance if acceptance is not None else Acceptance(),
        max_observations=max_observations,
        max_cost_usd=max_cost_usd,
        manifest=manifest,
        verification=registry.verify(dataset_id, version, files),
    )


class FixtureCase(ResearchModel):
    task_family: PublicId
    case: BenchmarkCase


class FixtureSuite(ResearchModel):
    dataset_id: Literal["grand-fictional-v1"] = "grand-fictional-v1"
    cases: tuple[FixtureCase, ...]

    @property
    def digest(self) -> str:
        return input_digest(self.model_dump(mode="json"))


def fixture_suite() -> FixtureSuite:
    fixtures: tuple[tuple[str, str, JsonValue, JsonValue], ...] = (
        (
            "extract-name",
            "structured-extraction",
            {"text": " Rowan Vale "},
            "rowan vale",
        ),
        ("extract-role", "structured-extraction", {"text": " Analyst "}, "analyst"),
        ("math-sum", "mathematics", {"values": [3, 5]}, 8),
        ("math-difference", "mathematics", {"values": [9, -4]}, 5),
        (
            "grounded-red",
            "grounded-qa",
            {"facts": {"A": "red", "B": "blue"}, "key": "A"},
            "red",
        ),
        (
            "grounded-blue",
            "grounded-qa",
            {"facts": {"A": "red", "B": "blue"}, "key": "B"},
            "blue",
        ),
    )
    return FixtureSuite(
        cases=tuple(
            FixtureCase(
                task_family=family,
                case=BenchmarkCase(
                    case_id=case_id, input=visible, expected_output=gold
                ),
            )
            for case_id, family, visible, gold in fixtures
        )
    )


def _fixture_arm(name: str, role: Role, per_case: str) -> Arm:
    return Arm(
        role=role,
        strategy=StrategyIdentity(
            strategy_id=name,
            version="v1",
            configuration_sha256=input_digest(["fixture-v1", name]),
        ),
        provider_id="offline-fixture",
        model_id=name,
        max_input_tokens=256,
        max_output_tokens=16,
        max_model_calls=1,
        max_tool_calls=0,
        reservation_usd=Decimal(per_case),
    )


def plan_fixture(suite: FixtureSuite) -> GrandPlan:
    suite = FixtureSuite.model_validate(suite.model_dump())
    return GrandPlan(
        lane="synthetic",
        source_sha256=suite.digest,
        evaluator_sha256=exact_match_policy_digest(),
        cases=tuple(
            CaseIdentity(
                case_id=row.case.case_id,
                task_family=row.task_family,
                case_sha256=input_digest(row.case.model_dump(mode="json")),
            )
            for row in suite.cases
        ),
        arms=(
            _fixture_arm("standard", "standard", "0.003"),
            _fixture_arm("economical", "economical", "0.001"),
            _fixture_arm("static-filter", "candidate", "0.0008"),
        ),
    )


class _FixtureAdapter:
    """Synthetic resource units and deliberate negative cases for engineering checks."""

    def __init__(self, arm: Arm) -> None:
        self._arm = arm

    def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
        if not isinstance(input_data, dict):
            raise ValueError("fixture input requires a JSON object")
        output: JsonValue
        if isinstance(text := input_data.get("text"), str):
            output = text.strip().lower()
        elif isinstance(values := input_data.get("values"), list) and all(
            type(value) is int for value in values
        ):
            output = sum(
                abs(value) if self._arm.role == "economical" else value
                for value in values
                if type(value) is int
            )
        elif isinstance(facts := input_data.get("facts"), dict) and isinstance(
            key := input_data.get("key"), str
        ):
            output = facts.get("A" if self._arm.role == "candidate" else key)
        else:
            raise ValueError("fixture input does not match a registered task")
        return ExecutionResult(
            case_id=case_id,
            status="success",
            output=output,
            metrics=MetricResult(
                input_tokens=len(json.dumps(input_data)),
                output_tokens=1,
                model_calls=1,
                tool_calls=0,
                latency_ms={"standard": 6, "economical": 3, "candidate": 3}[
                    self._arm.role
                ],
                cost_usd=self._arm.reservation_usd,
            ),
        )


class ScoredObservation(ResearchModel):
    slot: ScheduleRow
    run: CaseRunResult | None
    source_run_sha256: Digest | None = None
    unscored_usage: MetricResult | None = None

    @model_validator(mode="after")
    def _identity(self) -> Self:
        if self.run is None:
            if self.unscored_usage is not None and self.source_run_sha256 is None:
                raise ValueError("unscored usage requires recorded custody")
            return self
        execution = self.run.execution
        if self.slot.case_id != execution.case_id:
            raise ValueError("observation case identity differs from its schedule slot")
        if execution.output is not None or execution.trace is not None:
            raise ValueError(
                "benchmark observations contain only verdict and usage data"
            )
        if self.unscored_usage is not None:
            raise ValueError("a scored row has one usage projection")
        return self


class PairedOutcome(ResearchModel):
    baseline_id: PublicId
    candidate_id: PublicId
    expected_cases: PositiveCount
    paired: Count
    improved: Count
    regressed: Count
    outcome: Literal["pass", "fail", "inconclusive"]
    comparison: ComparisonReport


class GrandArtifact(ResearchModel):
    schema_version: Literal[1] = 1
    run_id: PublicId
    lane: Lane
    plan_sha256: Digest
    authorization_sha256: Digest | None = None
    observations: tuple[ScoredObservation, ...]
    paired: tuple[PairedOutcome, ...]
    limitations: tuple[PublicId, ...]
    receipt_sha256: Digest

    @property
    def digest(self) -> str:
        return input_digest(self.model_dump(mode="json", exclude={"receipt_sha256"}))


def _compare(
    baseline: Arm,
    candidate: Arm,
    rows: Mapping[str, list[CaseRunResult]],
    acceptance: Acceptance,
    expected_cases: int,
) -> PairedOutcome:
    baseline_rows = {row.execution.case_id: row for row in rows[baseline.arm_id]}
    candidate_rows = {row.execution.case_id: row for row in rows[candidate.arm_id]}
    shared = sorted(baseline_rows.keys() & candidate_rows.keys())
    report = compare(
        [baseline_rows[case_id] for case_id in shared],
        [candidate_rows[case_id] for case_id in shared],
    )
    both = tuple(
        pair
        for pair in report.verdict_transitions
        if pair.baseline != "unavailable" and pair.candidate != "unavailable"
    )
    regressed = sum(
        pair.baseline == "pass" and pair.candidate == "fail" for pair in both
    )
    improved = sum(
        pair.baseline == "fail" and pair.candidate == "pass" for pair in both
    )
    quality = report.candidate.overall_pass_rate
    savings = report.resources.cost_usd.relative_change
    outcome: Literal["inconclusive", "pass", "fail"] = "inconclusive"
    if len(both) == expected_cases and quality is not None:
        if quality < acceptance.min_quality or regressed > acceptance.max_regressions:
            outcome = "fail"
        elif savings is not None:
            outcome = (
                "pass"
                if -savings >= Decimal(str(acceptance.min_cost_reduction))
                else "fail"
            )
    return PairedOutcome(
        baseline_id=baseline.arm_id,
        candidate_id=candidate.arm_id,
        expected_cases=expected_cases,
        paired=len(both),
        improved=improved,
        regressed=regressed,
        outcome=outcome,
        comparison=report,
    )


def _artifact(
    plan: GrandPlan,
    run_id: str,
    observations: tuple[ScoredObservation, ...],
    *,
    authorization_sha256: str | None = None,
) -> GrandArtifact:
    if (plan.lane == "prospective") != (authorization_sha256 is not None):
        raise ValueError("prospective artifacts require an exact authorization digest")
    if tuple(row.slot for row in observations) != plan.schedule:
        raise ValueError("observation rows do not cover the exact planned schedule")
    arms = {arm.arm_id: arm for arm in plan.arms}
    groups: dict[str, list[CaseRunResult]] = {arm_id: [] for arm_id in arms}
    for row in observations:
        if plan.lane != "retrospective" and (
            row.source_run_sha256 is not None or row.run is None
        ):
            raise ValueError("fresh execution requires complete observation slots")
        if row.run is not None:
            if plan.lane == "retrospective" and row.source_run_sha256 is None:
                raise ValueError("a historical verdict needs a source artifact digest")
            if plan.lane == "prospective" and not _within_arm_limits(
                row.run.execution, arms[row.slot.arm_id]
            ):
                raise ValueError("a prospective row lacks bounded execution evidence")
            groups[row.slot.arm_id].append(row.run)
    paired = tuple(
        _compare(base, candidate, groups, plan.acceptance, len(plan.cases))
        for base in plan.arms
        if base.role != "candidate"
        for candidate in plan.arms
        if candidate.role == "candidate"
        or (base.role == "standard" and candidate.role == "economical")
    )
    receipt = GrandArtifact(
        run_id=run_id,
        lane=plan.lane,
        plan_sha256=plan.digest,
        authorization_sha256=authorization_sha256,
        observations=observations,
        paired=paired,
        limitations=(
            "descriptive-paired-comparisons",
            *(
                ("projected-verdict-and-usage", "verify-owner-authorization-separately")
                if plan.lane == "prospective"
                else (
                    "no-prospective-evidence",
                    "synthetic-resource-units"
                    if plan.lane == "synthetic"
                    else "recorded-observations-only",
                )
            ),
        ),
        receipt_sha256="0" * 64,
    )
    return GrandArtifact.model_validate(
        {**receipt.model_dump(), "receipt_sha256": receipt.digest}
    )


def verify_artifact(
    plan: GrandPlan, artifact: GrandArtifact, *, expected_sha256: str | None = None
) -> GrandArtifact:
    """Recompute paired outcomes and verify canonical receipt integrity."""
    plan = GrandPlan.model_validate(plan)
    artifact = GrandArtifact.model_validate(artifact.model_dump())
    recomputed = _artifact(
        plan,
        artifact.run_id,
        artifact.observations,
        authorization_sha256=artifact.authorization_sha256,
    )
    if recomputed != artifact or (
        expected_sha256 is not None and artifact.receipt_sha256 != expected_sha256
    ):
        raise ValueError("artifact receipt or recomputed decisions differ")
    return recomputed


def _recorded_plan(
    playback: Playback,
    *,
    split: Split,
    arms: tuple[Arm, ...],
    evaluator_sha256: str,
    acceptance: Acceptance,
) -> GrandPlan:
    if playback.corpus.source != "recorded":
        raise ValueError("retrospective plans require recorded observations")
    cases = []
    for opportunity in playback.opportunities(split):
        alternatives = {
            option.action: option.target for option in opportunity.alternatives
        }
        for arm in arms:
            target = alternatives.get(arm.strategy)
            if (
                target is None
                or target.evaluator_sha256 != evaluator_sha256
                or target.scope.provider_id != arm.provider_id
                or target.scope.model_id != arm.model_id
            ):
                raise ValueError("recorded opportunity differs from the paired matrix")
        cases.append(
            CaseIdentity(
                case_id=opportunity.opportunity_id,
                case_sha256=opportunity.case_sha256,
                task_family=opportunity.alternatives[0].target.scope.task_family,
            )
        )
    return GrandPlan(
        lane="retrospective",
        source_sha256=playback.corpus.digest,
        evaluator_sha256=evaluator_sha256,
        cases=tuple(cases),
        arms=arms,
        replay_split=split,
        acceptance=acceptance,
    )


def plan_retrospective(
    corpus: Corpus,
    custody: CorpusCustody,
    *,
    split: Split,
    arms: tuple[Arm, ...],
    evaluator_sha256: str,
    acceptance: Acceptance | None = None,
) -> GrandPlan:
    """Bind recorded cases, offered arms, evaluator and verified source files."""
    return _recorded_plan(
        Playback(corpus, custody=custody),
        split=split,
        arms=arms,
        evaluator_sha256=evaluator_sha256,
        acceptance=acceptance if acceptance is not None else Acceptance(),
    )


def _recorded_row(
    slot: ScheduleRow, observation: Observation | None
) -> ScoredObservation:
    if observation is None:
        return ScoredObservation(slot=slot, run=None)
    quality = observation.quality
    if quality not in {0.0, 1.0}:
        return ScoredObservation(
            slot=slot,
            run=None,
            source_run_sha256=observation.run_sha256,
            unscored_usage=observation.usage,
        )
    return ScoredObservation(
        slot=slot,
        run=CaseRunResult(
            execution=ExecutionResult(
                case_id=slot.case_id, status="success", metrics=observation.usage
            ),
            evaluation=EvaluationResult(
                case_id=slot.case_id, passed=quality == 1.0, score=quality
            ),
        ),
        source_run_sha256=observation.run_sha256,
    )


def replay_retrospective(
    plan: GrandPlan, corpus: Corpus, custody: CorpusCustody, run_id: str
) -> GrandArtifact:
    """Recompute paired reports using only verified recorded projections."""
    plan = GrandPlan.model_validate(plan)
    if plan.lane != "retrospective" or plan.replay_split is None:
        raise ValueError("recorded replay requires a retrospective plan")
    playback = Playback(corpus, custody=custody)
    expected = _recorded_plan(
        playback,
        split=plan.replay_split,
        arms=plan.arms,
        evaluator_sha256=plan.evaluator_sha256,
        acceptance=plan.acceptance,
    )
    if plan != expected:
        raise ValueError("the selected plan differs from the matched recorded corpus")
    by_arm = {arm.arm_id: arm.strategy for arm in plan.arms}
    observations = tuple(
        _recorded_row(slot, playback.observation(slot.case_id, by_arm[slot.arm_id]))
        for slot in plan.schedule
    )
    return _artifact(plan, run_id, observations)


def _project_run(result: CaseRunResult) -> CaseRunResult:
    run = result.execution
    passed = result.evaluation
    return CaseRunResult(
        execution=ExecutionResult(
            case_id=run.case_id,
            status=run.status,
            metrics=run.metrics,
            error_message="execution unavailable" if run.status != "success" else None,
        ),
        evaluation=EvaluationResult(
            case_id=passed.case_id, passed=passed.passed, score=passed.score
        )
        if passed is not None
        else None,
        evaluation_error="verdict unavailable" if result.evaluation_error else None,
    )


def _within_arm_limits(result: ExecutionResult, arm: Arm) -> bool:
    metrics = result.metrics
    amounts = (
        (metrics.model_calls, arm.max_model_calls),
        (metrics.tool_calls, arm.max_tool_calls),
        (metrics.input_tokens, arm.max_input_tokens),
        (metrics.output_tokens, arm.max_output_tokens),
        (metrics.cost_usd, arm.reservation_usd),
    )
    return (
        result.status != "timeout"
        and not (
            metrics.model_calls == 0 and (metrics.input_tokens or metrics.output_tokens)
        )
        and all(
            amount is not None and allowed is not None and amount <= allowed
            for amount, allowed in amounts
        )
    )


def _journal_id(run_id: str) -> str:
    return f"grand.{input_digest(run_id)}"


def _recover(
    plan: GrandPlan, run_id: str, snapshot: JournalRun | None
) -> GrandArtifact:
    if (
        plan.lane != "synthetic"
        or snapshot is None
        or snapshot.plan_sha256 != plan.digest
    ):
        raise ValueError("a matching synthetic journal is required")
    if tuple(row.attempt_id for row in snapshot.attempts) != tuple(
        row.attempt_id for row in plan.schedule
    ) or any(row.status != "settled" for row in snapshot.attempts):
        raise ValueError("the journal contains incomplete or unresolved observations")
    observations = tuple(
        ScoredObservation.model_validate(row.observation) for row in snapshot.attempts
    )
    artifact = _artifact(plan, run_id, observations)
    if snapshot.status == "finished" and artifact != GrandArtifact.model_validate(
        snapshot.report
    ):
        raise ValueError(
            "the stored report differs from recomputed journal observations"
        )
    return artifact


def recover_fixture(
    plan: GrandPlan, run_id: str, journal: SQLiteOptimizationJournal
) -> GrandArtifact:
    """Recover a completed synthetic publication without invoking any adapter."""
    plan = GrandPlan.model_validate(plan)
    run_id = TypeAdapter(PublicId).validate_python(run_id)
    return _recover(plan, run_id, journal.get(_journal_id(run_id)))


def run_fixture(
    plan: GrandPlan,
    suite: FixtureSuite,
    run_id: str,
    journal: SQLiteOptimizationJournal,
) -> GrandArtifact:
    plan = GrandPlan.model_validate(plan)
    run_id = TypeAdapter(PublicId).validate_python(run_id)
    if plan != plan_fixture(suite):
        raise ValueError(
            "the selected plan differs from the registered synthetic suite"
        )
    journal_id = _journal_id(run_id)
    previous = journal.begin(journal_id, plan.digest)
    if previous is not None:
        return _recover(plan, run_id, previous)
    by_arm = {arm.arm_id: arm for arm in plan.arms}
    by_case = {row.case.case_id: row.case for row in suite.cases}
    rows = []
    for slot in plan.schedule:
        arm = by_arm[slot.arm_id]
        assert arm.reservation_usd is not None
        journal.reserve(
            journal_id,
            slot.attempt_id,
            arm.reservation_usd,
            arm.max_model_calls,
            arm.max_tool_calls,
        )
        result = BenchmarkRunner(_FixtureAdapter(arm), ExactMatchEvaluator()).run_case(
            by_case[slot.case_id]
        )
        row = ScoredObservation(slot=slot, run=_project_run(result))
        journal.settle(journal_id, slot.attempt_id, row.model_dump(mode="json"))
        rows.append(row)
    artifact = _artifact(plan, run_id, tuple(rows))
    journal.finish(journal_id, artifact.model_dump(mode="json"))
    return artifact


class ProspectiveSpec(ResearchModel):
    """Owner-side planning input without benchmark texts or credentials."""

    dataset_id: PublicId
    version: PublicId
    evaluator_sha256: Digest
    cases: tuple[CaseIdentity, ...] = Field(min_length=1, max_length=1_000)
    arms: tuple[Arm, ...] = Field(min_length=3, max_length=12)
    acceptance: Acceptance = Field(default_factory=Acceptance)
    max_observations: PositiveCount = 12_000
    max_cost_usd: CostUsd | None = None


class RetrospectiveSpec(ResearchModel):
    evaluator_sha256: Digest
    split: Split
    arms: tuple[Arm, ...] = Field(min_length=3, max_length=12)
    acceptance: Acceptance = Field(default_factory=Acceptance)


def _read_model[T: ResearchModel](path: Path, contract: type[T]) -> T:
    with path.open("rb") as stream:
        raw = stream.read(32 * 1024 * 1024 + 1)
    if len(raw) > 32 * 1024 * 1024:
        raise ValueError("benchmark control input exceeds the byte limit")
    return contract.model_validate_json(raw)


def _files(entries: tuple[str, ...] | list[str]) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for entry in entries:
        key, separator, name = entry.partition("=")
        if not separator or not key or not name or key in files:
            raise ValueError("file mappings need distinct ID=PATH entries")
        files[key] = Path(name)
    return files


def _recorded_source(args: argparse.Namespace) -> tuple[Corpus, CorpusCustody]:
    corpus = _read_model(args.corpus, Corpus)
    if corpus.digest != args.expected_corpus_sha256:
        raise ValueError("the recorded corpus digest differs from its custody pin")
    return corpus, CorpusCustody(corpus, run_paths=_files(args.run_file))


def _publish(report: ResearchModel, destination: Path | None = None) -> None:
    payload = report.model_dump_json(indent=2) + "\n"
    if destination is None:
        sys.stdout.write(payload)
        return
    with NamedTemporaryFile(
        dir=destination.parent, prefix=".grand-benchmark-", delete=False
    ) as staged:
        stage = Path(staged.name)
        try:
            staged.write(payload.encode("utf-8"))
            staged.flush()
            os.fsync(staged.fileno())
        except BaseException:
            staged.close()
            stage.unlink(missing_ok=True)
            raise
    try:
        os.link(stage, destination)
    finally:
        stage.unlink(missing_ok=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare and verify AOLAB benchmark plans offline."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="List registered benchmark manifests")
    verify = commands.add_parser("verify-manifest", help="Verify existing local files")
    verify.add_argument("dataset")
    verify.add_argument("version")
    verify.add_argument("--file", action="append", default=[], metavar="ID=PATH")
    commands.add_parser("plan-fixture").add_argument("--output", type=Path)
    prospective = commands.add_parser("plan-prospective")
    prospective.add_argument("--spec", type=Path, required=True)
    prospective.add_argument("--file", action="append", default=[], metavar="ID=PATH")
    prospective.add_argument("--output", type=Path)

    for name in ("plan-retrospective", "replay"):
        replay = commands.add_parser(name)
        replay.add_argument("--corpus", type=Path, required=True)
        replay.add_argument("--expected-corpus-sha256", required=True)
        replay.add_argument(
            "--run-file", action="append", default=[], metavar="SHA=PATH"
        )
        replay.add_argument("--output", type=Path)
        if name == "plan-retrospective":
            replay.add_argument("--spec", type=Path, required=True)
        else:
            replay.add_argument("--plan", type=Path, required=True)
            replay.add_argument("--run-id", required=True)

    for name in (
        "inspect",
        "propose-authorization",
        "verify-artifact",
        "run-fixture",
        "recover",
        "recover-prospective",
    ):
        command = commands.add_parser(name)
        command.add_argument("--plan", type=Path, required=True)
        if name == "verify-artifact":
            command.add_argument("--artifact", type=Path, required=True)
            command.add_argument("--expected-sha256")
        if name in ("run-fixture", "recover"):
            command.add_argument("--journal", type=Path, required=True)
            command.add_argument("--run-id", required=True)
            command.add_argument("--output", type=Path)
        if name == "recover-prospective":
            command.add_argument("--journal", type=Path, required=True)
            command.add_argument("--approval-id", required=True)
            command.add_argument("--output", type=Path)
    return parser


def _execute_command(args: argparse.Namespace) -> int:
    if args.command in {"prepare", "verify-manifest", "plan-prospective"}:
        registry = default_benchmark_registry()
        if args.command == "prepare":
            print(
                json.dumps(
                    [manifest.model_dump(mode="json") for manifest in registry.list()],
                    indent=2,
                )
            )
            return 0
        if args.command == "verify-manifest":
            report = registry.verify(args.dataset, args.version, _files(args.file))
            _publish(report)
            return 0 if report.status == "verified" else 2
        spec = _read_model(args.spec, ProspectiveSpec)
        _publish(
            plan_prospective(
                registry,
                spec.dataset_id,
                spec.version,
                files=_files(args.file),
                cases=spec.cases,
                arms=spec.arms,
                evaluator_sha256=spec.evaluator_sha256,
                max_cost_usd=spec.max_cost_usd,
                acceptance=spec.acceptance,
                max_observations=spec.max_observations,
            ),
            args.output,
        )
        return 0
    if args.command == "plan-fixture":
        _publish(plan_fixture(fixture_suite()), args.output)
        return 0
    if args.command == "plan-retrospective":
        corpus, custody = _recorded_source(args)
        replay_spec = _read_model(args.spec, RetrospectiveSpec)
        _publish(
            plan_retrospective(
                corpus,
                custody,
                split=replay_spec.split,
                arms=replay_spec.arms,
                evaluator_sha256=replay_spec.evaluator_sha256,
                acceptance=replay_spec.acceptance,
            ),
            args.output,
        )
        return 0

    plan = _read_model(args.plan, GrandPlan)
    if args.command == "inspect":
        print(
            json.dumps(
                {
                    "plan_sha256": plan.digest,
                    "plan": plan.model_dump(mode="json"),
                    "reservation": plan.reservation.model_dump(mode="json"),
                    "schedule": [row.model_dump(mode="json") for row in plan.schedule],
                },
                indent=2,
            )
        )
    elif args.command == "propose-authorization":
        _publish(propose_authorization(plan))
    elif args.command == "verify-artifact":
        artifact = _read_model(args.artifact, GrandArtifact)
        _publish(verify_artifact(plan, artifact, expected_sha256=args.expected_sha256))
    elif args.command == "replay":
        corpus, custody = _recorded_source(args)
        _publish(replay_retrospective(plan, corpus, custody, args.run_id), args.output)
    elif args.command == "run-fixture":
        if plan.lane != "synthetic":
            raise ValueError("the fixture runner requires a synthetic plan")
        _publish(
            run_fixture(
                plan,
                fixture_suite(),
                args.run_id,
                SQLiteOptimizationJournal(args.journal),
            ),
            args.output,
        )
    elif args.command == "recover-prospective":
        from agent_optimizer_lab.research.grand_execution import (
            GrandExecutionRefused,
            recover_prospective,
        )

        if not args.journal.is_file():
            raise ValueError("recovery requires an existing journal")
        try:
            artifact = recover_prospective(
                plan, args.approval_id, SQLiteOptimizationJournal(args.journal)
            )
        except GrandExecutionRefused as exc:
            raise ValueError(str(exc)) from exc
        _publish(artifact, args.output)
    else:
        if not args.journal.is_file():
            raise ValueError("recovery requires an existing journal")
        _publish(
            recover_fixture(plan, args.run_id, SQLiteOptimizationJournal(args.journal)),
            args.output,
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _execute_command(args)
    except ValidationError:
        message = "input does not match the benchmark contract"
    except (ValueError, OptimizationJournalError) as exc:
        message = str(exc)
    except KeyError:
        message = "benchmark version is not registered"
    except FileExistsError:
        message = "refusing to overwrite the published file"
    except OSError:
        message = "a required local file or output is unavailable"
    print(f"grand-benchmark: {message}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
