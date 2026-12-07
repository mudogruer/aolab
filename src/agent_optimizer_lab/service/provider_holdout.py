"""Separately authorized, independent held-out evaluation of one recommendation.

A held-out plan freezes the recommended candidate of one completed
optimization, its exact baseline, a published dataset revision's evaluation
split, a published evaluator revision and the protocol. It needs its own
owner approval and budget. Evaluation cases must be disjoint from the
development cases. The completed optimization never reads held-out records,
so held-out results cannot feed generation. Reusing a dataset for another
held-out evaluation is reported, because repeated use is no longer
independent validation.
"""

import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from agent_optimizer_lab.contracts import (
    CostUsd,
    Count,
    NonNegativeFloat,
    UnitScore,
    _money_sum,
)
from agent_optimizer_lab.control import input_digest
from agent_optimizer_lab.optimization.selection import (
    CandidateMeasurement,
    SelectionPolicy,
    select_candidate,
)
from agent_optimizer_lab.providers.catalog import RecordRef
from agent_optimizer_lab.providers.inference import OBJECT_OUTPUT_CONTRACT
from agent_optimizer_lab.providers.registry import ProviderRegistry
from agent_optimizer_lab.providers.vault import ProviderError
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel, Timestamp
from agent_optimizer_lab.runtime.gateway import RuntimeGateway, RuntimeRequest
from agent_optimizer_lab.runtime.ledger import SQLiteExecutionLedger
from agent_optimizer_lab.runtime.registry import (
    DeploymentScope,
    SQLiteRuntimeRegistry,
    StrategyRef,
)
from agent_optimizer_lab.service.jobs import (
    JobReceipt,
    JobStore,
    JobSubmission,
    JobSummary,
)
from agent_optimizer_lab.service.provider_optimization import (
    CandidateRecord,
    EvidenceKind,
    ProviderOptimizations,
    dispatch_research,
    namespace_guard,
    research_target,
    scored,
)
from agent_optimizer_lab.service.provider_studies import (
    DevelopmentCase,
    DevelopmentSuite,
    RecordedStudyObservation,
    StudyAttempt,
    evaluator_compatible,
    scored_cases,
)
from agent_optimizer_lab.service.research_assets import (
    DatasetDefinition,
    DatasetSource,
    EvaluatorDefinition,
    ResearchAssets,
)

HOLDOUT_HANDLER = "provider-holdout-evaluation"
type HoldoutOutcome = Literal["supported", "rejected", "inconclusive"]


class HoldoutDraft(ResearchModel):
    evaluation_id: PublicId
    project_id: PublicId
    optimization_id: PublicId
    candidate_id: PublicId
    dataset: RecordRef
    evaluator: RecordRef
    repetitions: Annotated[Count, Field(ge=1, le=3)] = 1
    minimum_improvement: UnitScore = 0
    max_requests: Annotated[Count, Field(gt=0, le=400)]
    max_cost_usd: CostUsd
    deadline: Timestamp


class HoldoutPlan(ResearchModel):
    draft: HoldoutDraft
    source: Literal["independent-held-out"] = "independent-held-out"
    evidence: EvidenceKind
    scope: DeploymentScope
    baseline: StrategyRef
    candidate: CandidateRecord
    selection: SelectionPolicy
    optimization_plan_sha256: Digest
    optimization_report_sha256: Digest
    dataset_sha256: Digest
    evaluator_sha256: Digest
    case_ids: tuple[PublicId, ...]
    attempts: tuple[StudyAttempt, ...]
    reservation_usd: CostUsd
    prior_dataset_uses: Count
    independence: Literal["first-use", "dataset-previously-used"]
    # The held-out dataset's declared public origin; omitted for fictional or
    # synthetic datasets, so earlier plans keep their digests.
    dataset_source: DatasetSource | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @property
    def digest(self) -> str:
        return input_digest(self.model_dump(mode="json"))

    @model_validator(mode="after")
    def _paired(self) -> Self:
        if len(self.attempts) != 2 * len(self.case_ids) * self.draft.repetitions:
            raise ValueError("held-out plans pair both arms on every case")
        return self


class HoldoutPreflight(ResearchModel):
    plan: HoldoutPlan
    plan_sha256: Digest


class FreezeHoldout(ResearchModel):
    draft: HoldoutDraft
    plan_sha256: Digest


class HoldoutApproval(ResearchModel):
    approval_id: PublicId
    plan_sha256: Digest
    max_requests: Annotated[Count, Field(gt=0, le=400)]
    max_cost_usd: CostUsd
    expires_at: Timestamp


class HoldoutArm(ResearchModel):
    label: Literal["baseline", "candidate"]
    strategy: StrategyRef
    planned: Count
    evaluated: Count
    coverage: UnitScore
    quality: UnitScore | None = None
    reliability: UnitScore | None = None
    cost_usd: CostUsd | None = None
    latency_ms: NonNegativeFloat | None = None
    total_tokens: Count | None = None


class HoldoutReport(ResearchModel):
    plan_sha256: Digest
    source: Literal["independent-held-out"] = "independent-held-out"
    evidence: EvidenceKind
    observations: tuple[RecordedStudyObservation, ...]
    baseline: HoldoutArm
    candidate: HoldoutArm
    improvements: Count
    regressions: Count
    ties: Count
    quality_delta: float | None = None
    outcome: HoldoutOutcome
    reasons: tuple[PublicId, ...]
    independence: Literal["first-use", "dataset-previously-used"]
    promotion: Literal["not-performed"] = "not-performed"
    limitations: tuple[str, ...]

    @property
    def digest(self) -> str:
        return input_digest(self.model_dump(mode="json"))


class HoldoutProgress(ResearchModel):
    plan_sha256: Digest
    planned: Count
    observed: Count
    approved: bool
    report_available: bool


class HoldoutEvaluations:
    """Plan, approve and run one paired, independent held-out evaluation."""

    def __init__(
        self,
        providers: ProviderRegistry,
        registry: SQLiteRuntimeRegistry,
        gateway: RuntimeGateway,
        jobs: JobStore,
        ledger: SQLiteExecutionLedger,
        optimizations: ProviderOptimizations,
        *,
        execution_enabled: bool,
        evidence: EvidenceKind,
    ) -> None:
        if providers.path != jobs.path or providers.path != ledger.path:
            raise ValueError("held-out evaluation must share SQLite state")
        self._providers = providers
        self._registry = registry
        self._gateway = gateway
        self._jobs = jobs
        self._ledger = ledger
        self._optimizations = optimizations
        self._assets = ResearchAssets(registry.path)
        self._enabled = execution_enabled
        self._evidence: EvidenceKind = evidence
        with providers.transaction(write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS provider_holdouts (
                project_id TEXT NOT NULL, evaluation_id TEXT NOT NULL,
                plan_sha256 TEXT NOT NULL, plan TEXT NOT NULL,
                dataset_sha256 TEXT NOT NULL,
                approval_id TEXT UNIQUE, approval_sha256 TEXT, approval TEXT,
                report_sha256 TEXT, report TEXT,
                PRIMARY KEY (project_id, evaluation_id)
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS provider_holdout_observations (
                project_id TEXT NOT NULL, evaluation_id TEXT NOT NULL,
                request_id TEXT NOT NULL, digest TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY (project_id, evaluation_id, request_id)
            )""")

    @staticmethod
    def namespace(scope: DeploymentScope, evaluation_id: str) -> str:
        return "hold-" + input_digest([scope.digest, evaluation_id])[:24] + "-"

    def _cases(
        self,
        draft: HoldoutDraft,
        scope: DeploymentScope,
        development: DevelopmentSuite,
    ) -> tuple[str, str, EvaluatorDefinition, tuple[DevelopmentCase, ...]]:
        dataset = self._assets.revision(draft.project_id, "datasets", draft.dataset)
        evaluator = self._assets.revision(
            draft.project_id, "evaluators", draft.evaluator
        )
        definition = EvaluatorDefinition.model_validate(evaluator.definition)
        task = self._registry.get_task(scope)
        if task is None:
            raise ProviderError("holdout-task-unavailable")
        structured = task.output_contract_id == OBJECT_OUTPUT_CONTRACT
        if not evaluator_compatible(definition, structured=structured):
            raise ProviderError("holdout-evaluator-incompatible")
        declared = DatasetDefinition.model_validate(dataset.definition)
        # A declared public dataset reaches a provider only with recorded
        # permission; checked at preflight and again before execution.
        if declared.source is not None and not declared.source.provider_transmission:
            raise ProviderError("holdout-dataset-transmission-not-authorized")
        records = [case for case in declared.cases if case.split == "evaluation"]
        if not 1 <= len(records) <= 64:
            raise ProviderError("holdout-evaluation-case-limit")
        cases = tuple(scored_cases(records, structured=structured))
        seen_inputs = {input_digest(case.text) for case in development.cases}
        seen_ids = {case.case_id for case in development.cases}
        if any(
            case.case_id in seen_ids or input_digest(case.text) in seen_inputs
            for case in cases
        ):
            raise ProviderError("holdout-cases-not-independent")
        return dataset.definition_sha256, evaluator.definition_sha256, definition, cases

    def preflight(self, draft: HoldoutDraft) -> HoldoutPreflight:
        now = datetime.now(UTC)
        if not now < draft.deadline <= now + timedelta(hours=1):
            raise ProviderError("holdout-deadline-out-of-range")
        report = self._optimizations.report(draft.project_id, draft.optimization_id)
        if (
            report.recommendation != "recommend"
            or report.recommended_candidate_id != draft.candidate_id
        ):
            raise ProviderError("holdout-requires-recommended-candidate")
        optimization, candidate, _ = self._optimizations.candidate(
            draft.project_id, draft.optimization_id, draft.candidate_id
        )
        scope = optimization.draft.scope
        development = self._optimizations.suite(optimization)
        dataset_sha, evaluator_sha, _, cases = self._cases(draft, scope, development)
        ref, research = research_target(candidate)
        baseline = optimization.draft.baseline
        namespace = self.namespace(scope, draft.evaluation_id)
        attempts = []
        for repetition in range(draft.repetitions):
            for position, case in enumerate(cases):
                arms = (
                    (("b", baseline, None), ("c", ref, research))
                    if (position + repetition) % 2 == 0
                    else (("c", ref, research), ("b", baseline, None))
                )
                for label, strategy, target in arms:
                    request = RuntimeRequest(
                        scope=scope,
                        request_id=namespace
                        + label
                        + "-"
                        + input_digest([case.case_id, repetition])[:16],
                        input={"text": case.text},
                        deadline=draft.deadline,
                    )
                    intent = self._gateway.study_intent(
                        request, strategy, max_cost=draft.max_cost_usd, candidate=target
                    )
                    attempts.append(
                        StudyAttempt(
                            case_id=case.case_id,
                            repetition=repetition,
                            strategy=strategy,
                            intent=intent,
                        )
                    )
        total = _money_sum(step.intent.reservation_usd for step in attempts)
        if total > draft.max_cost_usd or len(attempts) > draft.max_requests:
            raise ProviderError("holdout-plan-over-limit")
        with self._providers.transaction() as db:
            prior = db.execute(
                """SELECT COUNT(*) FROM provider_holdouts
                WHERE project_id = ? AND dataset_sha256 = ? AND evaluation_id != ?""",
                (draft.project_id, dataset_sha, draft.evaluation_id),
            ).fetchone()[0]
        plan = HoldoutPlan(
            draft=draft,
            evidence=self._evidence,
            scope=scope,
            baseline=baseline,
            candidate=candidate,
            selection=optimization.draft.selection,
            optimization_plan_sha256=optimization.digest,
            optimization_report_sha256=report.digest,
            dataset_sha256=dataset_sha,
            evaluator_sha256=evaluator_sha,
            case_ids=tuple(case.case_id for case in cases),
            attempts=tuple(attempts),
            reservation_usd=total,
            prior_dataset_uses=prior,
            independence="dataset-previously-used" if prior else "first-use",
            dataset_source=DatasetDefinition.model_validate(
                self._assets.revision(
                    draft.project_id, "datasets", draft.dataset
                ).definition
            ).source,
        )
        return HoldoutPreflight(plan=plan, plan_sha256=plan.digest)

    @staticmethod
    def _row(
        db: sqlite3.Connection, project_id: str, evaluation_id: str
    ) -> sqlite3.Row:
        row: sqlite3.Row | None = db.execute(
            """SELECT * FROM provider_holdouts
            WHERE project_id = ? AND evaluation_id = ?""",
            (project_id, evaluation_id),
        ).fetchone()
        if row is None:
            raise ProviderError("holdout-not-found")
        return row

    @staticmethod
    def _plan(row: sqlite3.Row) -> HoldoutPlan:
        plan = HoldoutPlan.model_validate_json(row["plan"])
        if plan.digest != row["plan_sha256"]:
            raise ProviderError("holdout-plan-integrity-failed")
        return plan

    @staticmethod
    def _approval(row: sqlite3.Row) -> HoldoutApproval:
        if row["approval"] is None:
            raise ProviderError("holdout-approval-unavailable")
        approval = HoldoutApproval.model_validate_json(row["approval"])
        if (
            approval.approval_id != row["approval_id"]
            or input_digest(approval.model_dump(mode="json")) != row["approval_sha256"]
        ):
            raise ProviderError("holdout-approval-integrity-failed")
        return approval

    def evaluation_ids(self, project_id: str) -> tuple[str, ...]:
        """Identities of every frozen held-out evaluation of one project."""
        with self._providers.transaction() as db:
            rows = db.execute(
                """SELECT evaluation_id FROM provider_holdouts
                WHERE project_id = ? ORDER BY evaluation_id""",
                (project_id,),
            ).fetchall()
        return tuple(row[0] for row in rows)

    def plan(self, project_id: str, evaluation_id: str) -> HoldoutPlan:
        with self._providers.transaction() as db:
            return self._plan(self._row(db, project_id, evaluation_id))

    def freeze(self, draft: HoldoutDraft, expected_digest: str) -> HoldoutPreflight:
        checked = self.preflight(draft)
        if checked.plan_sha256 != expected_digest:
            raise ProviderError("holdout-plan-changed")
        with self._providers.transaction(write=True) as db:
            db.execute(
                """INSERT OR IGNORE INTO provider_holdouts
                (project_id, evaluation_id, plan_sha256, plan, dataset_sha256)
                VALUES (?, ?, ?, ?, ?)""",
                (
                    draft.project_id,
                    draft.evaluation_id,
                    expected_digest,
                    checked.plan.model_dump_json(),
                    checked.plan.dataset_sha256,
                ),
            )
            if self._plan(self._row(db, draft.project_id, draft.evaluation_id)) != (
                checked.plan
            ):
                raise ProviderError("holdout-identity-conflict")
        return checked

    def enqueue(
        self, project_id: str, evaluation_id: str, approval: HoldoutApproval
    ) -> JobReceipt:
        if not self._enabled:
            raise ProviderError("holdout-execution-disabled")
        with self._providers.transaction(write=True) as db:
            row = self._row(db, project_id, evaluation_id)
            plan = self._plan(row)
            submission = JobSubmission(
                scope=plan.scope,
                job_id=evaluation_id,
                kind="experiment",
                handler_id=HOLDOUT_HANDLER,
            )
            previous = row["approval"] is not None
            if previous:
                if self._approval(row) != approval:
                    raise ProviderError("holdout-approval-already-claimed")
                if self._jobs.get(project_id, evaluation_id, db=db) is not None:
                    return self._jobs.enqueue(submission, db=db)
            optimization = db.execute(
                """SELECT approval_id FROM provider_optimizations
                WHERE project_id = ? AND optimization_id = ?""",
                (project_id, plan.draft.optimization_id),
            ).fetchone()
            if optimization is None or optimization[0] == approval.approval_id:
                raise ProviderError("holdout-requires-separate-authorization")
            now = datetime.now(UTC)
            if (
                approval.plan_sha256 != plan.digest
                or not now < plan.draft.deadline <= approval.expires_at
                or approval.expires_at > now + timedelta(hours=1)
                or not len(plan.attempts)
                <= approval.max_requests
                <= plan.draft.max_requests
                or not plan.reservation_usd
                <= approval.max_cost_usd
                <= plan.draft.max_cost_usd
            ):
                raise ProviderError("holdout-approval-mismatch")
            self._gateway.check_study_capacity(
                plan.scope, tuple(step.intent for step in plan.attempts), connection=db
            )
            if not previous:
                if db.execute(
                    "SELECT 1 FROM provider_holdouts WHERE approval_id = ?",
                    (approval.approval_id,),
                ).fetchone():
                    raise ProviderError("holdout-approval-already-claimed")
                db.execute(
                    """UPDATE provider_holdouts
                    SET approval_id = ?, approval_sha256 = ?, approval = ?
                    WHERE project_id = ? AND evaluation_id = ?""",
                    (
                        approval.approval_id,
                        input_digest(approval.model_dump(mode="json")),
                        approval.model_dump_json(),
                        project_id,
                        evaluation_id,
                    ),
                )
            return self._jobs.enqueue(submission, db=db)

    def _observations(self, plan: HoldoutPlan) -> dict[str, RecordedStudyObservation]:
        planned = {step.intent.request_id for step in plan.attempts}
        observations = {}
        with self._providers.transaction() as db:
            rows = db.execute(
                """SELECT request_id, digest, payload FROM provider_holdout_observations
                WHERE project_id = ? AND evaluation_id = ?""",
                (plan.draft.project_id, plan.draft.evaluation_id),
            ).fetchall()
        for row in rows:
            value = RecordedStudyObservation.model_validate_json(row["payload"])
            if (
                value.request_id not in planned
                or value.request_id != row["request_id"]
                or input_digest(value.model_dump(mode="json")) != row["digest"]
            ):
                raise ProviderError("holdout-observation-integrity-failed")
            observations[value.request_id] = value
        return observations

    def _store(self, plan: HoldoutPlan, observation: RecordedStudyObservation) -> None:
        with self._providers.transaction(write=True) as db:
            db.execute(
                "INSERT INTO provider_holdout_observations VALUES (?, ?, ?, ?, ?)",
                (
                    plan.draft.project_id,
                    plan.draft.evaluation_id,
                    observation.request_id,
                    input_digest(observation.model_dump(mode="json")),
                    observation.model_dump_json(),
                ),
            )

    def run(
        self, submission: JobSubmission, cancelled: Callable[[], bool]
    ) -> JobSummary:
        project_id = submission.scope.project_id
        with self._providers.transaction() as db:
            row = self._row(db, project_id, submission.job_id)
            plan = self._plan(row)
            approval = self._approval(row)
        if (
            not self._enabled
            or submission.scope != plan.scope
            or approval.plan_sha256 != plan.digest
        ):
            raise ProviderError("holdout-approval-mismatch")
        optimization = self._optimizations.plan(project_id, plan.draft.optimization_id)
        development = self._optimizations.suite(optimization)
        dataset_sha, evaluator_sha, evaluator, cases = self._cases(
            plan.draft, plan.scope, development
        )
        if (dataset_sha, evaluator_sha) != (plan.dataset_sha256, plan.evaluator_sha256):
            raise ProviderError("holdout-assets-changed")
        scorer = DevelopmentSuite(
            ref=RecordRef(
                identity="held-out-" + plan.draft.evaluation_id[:100], revision=1
            ),
            scope=plan.scope,
            cases=cases[:32],
            evaluator=evaluator if evaluator.method != "exact-match" else None,
        )
        by_case = {case.case_id: case for case in cases}
        _, research = research_target(plan.candidate)
        guard = namespace_guard(
            self._ledger,
            project_id,
            self.namespace(plan.scope, plan.draft.evaluation_id),
            max_requests=approval.max_requests,
            max_model_calls=approval.max_requests,
            max_cost_usd=approval.max_cost_usd,
            code="holdout",
        )
        recorded = self._observations(plan)
        for step in plan.attempts:
            request_id = step.intent.request_id
            if request_id in recorded:
                if recorded[request_id].status in {"executed", "failed"}:
                    continue
                break
            if cancelled() or datetime.now(UTC) >= min(
                plan.draft.deadline, approval.expires_at
            ):
                break
            case = by_case[step.case_id]
            request = RuntimeRequest(
                scope=plan.scope,
                request_id=request_id,
                input={"text": case.text},
                deadline=plan.draft.deadline,
            )
            observation, response = dispatch_research(
                self._gateway,
                request,
                step.intent,
                authority_id="holdout-"
                + input_digest([approval.approval_id, request_id]),
                expires_at=approval.expires_at,
                cancelled=cancelled,
                candidate=research if step.strategy != plan.baseline else None,
                budget=guard,
            )
            observation = scored(scorer, case, observation, response)
            self._store(plan, observation)
            recorded[request_id] = observation
            if observation.status not in {"executed", "failed"}:
                break
        report = self._publish(plan)
        return JobSummary(
            outcome="pass"
            if report.outcome == "supported"
            else "fail"
            if report.outcome == "rejected"
            else "inconclusive",
            observations=len(report.observations),
            report_sha256=report.digest,
            reason_codes=("independent-held-out", *report.reasons),
        )

    def _report(self, plan: HoldoutPlan) -> HoldoutReport:
        observations = self._observations(plan)
        arms = []
        measures = []
        for label, strategy in (("baseline", plan.baseline), ("candidate", None)):
            steps = [
                step
                for step in plan.attempts
                if (step.strategy == plan.baseline) == (label == "baseline")
            ]
            rows = [
                observations[step.intent.request_id]
                for step in steps
                if step.intent.request_id in observations
            ]
            done = [row for row in rows if row.status in {"executed", "failed"}]
            complete = len(done) == len(steps)
            count = len(steps)
            costs = [row.cost_usd for row in done if row.cost_usd is not None]
            latencies = [row.latency_ms for row in done if row.latency_ms is not None]
            tokens = [row.total_tokens for row in done if row.total_tokens is not None]
            arm = HoldoutArm(
                label="baseline" if label == "baseline" else "candidate",
                strategy=strategy or steps[0].strategy,
                planned=count,
                evaluated=len(done),
                coverage=len(done) / count,
                quality=sum(row.passed is True for row in done) / count
                if complete
                else None,
                reliability=sum(row.valid_output for row in done) / count
                if complete
                else None,
                cost_usd=_money_sum(costs)
                if complete and len(costs) == count
                else None,
                latency_ms=sum(latencies) / count
                if complete and len(latencies) == count
                else None,
                total_tokens=sum(tokens) if complete and len(tokens) == count else None,
            )
            arms.append(arm)
            measures.append(
                CandidateMeasurement(
                    candidate_id=input_digest([label, plan.digest]),
                    evidence_refs=tuple(
                        row.receipt_sha256 for row in done if row.receipt_sha256
                    ),
                    quality=arm.quality,
                    cost_usd=arm.cost_usd,
                    latency_ms=arm.latency_ms,
                    total_tokens=arm.total_tokens,
                    reliability=arm.reliability,
                    safety_passed=True if complete else None,
                )
            )
        baseline, candidate = arms
        # Paired by case and repetition. An invalid output counts as a failure.
        pairs: dict[tuple[str, int], dict[bool, bool | None]] = {}
        for step in plan.attempts:
            row = observations.get(step.intent.request_id)
            settled = row is not None and row.status in {"executed", "failed"}
            pairs.setdefault((step.case_id, step.repetition), {})[
                step.strategy == plan.baseline
            ] = (row.passed is True) if settled and row is not None else None
        deltas = [
            int(bool(pair[False])) - int(bool(pair[True]))
            for pair in pairs.values()
            if pair.get(True) is not None and pair.get(False) is not None
        ]
        reasons: list[str] = []
        outcome: HoldoutOutcome
        delta = None
        if baseline.quality is None or candidate.quality is None:
            outcome = "inconclusive"
            reasons.append("held-out-evidence-incomplete")
        else:
            delta = candidate.quality - baseline.quality
            selection = select_candidate(measures[0], (measures[1],), plan.selection)
            if selection.action != "recommend":
                reasons.append("selection-policy-not-met")
            if delta < plan.draft.minimum_improvement:
                reasons.append("quality-improvement-below-minimum")
            outcome = "rejected" if reasons else "supported"
            if not reasons:
                reasons.append("held-out-policy-improvement")
        limitations = [
            "advisory-only",
            "no-automatic-promotion",
            "single-held-out-evaluation",
        ]
        if plan.independence != "first-use":
            limitations.append("dataset-previously-used-not-independent")
        if plan.evidence != "measured-provider":
            limitations.append("fixture-evidence-not-real-performance")
        ordered = tuple(
            observations[step.intent.request_id]
            for step in plan.attempts
            if step.intent.request_id in observations
        )
        return HoldoutReport(
            plan_sha256=plan.digest,
            evidence=plan.evidence,
            observations=ordered,
            baseline=baseline,
            candidate=candidate,
            improvements=deltas.count(1),
            regressions=deltas.count(-1),
            ties=deltas.count(0),
            quality_delta=delta,
            outcome=outcome,
            reasons=tuple(reasons),
            independence=plan.independence,
            limitations=tuple(limitations),
        )

    def _publish(self, plan: HoldoutPlan) -> HoldoutReport:
        with self._providers.transaction(write=True) as db:
            row = self._row(db, plan.draft.project_id, plan.draft.evaluation_id)
            if row["report"] is not None:
                return self._read(row)
            report = self._report(plan)
            db.execute(
                """UPDATE provider_holdouts SET report_sha256 = ?, report = ?
                WHERE project_id = ? AND evaluation_id = ?""",
                (
                    report.digest,
                    report.model_dump_json(),
                    plan.draft.project_id,
                    plan.draft.evaluation_id,
                ),
            )
        return report

    @staticmethod
    def _read(row: sqlite3.Row) -> HoldoutReport:
        if row["report"] is None:
            raise ProviderError("holdout-report-unavailable")
        report = HoldoutReport.model_validate_json(row["report"])
        if (
            report.digest != row["report_sha256"]
            or report.plan_sha256 != row["plan_sha256"]
        ):
            raise ProviderError("holdout-report-integrity-failed")
        return report

    def report(self, project_id: str, evaluation_id: str) -> HoldoutReport:
        with self._providers.transaction() as db:
            return self._read(self._row(db, project_id, evaluation_id))

    def reported_for(
        self, project_id: str, optimization_id: str
    ) -> tuple[tuple[HoldoutPlan, HoldoutReport], ...]:
        """Verified published held-out reports of one optimization."""
        with self._providers.transaction() as db:
            rows = db.execute(
                """SELECT * FROM provider_holdouts
                WHERE project_id = ? AND report IS NOT NULL
                ORDER BY evaluation_id""",
                (project_id,),
            ).fetchall()
            found = []
            for row in rows:
                plan = self._plan(row)
                if plan.draft.optimization_id == optimization_id:
                    found.append((plan, self._read(row)))
        return tuple(found)

    def recover(self, project_id: str, evaluation_id: str) -> HoldoutReport:
        job = self._jobs.get(project_id, evaluation_id)
        if job is None or job.status in {"queued", "running"}:
            raise ProviderError("holdout-recovery-not-ready")
        plan = self.plan(project_id, evaluation_id)
        recorded = self._publish(plan)
        if self._report(plan) != recorded:
            raise ProviderError("holdout-report-integrity-failed")
        return recorded

    def progress(self, project_id: str, evaluation_id: str) -> HoldoutProgress:
        with self._providers.transaction() as db:
            row = self._row(db, project_id, evaluation_id)
            plan = self._plan(row)
            approved = row["approval"] is not None
            available = row["report"] is not None
        return HoldoutProgress(
            plan_sha256=plan.digest,
            planned=len(plan.attempts),
            observed=len(self._observations(plan)),
            approved=approved,
            report_available=available,
        )
