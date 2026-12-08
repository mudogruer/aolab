"""Frozen, bounded synthetic development studies over the protected provider runtime."""

import sqlite3
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from agent_optimizer_lab.contracts import (
    CostUsd,
    Count,
    JsonValue,
    NonNegativeFloat,
    RequiredText,
    SignedDecimal,
    UnitScore,
    _money_subtract,
    _money_sum,
)
from agent_optimizer_lab.control import input_digest
from agent_optimizer_lab.optimization.selection import (
    CandidateMeasurement,
    CandidateSelection,
    SelectionPolicy,
    select_candidate,
)
from agent_optimizer_lab.providers.catalog import ProviderIdentity, RecordRef
from agent_optimizer_lab.providers.inference import (
    INPUT_CONTRACT,
    OBJECT_OUTPUT_CONTRACT,
    OUTPUT_CONTRACT,
)
from agent_optimizer_lab.providers.registry import ProviderRegistry
from agent_optimizer_lab.providers.vault import ProviderError
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel, Timestamp
from agent_optimizer_lab.runtime.gateway import (
    RuntimeGateway,
    RuntimeGatewayError,
    RuntimeRequest,
)
from agent_optimizer_lab.runtime.ledger import (
    ProviderCapacityIssue,
    RuntimeIntent,
    RuntimeLedgerError,
    SQLiteExecutionLedger,
)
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
from agent_optimizer_lab.service.research_assets import (
    AssetError,
    DatasetCase,
    DatasetDefinition,
    DatasetOrigin,
    DatasetSource,
    EvaluatorDefinition,
    ManagedSuite,
    ManagedSuiteView,
    PromptBinding,
    RegisterManagedSuite,
    ResearchAssets,
    normalized_case_digest,
)
from agent_optimizer_lab.workflow import exact_match_policy_digest

STUDY_HANDLER = "provider-development-study"


class DevelopmentCase(ResearchModel):
    case_id: PublicId
    text: Annotated[RequiredText, Field(max_length=32768)]
    expected_answer: Annotated[RequiredText, Field(max_length=32768)] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    expected_object: dict[str, JsonValue] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def _expected(self) -> Self:
        if (self.expected_answer is None) == (self.expected_object is None):
            raise ValueError("exactly one expected answer or object is required")
        return self


class DevelopmentSuite(ResearchModel):
    ref: RecordRef
    scope: DeploymentScope
    provenance: DatasetOrigin = "synthetic-development"
    cases: tuple[DevelopmentCase, ...] = Field(min_length=1, max_length=32)
    evaluator: EvaluatorDefinition | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # Public labelled suites only; omitted for synthetic suites, whose digests
    # are therefore unchanged.
    source: DatasetSource | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def _declared_origin(self) -> Self:
        # Origin and declaration must agree, and a public dataset may reach a
        # provider only with recorded transmission permission.
        if (self.provenance == "public-labelled") != (self.source is not None) or (
            self.source is not None and not self.source.provider_transmission
        ):
            raise ValueError("suite provenance does not match its dataset source")
        return self

    @property
    def evaluator_digest(self) -> str:
        if self.evaluator is None:
            return exact_match_policy_digest()
        return input_digest(self.evaluator.model_dump(mode="json"))

    def score(self, actual: JsonValue, case: DevelopmentCase) -> bool:
        if case.expected_object is not None:
            return (
                input_digest(actual) == input_digest(case.expected_object)
                if self.evaluator is None
                else self.evaluator.compare(actual, case.expected_object)
            )
        if self.evaluator is None:
            return actual == {"answer": case.expected_answer}
        if self.evaluator.method == "normalized-string":
            return isinstance(actual, dict) and self.evaluator.compare(
                actual.get("answer"), case.expected_answer
            )
        return self.evaluator.compare(actual, {"answer": case.expected_answer})

    @model_validator(mode="after")
    def _unique(self) -> Self:
        if len({case.case_id for case in self.cases}) != len(self.cases):
            raise ValueError("case IDs must be distinct")
        return self

    @property
    def digest(self) -> str:
        return input_digest(self.model_dump(mode="json"))


def scored_cases(
    records: Iterable[DatasetCase], *, structured: bool
) -> list[DevelopmentCase]:
    """Convert published dataset cases into text inputs and contract expectations."""
    cases: list[DevelopmentCase] = []
    for record in records:
        text = record.input
        expected = record.expected
        if isinstance(text, dict) and set(text) == {"text"}:
            text = text["text"]
        if (
            not structured
            and isinstance(expected, dict)
            and set(expected) == {"answer"}
        ):
            expected = expected["answer"]
        if not isinstance(text, str) or not isinstance(
            expected, dict if structured else str
        ):
            raise AssetError("study-cases-must-be-text-answers", status=422)
        try:
            cases.append(
                DevelopmentCase(
                    case_id=record.case_id,
                    text=text,
                    expected_object=expected if isinstance(expected, dict) else None,
                    expected_answer=expected if isinstance(expected, str) else None,
                )
            )
        except ValueError:
            raise AssetError("study-cases-must-be-text-answers", status=422) from None
    return cases


def evaluator_compatible(definition: EvaluatorDefinition, *, structured: bool) -> bool:
    """Reject evaluators whose criteria can never pass for the task output contract.

    Answer-envelope tasks compare only the ``answer`` field. Object tasks compare
    whole objects. Combined criteria always receive the provider object, so a
    string comparison inside them is never satisfiable.
    """
    combined = definition.method == "all"
    for rule in definition.rules():
        if rule.method == "normalized-string" and (structured or combined):
            return False
        if structured:
            continue
        if rule.method == "json-fields" and rule.fields != ("answer",):
            return False
        if rule.method == "schema":
            assert rule.output_schema is not None
            fields = rule.output_schema.fields
            if len(fields) != 1 or (fields[0].name, fields[0].kind) != (
                "answer",
                "string",
            ):
                return False
    return True


class SuiteAvailability(ResearchModel):
    ref: RecordRef
    scope: DeploymentScope
    digest: Digest
    evaluator_sha256: Digest
    case_ids: tuple[PublicId, ...]
    provenance: DatasetOrigin = "synthetic-development"
    source: DatasetSource | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class StudyDraft(ResearchModel):
    study_id: PublicId
    suite: RecordRef
    scope: DeploymentScope
    hypothesis: Annotated[RequiredText, Field(max_length=1000)]
    baseline: StrategyRef
    candidates: tuple[StrategyRef, ...] = Field(min_length=1, max_length=4)
    case_ids: tuple[PublicId, ...] = Field(default=(), max_length=32)
    repetitions: Annotated[Count, Field(ge=1, le=3)] = 1
    order: Literal["fixed", "rotate-by-case"] = "rotate-by-case"
    max_requests: Annotated[Count, Field(gt=0, le=100)]
    max_cost_usd: CostUsd
    deadline: Timestamp
    minimum_improvement: UnitScore
    require_measured_cost: bool = True
    selection: SelectionPolicy
    artifact_retention: Literal["metadata-only"] = "metadata-only"

    @model_validator(mode="after")
    def _distinct(self) -> Self:
        if self.baseline in self.candidates or len(set(self.candidates)) != len(
            self.candidates
        ):
            raise ValueError("choose distinct baseline and candidate revisions")
        if len(set(self.case_ids)) != len(self.case_ids):
            raise ValueError("case IDs must be distinct")
        return self


class StudyAttempt(ResearchModel):
    case_id: PublicId
    repetition: Count
    strategy: StrategyRef
    intent: RuntimeIntent


class StudyPlan(ResearchModel):
    draft: StudyDraft
    suite: SuiteAvailability
    attempts: tuple[StudyAttempt, ...]
    reservation_usd: CostUsd

    @property
    def digest(self) -> str:
        return input_digest(self.model_dump(mode="json"))


class StudyPreflight(ResearchModel):
    plan: StudyPlan
    plan_sha256: Digest


class StudyPreflightView(StudyPreflight):
    capacity: tuple[ProviderCapacityIssue, ...]


class StudyApproval(ResearchModel):
    approval_id: PublicId
    plan_sha256: Digest
    max_requests: Annotated[Count, Field(gt=0, le=100)]
    max_cost_usd: CostUsd
    expires_at: Timestamp


class FreezeStudy(ResearchModel):
    draft: StudyDraft
    plan_sha256: Digest


class StudyObservation(ResearchModel):
    request_id: PublicId
    receipt_sha256: Digest | None = None
    passed: bool | None = None
    valid_output: bool = False
    cost_usd: CostUsd | None = None
    latency_ms: float | None = None
    total_tokens: Count | None = None
    status: PublicId


class RecordedStudyObservation(StudyObservation):
    error_code: PublicId | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class StudyCounts(ResearchModel):
    planned: Count
    attempted: Count
    successful: Count
    failed: Count
    refused: Count
    uncertain: Count
    replayed: Count
    scored: Count


type StudyOutcome = Literal["pass", "fail", "inconclusive"]


class StudyArm(ResearchModel):
    strategy: StrategyRef
    planned: Count
    evaluated: Count
    passed: Count
    improvements: Count
    regressions: Count
    ties: Count
    quality: UnitScore | None = None
    measured_cost_usd: CostUsd | None = None
    outcome: StudyOutcome


class StudyReport(ResearchModel):
    plan_sha256: Digest
    # Dataset origin of the suite, not execution evidence.
    source: DatasetOrigin = "synthetic-development"
    observations: tuple[StudyObservation, ...]
    arms: tuple[StudyArm, ...]
    selection: CandidateSelection

    @property
    def digest(self) -> str:
        return input_digest(self.model_dump(mode="json"))


class StudyArtifact(StudyReport):
    observations: tuple[RecordedStudyObservation, ...]
    counts: StudyCounts | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    outcome: StudyOutcome | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    def view(self) -> "StudyReportView":
        outcome, selection = _scientific_decision(self.arms, self.selection)
        return StudyReportView(
            recorded_artifact=self,
            artifact_sha256=self.digest,
            effective_outcome=outcome,
            effective_selection=selection,
            counts=_counts(sum(arm.planned for arm in self.arms), self.observations),
        )


class StudyReportView(ResearchModel):
    recorded_artifact: StudyArtifact
    artifact_sha256: Digest
    effective_outcome: StudyOutcome
    effective_selection: CandidateSelection
    counts: StudyCounts

    def v1_report(self) -> StudyReport:
        artifact = self.recorded_artifact
        selection = self.effective_selection
        if selection.reason == "comparison-evidence-incomplete":
            selection = selection.model_copy(
                update={"reason": "no-eligible-configuration"}
            )
        return StudyReport(
            plan_sha256=artifact.plan_sha256,
            source=artifact.source,
            observations=tuple(
                StudyObservation.model_validate(
                    {
                        **row.model_dump(exclude={"error_code"}),
                        "status": row.error_code
                        if row.status == "refused"
                        and row.receipt_sha256 is None
                        and row.error_code
                        else row.status,
                    }
                )
                for row in artifact.observations
            ),
            arms=artifact.arms,
            selection=selection,
        )


class StudyArmMetrics(ResearchModel):
    strategy: StrategyRef
    selection_id: Digest
    input_tokens: Count | None
    output_tokens: Count | None
    total_tokens: Count | None
    average_latency_ms: NonNegativeFloat | None
    estimated_cost_delta_usd: SignedDecimal | None


class StudyComparisonView(StudyReportView):
    comparison: tuple[StudyArmMetrics, ...]


class StudyArmProvenance(ResearchModel):
    strategy: StrategyRef
    provider: ProviderIdentity | None
    prompt: PromptBinding | None
    observed_latencies_ms: tuple[NonNegativeFloat, ...]


class StudyAnalysisView(StudyComparisonView):
    draft: StudyDraft
    suite: SuiteAvailability
    research_assets: ManagedSuiteView | None
    arm_provenance: tuple[StudyArmProvenance, ...]


class StudyProgress(ResearchModel):
    plan_sha256: Digest
    planned: Count
    observed: Count
    approved: bool
    report_available: bool


class StudyProgressView(StudyProgress):
    counts: StudyCounts

    def v1_progress(self) -> StudyProgress:
        return StudyProgress.model_validate(self.model_dump(exclude={"counts"}))


def _counts(planned: int, rows: tuple[StudyObservation, ...]) -> StudyCounts:
    successful = sum(row.status == "executed" for row in rows)
    failed = sum(row.status == "failed" for row in rows)
    uncertain = sum(row.status == "uncertain" for row in rows)
    replayed = sum(row.status == "replayed" for row in rows)
    return StudyCounts(
        planned=planned,
        attempted=len(rows),
        successful=successful,
        failed=failed,
        refused=len(rows) - successful - failed - uncertain - replayed,
        uncertain=uncertain,
        replayed=replayed,
        scored=sum(row.passed is not None for row in rows),
    )


class ProviderStudies:
    """Pair host fixtures, a separate owner approval, and an immutable job."""

    def __init__(
        self,
        providers: ProviderRegistry,
        registry: SQLiteRuntimeRegistry,
        gateway: RuntimeGateway,
        jobs: JobStore,
        ledger: SQLiteExecutionLedger,
        suites: Iterable[DevelopmentSuite],
        *,
        execution_enabled: bool,
    ) -> None:
        if providers.path != jobs.path or providers.path != ledger.path:
            raise ValueError(
                "provider studies, jobs, and ledger must share SQLite state"
            )
        self._providers = providers
        self._registry = registry
        self._gateway = gateway
        self._jobs = jobs
        self._ledger = ledger
        self._enabled = execution_enabled
        self._assets = ResearchAssets(registry.path)
        self._suites: dict[tuple[str, int], DevelopmentSuite] = {}
        for suite in suites:
            key = (suite.ref.identity, suite.ref.revision)
            if key in self._suites:
                raise ValueError("development suite revision duplicated")
            self._suites[key] = suite
        with providers.transaction(write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS provider_studies (
                project_id TEXT NOT NULL, study_id TEXT NOT NULL,
                plan_sha256 TEXT NOT NULL, plan TEXT NOT NULL,
                approval_id TEXT UNIQUE, approval_sha256 TEXT, approval TEXT,
                report_sha256 TEXT, report TEXT,
                quarantined INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (project_id, study_id)
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS provider_study_observations (
                project_id TEXT NOT NULL, study_id TEXT NOT NULL,
                request_id TEXT NOT NULL, digest TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY (project_id, study_id, request_id)
            )""")

    @staticmethod
    def _summary(suite: DevelopmentSuite) -> SuiteAvailability:
        return SuiteAvailability(
            ref=suite.ref,
            scope=suite.scope,
            digest=suite.digest,
            evaluator_sha256=suite.evaluator_digest,
            case_ids=tuple(case.case_id for case in suite.cases),
            provenance=suite.provenance,
            source=suite.source,
        )

    def _installed_suites(self, project_id: str) -> Iterable[DevelopmentSuite]:
        yield from (
            suite
            for suite in self._suites.values()
            if suite.scope.project_id == project_id
        )
        for linked in self._assets.managed_suites(project_id):
            yield DevelopmentSuite.model_validate(linked.definition)

    def suites(self, project_id: str) -> tuple[SuiteAvailability, ...]:
        return tuple(
            self._summary(suite) for suite in self._installed_suites(project_id)
        )

    def link_assets(self, payload: RegisterManagedSuite) -> ManagedSuite:
        source = payload.source_task
        project = source.project_id
        dataset = self._assets.revision(project, "datasets", payload.dataset)
        evaluator = self._assets.revision(project, "evaluators", payload.evaluator)
        definition = EvaluatorDefinition.model_validate(evaluator.definition)
        source_task = self._registry.get_task(source)
        if source_task is None:
            raise AssetError("study-provider-task-required", status=422)
        structured = source_task.output_contract_id == OBJECT_OUTPUT_CONTRACT
        if not evaluator_compatible(definition, structured=structured):
            raise AssetError("study-evaluator-fields-incompatible", status=422)
        declared = DatasetDefinition.model_validate(dataset.definition)
        # The attestation must match the dataset's recorded origin: a public
        # labelled dataset is never linked as synthetic, nor the reverse.
        if (declared.source is None) != (payload.synthetic_development is True):
            raise AssetError("study-dataset-provenance-mismatch", status=422)
        if declared.source is not None and not declared.source.provider_transmission:
            raise AssetError("study-dataset-transmission-not-authorized", status=422)
        records = declared.cases
        development = [case for case in records if case.split == "development"]
        if not 1 <= len(development) <= 32:
            raise AssetError("study-development-case-limit", status=422)
        scope = source.model_copy(update={"task_version": payload.task_version})
        if scope.task_version <= source.task_version:
            raise AssetError("study-task-version-must-advance", status=422)
        cases = scored_cases(development, structured=structured)
        identity = input_digest(
            [
                scope.model_dump(mode="json"),
                dataset.definition_sha256,
                evaluator.definition_sha256,
                dataset.ref.model_dump(mode="json"),
                evaluator.ref.model_dump(mode="json"),
            ]
        )
        suite = DevelopmentSuite(
            ref=RecordRef(identity="managed-" + identity[:40], revision=1),
            scope=scope,
            cases=tuple(cases),
            evaluator=definition if definition.method != "exact-match" else None,
            provenance=declared.origin,
            source=declared.source,
        )
        link = ManagedSuite(
            ref=suite.ref,
            scope=scope,
            dataset=dataset.ref,
            evaluator=evaluator.ref,
            definition=suite.model_dump(mode="json"),
        )
        with self._assets.transaction(write=True) as db:
            prior = self._registry.get_task(source, connection=db)
            if (
                prior is None
                or prior.input_contract_id != INPUT_CONTRACT
                or prior.output_contract_id
                not in {OUTPUT_CONTRACT, OBJECT_OUTPUT_CONTRACT}
            ):
                raise AssetError("study-provider-task-required", status=422)
            decision = prior.decision.model_copy(
                update={
                    "dataset_id": suite.ref.identity,
                    "dataset_sha256": suite.digest,
                    "evaluator_sha256": suite.evaluator_digest,
                }
            )
            task = prior.model_copy(update={"scope": scope, "decision": decision})
            self._registry.register_task(task, connection=db)
            self._assets.add_suite(db, link)
        return link

    def development_input_digests(self, project_id: str) -> set[str]:
        return {
            normalized_case_digest(case.text)
            for suite in self._installed_suites(project_id)
            for case in suite.cases
        }

    def _suite(self, scope: DeploymentScope, ref: RecordRef) -> DevelopmentSuite:
        suite = next(
            (
                candidate
                for candidate in self._installed_suites(scope.project_id)
                if candidate.ref == ref and candidate.scope == scope
            ),
            None,
        )
        task = self._registry.get_task(scope)
        if (
            suite is None
            or suite.scope != scope
            or task is None
            or task.decision.dataset_id != suite.ref.identity
            or task.decision.dataset_sha256 != suite.digest
            or task.decision.evaluator_sha256 != suite.evaluator_digest
        ):
            raise ProviderError("study-suite-not-registered")
        with self._providers.transaction() as db:
            if db.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'comparative_cases'"
            ).fetchone():
                sealed = db.execute(
                    "SELECT input_digest FROM comparative_cases WHERE project = ?",
                    (scope.project_id,),
                )
                inputs = {normalized_case_digest(case.text) for case in suite.cases}
                if any(row[0] in inputs for row in sealed):
                    raise ProviderError("study-cases-sealed-for-comparative-evaluation")
        return suite

    def suite(self, scope: DeploymentScope, ref: RecordRef) -> DevelopmentSuite:
        """Return one registered suite whose task still pins its exact digests."""
        return self._suite(scope, ref)

    def summary(self, suite: DevelopmentSuite) -> SuiteAvailability:
        return self._summary(suite)

    def preflight(self, draft: StudyDraft) -> StudyPreflight:
        reviewed = self.preflight_view(draft)
        return StudyPreflight(plan=reviewed.plan, plan_sha256=reviewed.plan_sha256)

    def preflight_view(self, draft: StudyDraft) -> StudyPreflightView:
        now = datetime.now(UTC)
        if not now < draft.deadline <= now + timedelta(hours=1):
            raise ProviderError("study-deadline-out-of-range")
        suite = self._suite(draft.scope, draft.suite)
        cases = {case.case_id: case for case in suite.cases}
        selected = draft.case_ids or tuple(cases)
        arms = (draft.baseline, *draft.candidates)
        project = self._registry.get_project(
            draft.scope.project_id, draft.scope.project_version
        )
        if project is None or not set(arms) <= set(project.allowed_strategies):
            raise ProviderError("study-strategy-not-registered")
        count = len(selected) * len(arms) * draft.repetitions
        if not set(selected) <= cases.keys() or count > draft.max_requests:
            raise ProviderError("study-plan-over-limit")
        steps = []
        for repetition in range(draft.repetitions):
            for position, case_id in enumerate(selected):
                offset = (
                    (repetition + position) % len(arms)
                    if draft.order == "rotate-by-case"
                    else 0
                )
                for arm in (*arms[offset:], *arms[:offset]):
                    request_id = "study-" + input_digest(
                        [
                            draft.scope.digest,
                            draft.study_id,
                            case_id,
                            repetition,
                            arm.model_dump(mode="json"),
                        ]
                    )
                    request = RuntimeRequest(
                        scope=draft.scope,
                        request_id=request_id,
                        input={"text": cases[case_id].text},
                        deadline=draft.deadline,
                    )
                    intent = self._gateway.study_intent(
                        request, arm, max_cost=draft.max_cost_usd
                    )
                    steps.append(
                        StudyAttempt(
                            case_id=case_id,
                            repetition=repetition,
                            strategy=arm,
                            intent=intent,
                        )
                    )
        total = _money_sum(step.intent.reservation_usd for step in steps)
        if total > draft.max_cost_usd:
            raise ProviderError("study-plan-over-budget")
        with self._providers.transaction() as db:
            db.execute("BEGIN")
            capacity = self._gateway.check_study_capacity(
                draft.scope, tuple(step.intent for step in steps), connection=db
            )
        plan = StudyPlan(
            draft=draft,
            suite=self._summary(suite),
            attempts=tuple(steps),
            reservation_usd=total,
        )
        return StudyPreflightView(plan=plan, plan_sha256=plan.digest, capacity=capacity)

    @staticmethod
    def _row(db: sqlite3.Connection, project_id: str, study_id: str) -> sqlite3.Row:
        row: sqlite3.Row | None = db.execute(
            "SELECT * FROM provider_studies WHERE project_id = ? AND study_id = ?",
            (project_id, study_id),
        ).fetchone()
        if row is None:
            raise ProviderError("study-not-found")
        return row

    @staticmethod
    def _plan(row: sqlite3.Row) -> StudyPlan:
        plan = StudyPlan.model_validate_json(row["plan"])
        if plan.digest != row["plan_sha256"]:
            raise ProviderError("study-plan-integrity-failed")
        return plan

    @staticmethod
    def _approval(row: sqlite3.Row) -> StudyApproval:
        if row["approval"] is None:
            raise ProviderError("study-approval-unavailable")
        approval = StudyApproval.model_validate_json(row["approval"])
        if (
            approval.approval_id != row["approval_id"]
            or input_digest(approval.model_dump(mode="json")) != row["approval_sha256"]
        ):
            raise ProviderError("study-approval-integrity-failed")
        return approval

    def study_ids(self, project_id: str) -> tuple[str, ...]:
        """Identities of every frozen study of one project, in identity order."""
        with self._providers.transaction() as db:
            rows = db.execute(
                "SELECT study_id FROM provider_studies WHERE project_id = ? "
                "ORDER BY study_id",
                (project_id,),
            ).fetchall()
        return tuple(row[0] for row in rows)

    def plan(self, project_id: str, study_id: str) -> StudyPlan:
        """Return one frozen plan after checking its digest."""
        with self._providers.transaction() as db:
            return self._plan(self._row(db, project_id, study_id))

    def freeze(self, draft: StudyDraft, expected_digest: str) -> StudyPreflight:
        checked = self.preflight(draft)
        if checked.plan_sha256 != expected_digest:
            raise ProviderError("study-plan-changed")
        with self._providers.transaction(write=True) as db:
            db.execute(
                """INSERT OR IGNORE INTO provider_studies
                (project_id, study_id, plan_sha256, plan) VALUES (?, ?, ?, ?)""",
                (
                    draft.scope.project_id,
                    draft.study_id,
                    expected_digest,
                    checked.plan.model_dump_json(),
                ),
            )
            if (
                self._plan(self._row(db, draft.scope.project_id, draft.study_id))
                != checked.plan
            ):
                raise ProviderError("study-identity-conflict")
        return checked

    def enqueue(
        self, project_id: str, study_id: str, approval: StudyApproval
    ) -> JobReceipt:
        if not self._enabled:
            raise ProviderError("study-execution-disabled")
        with self._providers.transaction(write=True) as db:
            row = self._row(db, project_id, study_id)
            plan = self._plan(row)
            if row["quarantined"]:
                raise ProviderError("study-restored-approval-quarantined")
            submission = JobSubmission(
                scope=plan.draft.scope,
                job_id=study_id,
                kind="experiment",
                handler_id=STUDY_HANDLER,
            )
            previous = row["approval"] is not None
            if previous:
                if self._approval(row) != approval:
                    raise ProviderError("study-approval-already-claimed")
                if self._jobs.get(project_id, study_id, db=db) is not None:
                    return self._jobs.enqueue(submission, db=db)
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
                raise ProviderError("study-approval-mismatch")
            self._gateway.check_study_capacity(
                plan.draft.scope,
                tuple(step.intent for step in plan.attempts),
                connection=db,
            )
            if not previous:
                if db.execute(
                    "SELECT 1 FROM provider_studies WHERE approval_id = ?",
                    (approval.approval_id,),
                ).fetchone():
                    raise ProviderError("study-approval-already-claimed")
                db.execute(
                    """UPDATE provider_studies
                    SET approval_id = ?, approval_sha256 = ?, approval = ?
                    WHERE project_id = ? AND study_id = ?""",
                    (
                        approval.approval_id,
                        input_digest(approval.model_dump(mode="json")),
                        approval.model_dump_json(),
                        project_id,
                        study_id,
                    ),
                )
            return self._jobs.enqueue(submission, db=db)

    def run(
        self, submission: JobSubmission, cancelled: Callable[[], bool]
    ) -> JobSummary:
        project_id = submission.scope.project_id
        with self._providers.transaction() as db:
            row = self._row(db, project_id, submission.job_id)
            plan = self._plan(row)
            if row["quarantined"]:
                raise ProviderError("study-restored-approval-quarantined")
            approval = self._approval(row)
        if (
            not self._enabled
            or submission.scope != plan.draft.scope
            or approval.plan_sha256 != plan.digest
        ):
            raise ProviderError("study-approval-mismatch")
        suite = self._suite(plan.draft.scope, plan.draft.suite)
        if suite.digest != plan.suite.digest:
            raise ProviderError("study-suite-changed")
        cases = {case.case_id: case for case in suite.cases}
        for step in plan.attempts:
            if cancelled() or datetime.now(UTC) >= min(
                plan.draft.deadline, approval.expires_at
            ):
                break
            case = cases[step.case_id]
            request_id = step.intent.request_id
            request = RuntimeRequest(
                scope=submission.scope,
                request_id=request_id,
                input={"text": case.text},
                deadline=plan.draft.deadline,
            )
            try:
                response = self._gateway.execute_study_attempt(
                    request,
                    step.intent,
                    expires_at=approval.expires_at,
                    cancelled=cancelled,
                    authority_id="approval-"
                    + input_digest([approval.approval_id, request_id]),
                )
            except (ProviderError, RuntimeGatewayError, RuntimeLedgerError) as exc:
                self._store_observation(
                    plan,
                    RecordedStudyObservation(
                        request_id=request_id, status="refused", error_code=exc.code
                    ),
                )
                break
            observed = (
                response.attempt.observation if response.attempt is not None else None
            )
            valid = (
                response.status == "executed"
                and observed is not None
                and observed.output_valid is True
            )
            self._store_observation(
                plan,
                RecordedStudyObservation(
                    request_id=request_id,
                    receipt_sha256=input_digest(
                        response.attempt.model_dump(mode="json")
                    )
                    if response.attempt is not None
                    else None,
                    status=response.status,
                    error_code=response.error_code,
                    valid_output=valid,
                    passed=suite.score(response.output, case) if valid else None,
                    latency_ms=observed.metrics.latency_ms if observed else None,
                    cost_usd=observed.metrics.cost_usd if observed else None,
                    total_tokens=observed.provider.total_tokens
                    if observed and observed.provider
                    else None,
                ),
            )
            if response.status in {"uncertain", "refused", "replayed", "abstained"}:
                break
        report = self._publish(plan)
        return JobSummary(
            outcome=report.outcome or "inconclusive",
            observations=len(report.observations),
            report_sha256=report.digest,
            reason_codes=("synthetic-development",),
        )

    def _store_observation(
        self, plan: StudyPlan, observation: RecordedStudyObservation
    ) -> None:
        with self._providers.transaction(write=True) as db:
            db.execute(
                "INSERT INTO provider_study_observations VALUES (?, ?, ?, ?, ?)",
                (
                    plan.draft.scope.project_id,
                    plan.draft.study_id,
                    observation.request_id,
                    input_digest(observation.model_dump(mode="json")),
                    observation.model_dump_json(),
                ),
            )

    @staticmethod
    def _observations(
        db: sqlite3.Connection, plan: StudyPlan
    ) -> dict[str, RecordedStudyObservation]:
        observations = {}
        planned_ids = {step.intent.request_id for step in plan.attempts}
        for row in db.execute(
            """SELECT request_id, digest, payload FROM provider_study_observations
                WHERE project_id = ? AND study_id = ?""",
            (plan.draft.scope.project_id, plan.draft.study_id),
        ):
            value = RecordedStudyObservation.model_validate_json(row["payload"])
            if (
                value.request_id not in planned_ids
                or value.request_id != row["request_id"]
                or input_digest(value.model_dump(mode="json")) != row["digest"]
            ):
                raise ProviderError("study-observation-integrity-failed")
            observations[value.request_id] = value
        return observations

    def _publish(self, plan: StudyPlan) -> StudyArtifact:
        project = plan.draft.scope.project_id
        study = plan.draft.study_id
        with self._providers.transaction(write=True) as db:
            observations = self._observations(db, plan)
            old = self._row(db, project, study)
            if old["report"] is not None or old["report_sha256"] is not None:
                recorded = self._read_artifact(old)
                reconstructed = _report(
                    plan, observations, legacy=recorded.outcome is None
                )
                if reconstructed.digest != recorded.digest:
                    raise ProviderError("study-report-integrity-failed")
                return recorded
            report = _report(plan, observations)
            db.execute(
                """UPDATE provider_studies SET report_sha256 = ?, report = ?
                WHERE project_id = ? AND study_id = ?""",
                (report.digest, report.model_dump_json(), project, study),
            )
        return report

    def recover(self, project_id: str, study_id: str) -> StudyArtifact:
        job = self._jobs.get(project_id, study_id)
        if job is None or job.status in {"queued", "running"}:
            raise ProviderError("study-recovery-not-ready")
        with self._providers.transaction() as db:
            plan = self._plan(self._row(db, project_id, study_id))
        return self._publish(plan)

    @staticmethod
    def _read_artifact(row: sqlite3.Row) -> StudyArtifact:
        if row["report"] is None:
            raise ProviderError("study-report-unavailable")
        report = StudyArtifact.model_validate_json(row["report"])
        if (
            report.digest != row["report_sha256"]
            or report.plan_sha256 != row["plan_sha256"]
        ):
            raise ProviderError("study-report-integrity-failed")
        return report

    def report(self, project_id: str, study_id: str) -> StudyArtifact:
        with self._providers.transaction() as db:
            return self._read_artifact(self._row(db, project_id, study_id))

    def comparison_view(self, project_id: str, study_id: str) -> StudyComparisonView:
        """Read metric metadata without changing the report or its digest."""
        with self._providers.transaction() as db:
            row = self._row(db, project_id, study_id)
            plan = self._plan(row)
            artifact = self._read_artifact(row)

        journal = {row.request_id: row for row in artifact.observations}
        baseline_cost = artifact.arms[0].measured_cost_usd
        comparison = []
        for arm in artifact.arms:
            inputs: list[int] = []
            outputs: list[int] = []
            totals: list[int] = []
            latencies: list[float] = []
            for step in plan.attempts:
                if step.strategy != arm.strategy:
                    continue
                observed = journal.get(step.intent.request_id)
                if observed is None:
                    continue
                if observed.total_tokens is not None:
                    totals.append(observed.total_tokens)
                if observed.latency_ms is not None:
                    latencies.append(observed.latency_ms)
                if observed.receipt_sha256 is None:
                    continue
                receipt = self._ledger.get(project_id, step.intent.request_id)
                if (
                    receipt is None
                    or receipt.observation is None
                    or receipt.intent.digest != step.intent.digest
                    or input_digest(receipt.model_dump(mode="json"))
                    != observed.receipt_sha256
                ):
                    continue
                if receipt.observation.metrics.input_tokens is not None:
                    inputs.append(receipt.observation.metrics.input_tokens)
                if receipt.observation.metrics.output_tokens is not None:
                    outputs.append(receipt.observation.metrics.output_tokens)
            cost = arm.measured_cost_usd
            comparison.append(
                StudyArmMetrics(
                    strategy=arm.strategy,
                    selection_id=input_digest(arm.strategy.model_dump(mode="json")),
                    input_tokens=sum(inputs) if len(inputs) == arm.planned else None,
                    output_tokens=sum(outputs) if len(outputs) == arm.planned else None,
                    total_tokens=sum(totals) if len(totals) == arm.planned else None,
                    average_latency_ms=sum(latencies) / len(latencies)
                    if latencies and len(latencies) == arm.planned
                    else None,
                    estimated_cost_delta_usd=_money_subtract(cost, baseline_cost)
                    if cost is not None and baseline_cost is not None
                    else None,
                )
            )
        return StudyComparisonView(
            **artifact.view().model_dump(), comparison=tuple(comparison)
        )

    def analysis(self, project_id: str, study_id: str) -> StudyAnalysisView:
        with self._providers.transaction() as db:
            plan = self._plan(self._row(db, project_id, study_id))
        view = self.comparison_view(project_id, study_id)
        scope = plan.draft.scope
        bindings = {
            row.strategy: row
            for row in self._assets.prompt_bindings(project_id, scope.project_version)
        }
        observations = {
            row.request_id: row for row in view.recorded_artifact.observations
        }
        provenance = []
        for arm in view.recorded_artifact.arms:
            attempts = [step for step in plan.attempts if step.strategy == arm.strategy]
            latencies = [
                observed.latency_ms
                for step in attempts
                if (observed := observations.get(step.intent.request_id)) is not None
                and observed.latency_ms is not None
            ]
            identities = {step.intent.provider for step in attempts}
            provider = next(iter(identities)) if len(identities) == 1 else None
            provenance.append(
                StudyArmProvenance(
                    strategy=arm.strategy,
                    provider=provider,
                    prompt=bindings.get(arm.strategy),
                    observed_latencies_ms=tuple(latencies),
                )
            )
        linked = next(
            (
                row
                for row in self._assets.managed_suites(project_id)
                if row.ref == plan.suite.ref and row.scope == scope
            ),
            None,
        )
        assets = (
            ManagedSuiteView(
                ref=linked.ref,
                scope=linked.scope,
                dataset=linked.dataset,
                evaluator=linked.evaluator,
            )
            if linked
            else None
        )
        return StudyAnalysisView(
            **view.model_dump(),
            draft=plan.draft,
            suite=plan.suite,
            research_assets=assets,
            arm_provenance=tuple(provenance),
        )

    def progress(self, project_id: str, study_id: str) -> StudyProgressView:
        with self._providers.transaction() as db:
            db.execute("BEGIN")
            row = self._row(db, project_id, study_id)
            plan = self._plan(row)
            observations = self._observations(db, plan)
            counts = _counts(len(plan.attempts), tuple(observations.values()))
            return StudyProgressView(
                plan_sha256=plan.digest,
                planned=counts.planned,
                observed=counts.attempted,
                approved=row["approval"] is not None and not row["quarantined"],
                report_available=row["report"] is not None,
                counts=counts,
            )


def _report(
    plan: StudyPlan,
    observations: dict[str, RecordedStudyObservation],
    *,
    legacy: bool = False,
) -> StudyArtifact:
    arms = []
    measures = []
    draft = plan.draft
    baseline = {
        (step.case_id, step.repetition): observations.get(step.intent.request_id)
        for step in plan.attempts
        if step.strategy == draft.baseline
    }
    for arm in (draft.baseline, *draft.candidates):
        steps = [step for step in plan.attempts if step.strategy == arm]
        rows = [
            observations[step.intent.request_id]
            for step in steps
            if step.intent.request_id in observations
        ]
        verdicts = [row.passed for row in rows if row.passed is not None]
        costs = [row.cost_usd for row in rows if row.cost_usd is not None]
        latencies = [row.latency_ms for row in rows if row.latency_ms is not None]
        tokens = [row.total_tokens for row in rows if row.total_tokens is not None]
        passed = sum(verdicts)
        complete = len(verdicts) == len(steps)
        quality = passed / len(steps) if complete else None
        cost = _money_sum(costs) if len(costs) == len(steps) else None
        deltas = []
        for step in steps:
            test = observations.get(step.intent.request_id)
            standard = baseline[(step.case_id, step.repetition)]
            if (
                test
                and standard
                and test.passed is not None
                and standard.passed is not None
            ):
                deltas.append(int(test.passed) - int(standard.passed))
        outcome: StudyOutcome = "inconclusive"
        if (
            quality is not None
            and (cost is not None or not draft.require_measured_cost)
            and len(deltas) == len(steps)
        ):
            improvement = (
                arm == draft.baseline
                or sum(deltas) / len(steps) >= draft.minimum_improvement
            )
            outcome = (
                "pass"
                if improvement and quality >= draft.selection.min_quality
                else "fail"
            )
        arms.append(
            StudyArm(
                strategy=arm,
                planned=len(steps),
                evaluated=len(verdicts),
                passed=passed,
                improvements=deltas.count(1),
                regressions=deltas.count(-1),
                ties=deltas.count(0),
                quality=quality,
                measured_cost_usd=cost,
                outcome=outcome,
            )
        )
        measures.append(
            CandidateMeasurement(
                candidate_id=input_digest(arm.model_dump(mode="json")),
                evidence_refs=tuple(
                    row.receipt_sha256 for row in rows if row.receipt_sha256 is not None
                ),
                quality=quality if outcome == "pass" or arm == draft.baseline else None,
                cost_usd=cost,
                latency_ms=sum(latencies) / len(steps)
                if len(latencies) == len(steps)
                else None,
                total_tokens=sum(tokens) if len(tokens) == len(steps) else None,
                reliability=len(verdicts) / len(steps),
                safety_passed=all(row.valid_output for row in rows)
                if complete
                else None,
            )
        )
    ordered = tuple(
        observations[step.intent.request_id]
        for step in plan.attempts
        if step.intent.request_id in observations
    )
    selection = select_candidate(measures[0], tuple(measures[1:]), draft.selection)
    if legacy:
        return StudyArtifact(
            plan_sha256=plan.digest,
            source=plan.suite.provenance,
            arms=tuple(arms),
            observations=ordered,
            selection=selection,
        )

    study_outcome, selection = _scientific_decision(tuple(arms), selection)
    return StudyArtifact(
        plan_sha256=plan.digest,
        source=plan.suite.provenance,
        arms=tuple(arms),
        observations=ordered,
        selection=selection,
        counts=_counts(len(plan.attempts), ordered),
        outcome=study_outcome,
    )


def _scientific_decision(
    arms: tuple[StudyArm, ...], selection: CandidateSelection
) -> tuple[StudyOutcome, CandidateSelection]:
    if any(arm.outcome == "inconclusive" for arm in arms):
        return "inconclusive", selection.model_copy(
            update={
                "action": "abstain",
                "candidate_id": None,
                "reason": "comparison-evidence-incomplete",
                "pareto_ids": (),
            }
        )
    outcome: StudyOutcome = (
        "pass" if any(arm.outcome == "pass" for arm in arms[1:]) else "fail"
    )
    return outcome, selection
