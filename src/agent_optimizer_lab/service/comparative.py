"""Frozen classification comparisons through the research gateway and job queue."""

import random
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field

from agent_optimizer_lab.contracts import (
    CostUsd,
    Count,
    RequiredText,
    UnitScore,
    _money_sum,
)
from agent_optimizer_lab.control import input_digest
from agent_optimizer_lab.optimization.external import sample_indices
from agent_optimizer_lab.providers.catalog import ProviderStrategy, RecordRef
from agent_optimizer_lab.providers.inference import OUTPUT_CONTRACT
from agent_optimizer_lab.providers.registry import ProviderRegistry
from agent_optimizer_lab.providers.vault import ProviderError
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel, Timestamp
from agent_optimizer_lab.runtime.gateway import (
    ResearchCandidate,
    RuntimeGateway,
    RuntimeRequest,
)
from agent_optimizer_lab.runtime.ledger import RuntimeIntent, SQLiteExecutionLedger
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
    EvidenceKind,
    ProviderOptimizationReport,
    ProviderOptimizations,
    dispatch_research,
    namespace_guard,
)
from agent_optimizer_lab.service.provider_studies import (
    ProviderStudies,
    RecordedStudyObservation,
    scored_cases,
)
from agent_optimizer_lab.service.research_assets import (
    DatasetDefinition,
    DatasetSource,
    normalized_case_digest,
)
from agent_optimizer_lab.workflow import exact_match_policy_digest

if TYPE_CHECKING:
    from agent_optimizer_lab.service.comparative_metrics import ComparisonReport

COMPARATIVE_HANDLER = "comparative-held-out"
MAX_REQUESTS = 18_000  # 1,000 cases × six arms × three repetitions
type Method = Literal["baseline", "manual", "single-round", "random", "gepa", "aolab"]
type Prompt = Annotated[RequiredText, Field(max_length=8192)]
type RequestLimit = Annotated[Count, Field(gt=0, le=MAX_REQUESTS)]


class SearchResources(ResearchModel):
    generation_calls: Count | None = None
    reflection_calls: Count | None = None
    evaluation_calls: Count | None = None
    requests: Count | None = None
    model_calls: Count | None = None
    tool_calls: Count | None = None
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    cached_input_tokens: Count | None = None
    reasoning_tokens: Count | None = None
    reserved_usd: CostUsd | None = None
    settled_usd: CostUsd | None = None
    uncertain_usd: CostUsd | None = None
    unsettled_cost_requests: Count | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    wall_seconds: Count | None = None
    valid_candidates: Count | None = None
    invalid_candidates: Count | None = None
    rejected_candidates: Count | None = None
    evaluated_candidates: Count | None = None


class FinalistDraft(ResearchModel):
    arm_id: PublicId
    method: Method
    method_version: PublicId
    run_id: PublicId
    system_prompt: Prompt | None = None
    selection_sha256: Digest
    search_budget: SearchResources
    search_used: SearchResources
    native_run: bool = False
    human_seconds: Count | None = None
    random_seed: Count | None = None
    search_space_sha256: Digest | None = None


class ComparisonDraft(ResearchModel):
    comparison_id: PublicId
    experiment: RecordRef
    scope: DeploymentScope
    baseline: StrategyRef
    development_suite: RecordRef
    finalists: tuple[FinalistDraft, ...] = Field(min_length=2, max_length=6)
    labels: tuple[PublicId, ...] = Field(min_length=2, max_length=100)
    non_inferiority_margin: UnitScore = 0.05
    search_budget_basis: Literal["reported-only", "evaluation-count", "expenditure"] = (
        "reported-only"
    )
    seed: Annotated[Count, Field(le=2**32 - 1)]
    repetitions: Annotated[Count, Field(ge=1, le=3)] = 1
    batch_cases: Annotated[Count, Field(ge=1, le=100)] = Field(
        default=20, exclude_if=lambda value: value == 20
    )
    max_requests: RequestLimit
    max_cost_usd: CostUsd
    deadline: Timestamp


class ComparisonSubmission(ResearchModel):
    draft: ComparisonDraft
    held_out: DatasetDefinition


class FreezeComparison(ComparisonSubmission):
    plan_sha256: Digest


class ComparisonApproval(ResearchModel):
    approval_id: PublicId
    plan_sha256: Digest
    max_requests: RequestLimit
    max_cost_usd: CostUsd
    expires_at: Timestamp


class Finalist(ResearchModel):
    provenance: FinalistDraft
    origin: Literal["registered-baseline", "managed-optimizer", "owner-attested"]
    candidate: ResearchCandidate | None
    provider: ProviderStrategy
    prompt_sha256: Digest
    configuration_sha256: Digest


class ComparisonAttempt(ResearchModel):
    case_id: PublicId
    arm_id: PublicId
    repetition: Count
    intent: RuntimeIntent


class ComparisonPlan(ResearchModel):
    draft: ComparisonDraft
    finalists: tuple[Finalist, ...]
    evidence: EvidenceKind
    dataset_sha256: Digest
    dataset_source: DatasetSource | None
    development_sha256: Digest
    evaluator_sha256: Digest
    attempts: tuple[ComparisonAttempt, ...]
    reservation_usd: CostUsd

    def batches(self) -> tuple[tuple[ComparisonAttempt, ...], ...]:
        """Paired cases are never split across execution batches."""
        size = self.draft.batch_cases * len(self.finalists)
        return tuple(
            self.attempts[i : i + size] for i in range(0, len(self.attempts), size)
        )

    @property
    def digest(self) -> str:
        return fingerprint(self)


class ComparisonProgress(ResearchModel):
    plan_sha256: Digest
    evidence: EvidenceKind
    reservation_usd: CostUsd
    planned: Count
    observed: Count
    approved: bool
    report_available: bool
    planned_batches: Count
    settled_batches: Count
    finalists: tuple[Finalist, ...]


class ComparisonHistoryEntry(ResearchModel):
    comparison_id: PublicId
    experiment: RecordRef
    evidence: EvidenceKind
    integrity: Literal["verified", "failed", "unavailable"]
    complete: bool | None = None


class ComparisonObservation(ResearchModel):
    receipt: RecordedStudyObservation
    # Retain only labels from the fixed taxonomy. Untrusted outputs never reach storage.
    predicted: PublicId | None = None
    invalid_label: bool = False
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    cached_input_tokens: Count | None = None
    cache_write_tokens: Count | None = None
    reasoning_tokens: Count | None = None


def fingerprint(record: ResearchModel) -> str:
    return input_digest(record.model_dump(mode="json"))


def _native_search_resources(
    arm: FinalistDraft, report: ProviderOptimizationReport
) -> SearchResources:
    if report.digest != arm.selection_sha256:
        raise ProviderError("comparison-aolab-source-mismatch")
    consumed = report.search_consumption
    candidates = report.candidates
    invalid = sum(not item.candidate.accepted for item in candidates)
    verified = SearchResources(
        requests=report.usage.requests,
        model_calls=report.usage.model_calls,
        valid_candidates=len(candidates) - invalid,
        invalid_candidates=invalid,
        rejected_candidates=invalid + len(report.selection.rejected),
        evaluated_candidates=sum(
            item.evaluation is not None and item.evaluation.observed > 0
            for item in candidates
        ),
        generation_calls=consumed.generation_calls if consumed else None,
        reflection_calls=consumed.reflection_calls if consumed else None,
        evaluation_calls=consumed.evaluation_calls if consumed else None,
        input_tokens=consumed.input_tokens if consumed else None,
        output_tokens=consumed.output_tokens if consumed else None,
        reserved_usd=consumed.reserved_usd if consumed else None,
        settled_usd=consumed.settled_cost_usd if consumed else None,
        uncertain_usd=consumed.retained_reservation_usd if consumed else None,
        unsettled_cost_requests=consumed.unsettled_cost_requests if consumed else None,
    )
    for key, supplied in arm.search_used.model_dump().items():
        if supplied is not None and supplied != getattr(verified, key):
            raise ProviderError("comparison-native-search-usage-mismatch")
    return verified


def sample_prompts(
    space: tuple[Prompt, ...], *, seed: int, count: int
) -> tuple[str, ...]:
    """Sample a fixed ordered space. The caller records the original space and seed."""
    if len(set(space)) != len(space) or not 1 <= count <= len(space):
        raise ValueError("search space must be distinct and contain enough prompts")
    if any(not prompt.strip() or len(prompt) > 8192 for prompt in space):
        raise ValueError("search space contains an invalid prompt")
    return tuple(
        space[index] for index in sample_indices(len(space), seed=seed, count=count)
    )


class ComparativeEvaluations:
    def __init__(
        self,
        providers: ProviderRegistry,
        registry: SQLiteRuntimeRegistry,
        gateway: RuntimeGateway,
        jobs: JobStore,
        ledger: SQLiteExecutionLedger,
        studies: ProviderStudies,
        optimizations: ProviderOptimizations,
        *,
        enabled: bool,
        evidence: EvidenceKind,
    ) -> None:
        self.providers = providers
        self.registry = registry
        self.gateway = gateway
        self.jobs = jobs
        self.ledger = ledger
        self.studies = studies
        self.optimizations = optimizations
        self.enabled = enabled
        self.evidence = evidence
        with providers.transaction(write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS comparative_runs (
                project TEXT NOT NULL, id TEXT NOT NULL, digest TEXT NOT NULL,
                plan TEXT NOT NULL, dataset TEXT NOT NULL,
                approval_id TEXT UNIQUE, approval_digest TEXT, approval TEXT,
                report_digest TEXT, report TEXT, quarantined INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (project, id)
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS comparative_cases (
                project TEXT NOT NULL, input_digest TEXT NOT NULL,
                comparison_id TEXT NOT NULL, PRIMARY KEY (project, input_digest)
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS comparative_observations (
                project TEXT NOT NULL, comparison_id TEXT NOT NULL,
                request_id TEXT NOT NULL,
                digest TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY (project, comparison_id, request_id)
            )""")

    @staticmethod
    def _namespace(draft: ComparisonDraft) -> str:
        return (
            "comparison-"
            + input_digest([draft.scope.digest, draft.comparison_id])[:24]
            + "-"
        )

    def _finalists(
        self, draft: ComparisonDraft, baseline: ProviderStrategy, development_sha: str
    ) -> tuple[Finalist, ...]:
        methods = [arm.method for arm in draft.finalists]
        if (
            methods.count("baseline") != 1
            or len(set(methods)) != len(methods)
            or len({arm.arm_id for arm in draft.finalists}) != len(methods)
        ):
            raise ProviderError("comparison-duplicate-arm-or-missing-baseline")
        if draft.search_budget_basis != "reported-only":
            automated = [
                arm
                for arm in draft.finalists
                if arm.method not in {"baseline", "manual"}
            ]
            limits: set[int | Decimal | None]
            if any(arm.method != "aolab" and not arm.native_run for arm in automated):
                raise ProviderError("comparison-native-search-provenance-required")
            if draft.search_budget_basis == "evaluation-count":
                limits = {arm.search_budget.evaluation_calls for arm in automated}
            else:
                limits = {arm.search_budget.reserved_usd for arm in automated}
            if len(automated) < 2 or len(limits) != 1 or None in limits or 0 in limits:
                raise ProviderError("comparison-automated-budget-not-matched")
        finalists = []
        for arm in draft.finalists:
            origin: Literal[
                "registered-baseline", "managed-optimizer", "owner-attested"
            ]
            origin = "owner-attested"
            prompt = arm.system_prompt
            if arm.method == "baseline":
                origin = "registered-baseline"
                if prompt not in (None, baseline.system_prompt):
                    raise ProviderError("comparison-baseline-changed")
                if any(value for value in arm.search_used.model_dump().values()):
                    raise ProviderError("comparison-baseline-has-search-usage")
                prompt = baseline.system_prompt
            elif arm.method == "aolab" or (
                arm.method in {"single-round", "random", "gepa"} and arm.native_run
            ):
                origin = "managed-optimizer"
                source = self.optimizations.plan(draft.scope.project_id, arm.run_id)
                report = self.optimizations.report(draft.scope.project_id, arm.run_id)
                if (
                    source.draft.generation_mode
                    != ("iterative" if arm.method == "aolab" else arm.method)
                    or source.draft.scope != draft.scope
                    or source.draft.baseline != draft.baseline
                    or source.suite.digest != development_sha
                    or report.evidence != self.evidence
                    or (
                        arm.method == "gepa"
                        and (
                            source.draft.gepa is None
                            or arm.method_version != source.draft.gepa.version
                        )
                    )
                    or (
                        arm.method == "random"
                        and (
                            source.draft.prompt_space is None
                            or source.draft.prompt_space.seed != arm.random_seed
                            or fingerprint(source.draft.prompt_space)
                            != arm.search_space_sha256
                        )
                    )
                    or set(source.draft.allowed_operations)
                    - {"revise-instructions", "compress-prompt", "restructure-prompt"}
                    or (
                        arm.search_budget.reserved_usd is not None
                        and report.usage.accounted_cost_usd
                        > arm.search_budget.reserved_usd
                    )
                ):
                    raise ProviderError("comparison-aolab-source-mismatch")
                arm = arm.model_copy(
                    update={"search_used": _native_search_resources(arm, report)}
                )
                consumed = report.search_consumption
                if draft.search_budget_basis != "reported-only" and (
                    source.draft.phase_limits is None
                    or consumed is None
                    or source.draft.case_ids
                    or (
                        draft.search_budget_basis == "evaluation-count"
                        and arm.search_budget.evaluation_calls
                        != source.draft.phase_limits.evaluation_calls
                    )
                    or (
                        draft.search_budget_basis == "expenditure"
                        and arm.search_budget.reserved_usd != consumed.approved_cost_usd
                    )
                ):
                    raise ProviderError("comparison-native-search-budget-mismatch")
                phase = source.draft.phase_limits
                if draft.search_budget_basis == "evaluation-count" and (
                    phase is None
                    or consumed is None
                    or min(consumed.approved_requests, consumed.approved_model_calls)
                    < phase.evaluation_calls
                    + phase.generation_calls
                    + phase.reflection_calls
                ):
                    raise ProviderError("comparison-native-search-capacity-shortfall")
                chosen = next(
                    (
                        item.candidate
                        for item in report.candidates
                        if item.candidate.candidate_id
                        == report.recommended_candidate_id
                    ),
                    None,
                )
                if chosen is None and report.recommendation in {
                    "preserve-baseline",
                    "abstain",
                }:
                    selected = baseline
                elif (
                    chosen is not None
                    and chosen.provider is not None
                    and chosen.accepted
                ):
                    selected = chosen.provider
                else:
                    raise ProviderError("comparison-aolab-candidate-unavailable")
                if selected != baseline.model_copy(
                    update={"system_prompt": selected.system_prompt}
                ):
                    raise ProviderError("comparison-aolab-non-prompt-change")
                if prompt not in (None, selected.system_prompt):
                    raise ProviderError("comparison-aolab-source-mismatch")
                prompt = selected.system_prompt
            elif arm.method == "random" and (
                arm.random_seed is None or arm.search_space_sha256 is None
            ):
                raise ProviderError("comparison-random-provenance-required")
            if prompt is None:
                raise ProviderError("comparison-prompt-required")
            for key, limit in arm.search_budget.model_dump().items():
                if key == "reserved_usd" and origin == "managed-optimizer":
                    # The verified accounted cost was checked above. Gross historical
                    # reservations include capacity released at settlement.
                    continue
                used = getattr(arm.search_used, key)
                if limit is not None and (used is None or used > limit):
                    raise ProviderError("comparison-search-budget-mismatch")
            provider = baseline.model_copy(update={"system_prompt": prompt})
            config = fingerprint(provider)
            candidate = None
            if arm.method != "baseline":
                candidate = ResearchCandidate(
                    parent=draft.baseline,
                    candidate_id="finalist-"
                    + input_digest([draft.comparison_id, arm.arm_id, config])[:32],
                    provider=provider,
                )
            finalists.append(
                Finalist(
                    provenance=arm,
                    origin=origin,
                    candidate=candidate,
                    provider=provider,
                    prompt_sha256=input_digest(prompt),
                    configuration_sha256=config,
                )
            )
        return tuple(finalists)

    def _plan(self, submission: ComparisonSubmission) -> ComparisonPlan:
        draft, dataset = submission.draft, submission.held_out
        project = draft.scope.project_id
        if (
            not datetime.now(UTC)
            < draft.deadline
            <= datetime.now(UTC) + timedelta(hours=1)
        ):
            raise ProviderError("comparison-deadline-invalid")
        if (
            (self.evidence == "measured-provider" and dataset.source is None)
            or (dataset.source is not None and not dataset.source.provider_transmission)
            or any(case.split != "evaluation" for case in dataset.cases)
        ):
            raise ProviderError("comparison-held-out-custody-invalid")
        task = self.registry.get_task(draft.scope)
        baseline = self.registry.get_strategy(
            project, draft.scope.project_version, draft.baseline
        )
        if (
            task is None
            or task.output_contract_id != OUTPUT_CONTRACT
            or baseline is None
            or baseline.provider is None
        ):
            raise ProviderError("comparison-classifier-required")
        suite = self.studies.suite(draft.scope, draft.development_suite)
        if suite.evaluator_digest != exact_match_policy_digest():
            raise ProviderError("comparison-exact-match-required")
        if self.evidence == "measured-provider" and suite.source is None:
            raise ProviderError("comparison-public-development-required")
        cases = scored_cases(dataset.cases, structured=False)
        labels = set(draft.labels)
        if (
            len(labels) != len(draft.labels)
            or {case.expected_answer for case in cases} != labels
        ):
            raise ProviderError("comparison-label-taxonomy-mismatch")
        ids = {case.case_id for case in suite.cases}
        dev = self.studies.development_input_digests(project)
        hidden = {normalized_case_digest(case.text) for case in cases}
        if (
            len(hidden) != len(cases)
            or hidden & dev
            or ids & {case.case_id for case in cases}
        ):
            raise ProviderError("comparison-held-out-overlap")
        with self.providers.transaction() as db:
            previous = db.execute(
                "SELECT input_digest, comparison_id FROM comparative_cases "
                "WHERE project = ?",
                (project,),
            ).fetchall()
        if any(
            row[0] in dev or (row[0] in hidden and row[1] != draft.comparison_id)
            for row in previous
        ):
            raise ProviderError("comparison-held-out-reuse")
        finalists = self._finalists(draft, baseline.provider, suite.digest)
        if len(cases) * len(finalists) * draft.repetitions > draft.max_requests:
            raise ProviderError("comparison-request-limit")
        attempts = []
        rng = random.Random(draft.seed)
        order = list(finalists)
        rng.shuffle(order)
        for repetition in range(draft.repetitions):
            rng.shuffle(cases)
            for position, case in enumerate(cases):
                start = (position + repetition) % len(order)
                for finalist in order[start:] + order[:start]:
                    arm = finalist.provenance.arm_id
                    request = self._request(
                        draft, case.case_id, case.text, arm, repetition
                    )
                    target = finalist.candidate
                    intent = self.gateway.study_intent(
                        request,
                        target.ref if target else draft.baseline,
                        max_cost=draft.max_cost_usd,
                        candidate=target,
                    )
                    attempts.append(
                        ComparisonAttempt(
                            case_id=case.case_id,
                            arm_id=arm,
                            repetition=repetition,
                            intent=intent,
                        )
                    )
        reserved = _money_sum(step.intent.reservation_usd for step in attempts)
        if reserved > draft.max_cost_usd:
            raise ProviderError("comparison-cost-limit")
        return ComparisonPlan(
            draft=draft,
            finalists=finalists,
            evidence=self.evidence,
            dataset_sha256=fingerprint(dataset),
            dataset_source=dataset.source,
            development_sha256=suite.digest,
            evaluator_sha256=suite.evaluator_digest,
            attempts=tuple(attempts),
            reservation_usd=reserved,
        )

    def _request(
        self, draft: ComparisonDraft, case_id: str, text: str, arm: str, repetition: int
    ) -> RuntimeRequest:
        return RuntimeRequest(
            scope=draft.scope,
            request_id=self._namespace(draft)
            + input_digest([case_id, arm, repetition])[:32],
            input={"text": text},
            deadline=draft.deadline,
        )

    @staticmethod
    def _summary(
        plan: ComparisonPlan,
        *,
        observed: int = 0,
        approved: bool = False,
        published: bool = False,
        settled_batches: int = 0,
    ) -> ComparisonProgress:
        return ComparisonProgress(
            plan_sha256=plan.digest,
            evidence=plan.evidence,
            reservation_usd=plan.reservation_usd,
            planned=len(plan.attempts),
            observed=observed,
            approved=approved,
            report_available=published,
            planned_batches=len(plan.batches()),
            settled_batches=settled_batches,
            finalists=plan.finalists,
        )

    def preflight(self, submission: ComparisonSubmission) -> ComparisonProgress:
        return self._summary(self._plan(submission))

    def freeze(self, submission: FreezeComparison) -> ComparisonProgress:
        plan = self._plan(submission)
        if plan.digest != submission.plan_sha256:
            raise ProviderError("comparison-plan-changed")
        project = plan.draft.scope.project_id
        identity = plan.draft.comparison_id
        with self.providers.transaction(write=True) as db:
            row = db.execute(
                "SELECT digest FROM comparative_runs WHERE project = ? AND id = ?",
                (project, identity),
            ).fetchone()
            if row is not None and row[0] != plan.digest:
                raise ProviderError("comparison-identity-conflict")
            if row is None:
                try:
                    db.executemany(
                        "INSERT INTO comparative_cases VALUES (?, ?, ?)",
                        (
                            (project, normalized_case_digest(case.text), identity)
                            for case in scored_cases(
                                submission.held_out.cases, structured=False
                            )
                        ),
                    )
                except sqlite3.IntegrityError:
                    raise ProviderError("comparison-held-out-reuse") from None
                db.execute(
                    "INSERT INTO comparative_runs (project, id, digest, plan, dataset) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        project,
                        identity,
                        plan.digest,
                        plan.model_dump_json(),
                        submission.held_out.model_dump_json(),
                    ),
                )
        return self._summary(plan)

    @staticmethod
    def _row(db: sqlite3.Connection, project: str, identity: str) -> sqlite3.Row:
        row: sqlite3.Row | None = db.execute(
            "SELECT * FROM comparative_runs WHERE project = ? AND id = ?",
            (project, identity),
        ).fetchone()
        if row is None:
            raise ProviderError("comparison-not-found", status=404)
        return row

    @staticmethod
    def _stored_plan(row: sqlite3.Row) -> ComparisonPlan:
        plan = ComparisonPlan.model_validate_json(row["plan"])
        if plan.digest != row["digest"]:
            raise ProviderError("comparison-plan-integrity")
        return plan

    def enqueue(
        self, project: str, identity: str, approval: ComparisonApproval
    ) -> JobReceipt:
        with self.providers.transaction(write=True) as db:
            row = self._row(db, project, identity)
            plan = self._stored_plan(row)
            submission = JobSubmission(
                scope=plan.draft.scope,
                job_id=identity,
                kind="experiment",
                handler_id=COMPARATIVE_HANDLER,
            )
            if not self.enabled or row["quarantined"] or plan.evidence != self.evidence:
                raise ProviderError("comparison-execution-disabled")
            if row["approval_digest"] is not None:
                if row["approval_digest"] != fingerprint(approval):
                    raise ProviderError("comparison-approval-already-claimed")
                if datetime.now(UTC) >= min(plan.draft.deadline, approval.expires_at):
                    raise ProviderError("comparison-approval-expired")
                return self.jobs.resume_interrupted(submission, db=db)
            now = datetime.now(UTC)
            if (
                approval.plan_sha256 != plan.digest
                or not now
                < plan.draft.deadline
                <= approval.expires_at
                <= now + timedelta(hours=1)
                or not len(plan.attempts)
                <= approval.max_requests
                <= plan.draft.max_requests
                or not plan.reservation_usd
                <= approval.max_cost_usd
                <= plan.draft.max_cost_usd
                or any(
                    arm.provenance.run_id == approval.approval_id
                    for arm in plan.finalists
                )
                or db.execute(
                    "SELECT 1 FROM provider_optimizations WHERE approval_id = ?",
                    (approval.approval_id,),
                ).fetchone()
                or db.execute(
                    "SELECT 1 FROM provider_studies WHERE approval_id = ?",
                    (approval.approval_id,),
                ).fetchone()
            ):
                raise ProviderError("comparison-approval-mismatch")
            self.gateway.check_study_capacity(
                plan.draft.scope,
                tuple(step.intent for step in plan.attempts),
                connection=db,
            )
            try:
                db.execute(
                    "UPDATE comparative_runs SET approval_id = ?, approval_digest = ?, "
                    "approval = ? WHERE project = ? AND id = ?",
                    (
                        approval.approval_id,
                        fingerprint(approval),
                        approval.model_dump_json(),
                        project,
                        identity,
                    ),
                )
            except sqlite3.IntegrityError:
                raise ProviderError("comparison-approval-already-claimed") from None
            return self.jobs.enqueue(submission, db=db)

    def progress(self, project: str, identity: str) -> ComparisonProgress:
        with self.providers.transaction() as db:
            row = self._row(db, project, identity)
        plan = self._stored_plan(row)
        observations = self._observations(project, identity)
        settled = {
            key
            for key, value in observations.items()
            if value.receipt.status in {"executed", "failed"}
        }
        return self._summary(
            plan,
            observed=len(observations),
            approved=row["approval"] is not None,
            published=row["report"] is not None,
            settled_batches=sum(
                all(step.intent.request_id in settled for step in batch)
                for batch in plan.batches()
            ),
        )

    def history(self, project: str) -> tuple[ComparisonHistoryEntry, ...]:
        with self.providers.transaction() as db:
            rows = db.execute(
                "SELECT * FROM comparative_runs WHERE project = ? ORDER BY id",
                (project,),
            ).fetchall()
        entries = []
        for row in rows:
            plan = self._stored_plan(row)
            integrity: Literal["verified", "failed", "unavailable"] = "unavailable"
            complete = None
            if row["report"] is not None:
                try:
                    complete = self.report(project, plan.draft.comparison_id).complete
                    integrity = "verified"
                except ProviderError:
                    integrity = "failed"
            entries.append(
                ComparisonHistoryEntry(
                    comparison_id=plan.draft.comparison_id,
                    experiment=plan.draft.experiment,
                    evidence=plan.evidence,
                    integrity=integrity,
                    complete=complete,
                )
            )
        return tuple(entries)

    def _observations(
        self, project: str, identity: str
    ) -> dict[str, ComparisonObservation]:
        with self.providers.transaction() as db:
            rows = db.execute(
                "SELECT request_id, digest, payload FROM comparative_observations "
                "WHERE project = ? AND comparison_id = ?",
                (project, identity),
            ).fetchall()
        observations = {}
        for row in rows:
            observation = ComparisonObservation.model_validate_json(row["payload"])
            if (
                fingerprint(observation) != row["digest"]
                or observation.receipt.request_id != row["request_id"]
            ):
                raise ProviderError("comparison-observation-integrity")
            observations[row["request_id"]] = observation
        return observations

    def run(
        self, submission: JobSubmission, cancelled: Callable[[], bool]
    ) -> JobSummary:
        from agent_optimizer_lab.service.comparative_metrics import build_report

        project, identity = submission.scope.project_id, submission.job_id
        with self.providers.transaction() as db:
            row = self._row(db, project, identity)
        plan = self._stored_plan(row)
        if (
            not self.enabled
            or row["quarantined"]
            or plan.draft.scope != submission.scope
            or plan.evidence != self.evidence
        ):
            raise ProviderError("comparison-execution-disabled")
        if row["report"] is not None:
            prior = self.report(project, identity)
            return JobSummary(
                outcome="completed" if prior.complete else "inconclusive",
                observations=len(prior.observations),
                report_sha256=prior.digest,
            )
        approval = ComparisonApproval.model_validate_json(row["approval"])
        dataset = DatasetDefinition.model_validate_json(row["dataset"])
        if (
            approval.plan_sha256 != plan.digest
            or fingerprint(approval) != row["approval_digest"]
            or fingerprint(dataset) != plan.dataset_sha256
        ):
            raise ProviderError("comparison-storage-integrity")
        # Older frozen plans can still run against their pinned reports. Rebind
        # usage before dispatch without changing the original approval digest.
        search_resources = {
            arm.provenance.arm_id: _native_search_resources(
                arm.provenance,
                self.optimizations.report(project, arm.provenance.run_id),
            )
            if arm.origin == "managed-optimizer"
            else arm.provenance.search_used
            for arm in plan.finalists
        }
        cases = {
            case.case_id: case for case in scored_cases(dataset.cases, structured=False)
        }
        targets = {arm.provenance.arm_id: arm.candidate for arm in plan.finalists}
        observations = self._observations(project, identity)
        guard = namespace_guard(
            self.ledger,
            project,
            self._namespace(plan.draft),
            max_requests=approval.max_requests,
            max_model_calls=approval.max_requests,
            max_cost_usd=approval.max_cost_usd,
            code="comparison",
        )
        for step in (step for batch in plan.batches() for step in batch):
            request_id = step.intent.request_id
            previous = observations.get(request_id)
            if previous is not None:
                if previous.receipt.status not in {"executed", "failed"}:
                    break
                continue
            if cancelled() or datetime.now(UTC) >= min(
                plan.draft.deadline, approval.expires_at
            ):
                break
            case = cases[step.case_id]
            request = self._request(
                plan.draft, case.case_id, case.text, step.arm_id, step.repetition
            )
            receipt, response = dispatch_research(
                self.gateway,
                request,
                step.intent,
                authority_id="comparison-"
                + input_digest([approval.approval_id, request_id]),
                expires_at=approval.expires_at,
                cancelled=cancelled,
                candidate=targets[step.arm_id],
                budget=guard,
            )
            output = response.output if response else None
            label = (
                output.get("answer")
                if receipt.valid_output and isinstance(output, dict)
                else None
            )
            predicted = (
                label if isinstance(label, str) and label in plan.draft.labels else None
            )
            observed = (
                response.attempt.observation if response and response.attempt else None
            )
            usage = observed.provider if observed else None
            observation = ComparisonObservation(
                receipt=receipt.model_copy(
                    update={
                        "passed": predicted == case.expected_answer
                        if receipt.valid_output
                        else None
                    }
                ),
                predicted=predicted,
                invalid_label=receipt.valid_output and predicted is None,
                input_tokens=observed.metrics.input_tokens if observed else None,
                output_tokens=observed.metrics.output_tokens if observed else None,
                cached_input_tokens=usage.cached_input_tokens if usage else None,
                cache_write_tokens=usage.cache_write_tokens if usage else None,
                reasoning_tokens=usage.reasoning_tokens if usage else None,
            )
            with self.providers.transaction(write=True) as db:
                db.execute(
                    "INSERT INTO comparative_observations VALUES (?, ?, ?, ?, ?)",
                    (
                        project,
                        identity,
                        request_id,
                        fingerprint(observation),
                        observation.model_dump_json(),
                    ),
                )
            observations[request_id] = observation
            if receipt.status not in {"executed", "failed"}:
                break
        with self.providers.transaction() as db:
            accounted = self.ledger.prefix_usage(
                db, project, self._namespace(plan.draft)
            )
        report = build_report(plan, cases, observations, accounted, search_resources)
        with self.providers.transaction(write=True) as db:
            db.execute(
                "UPDATE comparative_runs SET report_digest = ?, report = ? "
                "WHERE project = ? AND id = ? AND report IS NULL",
                (report.digest, report.model_dump_json(), project, identity),
            )
        return JobSummary(
            outcome="completed" if report.complete else "inconclusive",
            observations=len(report.observations),
            report_sha256=report.digest,
        )

    def report(self, project: str, identity: str) -> "ComparisonReport":
        from agent_optimizer_lab.service.comparative_metrics import ComparisonReport

        with self.providers.transaction() as db:
            row = self._row(db, project, identity)
        if row["report"] is None:
            raise ProviderError("comparison-report-unavailable", status=404)
        report = ComparisonReport.model_validate_json(row["report"])
        if (
            report.digest != row["report_digest"]
            or report.plan_sha256 != self._stored_plan(row).digest
        ):
            raise ProviderError("comparison-report-integrity")
        return report
