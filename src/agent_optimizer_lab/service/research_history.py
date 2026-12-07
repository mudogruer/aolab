"""A derived, never-stored history of one project revision's research records.

Every entry is projected on request from the authoritative plans, reports and
job receipts through their verified read methods. Nothing here writes, and no
value is invented: usage a record does not state stays ``None``, never zero.
Each entry reports only its own records, so a held-out evaluation's requests
are never added to the optimization it evaluated.
"""

from collections.abc import Callable, Iterable
from decimal import Decimal
from typing import Literal, TypeVar

from agent_optimizer_lab.contracts import (
    CostUsd,
    Count,
    NonNegativeFloat,
    UnitScore,
    _money_sum,
)
from agent_optimizer_lab.control import input_digest
from agent_optimizer_lab.providers.catalog import RecordRef
from agent_optimizer_lab.providers.vault import ProviderError
from agent_optimizer_lab.research import PublicId, ResearchModel, Timestamp
from agent_optimizer_lab.runtime.gateway import RESEARCH_CANDIDATE_VERSION
from agent_optimizer_lab.runtime.ledger import SQLiteExecutionLedger
from agent_optimizer_lab.runtime.registry import (
    DeploymentScope,
    SQLiteRuntimeRegistry,
    StrategyRef,
)
from agent_optimizer_lab.service.jobs import JobReceipt, JobStore
from agent_optimizer_lab.service.optimization_diagnostics import (
    HeldOutReference,
    diagnose,
)
from agent_optimizer_lab.service.provider_holdout import (
    HoldoutArm,
    HoldoutEvaluations,
)
from agent_optimizer_lab.service.provider_optimization import (
    ArmSummary,
    CandidateSummary,
    EvidenceKind,
    ProviderOptimizationReport,
    ProviderOptimizations,
)
from agent_optimizer_lab.service.provider_studies import (
    ProviderStudies,
    RecordedStudyObservation,
    StudyArm,
    StudyArmMetrics,
)
from agent_optimizer_lab.service.research_assets import (
    DatasetOrigin,
    DatasetSource,
    ResearchAssets,
)

type HistoryKind = Literal["study", "optimization", "held-out"]
type Integrity = Literal["verified", "failed", "unavailable"]
type StrategyRole = Literal["baseline", "candidate", "generator", "alternative"]
_Read = TypeVar("_Read")
# Verified reads raise these when a stored record no longer matches its digest
# (ValidationError is a ValueError).
_INTEGRITY_ERRORS = (ProviderError, ValueError)


class ArmMetrics(ResearchModel):
    quality: UnitScore | None = None
    reliability: UnitScore | None = None
    cost_usd: CostUsd | None = None
    latency_ms: NonNegativeFloat | None = None
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    total_tokens: Count | None = None
    cases_planned: Count | None = None
    cases_evaluated: Count | None = None


class HistoryStrategy(ResearchModel):
    strategy_id: PublicId
    version: PublicId
    role: StrategyRole
    provider_id: str | None = None
    model_id: str | None = None


class GenerationUsage(ResearchModel):
    """Generator overhead of one optimization, from its generation records."""

    requests: Count
    cost_usd: CostUsd | None = None
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    total_tokens: Count | None = None


HeldOutStatus = Literal["reported", "awaiting", "not-applicable"]


def held_out_status(recommendation: str, reported: bool) -> HeldOutStatus:
    """Whether an optimization's held-out step is done, pending or does not apply.

    Only a recommended candidate is eligible; an abstained or preserved-baseline
    run has nothing to evaluate, so it is never shown as pending.
    """
    if recommendation != "recommend":
        return "not-applicable"
    return "reported" if reported else "awaiting"


class ResearchHistoryEntry(ResearchModel):
    kind: HistoryKind
    record_id: PublicId
    project_id: PublicId
    project_version: Count
    # A job status, or awaiting-approval for a frozen plan with no job yet.
    status: str
    created_at: Timestamp | None = None
    updated_at: Timestamp | None = None
    report_available: bool
    integrity: Integrity
    evidence: EvidenceKind | None = None
    outcome: str | None = None
    diagnosis_outcome: str | None = None
    split: Literal["development", "evaluation"]
    # Where the cases came from, independent of execution evidence. None for a
    # held-out dataset that declares no public source.
    dataset_origin: DatasetOrigin | None = None
    dataset_source: DatasetSource | None = None
    suite: RecordRef | None = None
    dataset: RecordRef | None = None
    evaluator: RecordRef | None = None
    strategies: tuple[HistoryStrategy, ...] = ()
    related_optimization_id: PublicId | None = None
    candidate_id: PublicId | None = None
    # Optimization only: whether ``candidate`` is the recommended candidate or
    # the best evaluated one when nothing was recommended.
    candidate_basis: Literal["recommended", "best-evaluated"] | None = None
    # Optimization only: held-out evaluation needs a recommended candidate.
    held_out_status: HeldOutStatus | None = None
    requests: Count | None = None
    model_calls: Count | None = None
    measured_cost_usd: CostUsd | None = None
    # Optimization only: the run's ledger-accounted cost, which keeps the full
    # reservation of any unresolved or uncertain attempt.
    accounted_cost_usd: CostUsd | None = None
    uncertain_usd: CostUsd | None = None
    generation: GenerationUsage | None = None
    baseline: ArmMetrics | None = None
    candidate: ArmMetrics | None = None


class ResearchHistory(ResearchModel):
    items: tuple[ResearchHistoryEntry, ...]


def held_out_references(
    holdouts: HoldoutEvaluations | None, project_id: str, optimization_id: str
) -> tuple[HeldOutReference, ...]:
    """Verified published held-out reports of one optimization, for diagnosis."""
    return tuple(
        HeldOutReference(
            evaluation_id=plan.draft.evaluation_id,
            candidate_id=plan.draft.candidate_id,
            outcome=result.outcome,
            independence=result.independence,
            baseline_quality=result.baseline.quality,
            candidate_quality=result.candidate.quality,
            baseline_total_tokens=result.baseline.total_tokens,
            candidate_total_tokens=result.candidate.total_tokens,
        )
        for plan, result in (
            holdouts.reported_for(project_id, optimization_id) if holdouts else ()
        )
    )


def _dispatched(
    rows: Iterable[RecordedStudyObservation],
) -> list[RecordedStudyObservation]:
    # A refused attempt never reached the provider and spent nothing.
    return [row for row in rows if row.status != "refused"]


def _known_cost(rows: list[RecordedStudyObservation]) -> Decimal | None:
    costs = [row.cost_usd for row in rows if row.cost_usd is not None]
    return _money_sum(costs) if len(costs) == len(rows) else None


class _Builder:
    def __init__(
        self,
        registry: SQLiteRuntimeRegistry,
        ledger: SQLiteExecutionLedger,
        jobs: JobStore,
        project_id: str,
        project_version: int,
    ) -> None:
        self._registry = registry
        self._ledger = ledger
        self._jobs = jobs
        self._project = project_id
        self._version = project_version
        self._suites = ResearchAssets(registry.path).managed_suites(project_id)

    def _job(self, record_id: str) -> JobReceipt | None:
        return self._jobs.get(self._project, record_id)

    def _base(
        self, kind: HistoryKind, record_id: str, job: JobReceipt | None
    ) -> dict[str, object]:
        return {
            "kind": kind,
            "record_id": record_id,
            "project_id": self._project,
            "project_version": self._version,
            "status": job.status if job is not None else "awaiting-approval",
            "created_at": job.created_at if job is not None else None,
            "updated_at": job.updated_at if job is not None else None,
        }

    def _in_revision(self, scope: DeploymentScope) -> bool:
        return (scope.project_id, scope.project_version) == (
            self._project,
            self._version,
        )

    def _failed(
        self,
        kind: HistoryKind,
        record_id: str,
        split: Literal["development", "evaluation"],
    ) -> ResearchHistoryEntry | None:
        """An entry whose plan failed verification; attributed by its job only."""
        job = self._job(record_id)
        if job is None or not self._in_revision(job.scope):
            return None
        return ResearchHistoryEntry.model_validate(
            {
                **self._base(kind, record_id, job),
                "report_available": False,
                "integrity": "failed",
                "split": split,
            }
        )

    @staticmethod
    def _report(read: Callable[[], _Read]) -> tuple[_Read | None, Integrity]:
        try:
            return read(), "verified"
        except ProviderError as exc:
            if exc.code.endswith("-report-unavailable"):
                return None, "unavailable"
            return None, "failed"
        except ValueError:
            return None, "failed"

    def _strategy(
        self,
        ref: StrategyRef,
        role: StrategyRole,
        *,
        profile: StrategyRef | None = None,
    ) -> HistoryStrategy:
        definition = self._registry.get_strategy(
            self._project, self._version, profile or ref
        )
        option = definition.registration.option if definition is not None else None
        return HistoryStrategy(
            strategy_id=ref.strategy_id,
            version=ref.version,
            role=role,
            provider_id=option.profile.provider_id if option else None,
            model_id=option.profile.model_id if option else None,
        )

    def _assets(
        self, scope: DeploymentScope, suite: RecordRef
    ) -> tuple[RecordRef | None, RecordRef | None]:
        linked = next(
            (row for row in self._suites if row.ref == suite and row.scope == scope),
            None,
        )
        return (linked.dataset, linked.evaluator) if linked else (None, None)

    # Studies ------------------------------------------------------------------

    def study(
        self, studies: ProviderStudies, study_id: str
    ) -> ResearchHistoryEntry | None:
        try:
            plan = studies.plan(self._project, study_id)
        except _INTEGRITY_ERRORS:
            return self._failed("study", study_id, "development")
        draft = plan.draft
        if not self._in_revision(draft.scope):
            return None
        job = self._job(study_id)
        view, integrity = self._report(
            lambda: studies.comparison_view(self._project, study_id)
        )
        dataset, evaluator = self._assets(draft.scope, draft.suite)
        entry: dict[str, object] = {
            **self._base("study", study_id, job),
            "report_available": view is not None,
            "integrity": integrity,
            "split": "development",
            "dataset_origin": plan.suite.provenance,
            "dataset_source": plan.suite.source,
            "suite": draft.suite,
            "dataset": dataset,
            "evaluator": evaluator,
            "strategies": (
                self._strategy(draft.baseline, "baseline"),
                *(self._strategy(ref, "candidate") for ref in draft.candidates),
            ),
        }
        if view is not None:
            artifact = view.recorded_artifact
            dispatched = _dispatched(artifact.observations)
            metrics = {row.strategy: row for row in view.comparison}
            arms = artifact.arms
            entry |= {
                "outcome": view.effective_outcome,
                "requests": len(dispatched),
                "measured_cost_usd": _known_cost(dispatched),
                "baseline": _study_arm(arms[0], metrics.get(arms[0].strategy)),
                "candidate": _study_arm(arms[1], metrics.get(arms[1].strategy))
                if len(arms) > 1
                else None,
            }
        return ResearchHistoryEntry.model_validate(entry)

    # Optimizations ------------------------------------------------------------

    def optimization(
        self,
        optimizations: ProviderOptimizations,
        holdouts: HoldoutEvaluations | None,
        optimization_id: str,
    ) -> ResearchHistoryEntry | None:
        try:
            plan = optimizations.plan(self._project, optimization_id)
        except _INTEGRITY_ERRORS:
            return self._failed("optimization", optimization_id, "development")
        draft = plan.draft
        if not self._in_revision(draft.scope):
            return None
        job = self._job(optimization_id)
        report, integrity = self._report(
            lambda: optimizations.report(self._project, optimization_id)
        )
        dataset, evaluator = self._assets(draft.scope, draft.suite)
        entry: dict[str, object] = {
            **self._base("optimization", optimization_id, job),
            "report_available": report is not None,
            "integrity": integrity,
            "evidence": report.evidence if report is not None else plan.evidence,
            "split": "development",
            "dataset_origin": plan.suite.provenance,
            "dataset_source": plan.suite.source,
            "suite": draft.suite,
            "dataset": dataset,
            "evaluator": evaluator,
            "strategies": (
                self._strategy(draft.baseline, "baseline"),
                *(self._strategy(ref, "alternative") for ref in draft.alternatives),
                self._strategy(draft.generator, "generator"),
            ),
        }
        if report is not None:
            held_out: tuple[HeldOutReference, ...] = ()
            try:
                held_out = held_out_references(holdouts, self._project, optimization_id)
                diagnosis = diagnose(plan, report, held_out).outcome
            except _INTEGRITY_ERRORS:
                diagnosis = None
            shown, basis = _shown_candidate(report)
            entry |= {
                "outcome": report.recommendation,
                "diagnosis_outcome": diagnosis,
                "candidate_id": shown.candidate.candidate_id if shown else None,
                "candidate_basis": basis,
                "held_out_status": held_out_status(
                    report.recommendation, bool(held_out)
                ),
                "requests": report.usage.requests,
                "model_calls": report.usage.model_calls,
                "accounted_cost_usd": report.usage.accounted_cost_usd,
                "measured_cost_usd": _optimization_cost(report),
                "generation": self._generation(report),
                "baseline": _optimization_arm(report.baseline),
                "candidate": _optimization_arm(shown.evaluation)
                if shown is not None and shown.evaluation is not None
                else None,
            }
        return ResearchHistoryEntry.model_validate(entry)

    def _generation(self, report: ProviderOptimizationReport) -> GenerationUsage:
        rows = _dispatched(row.generation.observation for row in report.candidates)
        tokens = [row.total_tokens for row in rows if row.total_tokens is not None]
        inputs: list[int] = []
        outputs: list[int] = []
        for row in rows:
            receipt = (
                self._ledger.get(self._project, row.request_id)
                if row.receipt_sha256 is not None
                else None
            )
            if (
                receipt is None
                or receipt.observation is None
                or input_digest(receipt.model_dump(mode="json")) != row.receipt_sha256
            ):
                continue
            measured = receipt.observation.metrics
            if measured.input_tokens is not None:
                inputs.append(measured.input_tokens)
            if measured.output_tokens is not None:
                outputs.append(measured.output_tokens)
        count = len(rows)
        return GenerationUsage(
            requests=count,
            cost_usd=_known_cost(rows),
            input_tokens=sum(inputs) if len(inputs) == count else None,
            output_tokens=sum(outputs) if len(outputs) == count else None,
            total_tokens=sum(tokens) if len(tokens) == count else None,
        )

    # Held-out evaluations -----------------------------------------------------

    def held_out(
        self, holdouts: HoldoutEvaluations, evaluation_id: str
    ) -> ResearchHistoryEntry | None:
        try:
            plan = holdouts.plan(self._project, evaluation_id)
        except _INTEGRITY_ERRORS:
            return self._failed("held-out", evaluation_id, "evaluation")
        if not self._in_revision(plan.scope):
            return None
        job = self._job(evaluation_id)
        report, integrity = self._report(
            lambda: holdouts.report(self._project, evaluation_id)
        )
        candidate = plan.candidate
        if candidate.registered is not None:
            shown = self._strategy(candidate.registered, "candidate")
        else:
            shown = self._strategy(
                StrategyRef(
                    strategy_id=candidate.candidate_id,
                    version=RESEARCH_CANDIDATE_VERSION,
                ),
                "candidate",
                profile=candidate.parent,
            )
        entry: dict[str, object] = {
            **self._base("held-out", evaluation_id, job),
            "report_available": report is not None,
            "integrity": integrity,
            "evidence": report.evidence if report is not None else plan.evidence,
            "split": "evaluation",
            "dataset_origin": "public-labelled" if plan.dataset_source else None,
            "dataset_source": plan.dataset_source,
            "dataset": plan.draft.dataset,
            "evaluator": plan.draft.evaluator,
            "strategies": (self._strategy(plan.baseline, "baseline"), shown),
            "related_optimization_id": plan.draft.optimization_id,
            "candidate_id": plan.draft.candidate_id,
        }
        if report is not None:
            dispatched = _dispatched(report.observations)
            entry |= {
                "outcome": report.outcome,
                "requests": len(dispatched),
                "measured_cost_usd": _known_cost(dispatched),
                "baseline": _held_out_arm(report.baseline),
                "candidate": _held_out_arm(report.candidate),
            }
        return ResearchHistoryEntry.model_validate(entry)


def _study_arm(arm: StudyArm, metrics: StudyArmMetrics | None) -> ArmMetrics:
    return ArmMetrics(
        quality=arm.quality,
        cost_usd=arm.measured_cost_usd,
        latency_ms=metrics.average_latency_ms if metrics else None,
        input_tokens=metrics.input_tokens if metrics else None,
        output_tokens=metrics.output_tokens if metrics else None,
        total_tokens=metrics.total_tokens if metrics else None,
        cases_planned=arm.planned,
        cases_evaluated=arm.evaluated,
    )


def _optimization_arm(arm: ArmSummary) -> ArmMetrics:
    return ArmMetrics(
        quality=arm.quality,
        reliability=arm.reliability,
        cost_usd=arm.cost_usd,
        latency_ms=arm.latency_ms,
        input_tokens=arm.input_tokens,
        output_tokens=arm.output_tokens,
        total_tokens=arm.total_tokens,
        cases_planned=arm.planned,
        cases_evaluated=arm.observed,
    )


def _held_out_arm(arm: HoldoutArm) -> ArmMetrics:
    return ArmMetrics(
        quality=arm.quality,
        reliability=arm.reliability,
        cost_usd=arm.cost_usd,
        latency_ms=arm.latency_ms,
        total_tokens=arm.total_tokens,
        cases_planned=arm.planned,
        cases_evaluated=arm.evaluated,
    )


def _shown_candidate(
    report: ProviderOptimizationReport,
) -> tuple[CandidateSummary | None, Literal["recommended", "best-evaluated"] | None]:
    evaluated = [
        row
        for row in report.candidates
        if row.candidate.accepted
        and row.evaluation is not None
        and row.evaluation.observed > 0
    ]
    for row in evaluated:
        if row.candidate.candidate_id == report.recommended_candidate_id:
            return row, "recommended"
    if not evaluated:
        return None, None

    def rank(row: CandidateSummary) -> tuple[float, float]:
        arm = row.evaluation
        assert arm is not None
        return (
            arm.quality if arm.quality is not None else -1.0,
            arm.reliability if arm.reliability is not None else -1.0,
        )

    # The first of the best, in report order, on quality then reliability.
    best = max(evaluated, key=rank)
    return best, "best-evaluated"


def _optimization_cost(report: ProviderOptimizationReport) -> Decimal | None:
    """Measured spend of baseline, generation and evaluation, if all is known."""
    parts: list[Decimal | None] = [report.baseline.cost_usd]
    for row in report.candidates:
        observation = row.generation.observation
        if observation.status != "refused":
            parts.append(observation.cost_usd)
        if row.evaluation is not None and row.evaluation.observed > 0:
            parts.append(row.evaluation.cost_usd)
    known = [part for part in parts if part is not None]
    return _money_sum(known) if len(known) == len(parts) else None


def research_history(
    *,
    registry: SQLiteRuntimeRegistry,
    ledger: SQLiteExecutionLedger,
    jobs: JobStore,
    project_id: str,
    project_version: int,
    studies: ProviderStudies | None,
    optimizations: ProviderOptimizations | None,
    holdouts: HoldoutEvaluations | None,
) -> ResearchHistory:
    """Project every study, optimization and held-out record of one revision."""
    builder = _Builder(registry, ledger, jobs, project_id, project_version)
    entries: list[ResearchHistoryEntry | None] = []
    if studies is not None:
        entries.extend(
            builder.study(studies, item) for item in studies.study_ids(project_id)
        )
    if optimizations is not None:
        entries.extend(
            builder.optimization(optimizations, holdouts, item)
            for item in optimizations.optimization_ids(project_id)
        )
    if holdouts is not None:
        entries.extend(
            builder.held_out(holdouts, item)
            for item in holdouts.evaluation_ids(project_id)
        )
    found = [entry for entry in entries if entry is not None]
    pending = sorted(
        (entry for entry in found if entry.created_at is None),
        key=lambda entry: (entry.kind, entry.record_id),
    )
    started = sorted(
        (entry for entry in found if entry.created_at is not None),
        key=lambda entry: (entry.created_at, entry.record_id),
        reverse=True,
    )
    return ResearchHistory(items=(*pending, *started))
