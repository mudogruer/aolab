"""Configure the host-installed deterministic optimizer and pin review evidence."""

import sqlite3
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Literal

from pydantic import ValidationError

from agent_optimizer_lab.contracts import CostUsd, JsonData, RequiredText, UnitScore
from agent_optimizer_lab.control import input_digest
from agent_optimizer_lab.optimization.selection import SelectionProfile
from agent_optimizer_lab.optimization.workflow import (
    OptimizationLimits,
    OptimizationPlan,
    OptimizationReport,
    PositiveCount,
)
from agent_optimizer_lab.providers.catalog import RecordRef
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel
from agent_optimizer_lab.runtime.registry import DeploymentScope
from agent_optimizer_lab.service.jobs import JobReceipt, JobStore, JobSubmission
from agent_optimizer_lab.service.research_assets import (
    AssetError,
    DatasetDefinition,
    EvaluatorDefinition,
    ResearchAssets,
)

FIXTURE_OPTIMIZATION_HANDLER = "normalization-configured-v1"


class NormalizeInput(ResearchModel):
    token: RequiredText


class NormalizeOutput(ResearchModel):
    normalized: RequiredText


class FixtureOptimizationRequest(ResearchModel):
    scope: DeploymentScope
    job_id: PublicId
    baseline_strategy_id: PublicId
    objective: SelectionProfile
    min_quality: UnitScore
    min_reliability: UnitScore
    max_candidate_cost_usd: CostUsd
    max_generations: PositiveCount
    max_candidates: PositiveCount
    max_attempts: PositiveCount
    max_cost_usd: CostUsd


class HeldOutReviewRequest(ResearchModel):
    dataset: RecordRef
    evaluator: RecordRef


class HeldOutReviewOptions(ResearchModel):
    datasets: tuple[RecordRef, ...]
    evaluators: tuple[RecordRef, ...]


class HeldOutReview(ResearchModel):
    """Owner-visible evidence pins awaiting independent execution authorization."""

    run_id: PublicId
    candidate_id: Digest
    candidate_configuration_sha256: Digest
    optimization_report_sha256: Digest
    dataset: RecordRef
    dataset_sha256: Digest
    evaluator: RecordRef
    evaluator_sha256: Digest
    split: Literal["evaluation"] = "evaluation"
    held_out_cases: PositiveCount
    status: Literal["awaiting-authorization"] = "awaiting-authorization"


def optimization_run_id(submission: JobSubmission) -> str:
    return "job-" + input_digest(submission.model_dump(mode="json"))


@dataclass(frozen=True)
class FixtureOptimization:
    scope: DeploymentScope
    fixture_plan: OptimizationPlan
    development_inputs: tuple[JsonData, ...]
    jobs: JobStore
    assets: ResearchAssets

    def __post_init__(self) -> None:
        if self.jobs.path != self.assets.path:
            raise ValueError("fixture optimization and queue must share SQLite")
        with self.assets.transaction() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS research_fixture_optimizations (
                    project_id TEXT NOT NULL, job_id TEXT NOT NULL,
                    payload TEXT NOT NULL, payload_sha256 TEXT NOT NULL,
                    PRIMARY KEY (project_id, job_id)
                );
                CREATE TABLE IF NOT EXISTS research_held_out_reviews (
                    project_id TEXT NOT NULL, job_id TEXT NOT NULL,
                    payload TEXT NOT NULL, payload_sha256 TEXT NOT NULL,
                    PRIMARY KEY (project_id, job_id)
                );
                """
            )

    def _plan(self, payload: FixtureOptimizationRequest) -> OptimizationPlan:
        host = self.fixture_plan
        if payload.scope != self.scope:
            raise AssetError("fixture-optimizer-scope-unavailable", status=404)
        if (
            payload.baseline_strategy_id != host.baseline_strategy_id
            or payload.objective != host.selection.profile
            or payload.min_quality < (host.task.min_quality or 0)
            or (
                host.task.max_cost_usd is not None
                and payload.max_candidate_cost_usd > host.task.max_cost_usd
            )
            or payload.max_generations > host.limits.max_generations
            or payload.max_candidates > host.limits.max_candidates
            or payload.max_attempts > host.limits.max_attempts
            or payload.max_cost_usd > host.limits.max_cost_usd
        ):
            raise AssetError("fixture-optimizer-policy-limit", status=422)
        submission = self._submission(payload)
        return OptimizationPlan(
            run_id=optimization_run_id(submission),
            task=host.task,
            baseline_strategy_id=payload.baseline_strategy_id,
            limits=OptimizationLimits.model_validate(
                {
                    **host.limits.model_dump(),
                    "max_generations": payload.max_generations,
                    "max_candidates": payload.max_candidates,
                    "max_attempts": payload.max_attempts,
                    "max_model_calls": min(
                        payload.max_attempts, host.limits.max_model_calls
                    ),
                    "max_cost_usd": payload.max_cost_usd,
                }
            ),
            selection=host.selection.model_copy(
                update={
                    "profile": payload.objective,
                    "min_quality": payload.min_quality,
                    "min_reliability": payload.min_reliability,
                    "max_cost_usd": payload.max_candidate_cost_usd,
                }
            ),
            diagnosis=host.diagnosis.model_copy(
                update={
                    "max_cost_usd": payload.max_candidate_cost_usd,
                    "min_quality": payload.min_quality,
                }
            ),
        )

    @staticmethod
    def _submission(payload: FixtureOptimizationRequest) -> JobSubmission:
        return JobSubmission(
            scope=payload.scope,
            job_id=payload.job_id,
            kind="optimization",
            handler_id=FIXTURE_OPTIMIZATION_HANDLER,
        )

    def submit(self, payload: FixtureOptimizationRequest) -> JobReceipt:
        submission = self._submission(payload)
        with self.assets.transaction(write=True) as db:
            previous = self.plan(submission.scope.project_id, submission.job_id, db=db)
            plan = self._plan(payload)
            if previous is not None and previous != plan:
                raise AssetError("fixture-optimizer-identity-conflict")
            receipt = self.jobs.enqueue(submission, db=db)
            if previous is None:
                db.execute(
                    "INSERT INTO research_fixture_optimizations VALUES (?, ?, ?, ?)",
                    (
                        submission.scope.project_id,
                        submission.job_id,
                        plan.model_dump_json(),
                        input_digest(plan.model_dump(mode="json")),
                    ),
                )
        return receipt

    def plan(
        self, project_id: str, job_id: str, *, db: sqlite3.Connection | None = None
    ) -> OptimizationPlan | None:
        with self.assets.transaction() if db is None else nullcontext(db) as connection:
            row = connection.execute(
                "SELECT payload, payload_sha256 FROM research_fixture_optimizations "
                "WHERE project_id = ? AND job_id = ?",
                (project_id, job_id),
            ).fetchone()
        if row is None:
            return None
        plan = OptimizationPlan.model_validate_json(row[0])
        if input_digest(plan.model_dump(mode="json")) != row[1]:
            raise AssetError("fixture-optimizer-integrity", status=503)
        return plan

    def held_out_options(self, project_id: str) -> HeldOutReviewOptions:
        return HeldOutReviewOptions(
            datasets=tuple(
                version.ref
                for draft in self.assets.drafts(project_id, "datasets")
                for version in self.assets.revisions(
                    project_id, "datasets", draft.asset_id
                )
                if any(
                    case.split == "evaluation"
                    for case in DatasetDefinition.model_validate(
                        version.definition
                    ).cases
                )
            ),
            evaluators=tuple(
                version.ref
                for draft in self.assets.drafts(project_id, "evaluators")
                for version in self.assets.revisions(
                    project_id, "evaluators", draft.asset_id
                )
                if EvaluatorDefinition.model_validate(version.definition).method
                == "exact-match"
            ),
        )

    def prepare_held_out(
        self,
        job: JobReceipt,
        report: OptimizationReport,
        payload: HeldOutReviewRequest,
    ) -> HeldOutReview:
        project_id = job.scope.project_id
        if (
            job.scope != self.scope
            or job.submission.handler_id != FIXTURE_OPTIMIZATION_HANDLER
            or job.status != "completed"
            or job.summary is None
            or job.summary.report_sha256 is None
            or report.selection.action != "recommend"
        ):
            raise AssetError("eligible-recommendation-required")
        candidate = next(
            (
                row.candidate
                for row in report.evaluations
                if row.candidate.candidate_id == report.selection.candidate_id
            ),
            None,
        )
        if candidate is None:
            raise AssetError("fixture-optimizer-integrity", status=503)
        dataset = self.assets.revision(project_id, "datasets", payload.dataset)
        evaluator = self.assets.revision(project_id, "evaluators", payload.evaluator)
        if (
            EvaluatorDefinition.model_validate(evaluator.definition).method
            != "exact-match"
        ):
            raise AssetError("fixture-optimizer-evaluator-unsupported", status=422)
        held_out = [
            case
            for case in DatasetDefinition.model_validate(dataset.definition).cases
            if case.split == "evaluation"
        ]
        if not held_out:
            raise AssetError("held-out-split-empty", status=422)
        try:
            seen = {
                NormalizeInput.model_validate(value).token.lower()
                for value in self.development_inputs
            }
            for case in held_out:
                token = NormalizeInput.model_validate(case.input).token
                NormalizeOutput.model_validate(case.expected)
                if token.lower() in seen:
                    raise AssetError("held-out-development-overlap", status=422)
        except ValidationError:
            raise AssetError("held-out-normalization-contract", status=422) from None
        review = HeldOutReview(
            run_id=report.run_id,
            candidate_id=candidate.candidate_id,
            candidate_configuration_sha256=candidate.configuration_sha256,
            optimization_report_sha256=job.summary.report_sha256,
            dataset=dataset.ref,
            dataset_sha256=dataset.definition_sha256,
            evaluator=evaluator.ref,
            evaluator_sha256=evaluator.definition_sha256,
            held_out_cases=len(held_out),
        )
        with self.assets.transaction(write=True) as db:
            previous = self.held_out_review(project_id, job.submission.job_id, db=db)
            if previous is not None:
                if previous != review:
                    raise AssetError("held-out-review-identity-conflict")
                return previous
            db.execute(
                "INSERT INTO research_held_out_reviews VALUES (?, ?, ?, ?)",
                (
                    project_id,
                    job.submission.job_id,
                    review.model_dump_json(),
                    input_digest(review.model_dump(mode="json")),
                ),
            )
        return review

    def held_out_review(
        self, project_id: str, job_id: str, *, db: sqlite3.Connection | None = None
    ) -> HeldOutReview | None:
        with self.assets.transaction() if db is None else nullcontext(db) as connection:
            row = connection.execute(
                "SELECT payload, payload_sha256 FROM research_held_out_reviews "
                "WHERE project_id = ? AND job_id = ?",
                (project_id, job_id),
            ).fetchone()
        if row is None:
            return None
        review = HeldOutReview.model_validate_json(row[0])
        if input_digest(review.model_dump(mode="json")) != row[1]:
            raise AssetError("held-out-review-integrity", status=503)
        return review
