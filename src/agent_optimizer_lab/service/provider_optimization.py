"""Bounded provider-assisted candidate generation and iterative optimization.

The generator is a registered provider strategy on its own task. Its output
contract is the canonical proposal object below, so the protected provider
plan validates every reply before this module validates the proposal again.
Proposals are data. They can change instructions, the output bound, the
reasoning setting, or select a registered alternative. Nothing they contain
is executed.

Every dispatch of one run shares a request namespace. A budget guard sums the
ledger's accounted usage for that namespace inside each admission and
dispatch transaction, so baseline, generation and evaluation draw from one
authoritative budget. Each step is recorded immutably under a deterministic
key. An interrupted run resumes by replaying records. An attempt that the
ledger saw but no record captured stops the run as uncertain.
"""

import json
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Annotated, Any, Literal, Self

from pydantic import Field, model_validator

from agent_optimizer_lab.contracts import (
    CostUsd,
    Count,
    JsonValue,
    NonNegativeFloat,
    RequiredText,
    UnitScore,
    _money_sum,
)
from agent_optimizer_lab.control import input_digest
from agent_optimizer_lab.optimization.external import sample_indices
from agent_optimizer_lab.optimization.gepa_adapter import (
    GEPA_REVISION,
    GEPA_VERSION,
    optimize_prompt,
    verify_gepa,
)
from agent_optimizer_lab.optimization.selection import (
    CandidateMeasurement,
    CandidateSelection,
    SelectionPolicy,
    select_candidate,
)
from agent_optimizer_lab.providers.catalog import (
    ProviderIdentity,
    ProviderStrategy,
    RecordRef,
)
from agent_optimizer_lab.providers.inference import OBJECT_OUTPUT_CONTRACT
from agent_optimizer_lab.providers.registry import ProviderRegistry
from agent_optimizer_lab.providers.vault import ProviderError
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel, Timestamp
from agent_optimizer_lab.runtime.gateway import (
    ResearchCandidate,
    RuntimeGateway,
    RuntimeGatewayError,
    RuntimeRequest,
    RuntimeResult,
)
from agent_optimizer_lab.runtime.ledger import (
    RuntimeIntent,
    RuntimeLedgerError,
    RuntimeUsage,
    SQLiteExecutionLedger,
)
from agent_optimizer_lab.runtime.registry import (
    DeploymentScope,
    SQLiteRuntimeRegistry,
    StrategyRef,
)
from agent_optimizer_lab.service.jobs import (
    JobReceipt,
    JobStatus,
    JobStore,
    JobSubmission,
    JobSummary,
)
from agent_optimizer_lab.service.provider_studies import (
    DevelopmentCase,
    DevelopmentSuite,
    ProviderStudies,
    RecordedStudyObservation,
    StudyAttempt,
    SuiteAvailability,
)
from agent_optimizer_lab.structured import ObjectSchema

OPTIMIZATION_HANDLER = "provider-optimization"
# v1 sends the canonical schema with all six operations. v2 sends a per-run
# narrowing of it (approved operations and sentinels only), lists rules and
# examples for approved operations only, and treats a copied current value of a
# field the operation does not change as unchanged. Stored v1 plans keep v1.
GENERATION_PROTOCOL: Literal["aolab-candidate-generation-v1"] = (
    "aolab-candidate-generation-v1"
)
GENERATION_PROTOCOL_V2: Literal["aolab-candidate-generation-v2"] = (
    "aolab-candidate-generation-v2"
)
type GenerationProtocol = Literal[
    "aolab-candidate-generation-v1", "aolab-candidate-generation-v2"
]
CONSTRAINED_GENERATOR_ID = "constrained-generator"
type EvidenceKind = Literal["synthetic-fixture", "measured-provider", "unverified"]
type Operation = Literal[
    "revise-instructions",
    "restructure-prompt",
    "compress-prompt",
    "adjust-output-limit",
    "adjust-reasoning",
    "select-registered-strategy",
]
OPERATIONS: tuple[Operation, ...] = (
    "revise-instructions",
    "restructure-prompt",
    "compress-prompt",
    "adjust-output-limit",
    "adjust-reasoning",
    "select-registered-strategy",
)
_PROMPT_OPERATIONS = frozenset(
    {"revise-instructions", "restructure-prompt", "compress-prompt"}
)
REASONING_CHOICES = ("unchanged", "none", "minimal", "low", "medium", "high")
PROPOSAL_SCHEMA = ObjectSchema.model_validate(
    {
        "fields": [
            {"name": "operation", "kind": "string", "choices": list(OPERATIONS)},
            {"name": "system_prompt", "kind": "string"},
            {"name": "max_output_tokens", "kind": "integer"},
            {
                "name": "reasoning_effort",
                "kind": "string",
                "choices": list(REASONING_CHOICES),
            },
            {"name": "strategy", "kind": "string"},
            {"name": "rationale", "kind": "string"},
        ]
    }
)
type StopReason = Literal[
    "iteration-limit",
    "candidate-limit",
    "budget-exhausted",
    "request-limit",
    "phase-limit",
    "search-complete",
    "model-call-limit",
    "deadline",
    "cancelled",
    "uncertain-execution",
    "dispatch-refused",
    "no-improvement",
    "baseline-incomplete",
    # The baseline lacked measurable evidence, so generation was not attempted.
    "baseline-unavailable",
]
type ValidationReason = Literal[
    "proposal-schema-invalid",
    "operation-not-allowed",
    "rationale-invalid",
    "unexpected-field-change",
    "prompt-invalid",
    "prompt-unchanged",
    "prompt-not-shorter",
    "output-limit-invalid",
    "reasoning-invalid",
    "strategy-not-allowed",
    "duplicate-candidate",
    "unsupported-configuration",
    "generator-output-invalid",
]
_GENERATOR_INPUT_LIMIT = 24_000
type ProposalField = Literal[
    "operation",
    "system_prompt",
    "max_output_tokens",
    "reasoning_effort",
    "strategy",
    "rationale",
]
CHANGEABLE: tuple[ProposalField, ...] = (
    "system_prompt",
    "max_output_tokens",
    "reasoning_effort",
    "strategy",
)
UNCHANGED: dict[ProposalField, JsonValue] = {
    "system_prompt": "",
    "max_output_tokens": 0,
    "reasoning_effort": "unchanged",
    "strategy": "",
}
TARGET_FIELD: dict[str, ProposalField] = {
    "revise-instructions": "system_prompt",
    "restructure-prompt": "system_prompt",
    "compress-prompt": "system_prompt",
    "adjust-output-limit": "max_output_tokens",
    "adjust-reasoning": "reasoning_effort",
    "select-registered-strategy": "strategy",
}


def constrained_proposal_schema(
    allowed: Iterable[str],
    alternatives: Iterable[str] = (),
    reasoning: Iterable[str] = (),
) -> ObjectSchema:
    """Narrow the canonical proposal schema to one run's approved operations.

    Every object it accepts is also accepted by ``PROPOSAL_SCHEMA``. Fields that
    no approved operation changes may only carry their unchanged sentinel. The
    integer output limit cannot be narrowed by the schema; validation checks it.
    """
    approved = set(allowed)
    prompt = bool(approved & _PROMPT_OPERATIONS)
    choices: dict[str, tuple[str, ...]] = {
        "operation": tuple(item for item in OPERATIONS if item in approved),
        "system_prompt": () if prompt else ("",),
        "reasoning_effort": (
            "unchanged",
            *(item for item in REASONING_CHOICES[1:] if item in set(reasoning)),
        )
        if "adjust-reasoning" in approved
        else ("unchanged",),
        "strategy": ("", *alternatives)
        if "select-registered-strategy" in approved
        else ("",),
    }
    return ObjectSchema.model_validate(
        {
            "fields": [
                {**field.model_dump(), "choices": list(choices.get(field.name, ()))}
                if field.name in choices
                else field.model_dump()
                for field in PROPOSAL_SCHEMA.fields
            ]
        }
    )


def strategy_label(ref: StrategyRef) -> str:
    return ref.strategy_id + "@" + ref.version


class ProviderOptimizationLimits(ResearchModel):
    """Explicit stopping conditions. The approval may only lower resources."""

    max_iterations: Annotated[Count, Field(ge=1, le=5)]
    candidates_per_iteration: Annotated[Count, Field(ge=1, le=3)] = 1
    max_candidates: Annotated[Count, Field(ge=1, le=12)]
    max_requests: Annotated[Count, Field(gt=0, le=400)]
    max_model_calls: Annotated[Count, Field(gt=0, le=400)]
    max_cost_usd: CostUsd
    max_wall_seconds: Annotated[Count, Field(ge=60, le=3600)]
    no_improvement_patience: Annotated[Count, Field(ge=0, le=5)] = 0

    @model_validator(mode="after")
    def _bounded(self) -> Self:
        if self.max_candidates > self.max_iterations * self.candidates_per_iteration:
            raise ValueError("the candidate limit exceeds the iteration schedule")
        return self


class PhaseLimits(ResearchModel):
    generation_calls: Count
    reflection_calls: Count
    evaluation_calls: Annotated[Count, Field(gt=0, le=400)]


class SeededPromptSpace(ResearchModel):
    seed: Annotated[Count, Field(le=2**32 - 1)]
    # Invalid and duplicate rows intentionally stay in the frozen space;
    # if sampled they consume a slot and get a durable rejection.
    prompts: tuple[Annotated[str, Field(max_length=8192)], ...] = Field(
        min_length=1, max_length=100
    )


class GepaSearch(ResearchModel):
    version: Literal["0.1.4"] = GEPA_VERSION
    revision: Literal["8b0ce6cd99a234f6b74daf37558a2ac0ce18f975"] = GEPA_REVISION
    seed: Annotated[Count, Field(le=2**32 - 1)]
    training_case_ids: tuple[PublicId, ...] = Field(min_length=1, max_length=31)
    validation_case_ids: tuple[PublicId, ...] = Field(min_length=1, max_length=31)
    max_metric_calls: Annotated[Count, Field(gt=0, le=400)]

    @model_validator(mode="after")
    def _distinct(self) -> Self:
        ids = self.training_case_ids + self.validation_case_ids
        if len(set(ids)) != len(ids):
            raise ValueError("GEPA training and validation cases must be disjoint")
        return self


class ProviderOptimizationDraft(ResearchModel):
    optimization_id: PublicId
    scope: DeploymentScope
    suite: RecordRef
    objective: Annotated[RequiredText, Field(max_length=1000)]
    baseline: StrategyRef
    generation_scope: DeploymentScope
    generator: StrategyRef
    allowed_operations: tuple[Operation, ...] = Field(min_length=1, max_length=6)
    generation_mode: Literal["iterative", "single-round", "random", "gepa"] = Field(
        default="iterative", exclude_if=lambda value: value == "iterative"
    )
    phase_limits: PhaseLimits | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    prompt_space: SeededPromptSpace | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    gepa: GepaSearch | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    alternatives: tuple[StrategyRef, ...] = Field(default=(), max_length=4)
    case_ids: tuple[PublicId, ...] = Field(default=(), max_length=32)
    selection: SelectionPolicy
    limits: ProviderOptimizationLimits
    deadline: Timestamp

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.generation_mode == "single-round" and (
            self.limits.max_iterations != 1
            or self.limits.max_candidates != self.limits.candidates_per_iteration
            or self.limits.no_improvement_patience
        ):
            raise ValueError("single-round requires one fixed candidate batch")
        if (self.prompt_space is not None) != (self.generation_mode == "random") or (
            (self.gepa is not None) != (self.generation_mode == "gepa")
        ):
            raise ValueError("provide settings for the selected search method")
        if self.prompt_space is not None or self.gepa is not None:
            if self.phase_limits is None or self.allowed_operations != (
                "revise-instructions",
            ):
                raise ValueError(
                    "external search requires phase ceilings and prompt-only proposals"
                )
            if self.phase_limits.generation_calls:
                raise ValueError("use the explicit reflection allowance for GEPA")
        if self.prompt_space is not None and (
            self.limits.max_candidates > len(self.prompt_space.prompts)
            or (self.phase_limits is not None and self.phase_limits.reflection_calls)
        ):
            raise ValueError(
                "random search needs enough rows and no reflection allowance"
            )
        if (
            self.gepa is not None
            and self.phase_limits is not None
            and not (
                1 <= self.phase_limits.reflection_calls <= self.limits.max_candidates
            )
        ):
            raise ValueError("GEPA reflection allowance must fit the candidate limit")
        generation = self.generation_scope
        if (generation.project_id, generation.project_version) != (
            self.scope.project_id,
            self.scope.project_version,
        ) or generation.task_id == self.scope.task_id:
            raise ValueError("generation needs its own task in the same project")
        if len(set(self.allowed_operations)) != len(self.allowed_operations):
            raise ValueError("operations must be distinct")
        if len(set(self.alternatives)) != len(self.alternatives) or (
            self.baseline in self.alternatives
        ):
            raise ValueError("alternatives must be distinct from the baseline")
        if bool(self.alternatives) != (
            "select-registered-strategy" in self.allowed_operations
        ):
            raise ValueError("registered alternatives need the selection operation")
        if self.generator == self.baseline or self.generator in self.alternatives:
            raise ValueError("the generator cannot be an evaluated strategy")
        if len(set(self.case_ids)) != len(self.case_ids):
            raise ValueError("case IDs must be distinct")
        return self


class ProviderOptimizationPlan(ResearchModel):
    draft: ProviderOptimizationDraft
    suite: SuiteAvailability
    protocol: GenerationProtocol = GENERATION_PROTOCOL_V2
    evidence: EvidenceKind
    baseline_attempts: tuple[StudyAttempt, ...]
    generator_provider: ProviderIdentity
    generation_reservation_usd: CostUsd
    candidate_case_ceiling_usd: CostUsd
    baseline_reservation_usd: CostUsd
    minimum_iteration_usd: CostUsd
    worst_case_usd: CostUsd
    worst_case_requests: Count
    worst_case_model_calls: Count
    output_limit_ceiling: Count
    reasoning_choices: tuple[PublicId, ...]
    # v2 only: the narrowed schema sent to the generator for this run.
    proposal_schema: ObjectSchema | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def _protocol(self) -> Self:
        if (self.protocol == GENERATION_PROTOCOL_V2) != (
            self.proposal_schema is not None
        ) or (
            self.proposal_schema is not None
            and not self.proposal_schema.narrows(PROPOSAL_SCHEMA)
        ):
            raise ValueError("the proposal schema must match the protocol")
        return self

    @property
    def digest(self) -> str:
        return input_digest(self.model_dump(mode="json"))


class ProviderOptimizationPreflight(ResearchModel):
    plan: ProviderOptimizationPlan
    plan_sha256: Digest


class FreezeProviderOptimization(ResearchModel):
    draft: ProviderOptimizationDraft
    plan_sha256: Digest


class ProviderOptimizationApproval(ResearchModel):
    approval_id: PublicId
    plan_sha256: Digest
    max_requests: Annotated[Count, Field(gt=0, le=400)]
    max_model_calls: Annotated[Count, Field(gt=0, le=400)]
    max_cost_usd: CostUsd
    expires_at: Timestamp


class GenerationRecord(ResearchModel):
    iteration: Count
    index: Count
    request_id: PublicId
    generator: StrategyRef
    generator_model: ProviderIdentity
    protocol: GenerationProtocol = GENERATION_PROTOCOL
    input_sha256: Digest
    observation: RecordedStudyObservation
    dispatch_kind: Literal["generation", "reflection", "sample"] = Field(
        default="generation", exclude_if=lambda value: value == "generation"
    )
    sample_index: Count | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    proposal: dict[str, JsonValue] | None = None


class CandidateRecord(ResearchModel):
    candidate_id: PublicId
    candidate_sha256: Digest
    iteration: Count
    index: Count
    generation_request_id: PublicId
    operation: Operation | None = None
    rationale: Annotated[str, Field(max_length=2000)] = ""
    parent: StrategyRef | None = None
    registered: StrategyRef | None = None
    provider: ProviderStrategy | None = None
    accepted: bool
    validation_reasons: tuple[ValidationReason, ...] = ()
    # Diagnostics, absent from records written before they existed.
    offending_fields: tuple[ProposalField, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    normalized_fields: tuple[ProposalField, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )


class EvaluationRecord(ResearchModel):
    candidate_id: PublicId
    case_id: PublicId
    observation: RecordedStudyObservation


class StartRecord(ResearchModel):
    started_at: Timestamp


class GepaSelection(ResearchModel):
    candidate_id: PublicId
    scores: tuple[float, ...]
    metric_calls: Count | None


class SearchConsumption(ResearchModel):
    generation_calls: Count
    reflection_calls: Count
    evaluation_calls: Count
    dispatched_requests: Count
    failed_requests: Count
    input_tokens: Count | None
    output_tokens: Count | None
    settled_cost_usd: CostUsd | None
    reserved_usd: CostUsd
    retained_reservation_usd: CostUsd
    unsettled_cost_requests: Count | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    approved_requests: Count
    approved_model_calls: Count
    approved_cost_usd: CostUsd


class StopRecord(ResearchModel):
    reason: StopReason
    iterations_completed: Count


class IterationRecord(ResearchModel):
    iteration: Count
    incumbent: PublicId
    unchanged_iterations: Count


class CaseResult(ResearchModel):
    case_id: PublicId
    passed: bool | None
    # Report format 3: the recorded error of a case that did not execute.
    error_code: PublicId | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class ArmSummary(ResearchModel):
    label: PublicId
    selection_id: Digest
    planned: Count
    observed: Count
    quality: UnitScore | None = None
    reliability: UnitScore | None = None
    cost_usd: CostUsd | None = None
    latency_ms: NonNegativeFloat | None = None
    total_tokens: Count | None = None
    case_results: tuple[CaseResult, ...] = ()
    receipts: tuple[Digest, ...] = ()
    # Report format 2: summed from verified ledger receipts when all are known.
    input_tokens: Count | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    output_tokens: Count | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class CandidateSummary(ResearchModel):
    candidate: CandidateRecord
    generation: GenerationRecord
    evaluation: ArmSummary | None = None
    eligibility_reasons: tuple[PublicId, ...] = ()


class ProviderOptimizationUsage(ResearchModel):
    requests: Count
    model_calls: Count
    accounted_cost_usd: CostUsd
    remaining_requests: Count
    remaining_model_calls: Count
    remaining_cost_usd: CostUsd


type OptimizationReportFormat = Literal[1, 2, 3, 4]
REPORT_FORMAT: OptimizationReportFormat = 4


class ProviderOptimizationReport(ResearchModel):
    # Format 1 reports omit this field and the arms' input and output tokens;
    # they keep verifying against their original digest.
    format_version: OptimizationReportFormat = Field(
        default=1, exclude_if=lambda value: value == 1
    )
    plan_sha256: Digest
    source: Literal["development"] = "development"
    evidence: EvidenceKind
    baseline: ArmSummary
    candidates: tuple[CandidateSummary, ...]
    iterations_completed: Count
    stopping_reason: StopReason
    usage: ProviderOptimizationUsage
    search_consumption: SearchConsumption | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    gepa_selection: GepaSelection | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    selection: CandidateSelection
    recommendation: Literal["recommend", "preserve-baseline", "abstain"]
    recommended_candidate_id: PublicId | None = None
    promotion: Literal["not-performed"] = "not-performed"
    limitations: tuple[str, ...] = (
        "advisory-only",
        "development-evidence-only",
        "requires-independent-held-out-evaluation",
    )

    @property
    def digest(self) -> str:
        return input_digest(self.model_dump(mode="json"))


class ProviderOptimizationProgress(ResearchModel):
    plan_sha256: Digest
    approved: bool
    started: bool
    iterations_completed: Count
    generations: Count
    candidates_accepted: Count
    candidates_rejected: Count
    evaluations: Count
    usage: ProviderOptimizationUsage | None = None
    stopping_reason: StopReason | None = None
    report_available: bool
    job_status: JobStatus | None = None


class _Stop(Exception):
    def __init__(self, reason: StopReason) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass
class _Incumbent:
    label: str
    parent: StrategyRef
    provider: ProviderStrategy
    registered: StrategyRef | None


def _decode(payload: str, digest: str) -> dict[str, Any]:
    value = json.loads(payload)
    if input_digest(value) != digest or not isinstance(value, dict):
        raise ProviderError("optimization-record-integrity-failed")
    return value


class ProviderOptimizations:
    """Freeze, approve and run bounded optimization over protected dispatch."""

    def __init__(
        self,
        providers: ProviderRegistry,
        registry: SQLiteRuntimeRegistry,
        gateway: RuntimeGateway,
        jobs: JobStore,
        ledger: SQLiteExecutionLedger,
        studies: ProviderStudies,
        *,
        execution_enabled: bool,
        evidence: EvidenceKind,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if providers.path != jobs.path or providers.path != ledger.path:
            raise ValueError("optimization, jobs and ledger must share SQLite state")
        self._providers = providers
        self._registry = registry
        self._gateway = gateway
        self._jobs = jobs
        self._ledger = ledger
        self._studies = studies
        self._enabled = execution_enabled
        self._evidence: EvidenceKind = evidence
        self._now = clock
        with providers.transaction(write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS provider_optimizations (
                project_id TEXT NOT NULL, optimization_id TEXT NOT NULL,
                plan_sha256 TEXT NOT NULL, plan TEXT NOT NULL,
                approval_id TEXT UNIQUE, approval_sha256 TEXT, approval TEXT,
                report_sha256 TEXT, report TEXT,
                PRIMARY KEY (project_id, optimization_id)
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS provider_optimization_records (
                project_id TEXT NOT NULL, optimization_id TEXT NOT NULL,
                record_key TEXT NOT NULL, sequence INTEGER NOT NULL,
                digest TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY (project_id, optimization_id, record_key),
                UNIQUE (project_id, optimization_id, sequence)
            )""")

    # Planning -----------------------------------------------------------------

    @staticmethod
    def namespace(scope: DeploymentScope, optimization_id: str) -> str:
        return "opt-" + input_digest([scope.digest, optimization_id])[:24] + "-"

    def _cases(
        self, draft: ProviderOptimizationDraft
    ) -> tuple[DevelopmentSuite, tuple[DevelopmentCase, ...]]:
        suite = self._studies.suite(draft.scope, draft.suite)
        cases = {case.case_id: case for case in suite.cases}
        selected = draft.case_ids or tuple(cases)
        if not set(selected) <= cases.keys():
            raise ProviderError("optimization-case-unavailable")
        return suite, tuple(cases[case_id] for case_id in selected)

    def suite(self, plan: ProviderOptimizationPlan) -> DevelopmentSuite:
        """Return the development suite whose digest the plan froze."""
        suite = self._studies.suite(plan.draft.scope, plan.draft.suite)
        if suite.digest != plan.suite.digest:
            raise ProviderError("optimization-suite-changed")
        return suite

    def _strategy(self, scope: DeploymentScope, ref: StrategyRef) -> ProviderStrategy:
        strategy = self._registry.get_strategy(
            scope.project_id, scope.project_version, ref
        )
        if strategy is None or strategy.provider is None:
            raise ProviderError("optimization-strategy-unavailable")
        return strategy.provider

    def preflight(
        self, draft: ProviderOptimizationDraft
    ) -> ProviderOptimizationPreflight:
        now = self._now()
        if not now < draft.deadline <= now + timedelta(hours=1):
            raise ProviderError("optimization-deadline-out-of-range")
        suite, cases = self._cases(draft)
        if draft.gepa is not None:
            try:
                verify_gepa()
            except ValueError:
                raise ProviderError("optimization-gepa-version-unavailable") from None
            if set(draft.gepa.training_case_ids + draft.gepa.validation_case_ids) != {
                case.case_id for case in cases
            }:
                raise ProviderError("optimization-gepa-development-split-mismatch")
        project = self._registry.get_project(
            draft.scope.project_id, draft.scope.project_version
        )
        evaluated = (draft.baseline, *draft.alternatives)
        if project is None or not {*evaluated, draft.generator} <= set(
            project.allowed_strategies
        ):
            raise ProviderError("optimization-strategy-not-registered")
        generation_task = self._registry.get_task(draft.generation_scope)
        generator = self._strategy(draft.generation_scope, draft.generator)
        if (
            generation_task is None
            or generation_task.output_contract_id != OBJECT_OUTPUT_CONTRACT
            or generator.output_schema != PROPOSAL_SCHEMA
        ):
            raise ProviderError("optimization-generator-contract-invalid")
        namespace = self.namespace(draft.scope, draft.optimization_id)
        cap = draft.limits.max_cost_usd
        attempts = []
        for case in cases:
            request = RuntimeRequest(
                scope=draft.scope,
                request_id=namespace + "b-" + input_digest(case.case_id)[:16],
                input={"text": case.text},
                deadline=draft.deadline,
            )
            intent = self._gateway.study_intent(request, draft.baseline, max_cost=cap)
            attempts.append(
                StudyAttempt(
                    case_id=case.case_id,
                    repetition=0,
                    strategy=draft.baseline,
                    intent=intent,
                )
            )
        probe = cases[0].text
        ceiling_tokens, reasoning = self._capabilities(draft)
        if "adjust-reasoning" in draft.allowed_operations and not reasoning:
            # Every such proposal would be rejected after a paid generation.
            raise ProviderError("optimization-operation-unsupported")
        proposal_schema = constrained_proposal_schema(
            draft.allowed_operations,
            (strategy_label(ref) for ref in draft.alternatives),
            reasoning,
        )
        constrained = self._constrained_generator(draft, proposal_schema)
        generation = self._gateway.study_intent(
            RuntimeRequest(
                scope=draft.generation_scope,
                request_id=namespace + "probe-generation",
                input={"text": probe},
                deadline=draft.deadline,
            ),
            constrained.ref,
            max_cost=cap,
            candidate=constrained,
        )
        assert generation.provider is not None
        ceiling = Decimal(0)
        for ref in evaluated:
            parent = self._strategy(draft.scope, ref)
            limit = (
                ceiling_tokens
                if "adjust-output-limit" in draft.allowed_operations
                else parent.max_output_tokens
            )
            candidate = ResearchCandidate(
                parent=ref,
                candidate_id="ceiling-probe",
                provider=parent.model_copy(
                    update={"max_output_tokens": max(limit, parent.max_output_tokens)}
                ),
            )
            try:
                probe_intent = self._gateway.study_intent(
                    RuntimeRequest(
                        scope=draft.scope,
                        request_id=namespace + "probe-candidate",
                        input={"text": probe},
                        deadline=draft.deadline,
                    ),
                    candidate.ref,
                    max_cost=cap,
                    candidate=candidate,
                )
            except (ProviderError, RuntimeGatewayError):
                raise ProviderError("optimization-ceiling-unavailable") from None
            ceiling = max(ceiling, probe_intent.reservation_usd)
        baseline_total = _money_sum(step.intent.reservation_usd for step in attempts)
        candidate_block = _money_sum(ceiling for _ in cases)
        count = draft.limits.max_candidates
        is_random = draft.prompt_space is not None
        generation_cost = Decimal(0) if is_random else generation.reservation_usd
        minimum = _money_sum([baseline_total, candidate_block, generation_cost])
        minimum_requests = 2 * len(cases) + int(not is_random)
        proposal_calls = count if not is_random else 0
        evaluation_calls = len(cases) * (count + 1)
        if draft.phase_limits is not None:
            if draft.phase_limits.evaluation_calls < 2 * len(cases):
                raise ProviderError("optimization-evaluation-limit-insufficient")
            evaluation_calls = min(
                evaluation_calls, draft.phase_limits.evaluation_calls
            )
            proposal_calls = min(
                count,
                draft.phase_limits.generation_calls
                + draft.phase_limits.reflection_calls,
            )
        worst = _money_sum(
            [
                baseline_total,
                *[ceiling for _ in range(evaluation_calls - len(cases))],
                *[generation_cost for _ in range(proposal_calls)],
            ]
        )
        requests = evaluation_calls + proposal_calls
        if minimum > cap:
            raise ProviderError("optimization-budget-insufficient")
        if (
            min(draft.limits.max_requests, draft.limits.max_model_calls)
            < minimum_requests
        ):
            raise ProviderError("optimization-request-limit-insufficient")
        plan = ProviderOptimizationPlan(
            draft=draft,
            suite=self._studies.summary(suite),
            evidence=self._evidence,
            baseline_attempts=tuple(attempts),
            generator_provider=generation.provider,
            generation_reservation_usd=generation_cost,
            candidate_case_ceiling_usd=ceiling,
            baseline_reservation_usd=baseline_total,
            minimum_iteration_usd=minimum,
            worst_case_usd=worst,
            worst_case_requests=requests,
            worst_case_model_calls=requests,
            output_limit_ceiling=ceiling_tokens,
            reasoning_choices=reasoning,
            proposal_schema=proposal_schema,
        )
        return ProviderOptimizationPreflight(plan=plan, plan_sha256=plan.digest)

    def _constrained_generator(
        self, draft: ProviderOptimizationDraft, schema: ObjectSchema
    ) -> ResearchCandidate:
        """The registered generator with the run's narrowed proposal schema."""
        generator = self._strategy(draft.generation_scope, draft.generator)
        return ResearchCandidate(
            parent=draft.generator,
            candidate_id=CONSTRAINED_GENERATOR_ID,
            provider=generator.model_copy(update={"output_schema": schema}),
        )

    def _capabilities(
        self, draft: ProviderOptimizationDraft
    ) -> tuple[int, tuple[str, ...]]:
        baseline = self._strategy(draft.scope, draft.baseline)
        connection, model, _ = self._providers.resolve(
            baseline.identity, draft.scope.project_id
        )
        caps = model.capabilities
        limit = min(
            caps.max_output_tokens or baseline.max_output_tokens,
            connection.limits.max_output_tokens,
        )
        reasoning = (
            tuple(caps.reasoning_configuration or ())
            if caps.reasoning is True and connection.provider == "openai"
            else ()
        )
        return limit, reasoning

    # Storage ------------------------------------------------------------------

    @staticmethod
    def _row(
        db: sqlite3.Connection, project_id: str, optimization_id: str
    ) -> sqlite3.Row:
        row: sqlite3.Row | None = db.execute(
            """SELECT * FROM provider_optimizations
            WHERE project_id = ? AND optimization_id = ?""",
            (project_id, optimization_id),
        ).fetchone()
        if row is None:
            raise ProviderError("optimization-not-found")
        return row

    @staticmethod
    def _plan(row: sqlite3.Row) -> ProviderOptimizationPlan:
        plan = ProviderOptimizationPlan.model_validate_json(row["plan"])
        if plan.digest != row["plan_sha256"]:
            raise ProviderError("optimization-plan-integrity-failed")
        return plan

    @staticmethod
    def _approval(row: sqlite3.Row) -> ProviderOptimizationApproval:
        if row["approval"] is None:
            raise ProviderError("optimization-approval-unavailable")
        approval = ProviderOptimizationApproval.model_validate_json(row["approval"])
        if (
            approval.approval_id != row["approval_id"]
            or input_digest(approval.model_dump(mode="json")) != row["approval_sha256"]
        ):
            raise ProviderError("optimization-approval-integrity-failed")
        return approval

    def optimization_ids(self, project_id: str) -> tuple[str, ...]:
        """Identities of every frozen optimization of one project."""
        with self._providers.transaction() as db:
            rows = db.execute(
                """SELECT optimization_id FROM provider_optimizations
                WHERE project_id = ? ORDER BY optimization_id""",
                (project_id,),
            ).fetchall()
        return tuple(row[0] for row in rows)

    def plan(self, project_id: str, optimization_id: str) -> ProviderOptimizationPlan:
        with self._providers.transaction() as db:
            return self._plan(self._row(db, project_id, optimization_id))

    def freeze(
        self, draft: ProviderOptimizationDraft, expected_digest: str
    ) -> ProviderOptimizationPreflight:
        checked = self.preflight(draft)
        if checked.plan_sha256 != expected_digest:
            raise ProviderError("optimization-plan-changed")
        with self._providers.transaction(write=True) as db:
            db.execute(
                """INSERT OR IGNORE INTO provider_optimizations
                (project_id, optimization_id, plan_sha256, plan) VALUES (?, ?, ?, ?)""",
                (
                    draft.scope.project_id,
                    draft.optimization_id,
                    expected_digest,
                    checked.plan.model_dump_json(),
                ),
            )
            stored = self._plan(
                self._row(db, draft.scope.project_id, draft.optimization_id)
            )
            if stored != checked.plan:
                raise ProviderError("optimization-identity-conflict")
        return checked

    def enqueue(
        self,
        project_id: str,
        optimization_id: str,
        approval: ProviderOptimizationApproval,
    ) -> JobReceipt:
        if not self._enabled:
            raise ProviderError("optimization-execution-disabled")
        with self._providers.transaction(write=True) as db:
            row = self._row(db, project_id, optimization_id)
            plan = self._plan(row)
            limits = plan.draft.limits
            submission = JobSubmission(
                scope=plan.draft.scope,
                job_id=optimization_id,
                kind="optimization",
                handler_id=OPTIMIZATION_HANDLER,
            )
            previous = row["approval"] is not None
            if previous:
                if self._approval(row) != approval:
                    raise ProviderError("optimization-approval-already-claimed")
                if self._jobs.get(project_id, optimization_id, db=db) is not None:
                    return self._jobs.enqueue(submission, db=db)
            now = self._now()
            if (
                approval.plan_sha256 != plan.digest
                or not now < plan.draft.deadline <= approval.expires_at
                or approval.expires_at > now + timedelta(hours=1)
                or approval.max_requests > limits.max_requests
                or approval.max_model_calls > limits.max_model_calls
                or not plan.minimum_iteration_usd
                <= approval.max_cost_usd
                <= limits.max_cost_usd
                or approval.max_requests
                < 2 * len(plan.baseline_attempts) + int(plan.draft.prompt_space is None)
                or approval.max_model_calls
                < 2 * len(plan.baseline_attempts) + int(plan.draft.prompt_space is None)
            ):
                raise ProviderError("optimization-approval-mismatch")
            self._gateway.check_study_capacity(
                plan.draft.scope,
                tuple(step.intent for step in plan.baseline_attempts),
                connection=db,
            )
            if not previous:
                if db.execute(
                    "SELECT 1 FROM provider_optimizations WHERE approval_id = ?",
                    (approval.approval_id,),
                ).fetchone():
                    raise ProviderError("optimization-approval-already-claimed")
                db.execute(
                    """UPDATE provider_optimizations
                    SET approval_id = ?, approval_sha256 = ?, approval = ?
                    WHERE project_id = ? AND optimization_id = ?""",
                    (
                        approval.approval_id,
                        input_digest(approval.model_dump(mode="json")),
                        approval.model_dump_json(),
                        project_id,
                        optimization_id,
                    ),
                )
            return self._jobs.enqueue(submission, db=db)

    def _records(self, plan: ProviderOptimizationPlan) -> dict[str, dict[str, Any]]:
        draft = plan.draft
        with self._providers.transaction() as db:
            rows = db.execute(
                """SELECT record_key, digest, payload FROM provider_optimization_records
                WHERE project_id = ? AND optimization_id = ? ORDER BY sequence""",
                (draft.scope.project_id, draft.optimization_id),
            ).fetchall()
        return {row[0]: _decode(row[2], row[1]) for row in rows}

    def _store(
        self,
        plan: ProviderOptimizationPlan,
        records: dict[str, dict[str, Any]],
        key: str,
        value: ResearchModel,
    ) -> dict[str, Any]:
        payload = value.model_dump(mode="json")
        draft = plan.draft
        with self._providers.transaction(write=True) as db:
            db.execute(
                "INSERT INTO provider_optimization_records VALUES (?, ?, ?, ?, ?, ?)",
                (
                    draft.scope.project_id,
                    draft.optimization_id,
                    key,
                    len(records),
                    input_digest(payload),
                    json.dumps(payload, sort_keys=True, separators=(",", ":")),
                ),
            )
        records[key] = payload
        return payload

    # Accounting ---------------------------------------------------------------

    def _usage(self, plan: ProviderOptimizationPlan) -> RuntimeUsage:
        with self._providers.transaction() as db:
            return self._ledger.prefix_usage(
                db,
                plan.draft.scope.project_id,
                self.namespace(plan.draft.scope, plan.draft.optimization_id),
            )

    @staticmethod
    def _remaining(
        usage: RuntimeUsage, approval: ProviderOptimizationApproval
    ) -> ProviderOptimizationUsage:
        return ProviderOptimizationUsage(
            requests=usage.requests_used,
            model_calls=usage.model_calls,
            accounted_cost_usd=usage.cost_usd,
            remaining_requests=max(approval.max_requests - usage.requests_used, 0),
            remaining_model_calls=max(approval.max_model_calls - usage.model_calls, 0),
            remaining_cost_usd=max(approval.max_cost_usd - usage.cost_usd, Decimal(0)),
        )

    def _guard(
        self, plan: ProviderOptimizationPlan, approval: ProviderOptimizationApproval
    ) -> Callable[[sqlite3.Connection, RuntimeIntent], None]:
        shared = namespace_guard(
            self._ledger,
            plan.draft.scope.project_id,
            self.namespace(plan.draft.scope, plan.draft.optimization_id),
            max_requests=approval.max_requests,
            max_model_calls=approval.max_model_calls,
            max_cost_usd=approval.max_cost_usd,
            code="optimization",
        )

        limits = plan.draft.phase_limits
        if limits is None:
            return shared
        prefix = self.namespace(plan.draft.scope, plan.draft.optimization_id)

        def check(db: sqlite3.Connection, intent: RuntimeIntent) -> None:
            shared(db, intent)
            marker = intent.request_id.removeprefix(prefix)[0]
            markers, limit = {
                "b": (("b", "c"), limits.evaluation_calls),
                "c": (("b", "c"), limits.evaluation_calls),
                "g": (("g",), limits.generation_calls),
                "r": (("r",), limits.reflection_calls),
            }[marker]
            consumed = sum(
                self._ledger.prefix_usage(
                    db,
                    intent.project_id,
                    prefix + value,
                    exclude_request_id=intent.request_id,
                ).requests_used
                for value in markers
            )
            if consumed >= limit:
                raise RuntimeGatewayError("optimization-phase-limit")

        return check

    def _require(
        self,
        plan: ProviderOptimizationPlan,
        approval: ProviderOptimizationApproval,
        *,
        requests: int,
        cost: Decimal,
    ) -> None:
        remaining = self._remaining(self._usage(plan), approval)
        if remaining.remaining_requests < requests:
            raise _Stop("request-limit")
        if remaining.remaining_model_calls < requests:
            raise _Stop("model-call-limit")
        if remaining.remaining_cost_usd < cost:
            raise _Stop("budget-exhausted")

    # Execution ----------------------------------------------------------------

    def _dispatch(
        self,
        plan: ProviderOptimizationPlan,
        approval: ProviderOptimizationApproval,
        request: RuntimeRequest,
        intent: RuntimeIntent,
        cancelled: Callable[[], bool],
        candidate: ResearchCandidate | None = None,
    ) -> tuple[RecordedStudyObservation, RuntimeResult | None]:
        return dispatch_research(
            self._gateway,
            request,
            intent,
            authority_id="optimization-"
            + input_digest([approval.approval_id, request.request_id]),
            expires_at=approval.expires_at,
            cancelled=cancelled,
            candidate=candidate,
            budget=self._guard(plan, approval),
        )

    @staticmethod
    def _halt(observation: RecordedStudyObservation) -> None:
        if observation.status in {"uncertain", "replayed", "abstained"}:
            raise _Stop("uncertain-execution")
        if observation.status == "refused":
            code = observation.error_code or ""
            if code == "optimization-phase-limit":
                raise _Stop("phase-limit")
            if code == "optimization-budget-exhausted":
                raise _Stop("budget-exhausted")
            if code == "study-job-cancelled":
                raise _Stop("cancelled")
            if code in {"deadline", "execution-deadline-expired"}:
                raise _Stop("deadline")
            raise _Stop("dispatch-refused")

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
            or submission.scope != plan.draft.scope
            or approval.plan_sha256 != plan.digest
        ):
            raise ProviderError("optimization-approval-mismatch")
        suite, cases = self._cases(plan.draft)
        if suite.digest != plan.suite.digest:
            raise ProviderError("optimization-suite-changed")
        records = self._records(plan)
        if "stop" not in records:
            try:
                self._loop(plan, approval, suite, cases, records, cancelled)
            except _Stop as stop:
                self._store(
                    plan,
                    records,
                    "stop",
                    StopRecord(
                        reason=stop.reason,
                        iterations_completed=self._iterations(records),
                    ),
                )
        report = self._publish(plan, approval, records)
        return JobSummary(
            outcome="completed"
            if report.recommendation != "abstain"
            else "inconclusive",
            observations=len(records),
            report_sha256=report.digest,
            reason_codes=("development-optimization", report.stopping_reason),
        )

    @staticmethod
    def _iterations(records: dict[str, dict[str, Any]]) -> int:
        return sum(1 for key in records if key.startswith("iteration-complete-"))

    def _loop(
        self,
        plan: ProviderOptimizationPlan,
        approval: ProviderOptimizationApproval,
        suite: DevelopmentSuite,
        cases: tuple[DevelopmentCase, ...],
        records: dict[str, dict[str, Any]],
        cancelled: Callable[[], bool],
    ) -> None:
        draft = plan.draft
        if "start" not in records:
            self._store(plan, records, "start", StartRecord(started_at=self._now()))
        started = StartRecord.model_validate(records["start"]).started_at
        stop_at = min(
            draft.deadline,
            approval.expires_at,
            started + timedelta(seconds=draft.limits.max_wall_seconds),
        )

        def checkpoint() -> None:
            if cancelled():
                raise _Stop("cancelled")
            if self._now() >= stop_at:
                raise _Stop("deadline")

        by_case = {case.case_id: case for case in cases}
        for step in plan.baseline_attempts:
            key = "baseline-" + step.case_id
            if key not in records:
                checkpoint()
                case = by_case[step.case_id]
                request = RuntimeRequest(
                    scope=draft.scope,
                    request_id=step.intent.request_id,
                    input={"text": case.text},
                    deadline=draft.deadline,
                )
                observation, response = self._dispatch(
                    plan, approval, request, step.intent, cancelled
                )
                observation = scored(suite, case, observation, response)
                self._store(
                    plan,
                    records,
                    key,
                    EvaluationRecord(
                        candidate_id="baseline",
                        case_id=case.case_id,
                        observation=observation,
                    ),
                )
            stored = EvaluationRecord.model_validate(records[key]).observation
            if stored.status in {"refused", "uncertain", "replayed", "abstained"}:
                self._halt(stored)
            if stored.status != "executed" and stored.status != "failed":
                raise _Stop("baseline-incomplete")
        if not measurable(self._arm(plan, records, "baseline", cases)):
            # Selection would abstain for want of baseline evidence, so a
            # generated candidate could never be compared: spend nothing more.
            raise _Stop("baseline-unavailable")
        if draft.prompt_space is not None:
            self._random_search(
                plan, approval, suite, cases, records, checkpoint, cancelled
            )
            raise _Stop("search-complete")
        if draft.gepa is not None:
            self._gepa_search(
                plan, approval, suite, cases, records, checkpoint, cancelled
            )
            raise _Stop("search-complete")
        produced = sum(1 for key in records if key.startswith("candidate-"))
        before, stale = "baseline", 0
        for iteration in range(1, draft.limits.max_iterations + 1):
            marker = f"iteration-complete-{iteration}"
            if marker in records:
                done = IterationRecord.model_validate(records[marker])
                before, stale = done.incumbent, done.unchanged_iterations
                continue
            keys = []
            for index in range(1, draft.limits.candidates_per_iteration + 1):
                key = f"candidate-{iteration}-{index}"
                keys.append(key)
                if key not in records:
                    if produced >= draft.limits.max_candidates:
                        raise _Stop("candidate-limit")
                    checkpoint()
                    self._generate(
                        plan, approval, cases, records, iteration, index, cancelled
                    )
                    produced += 1
                if draft.generation_mode == "iterative":
                    self._evaluate(
                        plan,
                        approval,
                        suite,
                        cases,
                        records,
                        key,
                        checkpoint,
                        cancelled,
                    )
            if draft.generation_mode == "single-round":
                for key in keys:
                    self._evaluate(
                        plan,
                        approval,
                        suite,
                        cases,
                        records,
                        key,
                        checkpoint,
                        cancelled,
                    )
            after = self._incumbent(plan, records).label
            stale = stale + 1 if after == before else 0
            before = after
            self._store(
                plan,
                records,
                marker,
                IterationRecord(
                    iteration=iteration, incumbent=after, unchanged_iterations=stale
                ),
            )
            patience = draft.limits.no_improvement_patience
            if patience and stale >= patience:
                raise _Stop("no-improvement")
        raise _Stop("iteration-limit")

    def _random_search(
        self,
        plan: ProviderOptimizationPlan,
        approval: ProviderOptimizationApproval,
        suite: DevelopmentSuite,
        cases: tuple[DevelopmentCase, ...],
        records: dict[str, dict[str, Any]],
        checkpoint: Callable[[], None],
        cancelled: Callable[[], bool],
    ) -> None:
        space = plan.draft.prompt_space
        assert space is not None
        indices = sample_indices(
            len(space.prompts), seed=space.seed, count=plan.draft.limits.max_candidates
        )
        for index, slot in enumerate(indices, start=1):
            checkpoint()
            request_id = (
                self.namespace(plan.draft.scope, plan.draft.optimization_id)
                + f"sample-{index}"
            )
            generation = GenerationRecord(
                iteration=1,
                index=index,
                request_id=request_id,
                generator=plan.draft.generator,
                generator_model=plan.generator_provider,
                protocol=plan.protocol,
                input_sha256=input_digest(space.model_dump(mode="json")),
                observation=RecordedStudyObservation(
                    request_id=request_id, status="not-dispatched"
                ),
                proposal={
                    "operation": "revise-instructions",
                    **{str(key): value for key, value in UNCHANGED.items()},
                    "system_prompt": space.prompts[slot],
                    "rationale": "Seeded search slot.",
                },
                dispatch_kind="sample",
                sample_index=slot,
            )
            self._register_search_candidate(plan, cases, records, generation)
            self._evaluate(
                plan,
                approval,
                suite,
                cases,
                records,
                f"candidate-1-{index}",
                checkpoint,
                cancelled,
            )

    def _register_search_candidate(
        self,
        plan: ProviderOptimizationPlan,
        cases: tuple[DevelopmentCase, ...],
        records: dict[str, dict[str, Any]],
        generation: GenerationRecord,
    ) -> None:
        suffix = f"1-{generation.index}"
        generation_key = "generation-" + suffix
        if generation_key not in records:
            self._store(plan, records, generation_key, generation)
        elif GenerationRecord.model_validate(records[generation_key]) != generation:
            raise ProviderError("optimization-search-replay-mismatch")
        key = "candidate-" + suffix
        if key not in records:
            self._store(
                plan, records, key, self._validate(plan, cases, records, generation)
            )

    def _gepa_search(
        self,
        plan: ProviderOptimizationPlan,
        approval: ProviderOptimizationApproval,
        suite: DevelopmentSuite,
        cases: tuple[DevelopmentCase, ...],
        records: dict[str, dict[str, Any]],
        checkpoint: Callable[[], None],
        cancelled: Callable[[], bool],
    ) -> None:
        draft = plan.draft
        settings = draft.gepa
        limits = draft.phase_limits
        schema = plan.proposal_schema
        assert settings is not None and limits is not None and schema is not None
        baseline = self._strategy(draft.scope, draft.baseline).system_prompt
        by_case = {case.case_id: case for case in cases}
        namespace = self.namespace(draft.scope, draft.optimization_id)
        calls = 0

        def evaluate(prompt: str, ids: tuple[str, ...]) -> list[float]:
            checkpoint()
            if prompt == baseline:
                label = "baseline"
            else:
                candidate = next(
                    (
                        row
                        for row in self._candidates(records)
                        if row.accepted
                        and row.provider is not None
                        and row.provider.system_prompt == prompt
                    ),
                    None,
                )
                if candidate is None:
                    return [0.0] * len(ids)
                self._evaluate(
                    plan,
                    approval,
                    suite,
                    # GEPA can pad a minibatch with a repeated case. Dispatch
                    # each case once and return scores in the original order.
                    tuple(by_case[case] for case in dict.fromkeys(ids)),
                    records,
                    f"candidate-1-{candidate.index}",
                    checkpoint,
                    cancelled,
                )
                label = "evaluation-" + candidate.candidate_id
            return [
                float(
                    EvaluationRecord.model_validate(
                        records[f"{label}-{case}"]
                    ).observation.passed
                    is True
                )
                for case in ids
            ]

        def reflect(prompt: str) -> str:
            nonlocal calls
            checkpoint()
            if calls >= limits.reflection_calls:
                raise _Stop("phase-limit")
            calls += 1
            key = f"generation-1-{calls}"
            text = self._bounded(
                {
                    "instruction": "Return one revise-instructions proposal "
                    "in the registered JSON schema.",
                    "objective": draft.objective,
                    "reflection": prompt,
                    "development_evidence": [],
                }
            )
            request = RuntimeRequest(
                scope=draft.generation_scope,
                request_id=f"{namespace}r{calls}",
                input={"text": text},
                deadline=draft.deadline,
            )
            digest = input_digest(request.input)
            if key in records:
                generation = GenerationRecord.model_validate(records[key])
                if generation.input_sha256 != digest:
                    raise ProviderError("optimization-search-replay-mismatch")
            else:
                target = self._constrained_generator(draft, schema)
                try:
                    intent = self._gateway.study_intent(
                        request,
                        target.ref,
                        max_cost=approval.max_cost_usd,
                        candidate=target,
                    )
                except (ProviderError, RuntimeGatewayError):
                    raise _Stop("dispatch-refused") from None
                observation, response = self._dispatch(
                    plan,
                    approval,
                    request,
                    intent,
                    cancelled,
                    target,
                )
                output = (
                    response.output if response and observation.valid_output else None
                )
                generation = GenerationRecord(
                    iteration=1,
                    index=calls,
                    request_id=request.request_id,
                    generator=draft.generator,
                    generator_model=plan.generator_provider,
                    protocol=plan.protocol,
                    dispatch_kind="reflection",
                    input_sha256=digest,
                    proposal=output if isinstance(output, dict) else None,
                    observation=observation,
                )
            self._register_search_candidate(plan, cases, records, generation)
            self._halt(generation.observation)
            proposed = (generation.proposal or {}).get("system_prompt")
            return proposed if isinstance(proposed, str) else ""

        if "gepa-selection" in records:
            result = GepaSelection.model_validate(records["gepa-selection"])
        else:
            prompt, scores, metric_calls = optimize_prompt(
                baseline,
                settings.training_case_ids,
                settings.validation_case_ids,
                evaluate=evaluate,
                reflect=reflect,
                reflection_limit_reached=lambda: calls >= limits.reflection_calls,
                max_metric_calls=settings.max_metric_calls,
                seed=settings.seed,
            )
            candidate = next(
                (
                    row
                    for row in self._candidates(records)
                    if row.accepted
                    and row.provider is not None
                    and row.provider.system_prompt == prompt
                ),
                None,
            )
            label = candidate.candidate_id if candidate is not None else "baseline"
            result = GepaSelection(
                candidate_id=label, scores=tuple(scores), metric_calls=metric_calls
            )
            self._store(plan, records, "gepa-selection", result)
        for candidate in self._candidates(records):
            if candidate.candidate_id == result.candidate_id:
                self._evaluate(
                    plan,
                    approval,
                    suite,
                    cases,
                    records,
                    f"candidate-1-{candidate.index}",
                    checkpoint,
                    cancelled,
                )
                break

    def _incumbent(
        self, plan: ProviderOptimizationPlan, records: dict[str, dict[str, Any]]
    ) -> _Incumbent:
        draft = plan.draft
        baseline = self._strategy(draft.scope, draft.baseline)
        incumbent = _Incumbent("baseline", draft.baseline, baseline, draft.baseline)
        selection = self._selection(plan, records)
        if selection.action != "recommend" or selection.candidate_id is None:
            return incumbent
        for candidate in self._candidates(records):
            if candidate.candidate_sha256 == selection.candidate_id:
                if candidate.registered is not None:
                    return _Incumbent(
                        candidate.candidate_id,
                        candidate.registered,
                        self._strategy(draft.scope, candidate.registered),
                        candidate.registered,
                    )
                assert candidate.parent is not None and candidate.provider is not None
                return _Incumbent(
                    candidate.candidate_id, candidate.parent, candidate.provider, None
                )
        return incumbent

    @staticmethod
    def _candidates(records: dict[str, dict[str, Any]]) -> list[CandidateRecord]:
        return [
            CandidateRecord.model_validate(value)
            for key, value in records.items()
            if key.startswith("candidate-")
        ]

    def _generator_input(
        self,
        plan: ProviderOptimizationPlan,
        cases: tuple[DevelopmentCase, ...],
        records: dict[str, dict[str, Any]],
        iteration: int,
    ) -> str:
        draft = plan.draft
        incumbent = self._incumbent(plan, records)
        evidence: list[dict[str, Any]] = []
        baseline = self._arm(plan, records, "baseline", cases)
        baseline_prompt = self._strategy(draft.scope, draft.baseline).system_prompt
        evidence.append(_evidence("baseline", None, baseline_prompt, baseline))
        if draft.generation_mode == "iterative":
            for candidate in self._candidates(records):
                arm = (
                    self._arm(plan, records, candidate.candidate_id, cases)
                    if candidate.accepted
                    else None
                )
                prompt = (
                    candidate.provider.system_prompt
                    if candidate.provider is not None
                    else None
                )
                entry = _evidence(candidate.candidate_id, candidate, prompt, arm)
                evidence.append(entry)
        produced = len(self._candidates(records))
        if plan.protocol == GENERATION_PROTOCOL_V2:
            return self._bounded(
                _instructions_v2(
                    plan,
                    incumbent,
                    [
                        {
                            "strategy": strategy_label(ref),
                            "model": self._strategy(
                                draft.scope, ref
                            ).identity.model.identity,
                        }
                        for ref in draft.alternatives
                    ],
                    evidence,
                    iteration,
                    draft.limits.max_candidates - produced,
                )
            )
        document: dict[str, Any] = {
            "protocol": GENERATION_PROTOCOL,
            "instruction": (
                "Propose exactly one configuration change as one JSON object that "
                "matches the required schema. Choose only an allowed operation. "
                "Use an empty string, 0 or 'unchanged' for every field the "
                "operation does not change. Never include executable code."
            ),
            "objective": draft.objective,
            "selection": draft.selection.model_dump(mode="json"),
            "allowed_operations": list(draft.allowed_operations),
            "field_rules": {
                "revise-instructions": "system_prompt only",
                "restructure-prompt": "system_prompt only",
                "compress-prompt": "system_prompt only, shorter than the incumbent",
                "adjust-output-limit": "max_output_tokens only, 1 to "
                + str(plan.output_limit_ceiling),
                "adjust-reasoning": "reasoning_effort only, one of "
                + ", ".join(plan.reasoning_choices or ("none",)),
                "select-registered-strategy": "strategy only, one listed alternative",
            },
            "alternatives": [
                {
                    "strategy": strategy_label(ref),
                    "model": self._strategy(draft.scope, ref).identity.model.identity,
                }
                for ref in draft.alternatives
            ],
            "incumbent": {
                "label": incumbent.label,
                "system_prompt": incumbent.provider.system_prompt,
                "max_output_tokens": incumbent.provider.max_output_tokens,
                "reasoning_effort": incumbent.provider.reasoning_effort or "unchanged",
            },
            "development_evidence": evidence,
            "iteration": iteration,
            "remaining_candidates": draft.limits.max_candidates - produced,
        }
        return self._bounded(document)

    @staticmethod
    def _bounded(document: dict[str, Any]) -> str:
        """Drop the oldest candidate evidence until the input fits."""
        while True:
            text = json.dumps(document, sort_keys=True, ensure_ascii=False)
            if (
                len(text) <= _GENERATOR_INPUT_LIMIT
                or len(document["development_evidence"]) <= 1
            ):
                return text
            document["development_evidence"].pop(1)

    def _generate(
        self,
        plan: ProviderOptimizationPlan,
        approval: ProviderOptimizationApproval,
        cases: tuple[DevelopmentCase, ...],
        records: dict[str, dict[str, Any]],
        iteration: int,
        index: int,
        cancelled: Callable[[], bool],
    ) -> None:
        draft = plan.draft
        namespace = self.namespace(draft.scope, draft.optimization_id)
        key = f"generation-{iteration}-{index}"
        if key in records:
            generation = GenerationRecord.model_validate(records[key])
        else:
            self._require(
                plan,
                approval,
                requests=1 + len(cases),
                cost=_money_sum(
                    [
                        plan.generation_reservation_usd,
                        *(plan.candidate_case_ceiling_usd for _ in cases),
                    ]
                ),
            )
            text = self._generator_input(plan, cases, records, iteration)
            request = RuntimeRequest(
                scope=draft.generation_scope,
                request_id=f"{namespace}g{iteration}-{index}",
                input={"text": text},
                deadline=draft.deadline,
            )
            constrained = (
                self._constrained_generator(draft, plan.proposal_schema)
                if plan.proposal_schema is not None
                else None
            )
            try:
                intent = self._gateway.study_intent(
                    request,
                    constrained.ref if constrained else draft.generator,
                    max_cost=approval.max_cost_usd,
                    candidate=constrained,
                )
            except (ProviderError, RuntimeGatewayError):
                raise _Stop("dispatch-refused") from None
            observation, response = self._dispatch(
                plan, approval, request, intent, cancelled, constrained
            )
            proposal = (
                response.output
                if response is not None
                and observation.valid_output
                and isinstance(response.output, dict)
                else None
            )
            generation = GenerationRecord(
                iteration=iteration,
                index=index,
                request_id=request.request_id,
                generator=draft.generator,
                generator_model=plan.generator_provider,
                protocol=plan.protocol,
                input_sha256=input_digest(request.input),
                observation=observation,
                proposal=proposal,
            )
            self._store(plan, records, key, generation)
        observed = generation.observation
        if observed.status != "failed":
            self._halt(observed)
        candidate = self._validate(plan, cases, records, generation)
        self._store(plan, records, f"candidate-{iteration}-{index}", candidate)

    def _validate(
        self,
        plan: ProviderOptimizationPlan,
        cases: tuple[DevelopmentCase, ...],
        records: dict[str, dict[str, Any]],
        generation: GenerationRecord,
    ) -> CandidateRecord:
        draft = plan.draft
        proposal = generation.proposal
        common: dict[str, Any] = {
            "iteration": generation.iteration,
            "index": generation.index,
            "generation_request_id": generation.request_id,
        }

        def reject(
            reason: ValidationReason,
            offending: tuple[ProposalField, ...] = (),
            **fields: Any,
        ) -> CandidateRecord:
            identity = input_digest(["rejected", generation.request_id, proposal or {}])
            return CandidateRecord(
                candidate_id=f"cand-{generation.iteration}-{generation.index}-"
                + identity[:12],
                candidate_sha256=identity,
                accepted=False,
                validation_reasons=(reason,),
                offending_fields=offending,
                **common,
                **fields,
            )

        if proposal is None or (
            generation.dispatch_kind != "sample"
            and generation.observation.status != "executed"
        ):
            return reject("generator-output-invalid")
        if not PROPOSAL_SCHEMA.accepts(proposal):
            return reject("proposal-schema-invalid")
        operation = proposal["operation"]
        prompt = proposal["system_prompt"]
        tokens = proposal["max_output_tokens"]
        effort = proposal["reasoning_effort"]
        strategy = proposal["strategy"]
        rationale = proposal["rationale"]
        assert isinstance(operation, str) and isinstance(prompt, str)
        assert isinstance(tokens, int) and isinstance(effort, str)
        assert isinstance(strategy, str) and isinstance(rationale, str)
        fields: dict[str, Any] = {
            "operation": operation,
            "rationale": rationale[:2000],
        }
        if operation not in draft.allowed_operations:
            return reject("operation-not-allowed", ("operation",), **fields)
        if not rationale.strip() or len(rationale) > 2000:
            return reject("rationale-invalid", ("rationale",), **fields)
        if generation.dispatch_kind == "generation":
            incumbent = self._incumbent(plan, records)
        else:
            parent = draft.baseline
            incumbent = _Incumbent(
                "baseline", parent, self._strategy(draft.scope, parent), parent
            )
        current = incumbent.provider
        expected = TARGET_FIELD[operation]
        values: dict[ProposalField, JsonValue] = {
            name: proposal[name] for name in CHANGEABLE
        }
        normalized: list[ProposalField] = []
        if plan.protocol == GENERATION_PROTOCOL_V2:
            # A field the operation does not change may repeat its current value:
            # that changes nothing, so it is recorded and read as unchanged.
            currently: dict[ProposalField, JsonValue] = {
                "system_prompt": current.system_prompt,
                "max_output_tokens": current.max_output_tokens,
                "reasoning_effort": current.reasoning_effort or "unchanged",
                "strategy": strategy_label(incumbent.registered)
                if incumbent.registered is not None
                else "",
            }
            for name, value in values.items():
                if (
                    name != expected
                    and value != UNCHANGED[name]
                    and value == currently[name]
                ):
                    values[name] = UNCHANGED[name]
                    normalized.append(name)
        fields["normalized_fields"] = tuple(normalized)
        offending = tuple(
            name
            for name, value in values.items()
            if (value != UNCHANGED[name]) != (name == expected)
        )
        if offending:
            return reject("unexpected-field-change", offending, **fields)
        seen = {
            input_digest(["registered", strategy_label(draft.baseline)]),
            input_digest(
                [
                    "derived",
                    strategy_label(draft.baseline),
                    _config(self._strategy(draft.scope, draft.baseline)),
                ]
            ),
        }
        for prior in self._candidates(records):
            if prior.accepted:
                seen.add(prior.candidate_sha256)
        if operation == "select-registered-strategy":
            chosen = next(
                (ref for ref in draft.alternatives if strategy_label(ref) == strategy),
                None,
            )
            if chosen is None:
                return reject("strategy-not-allowed", ("strategy",), **fields)
            identity = input_digest(["registered", strategy_label(chosen)])
            if identity in seen:
                return reject("duplicate-candidate", **fields)
            fields["registered"] = chosen
            candidate_id = (
                f"cand-{generation.iteration}-{generation.index}-" + identity[:12]
            )
            try:
                self._gateway.study_intent(
                    self._probe(plan, cases[0], candidate_id),
                    chosen,
                    max_cost=draft.limits.max_cost_usd,
                )
            except (ProviderError, RuntimeGatewayError):
                return reject("unsupported-configuration", **fields)
            return CandidateRecord(
                candidate_id=candidate_id,
                candidate_sha256=identity,
                accepted=True,
                **common,
                **fields,
            )
        if operation in _PROMPT_OPERATIONS:
            if not prompt.strip() or len(prompt) > 8192:
                return reject("prompt-invalid", ("system_prompt",), **fields)
            if prompt == current.system_prompt:
                return reject("prompt-unchanged", ("system_prompt",), **fields)
            if operation == "compress-prompt" and len(prompt) >= len(
                current.system_prompt
            ):
                return reject("prompt-not-shorter", ("system_prompt",), **fields)
            provider = current.model_copy(update={"system_prompt": prompt})
        elif operation == "adjust-output-limit":
            if (
                not 1 <= tokens <= plan.output_limit_ceiling
                or tokens == current.max_output_tokens
            ):
                return reject("output-limit-invalid", ("max_output_tokens",), **fields)
            provider = current.model_copy(update={"max_output_tokens": tokens})
        else:
            if effort not in plan.reasoning_choices or effort == (
                current.reasoning_effort or "unchanged"
            ):
                return reject("reasoning-invalid", ("reasoning_effort",), **fields)
            provider = current.model_copy(update={"reasoning_effort": effort})
        provider = ProviderStrategy.model_validate(provider.model_dump(mode="json"))
        identity = input_digest(
            ["derived", strategy_label(incumbent.parent), _config(provider)]
        )
        if identity in seen:
            return reject("duplicate-candidate", **fields)
        candidate_id = (
            f"cand-{generation.iteration}-{generation.index}-" + identity[:12]
        )
        research = ResearchCandidate(
            parent=incumbent.parent, candidate_id=candidate_id, provider=provider
        )
        try:
            self._gateway.study_intent(
                self._probe(plan, cases[0], candidate_id),
                research.ref,
                max_cost=draft.limits.max_cost_usd,
                candidate=research,
            )
        except (ProviderError, RuntimeGatewayError):
            return reject("unsupported-configuration", **fields)
        return CandidateRecord(
            candidate_id=candidate_id,
            candidate_sha256=identity,
            accepted=True,
            parent=incumbent.parent,
            provider=provider,
            **common,
            **fields,
        )

    def _probe(
        self, plan: ProviderOptimizationPlan, case: DevelopmentCase, candidate_id: str
    ) -> RuntimeRequest:
        namespace = self.namespace(plan.draft.scope, plan.draft.optimization_id)
        return RuntimeRequest(
            scope=plan.draft.scope,
            request_id=namespace + "probe-" + candidate_id,
            input={"text": case.text},
            deadline=plan.draft.deadline,
        )

    def _evaluate(
        self,
        plan: ProviderOptimizationPlan,
        approval: ProviderOptimizationApproval,
        suite: DevelopmentSuite,
        cases: tuple[DevelopmentCase, ...],
        records: dict[str, dict[str, Any]],
        key: str,
        checkpoint: Callable[[], None],
        cancelled: Callable[[], bool],
    ) -> None:
        candidate = CandidateRecord.model_validate(records[key])
        if not candidate.accepted:
            return
        draft = plan.draft
        namespace = self.namespace(draft.scope, draft.optimization_id)
        research = (
            ResearchCandidate(
                parent=candidate.parent,
                candidate_id=candidate.candidate_id,
                provider=candidate.provider,
            )
            if candidate.provider is not None and candidate.parent is not None
            else None
        )
        ref = research.ref if research is not None else candidate.registered
        assert ref is not None
        pending = []
        for case in cases:
            record_key = f"evaluation-{candidate.candidate_id}-{case.case_id}"
            if record_key in records:
                stored = EvaluationRecord.model_validate(records[record_key])
                if stored.observation.status not in {"executed", "failed"}:
                    self._halt(stored.observation)
                continue
            request = RuntimeRequest(
                scope=draft.scope,
                request_id=f"{namespace}c{candidate.iteration}-{candidate.index}-"
                + input_digest(case.case_id)[:16],
                input={"text": case.text},
                deadline=draft.deadline,
            )
            try:
                intent = self._gateway.study_intent(
                    request, ref, max_cost=approval.max_cost_usd, candidate=research
                )
            except (ProviderError, RuntimeGatewayError):
                raise _Stop("dispatch-refused") from None
            pending.append((record_key, case, request, intent))
        if not pending:
            return
        self._require(
            plan,
            approval,
            requests=len(pending),
            cost=_money_sum(item[3].reservation_usd for item in pending),
        )
        for record_key, case, request, intent in pending:
            checkpoint()
            observation, response = self._dispatch(
                plan, approval, request, intent, cancelled, research
            )
            observation = scored(suite, case, observation, response)
            self._store(
                plan,
                records,
                record_key,
                EvaluationRecord(
                    candidate_id=candidate.candidate_id,
                    case_id=case.case_id,
                    observation=observation,
                ),
            )
            if observation.status not in {"executed", "failed"}:
                self._halt(observation)

    # Reporting ----------------------------------------------------------------

    def _arm(
        self,
        plan: ProviderOptimizationPlan,
        records: dict[str, dict[str, Any]],
        label: str,
        cases: Iterable[DevelopmentCase],
        split_tokens: bool = False,
        case_errors: bool = False,
    ) -> ArmSummary:
        planned = list(cases)
        rows = []
        for case in planned:
            key = (
                "baseline-" + case.case_id
                if label == "baseline"
                else f"evaluation-{label}-{case.case_id}"
            )
            if key in records:
                rows.append(EvaluationRecord.model_validate(records[key]))
        complete = len(rows) == len(planned) and all(
            row.observation.status in {"executed", "failed"} for row in rows
        )
        observations = [row.observation for row in rows]
        costs = [row.cost_usd for row in observations if row.cost_usd is not None]
        latencies = [
            row.latency_ms for row in observations if row.latency_ms is not None
        ]
        tokens = [
            row.total_tokens for row in observations if row.total_tokens is not None
        ]
        count = len(planned)
        inputs: list[int] = []
        outputs: list[int] = []
        if split_tokens and complete:
            project_id = plan.draft.scope.project_id
            for row in observations:
                receipt = (
                    self._ledger.get(project_id, row.request_id)
                    if row.receipt_sha256 is not None
                    else None
                )
                if (
                    receipt is None
                    or receipt.observation is None
                    or input_digest(receipt.model_dump(mode="json"))
                    != row.receipt_sha256
                ):
                    continue
                metrics = receipt.observation.metrics
                if metrics.input_tokens is not None:
                    inputs.append(metrics.input_tokens)
                if metrics.output_tokens is not None:
                    outputs.append(metrics.output_tokens)
        return ArmSummary(
            label=label,
            input_tokens=sum(inputs) if len(inputs) == count else None,
            output_tokens=sum(outputs) if len(outputs) == count else None,
            selection_id=self._selection_id(plan, records, label),
            planned=count,
            observed=len(rows),
            quality=sum(row.passed is True for row in observations) / count
            if complete
            else None,
            reliability=sum(row.valid_output for row in observations) / count
            if complete
            else None,
            cost_usd=_money_sum(costs) if complete and len(costs) == count else None,
            latency_ms=sum(latencies) / count
            if complete and len(latencies) == count
            else None,
            total_tokens=sum(tokens) if complete and len(tokens) == count else None,
            case_results=tuple(
                CaseResult(
                    case_id=row.case_id,
                    passed=row.observation.passed,
                    error_code=row.observation.error_code
                    if case_errors and row.observation.status != "executed"
                    else None,
                )
                for row in rows
            ),
            receipts=tuple(
                row.receipt_sha256
                for row in observations
                if row.receipt_sha256 is not None
            ),
        )

    def _selection_id(
        self,
        plan: ProviderOptimizationPlan,
        records: dict[str, dict[str, Any]],
        label: str,
    ) -> str:
        if label == "baseline":
            return input_digest(["registered", strategy_label(plan.draft.baseline)])
        for candidate in self._candidates(records):
            if candidate.candidate_id == label:
                return candidate.candidate_sha256
        raise ProviderError("optimization-record-integrity-failed")

    def _selection(
        self, plan: ProviderOptimizationPlan, records: dict[str, dict[str, Any]]
    ) -> CandidateSelection:
        _, cases = self._cases(plan.draft)
        baseline = _measurement(self._arm(plan, records, "baseline", cases))
        chosen = None
        if plan.draft.gepa is not None:
            record = records.get("gepa-selection")
            chosen = (
                GepaSelection.model_validate(record).candidate_id
                if record
                else "baseline"
            )
        candidates = tuple(
            _measurement(self._arm(plan, records, row.candidate_id, cases))
            for row in self._candidates(records)
            if row.accepted and (chosen is None or row.candidate_id == chosen)
        )
        return select_candidate(baseline, candidates, plan.draft.selection)

    def _search_consumption(
        self,
        plan: ProviderOptimizationPlan,
        approval: ProviderOptimizationApproval,
        format_version: OptimizationReportFormat,
    ) -> SearchConsumption | None:
        if plan.draft.phase_limits is None:
            return None
        scope = plan.draft.scope
        prefix = self.namespace(scope, plan.draft.optimization_id)
        rows = [
            row
            for row in self._ledger.project_attempts(
                scope.project_id, scope.project_version
            )
            if row.intent.request_id.startswith(prefix)
            and not (row.state == "cancelled" and row.dispatch_sha256 is None)
        ]
        actual = []
        retained = []
        inputs = []
        outputs = []
        failed = dispatched = 0
        for row in rows:
            observation = row.observation
            if row.dispatch_sha256 is not None:
                dispatched += 1
            if observation is not None:
                failed += int(observation.status != "success")
                if observation.metrics.input_tokens is not None:
                    inputs.append(observation.metrics.input_tokens)
                if observation.metrics.output_tokens is not None:
                    outputs.append(observation.metrics.output_tokens)
            if (
                row.state == "settled"
                and observation is not None
                and observation.status != "timeout"
                and observation.metrics.cost_usd is not None
            ):
                actual.append(observation.metrics.cost_usd)
            else:
                retained.append(row.intent.reservation_usd)
        markers = [row.intent.request_id.removeprefix(prefix)[0] for row in rows]
        return SearchConsumption(
            generation_calls=markers.count("g"),
            reflection_calls=markers.count("r"),
            evaluation_calls=markers.count("b") + markers.count("c"),
            dispatched_requests=dispatched,
            failed_requests=failed,
            input_tokens=sum(inputs) if len(inputs) == len(rows) else None,
            output_tokens=sum(outputs) if len(outputs) == len(rows) else None,
            settled_cost_usd=_money_sum(actual) if actual or not rows else None,
            reserved_usd=_money_sum(row.intent.reservation_usd for row in rows),
            retained_reservation_usd=_money_sum(retained),
            unsettled_cost_requests=len(retained) if format_version >= 4 else None,
            approved_requests=approval.max_requests,
            approved_model_calls=approval.max_model_calls,
            approved_cost_usd=approval.max_cost_usd,
        )

    def _report(
        self,
        plan: ProviderOptimizationPlan,
        approval: ProviderOptimizationApproval,
        records: dict[str, dict[str, Any]],
        format_version: OptimizationReportFormat,
    ) -> ProviderOptimizationReport:
        split = format_version >= 2
        errors = format_version >= 3
        _, cases = self._cases(plan.draft)
        stop = StopRecord.model_validate(records["stop"])
        selection = self._selection(plan, records)
        rejected = {row.candidate_id: row.reasons for row in selection.rejected}
        summaries = []
        for candidate in self._candidates(records):
            generation = GenerationRecord.model_validate(
                records[f"generation-{candidate.iteration}-{candidate.index}"]
            )
            arm = (
                self._arm(plan, records, candidate.candidate_id, cases, split, errors)
                if candidate.accepted
                else None
            )
            summaries.append(
                CandidateSummary(
                    candidate=candidate,
                    generation=generation,
                    evaluation=arm,
                    eligibility_reasons=tuple(
                        rejected.get(candidate.candidate_sha256, ())
                    )
                    if candidate.accepted
                    else tuple(candidate.validation_reasons),
                )
            )
        recommended = None
        if selection.action == "recommend":
            recommended = next(
                row.candidate_id
                for row in self._candidates(records)
                if row.candidate_sha256 == selection.candidate_id
            )
        return ProviderOptimizationReport(
            format_version=format_version,
            plan_sha256=plan.digest,
            evidence=plan.evidence,
            baseline=self._arm(plan, records, "baseline", cases, split, errors),
            candidates=tuple(summaries),
            iterations_completed=stop.iterations_completed,
            stopping_reason=stop.reason,
            usage=self._remaining(self._usage(plan), approval),
            search_consumption=self._search_consumption(plan, approval, format_version),
            gepa_selection=GepaSelection.model_validate(records["gepa-selection"])
            if "gepa-selection" in records
            else None,
            selection=selection,
            recommendation=selection.action,
            recommended_candidate_id=recommended,
        )

    def _publish(
        self,
        plan: ProviderOptimizationPlan,
        approval: ProviderOptimizationApproval,
        records: dict[str, dict[str, Any]],
    ) -> ProviderOptimizationReport:
        draft = plan.draft
        with self._providers.transaction(write=True) as db:
            row = self._row(db, draft.scope.project_id, draft.optimization_id)
            if row["report"] is not None:
                return self._read_report(row)
            # Only phase-accounted runs expose the format 4 measurements.
            format_version = REPORT_FORMAT if draft.phase_limits is not None else 3
            report = self._report(plan, approval, records, format_version)
            db.execute(
                """UPDATE provider_optimizations SET report_sha256 = ?, report = ?
                WHERE project_id = ? AND optimization_id = ?""",
                (
                    report.digest,
                    report.model_dump_json(),
                    draft.scope.project_id,
                    draft.optimization_id,
                ),
            )
        return report

    @staticmethod
    def _read_report(row: sqlite3.Row) -> ProviderOptimizationReport:
        if row["report"] is None:
            raise ProviderError("optimization-report-unavailable")
        report = ProviderOptimizationReport.model_validate_json(row["report"])
        if (
            report.digest != row["report_sha256"]
            or report.plan_sha256 != row["plan_sha256"]
        ):
            raise ProviderError("optimization-report-integrity-failed")
        return report

    def report(
        self, project_id: str, optimization_id: str
    ) -> ProviderOptimizationReport:
        with self._providers.transaction() as db:
            return self._read_report(self._row(db, project_id, optimization_id))

    def recover(
        self, project_id: str, optimization_id: str
    ) -> ProviderOptimizationReport:
        """Re-derive the published report from immutable records and verify it."""
        job = self._jobs.get(project_id, optimization_id)
        if job is None or job.status in {"queued", "running"}:
            raise ProviderError("optimization-recovery-not-ready")
        with self._providers.transaction() as db:
            row = self._row(db, project_id, optimization_id)
            plan = self._plan(row)
            approval = self._approval(row)
        records = self._records(plan)
        if "stop" not in records:
            raise ProviderError("optimization-recovery-not-ready")
        recorded = self._publish(plan, approval, records)
        rebuilt = self._report(plan, approval, records, recorded.format_version)
        if rebuilt.model_dump(
            exclude={"usage", "search_consumption"}
        ) != recorded.model_dump(exclude={"usage", "search_consumption"}):
            raise ProviderError("optimization-report-integrity-failed")
        return recorded

    def progress(
        self, project_id: str, optimization_id: str
    ) -> ProviderOptimizationProgress:
        with self._providers.transaction() as db:
            row = self._row(db, project_id, optimization_id)
            plan = self._plan(row)
            approval = self._approval(row) if row["approval"] is not None else None
            available = row["report"] is not None
        records = self._records(plan)
        candidates = self._candidates(records)
        stop = (
            StopRecord.model_validate(records["stop"]).reason
            if "stop" in records
            else None
        )
        return ProviderOptimizationProgress(
            plan_sha256=plan.digest,
            approved=approval is not None,
            started="start" in records,
            iterations_completed=self._iterations(records),
            generations=sum(1 for key in records if key.startswith("generation-")),
            candidates_accepted=sum(row.accepted for row in candidates),
            candidates_rejected=sum(not row.accepted for row in candidates),
            evaluations=sum(1 for key in records if key.startswith("evaluation-")),
            usage=self._remaining(self._usage(plan), approval) if approval else None,
            stopping_reason=stop,
            report_available=available,
            job_status=job.status
            if (job := self._jobs.get(project_id, optimization_id)) is not None
            else None,
        )

    def candidate(
        self, project_id: str, optimization_id: str, candidate_id: str
    ) -> tuple[ProviderOptimizationPlan, CandidateRecord, ArmSummary]:
        """Return one accepted, evaluated candidate of a completed optimization."""
        report = self.report(project_id, optimization_id)
        plan = self.plan(project_id, optimization_id)
        for row in report.candidates:
            if (
                row.candidate.candidate_id == candidate_id
                and row.candidate.accepted
                and row.evaluation is not None
            ):
                return plan, row.candidate, row.evaluation
        raise ProviderError("optimization-candidate-unavailable")


def namespace_guard(
    ledger: SQLiteExecutionLedger,
    project_id: str,
    prefix: str,
    *,
    max_requests: int,
    max_model_calls: int,
    max_cost_usd: Decimal,
    code: str,
) -> Callable[[sqlite3.Connection, RuntimeIntent], None]:
    """Reserve one research run's shared budget inside the ledger transaction."""

    def check(connection: sqlite3.Connection, intent: RuntimeIntent) -> None:
        if not intent.request_id.startswith(prefix):
            raise RuntimeGatewayError(code + "-request-out-of-scope")
        used = ledger.prefix_usage(
            connection, project_id, prefix, exclude_request_id=intent.request_id
        )
        if (
            used.requests_used + 1 > max_requests
            or used.model_calls + intent.model_calls > max_model_calls
            or used.cost_usd + intent.reservation_usd > max_cost_usd
        ):
            raise RuntimeGatewayError(code + "-budget-exhausted")

    return check


def dispatch_research(
    gateway: RuntimeGateway,
    request: RuntimeRequest,
    intent: RuntimeIntent,
    *,
    authority_id: str,
    expires_at: datetime,
    cancelled: Callable[[], bool],
    candidate: ResearchCandidate | None,
    budget: Callable[[sqlite3.Connection, RuntimeIntent], None],
) -> tuple[RecordedStudyObservation, RuntimeResult | None]:
    """Dispatch one exact research attempt and record only trusted metadata."""
    try:
        response = gateway.execute_study_attempt(
            request,
            intent,
            expires_at=expires_at,
            cancelled=cancelled,
            authority_id=authority_id,
            candidate=candidate,
            budget=budget,
        )
    except (ProviderError, RuntimeGatewayError, RuntimeLedgerError) as exc:
        return (
            RecordedStudyObservation(
                request_id=request.request_id, status="refused", error_code=exc.code
            ),
            None,
        )
    observed = response.attempt.observation if response.attempt is not None else None
    valid = (
        response.status == "executed"
        and observed is not None
        and observed.output_valid is True
    )
    return (
        RecordedStudyObservation(
            request_id=request.request_id,
            receipt_sha256=input_digest(response.attempt.model_dump(mode="json"))
            if response.attempt is not None
            else None,
            status=response.status,
            error_code=response.error_code,
            valid_output=valid,
            latency_ms=observed.metrics.latency_ms if observed else None,
            cost_usd=observed.metrics.cost_usd if observed else None,
            total_tokens=observed.provider.total_tokens
            if observed and observed.provider
            else None,
        ),
        response,
    )


def research_target(
    candidate: CandidateRecord,
) -> tuple[StrategyRef, ResearchCandidate | None]:
    """Return the dispatch reference of an accepted candidate."""
    if candidate.provider is not None and candidate.parent is not None:
        research = ResearchCandidate(
            parent=candidate.parent,
            candidate_id=candidate.candidate_id,
            provider=candidate.provider,
        )
        return research.ref, research
    if candidate.registered is None:
        raise ProviderError("optimization-candidate-unavailable")
    return candidate.registered, None


def _config(provider: ProviderStrategy) -> dict[str, Any]:
    return provider.model_dump(
        mode="json", include={"system_prompt", "max_output_tokens", "reasoning_effort"}
    )


def _instructions_v2(
    plan: ProviderOptimizationPlan,
    incumbent: _Incumbent,
    alternatives: list[dict[str, str]],
    evidence: list[dict[str, Any]],
    iteration: int,
    remaining: int,
) -> dict[str, Any]:
    """The v2 generator input: approved operations only, with exact examples."""
    draft = plan.draft
    allowed = [item for item in OPERATIONS if item in draft.allowed_operations]
    current = incumbent.provider
    ceiling = plan.output_limit_ceiling
    rules = {
        "revise-instructions": "Change system_prompt only: write the complete "
        "revised instructions.",
        "restructure-prompt": "Change system_prompt only: reorganize the "
        "complete instructions.",
        "compress-prompt": "Change system_prompt only: complete instructions "
        f"shorter than the current {len(current.system_prompt)} characters.",
        "adjust-output-limit": "Change max_output_tokens only: an integer from 1 "
        f"to {ceiling}, other than the current {current.max_output_tokens}.",
        "adjust-reasoning": "Change reasoning_effort only: one of "
        + ", ".join(plan.reasoning_choices or ("none",))
        + ", other than the current one.",
        "select-registered-strategy": "Change strategy only: one listed alternative.",
    }
    targets: dict[str, JsonValue] = {
        "system_prompt": "<complete new instructions>",
        "max_output_tokens": f"<integer from 1 to {ceiling}>",
        "reasoning_effort": "<one allowed reasoning setting>",
        "strategy": "<one listed alternative>",
    }
    examples = []
    for operation in allowed:
        target = TARGET_FIELD[operation]
        example: dict[str, JsonValue] = {"operation": operation}
        for name in CHANGEABLE:
            example[name] = targets[name] if name == target else UNCHANGED[name]
        example["rationale"] = "<why this change should help the objective>"
        examples.append(example)
    return {
        "protocol": GENERATION_PROTOCOL_V2,
        "instruction": (
            "Return exactly one JSON object that matches the required schema. "
            "Choose operation from allowed_operations only; no other operation "
            "is permitted in this run. Change only the field that field_rules "
            "names for that operation, and set every other field to its value "
            "in unchanged_values. Follow the example for the chosen operation "
            "and replace each <placeholder> with a value of the right type. "
            "Explain the change in rationale. Never include executable code."
        ),
        "objective": draft.objective,
        "selection": draft.selection.model_dump(mode="json"),
        "allowed_operations": allowed,
        "field_rules": {item: rules[item] for item in allowed},
        "unchanged_values": dict(UNCHANGED),
        "examples": examples,
        "alternatives": alternatives if "select-registered-strategy" in allowed else [],
        "incumbent": {
            "label": incumbent.label,
            "system_prompt": current.system_prompt,
            "max_output_tokens": current.max_output_tokens,
            "reasoning_effort": current.reasoning_effort or "unchanged",
        },
        "development_evidence": evidence,
        "iteration": iteration,
        "remaining_candidates": remaining,
    }


def _evidence(
    label: str,
    candidate: CandidateRecord | None,
    prompt: str | None,
    arm: ArmSummary | None,
) -> dict[str, Any]:
    """Development-only evidence. Expected answers and outputs never appear."""
    entry: dict[str, Any] = {"label": label}
    if candidate is not None:
        entry["operation"] = candidate.operation
        entry["accepted"] = candidate.accepted
        entry["validation_reasons"] = list(candidate.validation_reasons)
        if candidate.offending_fields:
            entry["offending_fields"] = list(candidate.offending_fields)
        if candidate.registered is not None:
            entry["strategy"] = strategy_label(candidate.registered)
        if candidate.provider is not None:
            entry["max_output_tokens"] = candidate.provider.max_output_tokens
            entry["reasoning_effort"] = candidate.provider.reasoning_effort
    if prompt is not None:
        entry["system_prompt"] = prompt[:2000]
    if arm is not None:
        entry["development_results"] = {
            "quality": arm.quality,
            "reliability": arm.reliability,
            "total_tokens": arm.total_tokens,
            "cost_usd": str(arm.cost_usd) if arm.cost_usd is not None else None,
            "latency_ms": arm.latency_ms,
            "passed_case_ids": [
                row.case_id for row in arm.case_results if row.passed is True
            ],
            "failed_case_ids": [
                row.case_id for row in arm.case_results if row.passed is not True
            ],
        }
    return entry


def scored(
    suite: DevelopmentSuite,
    case: DevelopmentCase,
    observation: RecordedStudyObservation,
    response: RuntimeResult | None,
) -> RecordedStudyObservation:
    if not observation.valid_output or response is None:
        return observation
    return observation.model_copy(update={"passed": suite.score(response.output, case)})


def measurable(arm: ArmSummary) -> bool:
    """Whether selection can use this arm as comparison evidence."""
    return bool(arm.receipts) and None not in (
        arm.quality,
        arm.reliability,
        arm.cost_usd,
        arm.latency_ms,
        arm.total_tokens,
    )


def _measurement(arm: ArmSummary) -> CandidateMeasurement:
    return CandidateMeasurement(
        candidate_id=arm.selection_id,
        evidence_refs=arm.receipts,
        quality=arm.quality,
        cost_usd=arm.cost_usd,
        latency_ms=arm.latency_ms,
        total_tokens=arm.total_tokens,
        reliability=arm.reliability,
        safety_passed=True if arm.reliability is not None else None,
    )
