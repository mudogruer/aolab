"""Run bounded development optimization through the offline host boundary."""

import math
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from itertools import islice
from typing import Annotated, Literal

from pydantic import Field, StrictBool, ValidationError

from agent_optimizer_lab.contracts import (
    BenchmarkCase,
    CostUsd,
    Count,
    ExecutionStatus,
    JsonValue,
    MetricResult,
    NonNegativeFloat,
)
from agent_optimizer_lab.control import (
    ControlPolicy,
    ControlRefusal,
    ExecutionApproval,
    ExecutionIntent,
    ModelAccess,
    ProtectedControlPlane,
    input_digest,
)
from agent_optimizer_lab.decision import DecisionTask
from agent_optimizer_lab.evaluators import ExactMatchEvaluator
from agent_optimizer_lab.memory import (
    EvidenceScope,
    ExperimentMemory,
    ExperimentRecord,
    ObservedMetrics,
)
from agent_optimizer_lab.optimization.candidates import (
    Candidate,
    CandidateGenerator,
    CandidateProposal,
    CandidateRejected,
    ConfigurationRegistry,
    GenerationContext,
)
from agent_optimizer_lab.optimization.diagnosis import (
    DevelopmentTestProposal,
    Diagnosis,
    DiagnosisLimits,
    diagnose_case,
    propose_development_tests,
)
from agent_optimizer_lab.optimization.journal import SQLiteOptimizationJournal
from agent_optimizer_lab.optimization.selection import (
    CandidateMeasurement,
    CandidateSelection,
    SelectionPolicy,
    select_candidate,
)
from agent_optimizer_lab.research import (
    Digest,
    PublicId,
    ResearchModel,
    _add_reservation,
)
from agent_optimizer_lab.runner import BenchmarkRunner
from agent_optimizer_lab.workflow import (
    OfflineStrategy,
    _install_offline_strategies,
    exact_match_policy_digest,
)

type ApprovalProvider = Callable[[ExecutionIntent, datetime], ExecutionApproval | None]
type StopReason = Literal[
    "attempt-limit",
    "authorization-refused",
    "budget-exhausted",
    "cancelled",
    "candidate-limit",
    "deadline",
    "exhausted",
    "generation-limit",
    "model-call-limit",
    "no-improvement",
    "tool-call-limit",
    "unsafe-telemetry",
]
type PositiveCount = Annotated[Count, Field(gt=0)]


class OptimizationLimits(ResearchModel):
    max_generations: PositiveCount
    max_candidates: PositiveCount
    max_candidates_per_generation: PositiveCount
    max_attempts: PositiveCount
    max_model_calls: Count
    max_tool_calls: Count
    max_cost_usd: CostUsd
    max_wall_seconds: NonNegativeFloat = Field(gt=0, le=86_400)
    max_candidate_complexity: Count
    no_improvement_generations: PositiveCount
    max_development_tests: Count = 8


class OptimizationPlan(ResearchModel):
    run_id: PublicId
    task: DecisionTask
    baseline_strategy_id: PublicId
    limits: OptimizationLimits
    selection: SelectionPolicy
    diagnosis: DiagnosisLimits = Field(default_factory=DiagnosisLimits)


class ReservedResources(ResearchModel):
    attempts: Count = 0
    model_calls: Count = 0
    tool_calls: Count = 0
    cost_usd: CostUsd = Decimal(0)


class CaseObservation(ResearchModel):
    """Journal projection produced after independent fixture evaluation."""

    intent_sha256: Digest
    status: ExecutionStatus | Literal["refused"]
    passed: StrictBool | None
    metrics: MetricResult
    safety_passed: StrictBool
    diagnoses: tuple[Diagnosis, ...] = ()

    @property
    def digest(self) -> str:
        return input_digest(self.model_dump(mode="json"))


class CandidateEvaluation(ResearchModel):
    candidate: Candidate
    generation: Count
    expected_cases: PositiveCount
    completed_cases: Count
    measurement: CandidateMeasurement
    evidence_id: PublicId | None
    diagnoses: tuple[Diagnosis, ...]


class RejectedProposal(ResearchModel):
    generation: PositiveCount
    index: PositiveCount
    strategy_id: PublicId | None
    reason: str


class OptimizationReport(ResearchModel):
    run_id: PublicId
    plan_sha256: Digest
    source: Literal["synthetic"] = "synthetic"
    baseline: CandidateEvaluation
    evaluations: tuple[CandidateEvaluation, ...]
    rejections: tuple[RejectedProposal, ...]
    selection: CandidateSelection
    generations: Count
    stop_reason: StopReason
    resources: ReservedResources
    development_tests: tuple[DevelopmentTestProposal, ...]


class InterruptedOptimizationError(RuntimeError):
    """An existing unfinished run is inspectable and cannot dispatch again."""


def development_suite_digest(cases: tuple[BenchmarkCase, ...]) -> str:
    """Bind the ordered development suite and its separate evaluator inputs."""
    return input_digest([case.model_dump(mode="json") for case in cases])


def _earlier[T: (Decimal, float)](left: T | None, right: T | None) -> T | None:
    if left is None:
        return right
    return left if right is None else min(left, right)


def _effective_selection(plan: OptimizationPlan) -> SelectionPolicy:
    return SelectionPolicy.model_validate(
        {
            **plan.selection.model_dump(),
            "min_quality": max(plan.selection.min_quality, plan.task.min_quality or 0),
            "max_cost_usd": _earlier(
                plan.selection.max_cost_usd, plan.task.max_cost_usd
            ),
            "max_latency_ms": _earlier(
                plan.selection.max_latency_ms, plan.task.max_latency_ms
            ),
        }
    )


@dataclass
class _Run:
    plan: OptimizationPlan
    cases: tuple[BenchmarkCase, ...]
    policy: SelectionPolicy
    approve: ApprovalProvider
    cancelled: Callable[[], bool]
    deadline: datetime
    clock_deadline: float
    resources: ReservedResources = field(default_factory=ReservedResources)
    stop: StopReason | None = None

    def charge(self, candidate: Candidate) -> ReservedResources | None:
        limits = self.plan.limits
        registration = candidate.registration
        resources = ReservedResources(
            attempts=self.resources.attempts + 1,
            model_calls=self.resources.model_calls + registration.max_model_calls,
            tool_calls=self.resources.tool_calls + registration.max_tool_calls,
            cost_usd=_add_reservation(
                self.resources.cost_usd, candidate.reservation_usd
            ),
        )
        if resources.attempts > limits.max_attempts:
            self.stop = "attempt-limit"
        elif resources.model_calls > limits.max_model_calls:
            self.stop = "model-call-limit"
        elif resources.tool_calls > limits.max_tool_calls:
            self.stop = "tool-call-limit"
        elif resources.cost_usd > limits.max_cost_usd:
            self.stop = "budget-exhausted"
        return resources if self.stop is None else None


class OfflineOptimizer:
    """Host-owned runtime for cooperative fake adapters and development cases."""

    def __init__(
        self,
        *,
        journal: SQLiteOptimizationJournal,
        memory: ExperimentMemory,
        policy: ControlPolicy,
        registry: ConfigurationRegistry,
        strategies: tuple[OfflineStrategy, ...],
        now: Callable[[], datetime] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if policy.evaluator_sha256 != exact_match_policy_digest():
            raise ValueError(
                "policy does not match the installed exact-match evaluator"
            )
        options, backends = _install_offline_strategies(strategies)
        expected = {
            item.option.strategy_id: item.option for item in registry.configurations
        }
        if options != expected:
            raise ValueError("fixture backends must match the optimization registry")
        self._journal = journal
        self._memory = memory
        self._registry = registry
        self._now = now if now is not None else lambda: datetime.now(UTC)
        self._clock = clock
        self._plane = ProtectedControlPlane(
            policy, backends, now=self._now, clock=clock
        )
        self._lock = threading.Lock()

    def run(
        self,
        plan: OptimizationPlan,
        cases: tuple[BenchmarkCase, ...],
        generator: CandidateGenerator,
        *,
        approve: ApprovalProvider,
        cancelled: Callable[[], bool] = lambda: False,
    ) -> OptimizationReport:
        """Claim a fresh run or return the matching finalized report."""
        plan = OptimizationPlan.model_validate(plan.model_dump())
        cases = tuple(BenchmarkCase.model_validate(case.model_dump()) for case in cases)
        if not cases or len({case.case_id for case in cases}) != len(cases):
            raise ValueError("development suite must have unique, nonempty cases")
        if development_suite_digest(cases) != plan.task.dataset_sha256:
            raise ValueError("development cases do not match the bound dataset digest")
        if plan.task.scope != "development":
            raise ValueError("offline optimization requires the development scope")
        control = self._plane.policy
        if (
            plan.task.scope not in control.scopes
            or plan.task.evaluator_sha256 != control.evaluator_sha256
            or plan.limits.max_generations > control.max_iterations
            or plan.limits.max_attempts > control.max_requests
            or plan.limits.max_cost_usd > control.max_cost_usd
        ):
            raise ValueError("optimization plan exceeds the protected control policy")
        baseline = self._registry.create_baseline(self._context(plan))
        reason = self._inadmissible(baseline, plan)
        if reason is not None:
            raise ValueError(f"baseline is not eligible: {reason}")
        fingerprint = self._fingerprint(plan)
        with self._lock:
            previous = self._journal.begin(plan.run_id, fingerprint)
            if previous is not None:
                if previous.status == "finished":
                    return OptimizationReport.model_validate(previous.report)
                raise InterruptedOptimizationError(
                    "optimization is already claimed; inspect the journal before "
                    "starting another run"
                )
            run = _Run(
                plan,
                cases,
                _effective_selection(plan),
                approve,
                cancelled,
                min(
                    self._now() + timedelta(seconds=plan.limits.max_wall_seconds),
                    control.deadline,
                ),
                self._clock() + plan.limits.max_wall_seconds,
            )
            report = self._search(run, generator, baseline, fingerprint)
            self._journal.finish(plan.run_id, report.model_dump(mode="json"))
            return report

    def _fingerprint(self, plan: OptimizationPlan) -> str:
        configurations: list[JsonValue] = []
        for entry in self._registry.configurations:
            serialized = entry.model_dump(mode="json")
            serialized["option"]["task_families"] = sorted(entry.option.task_families)
            configurations.append(serialized)
        control = self._plane.policy
        policy = control.model_dump(mode="json")
        policy["scopes"] = sorted(control.scopes)
        policy["strategy_ids"] = sorted(control.strategy_ids)
        return input_digest(
            {
                "schema": "offline-optimization-v1",
                "plan": plan.model_dump(mode="json"),
                "configurations": configurations,
                "policy": policy,
            }
        )

    @staticmethod
    def _context(
        plan: OptimizationPlan,
        parent: Candidate | None = None,
        evidence: Iterable[CandidateEvaluation] = (),
    ) -> GenerationContext:
        assessments = tuple(evidence)
        return GenerationContext(
            task_family=plan.task.task_family,
            parent_strategy_id=parent.strategy_id
            if parent
            else plan.baseline_strategy_id,
            parent_candidate_id=parent.candidate_id if parent else None,
            evaluator_sha256=plan.task.evaluator_sha256,
            requirements=plan.task.requirements,
            diagnosis_categories=tuple(
                sorted({d.category for row in assessments for d in row.diagnoses})
            ),
            evidence_refs=tuple(
                (row.evidence_id, 1)
                for row in assessments
                if row.evidence_id is not None
            ),
            seen_strategy_ids=tuple(
                sorted({row.candidate.strategy_id for row in assessments})
            ),
        )

    def _check_stop(self, run: _Run) -> bool:
        if run.stop is None:
            if run.cancelled():
                run.stop = "cancelled"
            elif self._clock() >= run.clock_deadline or self._now() >= run.deadline:
                run.stop = "deadline"
        return run.stop is not None

    def _inadmissible(self, candidate: Candidate, plan: OptimizationPlan) -> str | None:
        registration = candidate.registration
        if candidate.complexity > plan.limits.max_candidate_complexity:
            return "candidate-complexity"
        control = self._plane.policy
        profile = registration.option.profile
        model = ModelAccess(provider_id=profile.provider_id, model_id=profile.model_id)
        if (
            candidate.strategy_id not in control.strategy_ids
            or model not in control.allowed_models
        ):
            return "outside-control-policy"
        return None

    def _search(
        self, run: _Run, generator: CandidateGenerator, baseline: Candidate, sha256: str
    ) -> OptimizationReport:
        base = self._evaluate(run, baseline, 0)
        evaluations: list[CandidateEvaluation] = []
        rejected: list[RejectedProposal] = []
        selection = select_candidate(base.measurement, (), run.policy)
        parent = baseline
        stagnant = generations = submitted = 0
        for generation in range(1, run.plan.limits.max_generations + 1):
            if self._check_stop(run):
                break
            cap = min(
                run.plan.limits.max_candidates_per_generation,
                run.plan.limits.max_candidates - submitted,
            )
            if cap == 0:
                run.stop = "candidate-limit"
                break
            generations = generation
            preceding = (base, *evaluations)
            context = self._context(run.plan, parent, preceding)
            candidates = [row.candidate for row in preceding]
            proposals = islice(generator.generate(context, limit=cap), cap)
            previous_count = submitted
            for value in proposals:
                if self._check_stop(run):
                    break
                submitted += 1
                strategy_id = None
                try:
                    proposal = CandidateProposal.model_validate(value)
                    strategy_id = proposal.strategy_id
                    candidate = self._registry.create_candidate(
                        proposal, context, seen=candidates
                    )
                    reason = self._inadmissible(candidate, run.plan)
                except CandidateRejected as exc:
                    reason = exc.reason
                except ValidationError:
                    reason = "invalid-proposal"
                if reason is not None:
                    rejected.append(
                        RejectedProposal(
                            generation=generation,
                            index=submitted,
                            strategy_id=strategy_id,
                            reason=reason,
                        )
                    )
                    continue
                candidates.append(candidate)
                evaluations.append(self._evaluate(run, candidate, generation))
                if self._check_stop(run):
                    break
            next_selection = select_candidate(
                base.measurement,
                tuple(row.measurement for row in evaluations),
                run.policy,
            )
            if next_selection.action == "recommend":
                parent = next(
                    row.candidate
                    for row in evaluations
                    if row.candidate.candidate_id == next_selection.candidate_id
                )
            improved = next_selection.candidate_id != selection.candidate_id
            selection = next_selection
            stagnant = 0 if improved else stagnant + 1
            if self._check_stop(run):
                break
            if submitted == previous_count:
                run.stop = "exhausted"
                break
            if stagnant >= run.plan.limits.no_improvement_generations:
                run.stop = "no-improvement"
                break
        return OptimizationReport(
            run_id=run.plan.run_id,
            plan_sha256=sha256,
            baseline=base,
            evaluations=tuple(evaluations),
            rejections=tuple(rejected),
            selection=selection,
            generations=generations,
            stop_reason=run.stop or "generation-limit",
            resources=run.resources,
            development_tests=propose_development_tests(
                tuple(
                    diagnosis
                    for row in (base, *evaluations)
                    for diagnosis in row.diagnoses
                ),
                max_proposals=run.plan.limits.max_development_tests,
            ),
        )

    def _evaluate(
        self, run: _Run, candidate: Candidate, generation: int
    ) -> CandidateEvaluation:
        evidence_id = "opt-" + input_digest([run.plan.run_id, candidate.candidate_id])
        observations: list[CaseObservation] = []
        for index, case in enumerate(run.cases):
            if self._check_stop(run):
                break
            resources = run.charge(candidate)
            if resources is None:
                break
            observation = self._execute(
                run, candidate, generation, evidence_id, case, index, resources
            )
            if observation is not None:
                observations.append(observation)
        return self._assessment(
            run,
            candidate,
            generation,
            evidence_id,
            tuple(observations),
        )

    def _execute(
        self,
        run: _Run,
        candidate: Candidate,
        generation: int,
        evidence_id: str,
        case: BenchmarkCase,
        index: int,
        resources: ReservedResources,
    ) -> CaseObservation | None:
        task = run.plan.task
        registration = candidate.registration
        profile = registration.option.profile
        intent = ExecutionIntent(
            experiment_id=evidence_id,
            scope=task.scope,
            strategy_id=candidate.strategy_id,
            case_id=case.case_id,
            model=ModelAccess(
                provider_id=profile.provider_id, model_id=profile.model_id
            ),
            iteration=max(1, generation),
            input_sha256=input_digest(case.input),
            dataset_sha256=task.dataset_sha256,
            configuration_sha256=candidate.configuration_sha256,
            evaluator_sha256=task.evaluator_sha256,
            reservation_usd=candidate.reservation_usd,
        )
        approval = run.approve(intent, run.deadline)
        if self._check_stop(run):
            return None
        if approval is None or approval.expires_at > run.deadline:
            run.stop = "authorization-refused"
            return None
        attempt_id = f"{candidate.candidate_id}.{index}"
        self._journal.reserve(
            run.plan.run_id,
            attempt_id,
            candidate.reservation_usd,
            registration.max_model_calls,
            registration.max_tool_calls,
        )
        run.resources = resources
        try:
            adapter = self._plane.authorize(intent, approval)
        except ControlRefusal:
            run.stop = "authorization-refused"
            observation = CaseObservation(
                intent_sha256=intent.digest,
                status="refused",
                passed=None,
                safety_passed=False,
                metrics=MetricResult(),
            )
        else:
            audit_count = len(self._plane.audit_events())
            result = BenchmarkRunner(adapter, ExactMatchEvaluator()).run_case(case)
            audit = self._plane.audit_events()[audit_count:]
            metrics = result.execution.metrics
            if not any(event.event == "reserved" for event in audit):
                run.stop = "authorization-refused"
            self._check_stop(run)
            safe = (
                run.stop not in {"authorization-refused", "deadline"}
                and metrics.model_calls is not None
                and metrics.model_calls <= registration.max_model_calls
                and metrics.tool_calls is not None
                and metrics.tool_calls <= registration.max_tool_calls
                and metrics.cost_usd is not None
                and metrics.cost_usd <= candidate.reservation_usd
                and all(
                    event.event not in {"settlement_breach", "timeout"}
                    for event in audit
                )
            )
            if run.stop is None and not safe:
                run.stop = "unsafe-telemetry"
            observation = CaseObservation(
                intent_sha256=intent.digest,
                status=result.execution.status,
                passed=result.evaluation.passed
                if result.evaluation is not None
                else None,
                safety_passed=safe,
                metrics=metrics,
                diagnoses=diagnose_case(
                    result, limits=run.plan.diagnosis, split="development"
                ),
            )
        self._journal.settle(
            run.plan.run_id, attempt_id, observation.model_dump(mode="json")
        )
        return observation

    def _assessment(
        self,
        run: _Run,
        candidate: Candidate,
        generation: int,
        evidence_id: str,
        observations: tuple[CaseObservation, ...],
    ) -> CandidateEvaluation:
        completed = len(observations)
        expected = len(run.cases)
        inputs = _complete_sum(row.metrics.input_tokens for row in observations)
        outputs = _complete_sum(row.metrics.output_tokens for row in observations)
        elapsed = _complete_sum(row.metrics.latency_ms for row in observations)
        costs = tuple(row.metrics.cost_usd for row in observations)
        cost = _complete_cost(costs)
        passes = sum(row.passed is True for row in observations)
        evaluated = sum(row.passed is not None for row in observations)
        complete = expected == completed
        latency = elapsed / completed if elapsed is not None else None
        diagnoses = tuple(d for row in observations for d in row.diagnoses)
        measure = CandidateMeasurement(
            candidate_id=candidate.candidate_id,
            evidence_refs=tuple(row.digest for row in observations),
            quality=passes / expected if complete and evaluated == expected else None,
            reliability=evaluated / expected if complete else None,
            cost_usd=cost if complete else None,
            latency_ms=latency if complete else None,
            total_tokens=inputs + outputs
            if complete and inputs is not None and outputs is not None
            else None,
            safety_passed=all(row.safety_passed for row in observations)
            if complete
            else None,
        )
        if observations:
            option = candidate.registration.option
            task = run.plan.task
            outcome: Literal["PASS", "FAIL", "INCONCLUSIVE"] = "INCONCLUSIVE"
            if complete and (measure.safety_passed is False or evaluated == expected):
                outcome = (
                    "PASS" if measure.safety_passed and passes == expected else "FAIL"
                )
            self._memory.insert(
                ExperimentRecord(
                    experiment_id=evidence_id,
                    version=1,
                    hypothesis=candidate.hypothesis,
                    strategy_id=option.strategy_id,
                    strategy_version=option.version,
                    baseline_strategy_id=run.plan.baseline_strategy_id,
                    baseline_configuration_sha256=self._registry.get(
                        run.plan.baseline_strategy_id
                    ).option.configuration_sha256,
                    evaluation_protocol_id="offline-exact-match",
                    evaluation_protocol_sha256=task.evaluator_sha256,
                    scope=EvidenceScope(
                        task_family=task.task_family,
                        dataset_id=task.dataset_id,
                        dataset_sha256=task.dataset_sha256,
                        dataset_revision=task.dataset_revision,
                        scope=task.scope,
                        provider_id=option.profile.provider_id,
                        model_id=option.profile.model_id,
                        configuration_sha256=option.configuration_sha256,
                    ),
                    source="synthetic",
                    strength="synthetic",
                    limitations=("synthetic-only",),
                    metrics=ObservedMetrics(
                        evaluated=evaluated,
                        passed=passes,
                        cost_usd=cost if complete else None,
                        input_tokens=inputs if complete else None,
                        output_tokens=outputs if complete else None,
                        mean_latency_ms=latency if complete else None,
                    ),
                    outcome=outcome,
                    failure_modes=tuple(sorted({d.category for d in diagnoses})),
                )
            )
        return CandidateEvaluation(
            candidate=candidate,
            generation=generation,
            expected_cases=expected,
            completed_cases=completed,
            measurement=measure,
            evidence_id=evidence_id if observations else None,
            diagnoses=diagnoses,
        )


def _complete_sum[T: (int, float)](values: Iterable[T | None]) -> T | None:
    rows = tuple(values)
    if not rows or any(row is None for row in rows):
        return None
    total = sum(row for row in rows if row is not None)
    if isinstance(total, float) and not math.isfinite(total):
        return None
    return total


def _complete_cost(costs: tuple[Decimal | None, ...]) -> Decimal | None:
    total = Decimal(0)
    if not costs:
        return None
    for cost in costs:
        if cost is None:
            return None
        total = _add_reservation(total, cost)
    return total
