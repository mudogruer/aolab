"""Host-side integration of evidence, protected execution, and offline scoring."""

import hashlib
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from agent_optimizer_lab.adapters import AgentAdapter
from agent_optimizer_lab.composition.contract import CompositionConfig
from agent_optimizer_lab.composition.engine import CompositionEngine, PromptRenderer
from agent_optimizer_lab.contracts import (
    BenchmarkCase,
    CaseRunResult,
    ExecutionResult,
    JsonValue,
)
from agent_optimizer_lab.control import (
    AuditEvent,
    BackendIdentity,
    ControlPolicy,
    ControlRefusal,
    ExecutionApproval,
    ExecutionIntent,
    ProtectedBackend,
    ProtectedControlPlane,
    input_digest,
)
from agent_optimizer_lab.decision import (
    DecisionTask,
    Recommendation,
    StrategyOption,
    configuration_digest,
    recommend,
)
from agent_optimizer_lab.evaluators import ExactMatchEvaluator
from agent_optimizer_lab.memory import (
    EvidenceScope,
    ExperimentMemory,
    ExperimentRecord,
    ObservedMetrics,
)
from agent_optimizer_lab.strategies.contract import OptimizationStrategy
from agent_optimizer_lab.transforms.contract import InputTransformation


def exact_match_policy_digest() -> str:
    """Digest of the evaluator implementation this workflow actually uses."""
    return hashlib.sha256(
        Path(__file__).with_name("evaluators.py").read_bytes()
    ).hexdigest()


@dataclass(frozen=True)
class OfflineStrategy:
    """A composition and trusted, local adapter installed by the host."""

    option: StrategyOption
    config: CompositionConfig
    executor: AgentAdapter
    resolver: OptimizationStrategy | None = None
    transforms: Mapping[str, InputTransformation] = field(default_factory=dict)
    prompts: Mapping[str, PromptRenderer] = field(default_factory=dict)


@dataclass(frozen=True)
class OfflinePlan:
    """A host-held plan. The serialized benchmark case includes evaluator gold."""

    task: DecisionTask
    case_bytes: bytes = field(repr=False)
    recommendation: Recommendation
    intent: ExecutionIntent | None


@dataclass(frozen=True)
class WorkflowResult:
    status: Literal["abstained", "refused", "completed", "failed"]
    recommendation: Recommendation
    audit: tuple[AuditEvent, ...]
    run: CaseRunResult | None = None
    record: tuple[str, int] | None = None
    reason: str | None = None


class _CompositionBackend:
    def __init__(self, engine: CompositionEngine) -> None:
        self._engine = engine

    def execute(
        self, *, case_id: str, input_data: JsonValue, timeout_seconds: float
    ) -> ExecutionResult:
        # This host installs only local, cooperative components. The controller
        # bounds start time and records an overrun when the call returns.
        del timeout_seconds
        return self._engine.execute(case_id=case_id, input_data=input_data)


def _install_offline_strategies(
    strategies: tuple[OfflineStrategy, ...],
) -> tuple[dict[str, StrategyOption], dict[BackendIdentity, ProtectedBackend]]:
    options: dict[str, StrategyOption] = {}
    backends: dict[BackendIdentity, ProtectedBackend] = {}
    for strategy in strategies:
        config = CompositionConfig.model_validate(strategy.config)
        option = StrategyOption.model_validate(strategy.option.model_dump())
        if option.profile.provider_id != "offline-fixture":
            raise ValueError("offline workflow requires a fixture provider identity")
        if any(stage.kind == "model" for stage in config.stages):
            raise ValueError("offline workflow binds the model before composing")
        if configuration_digest(config, option.profile) != option.configuration_sha256:
            raise ValueError(
                "strategy configuration differs from the registered digest"
            )
        key = (
            option.profile.provider_id,
            option.profile.model_id,
            option.configuration_sha256,
        )
        if option.strategy_id in options or key in backends:
            raise ValueError("offline strategy or backend identity is duplicated")
        options[option.strategy_id] = option
        backends[key] = _CompositionBackend(
            CompositionEngine(
                config=config,
                executor=strategy.executor,
                strategy=strategy.resolver,
                transformations=strategy.transforms,
                prompts=strategy.prompts,
            )
        )
    return options, backends


class OfflineWorkflow:
    """Run a synthetic benchmark case through owner-configured offline components."""

    def __init__(
        self,
        *,
        memory: ExperimentMemory,
        policy: ControlPolicy,
        strategies: tuple[OfflineStrategy, ...],
        now: Callable[[], datetime] | None = None,
    ) -> None:
        if policy.evaluator_sha256 != exact_match_policy_digest():
            raise ValueError(
                "policy does not match the installed exact-match evaluator"
            )
        self._memory = memory
        self._now = now if now is not None else lambda: datetime.now(UTC)
        self._run_lock = threading.Lock()
        self._options, backends = _install_offline_strategies(strategies)
        self._plane = ProtectedControlPlane(policy, backends, now=self._now)

    def prepare(
        self,
        case: BenchmarkCase,
        task: DecisionTask,
        *,
        experiment_id: str,
        version: int = 1,
        iteration: int = 1,
    ) -> OfflinePlan:
        task = DecisionTask.model_validate(task.model_dump())
        case = BenchmarkCase.model_validate(case)
        self._verify_case(case, task)
        decision = recommend(
            task,
            tuple(self._options.values()),
            memory=self._memory,
            policy=self._plane.policy,
            at=self._now(),
        )
        intent = None
        if decision.strategy_id is not None:
            intent = self._intent(
                case, task, decision, experiment_id, version, iteration
            )
        return OfflinePlan(
            task, case.model_dump_json().encode("utf-8"), decision, intent
        )

    def execute(
        self, plan: OfflinePlan, approval: ExecutionApproval | None
    ) -> WorkflowResult:
        if plan.intent is None:
            return WorkflowResult(
                "abstained", plan.recommendation, self._plane.audit_events()
            )
        with self._run_lock:
            case = BenchmarkCase.model_validate_json(plan.case_bytes)
            self._verify_case(case, plan.task)
            intent = ExecutionIntent.model_validate(plan.intent)
            current = recommend(
                plan.task,
                tuple(self._options.values()),
                memory=self._memory,
                policy=self._plane.policy,
                at=self._now(),
            )
            if (
                current.strategy_id != plan.recommendation.strategy_id
                or current.configuration_sha256
                != plan.recommendation.configuration_sha256
            ):
                return WorkflowResult(
                    "refused",
                    current,
                    self._plane.audit_events(),
                    reason="recommendation changed since the authorization plan",
                )
            expected = self._intent(
                case,
                plan.task,
                plan.recommendation,
                intent.experiment_id,
                intent.experiment_version,
                intent.iteration,
            )
            if expected != intent:
                raise ValueError("workflow authorization intent differs from its plan")
            if (
                self._memory.get(intent.experiment_id, intent.experiment_version)
                is not None
            ):
                raise ValueError("experiment version already exists in memory")
            try:
                adapter = self._plane.authorize(intent, approval)
                execution = adapter.execute(case_id=case.case_id, input_data=case.input)
            except ControlRefusal as exc:
                return WorkflowResult(
                    "refused",
                    plan.recommendation,
                    self._plane.audit_events(),
                    reason=str(exc),
                )
            verdict = (
                ExactMatchEvaluator().evaluate(case=case, execution=execution)
                if execution.status == "success"
                else None
            )
            run = CaseRunResult(execution=execution, evaluation=verdict)
            self._store(plan, intent, run)
            return WorkflowResult(
                "completed" if execution.status == "success" else "failed",
                plan.recommendation,
                self._plane.audit_events(),
                run,
                (intent.experiment_id, intent.experiment_version),
            )

    def _intent(
        self,
        case: BenchmarkCase,
        task: DecisionTask,
        recommendation: Recommendation,
        experiment_id: str,
        version: int,
        iteration: int,
    ) -> ExecutionIntent:
        strategy_id = recommendation.strategy_id
        option = self._options.get(strategy_id) if strategy_id is not None else None
        if option is None or (
            recommendation.model is None
            or option.configuration_sha256 != recommendation.configuration_sha256
            or option.kind != recommendation.kind
            or option.estimated_cost_usd != recommendation.estimated_cost_usd
        ):
            raise ValueError("recommendation differs from its registered strategy")
        return ExecutionIntent(
            experiment_id=experiment_id,
            experiment_version=version,
            scope=task.scope,
            strategy_id=option.strategy_id,
            case_id=case.case_id,
            model=recommendation.model,
            iteration=iteration,
            input_sha256=input_digest(case.input),
            dataset_sha256=task.dataset_sha256,
            configuration_sha256=option.configuration_sha256,
            evaluator_sha256=task.evaluator_sha256,
            reservation_usd=option.estimated_cost_usd,
        )

    @staticmethod
    def _verify_case(case: BenchmarkCase, task: DecisionTask) -> None:
        if input_digest(case.model_dump(mode="json")) != task.dataset_sha256:
            raise ValueError(
                "case and evaluator gold do not match the offline dataset digest"
            )

    def _store(
        self, plan: OfflinePlan, intent: ExecutionIntent, run: CaseRunResult
    ) -> None:
        metrics = run.execution.metrics
        option = self._options[intent.strategy_id]
        baselines = tuple(
            configured.strategy_id
            for configured in self._options.values()
            if configured.kind in {"standard", "no-optimization"}
            and plan.task.task_family in configured.task_families
        )
        self._memory.insert(
            ExperimentRecord(
                experiment_id=intent.experiment_id,
                version=intent.experiment_version,
                observed_on=self._now().date(),
                hypothesis="Exercise the offline workflow and its custody boundaries.",
                scope=EvidenceScope(
                    task_family=plan.task.task_family,
                    dataset_id=plan.task.dataset_id,
                    dataset_sha256=plan.task.dataset_sha256,
                    dataset_revision=plan.task.dataset_revision,
                    scope=plan.task.scope,
                    provider_id=intent.model.provider_id,
                    model_id=intent.model.model_id,
                    configuration_sha256=intent.configuration_sha256,
                ),
                strategy_id=option.strategy_id,
                strategy_version=option.version,
                baseline_strategy_id=baselines[0]
                if len(baselines) == 1
                else "standard",
                evaluation_protocol_id="offline-exact-match",
                evaluation_protocol_sha256=intent.evaluator_sha256,
                metrics=ObservedMetrics(
                    evaluated=1 if run.evaluation is not None else None,
                    passed=int(run.evaluation.passed)
                    if run.evaluation is not None
                    else None,
                    cost_usd=metrics.cost_usd,
                    input_tokens=metrics.input_tokens,
                    output_tokens=metrics.output_tokens,
                    mean_latency_ms=metrics.latency_ms,
                ),
                outcome="INCONCLUSIVE",
                source="synthetic",
                strength="synthetic",
                limitations=("synthetic-only",),
                failure_modes=("Offline execution failed.",)
                if run.execution.status != "success"
                else (),
            )
        )
