"""One routing decision followed by at most one model execution.

``execute`` matches ``AgentAdapter`` and sees only the case id and task
input. ``run`` returns the same execution plus the decision, usage, and
cost bounds the experiment record needs.
"""

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

from agent_optimizer_lab.contracts import (
    ExecutionResult,
    ExecutionTrace,
    JsonValue,
    MetricResult,
    TraceEvent,
)
from agent_optimizer_lab.routing.contract import (
    CostEstimate,
    ModelCompletion,
    RoutingDecision,
    TokenUsage,
)
from agent_optimizer_lab.routing.cost import estimate_cost
from agent_optimizer_lab.routing.features import ExtractionResult, extract_task
from agent_optimizer_lab.routing.policies import RoutingPolicy
from agent_optimizer_lab.routing.registry import ModelRegistry, profile_meets


class AttemptCapReached(RuntimeError):
    """The scheduled provider-attempt limit was already used."""


class ModelExecutor(Protocol):
    """One model call. Implementations must not receive gold."""

    def execute(
        self,
        *,
        model_id: str,
        task_input: JsonValue,
    ) -> ModelCompletion:
        """Run the selected model on the visible task."""
        ...


@dataclass(frozen=True)
class RoutePlan:
    """A routing decision taken before any model call.

    ``feature_latency_ms`` and ``routing_latency_ms`` are disjoint. Their
    sum is the time through the decision. Model time is not included.
    """

    decision: RoutingDecision
    started: float
    features_at: float
    routed_at: float
    feature_latency_ms: float
    routing_latency_ms: float


@dataclass(frozen=True)
class RoutedRun:
    """One observation before evaluation."""

    execution: ExecutionResult
    decision: RoutingDecision
    estimate: CostEstimate
    usage: TokenUsage | None
    provider_attempts: int
    feature_latency_ms: float
    routing_latency_ms: float
    model_latency_ms: float | None
    returned_model_id: str | None
    capability_violation: bool


class RoutingExecutionAdapter:
    """Route one task and, when the decision selects a model, execute it."""

    def __init__(
        self,
        *,
        policy: RoutingPolicy,
        registry: ModelRegistry,
        executor: ModelExecutor,
        clock: Callable[[], float],
    ) -> None:
        self._policy = policy
        self._registry = registry
        self._executor = executor
        self._clock = clock

    def execute(
        self,
        *,
        case_id: str,
        input_data: JsonValue,
    ) -> ExecutionResult:
        """Run one case and return the execution contract."""
        return self.run(case_id=case_id, input_data=input_data).execution

    def plan(self, *, input_data: JsonValue) -> RoutePlan:
        """Decide without calling the executor."""
        started = self._clock()
        extracted = extract_task(input_data)
        features_at = self._clock()
        decision = self._decide(extracted)
        routed_at = self._clock()
        return RoutePlan(
            decision=decision,
            started=started,
            features_at=features_at,
            routed_at=routed_at,
            feature_latency_ms=_elapsed_ms(started, features_at),
            routing_latency_ms=_elapsed_ms(features_at, routed_at),
        )

    def run(self, *, case_id: str, input_data: JsonValue) -> RoutedRun:
        """Route and, when the decision selects a model, execute it once."""
        return self.dispatch(
            case_id=case_id,
            input_data=input_data,
            planned=self.plan(input_data=input_data),
        )

    def dispatch(
        self,
        *,
        case_id: str,
        input_data: JsonValue,
        planned: RoutePlan,
    ) -> RoutedRun:
        """Call the executor for a decision that was already reserved."""
        decision = planned.decision
        feature_ms = planned.feature_latency_ms
        routing_ms = planned.routing_latency_ms
        if decision.status != "selected" or decision.selected_model_id is None:
            return _stopped(
                case_id,
                decision,
                feature_ms=feature_ms,
                routing_ms=routing_ms,
                finished_ms=_elapsed_ms(planned.started, planned.routed_at),
                model_ms=None,
            )
        try:
            completion = self._executor.execute(
                model_id=decision.selected_model_id,
                task_input=input_data,
            )
        except AttemptCapReached:
            finished = self._clock()
            return _stopped(
                case_id,
                _replace(decision, reason="provider_attempt_cap"),
                feature_ms=feature_ms,
                routing_ms=routing_ms,
                finished_ms=_elapsed_ms(planned.started, finished),
                model_ms=_elapsed_ms(planned.routed_at, finished),
            )
        except Exception:
            finished = self._clock()
            return _failed_call(
                case_id,
                decision,
                feature_ms=feature_ms,
                routing_ms=routing_ms,
                finished_ms=_elapsed_ms(planned.started, finished),
                model_ms=_elapsed_ms(planned.routed_at, finished),
                message="provider execution failed",
            )
        finished = self._clock()
        finished_ms = _elapsed_ms(planned.started, finished)
        model_ms = _elapsed_ms(planned.routed_at, finished)
        if completion.model_id != decision.selected_model_id:
            return _failed_call(
                case_id,
                decision,
                feature_ms=feature_ms,
                routing_ms=routing_ms,
                finished_ms=finished_ms,
                model_ms=model_ms,
                message="model identity mismatch",
                returned_model_id=completion.model_id,
                usage=completion.usage,
            )
        estimate = estimate_cost(
            self._registry.get(completion.model_id).pricing,
            completion.usage,
        )
        execution = ExecutionResult(
            case_id=case_id,
            status="success",
            output=completion.output,
            metrics=MetricResult(
                latency_ms=finished_ms,
                input_tokens=completion.usage.input_tokens,
                output_tokens=completion.usage.output_tokens,
                cost_usd=estimate.low_usd if estimate.status == "known" else None,
                tool_calls=0,
                model_calls=1,
            ),
            trace=_trace(
                decision,
                feature_ms=feature_ms,
                routing_ms=routing_ms,
                model_ms=model_ms,
                model_status="success",
            ),
        )
        return RoutedRun(
            execution=execution,
            decision=decision,
            estimate=estimate,
            usage=completion.usage,
            provider_attempts=1,
            feature_latency_ms=feature_ms,
            routing_latency_ms=routing_ms,
            model_latency_ms=model_ms,
            returned_model_id=completion.model_id,
            capability_violation=False,
        )

    def _decide(self, extracted: ExtractionResult) -> RoutingDecision:
        if (
            not extracted.ok
            or extracted.features is None
            or extracted.requirements is None
        ):
            return _bare(self._policy, reason=extracted.reason)
        decision = self._policy.decide(
            requirements=extracted.requirements,
            features=extracted.features,
            registry=self._registry,
        )
        selected = decision.selected_model_id
        if decision.status != "selected" or selected is None:
            return decision
        try:
            profile = self._registry.get(selected)
        except KeyError:
            return _replace(decision, reason="capability_violation")
        if not profile_meets(profile, extracted.requirements):
            return _replace(decision, reason="capability_violation")
        return decision


def prepare_decision(
    policy: RoutingPolicy,
    registry: ModelRegistry,
    task_input: JsonValue,
) -> tuple[ExtractionResult, RoutingDecision]:
    """Route without executing. The dry run uses this path."""
    extracted = extract_task(task_input)
    if not extracted.ok or extracted.features is None or extracted.requirements is None:
        return extracted, _bare(policy, reason=extracted.reason)
    return extracted, policy.decide(
        requirements=extracted.requirements,
        features=extracted.features,
        registry=registry,
    )


def _bare(policy: RoutingPolicy, *, reason: str) -> RoutingDecision:
    return RoutingDecision(
        status="failed",
        selected_model_id=None,
        eligible_model_ids=(),
        policy_id=policy.policy_id,
        policy_version=policy.policy_version,
        reason=reason,
        feature_values={},
    )


def _replace(decision: RoutingDecision, *, reason: str) -> RoutingDecision:
    return decision.model_copy(
        update={"status": "failed", "selected_model_id": None, "reason": reason}
    )


def _stopped(
    case_id: str,
    decision: RoutingDecision,
    *,
    feature_ms: float,
    routing_ms: float,
    finished_ms: float,
    model_ms: float | None,
) -> RoutedRun:
    execution = ExecutionResult(
        case_id=case_id,
        status="error",
        output=None,
        metrics=MetricResult(
            latency_ms=finished_ms,
            input_tokens=0,
            output_tokens=0,
            cost_usd=Decimal(0),
            tool_calls=0,
            model_calls=0,
        ),
        trace=_trace(
            decision,
            feature_ms=feature_ms,
            routing_ms=routing_ms,
            model_ms=model_ms,
            model_status="not_called",
        ),
        error_message=decision.reason,
    )
    return RoutedRun(
        execution=execution,
        decision=decision,
        estimate=CostEstimate(status="known", low_usd=Decimal(0), high_usd=Decimal(0)),
        usage=None,
        provider_attempts=0,
        feature_latency_ms=feature_ms,
        routing_latency_ms=routing_ms,
        model_latency_ms=model_ms,
        returned_model_id=None,
        capability_violation=decision.reason == "capability_violation",
    )


def _failed_call(
    case_id: str,
    decision: RoutingDecision,
    *,
    feature_ms: float,
    routing_ms: float,
    finished_ms: float,
    model_ms: float | None,
    message: str,
    returned_model_id: str | None = None,
    usage: TokenUsage | None = None,
) -> RoutedRun:
    execution = ExecutionResult(
        case_id=case_id,
        status="error",
        output=None,
        metrics=MetricResult(
            latency_ms=finished_ms,
            input_tokens=None,
            output_tokens=None,
            cost_usd=None,
            tool_calls=0,
            model_calls=1,
        ),
        trace=_trace(
            decision,
            feature_ms=feature_ms,
            routing_ms=routing_ms,
            model_ms=model_ms,
            model_status="error",
        ),
        error_message=message,
    )
    return RoutedRun(
        execution=execution,
        decision=decision,
        estimate=CostEstimate(status="unknown", low_usd=None, high_usd=None),
        usage=usage,
        provider_attempts=1,
        feature_latency_ms=feature_ms,
        routing_latency_ms=routing_ms,
        model_latency_ms=model_ms,
        returned_model_id=returned_model_id,
        capability_violation=False,
    )


def _trace(
    decision: RoutingDecision,
    *,
    feature_ms: float,
    routing_ms: float,
    model_ms: float | None,
    model_status: str,
) -> ExecutionTrace:
    return ExecutionTrace(
        events=(
            TraceEvent(
                sequence=1,
                event_type="feature_extraction",
                name="task_features",
                duration_ms=feature_ms,
                status="success",
            ),
            TraceEvent(
                sequence=2,
                event_type="routing_decision",
                name=decision.policy_id,
                duration_ms=routing_ms,
                status=decision.status,
            ),
            TraceEvent(
                sequence=3,
                event_type="model_execution",
                name=decision.selected_model_id or "none",
                duration_ms=model_ms,
                status=model_status,
            ),
        )
    )


def _elapsed_ms(started: float, finished: float) -> float:
    elapsed = (finished - started) * 1000
    if elapsed < 0:
        return 0
    return elapsed
