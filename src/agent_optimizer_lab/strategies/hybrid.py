"""Run a deterministic strategy, then one injected fallback adapter.

The fallback is any ``AgentAdapter``. This module does not select a provider,
retry, or route among models. Local strategy work is not counted as a tool
call. ``tool_calls`` keeps its existing meaning: provider tool invocations
reported by the execution that produced them.

One fallback invocation is the number of times the fallback adapter is
entered. It is not a model-call count. The strategy and the fallback each
receive an independent copy of the caller's input.
"""

import json
import time
from collections.abc import Callable
from decimal import Decimal

from agent_optimizer_lab.adapters import AgentAdapter
from agent_optimizer_lab.contracts import (
    ExecutionResult,
    ExecutionStatus,
    ExecutionTrace,
    JsonValue,
    MetricResult,
    TraceEvent,
)
from agent_optimizer_lab.strategies.contract import (
    OptimizationStrategy,
    StrategyAttempt,
    StrategyOutcome,
)

_STRATEGY_FAILED = "optimization strategy failed"
_FALLBACK_FAILED = "fallback execution failed"
_FALLBACK_TIMED_OUT = "adapter timed out"
_FALLBACK_CASE_MISMATCH = "adapter returned a mismatched case_id"
_UNKNOWN_STRATEGY = "unknown-strategy"
_OUTCOMES = frozenset({"resolved", "abstained", "error"})


class HybridExecutionAdapter:
    """Resolve with a strategy, or delegate a copy of the original input once."""

    def __init__(
        self,
        *,
        strategy: OptimizationStrategy,
        fallback: AgentAdapter,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._strategy = strategy
        self._fallback = fallback
        self._clock = time.perf_counter if clock is None else clock

    def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
        """Try the strategy. Call the fallback only after a clean abstention."""
        started = self._clock()
        try:
            attempt = self._strategy.attempt(input_data=_isolated(input_data))
        except Exception:
            finished = self._clock()
            return _failure(
                case_id,
                reason="unexpected-strategy-failure",
                strategy_id=_current_strategy_id(self._strategy),
                latency_ms=_elapsed_ms(started, finished),
            )
        decided = self._clock()
        strategy_ms = _elapsed_ms(started, decided)
        problem = _attempt_problem(attempt)
        if problem is not None:
            return _failure(
                case_id,
                reason=problem,
                strategy_id=_strategy_label(
                    attempt,
                    _current_strategy_id(self._strategy),
                ),
                latency_ms=strategy_ms,
            )
        if attempt.outcome == "error":
            return _failure(
                case_id,
                reason=attempt.reason.strip(),
                strategy_id=attempt.strategy_id.strip(),
                latency_ms=strategy_ms,
            )
        if attempt.outcome == "resolved":
            return ExecutionResult(
                case_id=case_id,
                status="success",
                output=attempt.output,
                metrics=_deterministic_metrics(strategy_ms),
                trace=_trace(
                    strategy_id=attempt.strategy_id.strip(),
                    outcome="resolved",
                    reason=attempt.reason.strip(),
                    path="deterministic",
                    strategy_ms=strategy_ms,
                    fallback_count=0,
                    fallback_ms=None,
                    fallback_trace=None,
                ),
            )
        return self._delegate(
            case_id=case_id,
            input_data=input_data,
            started=started,
            strategy_id=attempt.strategy_id.strip(),
            reason=attempt.reason.strip(),
            strategy_ms=strategy_ms,
        )

    def _delegate(
        self,
        *,
        case_id: str,
        input_data: JsonValue,
        started: float,
        strategy_id: str,
        reason: str,
        strategy_ms: float,
    ) -> ExecutionResult:
        fallback_started = self._clock()
        try:
            raw = self._fallback.execute(
                case_id=case_id,
                input_data=_isolated(input_data),
            )
        except TimeoutError:
            finished = self._clock()
            return _fallback_boundary(
                case_id,
                status="timeout",
                message=_FALLBACK_TIMED_OUT,
                strategy_id=strategy_id,
                reason=reason,
                strategy_ms=strategy_ms,
                fallback_ms=_elapsed_ms(fallback_started, finished),
                total_ms=_elapsed_ms(started, finished),
            )
        except Exception:
            finished = self._clock()
            return _fallback_boundary(
                case_id,
                status="error",
                message=_FALLBACK_FAILED,
                strategy_id=strategy_id,
                reason=reason,
                strategy_ms=strategy_ms,
                fallback_ms=_elapsed_ms(fallback_started, finished),
                total_ms=_elapsed_ms(started, finished),
            )
        finished = self._clock()
        fallback_ms = _elapsed_ms(fallback_started, finished)
        total_ms = _elapsed_ms(started, finished)
        accepted = _validated_fallback(raw)
        if accepted is None:
            return _fallback_boundary(
                case_id,
                status="error",
                message=_FALLBACK_FAILED,
                strategy_id=strategy_id,
                reason=reason,
                strategy_ms=strategy_ms,
                fallback_ms=fallback_ms,
                total_ms=total_ms,
            )
        if accepted.case_id != case_id:
            return _fallback_boundary(
                case_id,
                status="error",
                message=_FALLBACK_CASE_MISMATCH,
                strategy_id=strategy_id,
                reason=reason,
                strategy_ms=strategy_ms,
                fallback_ms=fallback_ms,
                total_ms=total_ms,
                metrics=accepted.metrics,
                fallback_trace=accepted.trace,
            )
        return ExecutionResult(
            case_id=accepted.case_id,
            status=accepted.status,
            output=accepted.output,
            error_message=accepted.error_message,
            metrics=_with_latency(accepted.metrics, total_ms),
            trace=_trace(
                strategy_id=strategy_id,
                outcome="abstained",
                reason=reason,
                path="fallback",
                strategy_ms=strategy_ms,
                fallback_count=1,
                fallback_ms=fallback_ms,
                fallback_trace=accepted.trace,
            ),
        )


def _isolated(value: JsonValue) -> JsonValue:
    if isinstance(value, dict):
        return {key: _isolated(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_isolated(item) for item in value]
    return value


def _attempt_problem(attempt: object) -> str | None:
    if not isinstance(attempt, StrategyAttempt):
        return "invalid-strategy-attempt"
    if attempt.outcome not in _OUTCOMES:
        return "invalid-strategy-outcome"
    if not isinstance(attempt.reason, str) or attempt.reason.strip() == "":
        return "invalid-strategy-reason"
    if not isinstance(attempt.strategy_id, str) or attempt.strategy_id.strip() == "":
        return "invalid-strategy-identifier"
    if attempt.outcome == "resolved" and attempt.output is None:
        return "resolved-output-missing"
    if attempt.outcome != "resolved" and attempt.output is not None:
        return "partial-output-rejected"
    if attempt.outcome == "resolved" and not _json_compatible(attempt.output):
        return "resolved-output-invalid"
    return None


def _json_compatible(value: object) -> bool:
    try:
        encoded = json.dumps(value, allow_nan=False)
        json.loads(encoded)
    except (TypeError, ValueError):
        return False
    return True


def _current_strategy_id(strategy: OptimizationStrategy) -> str:
    try:
        value = strategy.strategy_id
    except Exception:
        return _UNKNOWN_STRATEGY
    return _safe_text(value) or _UNKNOWN_STRATEGY


def _strategy_label(attempt: object, fallback_id: str) -> str:
    if isinstance(attempt, StrategyAttempt):
        label = _safe_text(attempt.strategy_id)
        if label is not None:
            return label
    return _safe_text(fallback_id) or _UNKNOWN_STRATEGY


def _safe_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if stripped == "":
        return None
    return stripped


def _deterministic_metrics(latency_ms: float) -> MetricResult:
    return MetricResult(
        latency_ms=latency_ms,
        input_tokens=0,
        output_tokens=0,
        cost_usd=Decimal(0),
        tool_calls=0,
        model_calls=0,
    )


def _unknown_metrics(latency_ms: float) -> MetricResult:
    return MetricResult(
        latency_ms=latency_ms,
        input_tokens=None,
        output_tokens=None,
        cost_usd=None,
        tool_calls=None,
        model_calls=None,
    )


def _with_latency(metrics: MetricResult, latency_ms: float) -> MetricResult:
    return MetricResult(
        latency_ms=latency_ms,
        input_tokens=metrics.input_tokens,
        output_tokens=metrics.output_tokens,
        cost_usd=metrics.cost_usd,
        tool_calls=metrics.tool_calls,
        model_calls=metrics.model_calls,
    )


def _failure(
    case_id: str,
    *,
    reason: str,
    strategy_id: str,
    latency_ms: float,
) -> ExecutionResult:
    return ExecutionResult(
        case_id=case_id,
        status="error",
        output=None,
        error_message=_STRATEGY_FAILED,
        metrics=_unknown_metrics(latency_ms),
        trace=_trace(
            strategy_id=strategy_id,
            outcome="error",
            reason=reason,
            path="error",
            strategy_ms=latency_ms,
            fallback_count=0,
            fallback_ms=None,
            fallback_trace=None,
        ),
    )


def _fallback_boundary(
    case_id: str,
    *,
    status: ExecutionStatus,
    message: str,
    strategy_id: str,
    reason: str,
    strategy_ms: float,
    fallback_ms: float,
    total_ms: float,
    metrics: MetricResult | None = None,
    fallback_trace: ExecutionTrace | None = None,
) -> ExecutionResult:
    if metrics is None:
        recorded = _unknown_metrics(total_ms)
    else:
        recorded = _with_latency(metrics, total_ms)
    return ExecutionResult(
        case_id=case_id,
        status=status,
        output=None,
        error_message=message,
        metrics=recorded,
        trace=_trace(
            strategy_id=strategy_id,
            outcome="abstained",
            reason=reason,
            path="fallback",
            strategy_ms=strategy_ms,
            fallback_count=1,
            fallback_ms=fallback_ms,
            fallback_trace=fallback_trace,
        ),
    )


def _validated_fallback(raw: object) -> ExecutionResult | None:
    if not isinstance(raw, ExecutionResult):
        return None
    try:
        return ExecutionResult.model_validate(raw)
    except Exception:
        return None


def _trace(
    *,
    strategy_id: str,
    outcome: StrategyOutcome,
    reason: str,
    path: str,
    strategy_ms: float,
    fallback_count: int,
    fallback_ms: float | None,
    fallback_trace: ExecutionTrace | None,
) -> ExecutionTrace:
    events = [
        TraceEvent(
            sequence=1,
            event_type="strategy",
            name=strategy_id,
            duration_ms=strategy_ms,
            status=outcome,
        ),
        TraceEvent(
            sequence=2,
            event_type="strategy_reason",
            name=reason,
            status=path,
        ),
        TraceEvent(
            sequence=3,
            event_type="fallback_invocation",
            name="fallback",
            duration_ms=fallback_ms,
            status=str(fallback_count),
        ),
    ]
    if fallback_trace is not None:
        for event in fallback_trace.events:
            events.append(
                TraceEvent(
                    sequence=len(events) + 1,
                    event_type=event.event_type,
                    name=event.name,
                    duration_ms=event.duration_ms,
                    status=event.status,
                )
            )
    return ExecutionTrace(events=tuple(events))


def _elapsed_ms(started: float, finished: float) -> float:
    return max(0.0, (finished - started) * 1000.0)
