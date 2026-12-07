"""Delegate one downstream adapter after a single input transformation.

The downstream adapter is any ``AgentAdapter``. This module does not select a
provider, retry, or compare two model outputs. Local transformation work is
not a provider tool call. ``tool_calls`` keeps the downstream value.

A transformed attempt is executed once with the replacement input. A
preserved attempt is executed once with an independent copy of the original
input. An error attempt, a malformed attempt, or a raised strategy exception
is an execution error and does not call downstream.
"""

import json
import time
from collections.abc import Callable, Mapping

from agent_optimizer_lab.adapters import AgentAdapter
from agent_optimizer_lab.contracts import (
    ExecutionResult,
    ExecutionStatus,
    ExecutionTrace,
    JsonValue,
    MetricResult,
    TraceEvent,
)
from agent_optimizer_lab.transforms.contract import (
    InputTransformation,
    TransformationAttempt,
    TransformationOutcome,
)

_TRANSFORMATION_FAILED = "input transformation failed"
_DOWNSTREAM_FAILED = "downstream execution failed"
_DOWNSTREAM_TIMED_OUT = "downstream adapter timed out"
_DOWNSTREAM_CASE_MISMATCH = "downstream adapter returned a mismatched case_id"
_UNKNOWN_TRANSFORMATION = "unknown-transformation"
_OUTCOMES = frozenset({"transformed", "preserved", "error"})


class TransformingExecutionAdapter:
    """Transform an input once, then call one downstream adapter once."""

    def __init__(
        self,
        *,
        transformation: InputTransformation,
        downstream: AgentAdapter,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._transformation = transformation
        self._downstream = downstream
        self._clock = time.perf_counter if clock is None else clock

    def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
        """Copy the input, transform that copy, and delegate at most once."""
        started = self._clock()
        try:
            attempt = self._transformation.attempt(input_data=_isolated(input_data))
        except Exception:
            finished = self._clock()
            return _failure(
                case_id,
                reason="unexpected-transformation-failure",
                transformation_id=_current_transformation_id(self._transformation),
                latency_ms=_elapsed_ms(started, finished),
                observations=None,
            )
        decided = self._clock()
        elapsed = _elapsed_ms(started, decided)
        problem = _attempt_problem(attempt)
        if problem is not None:
            return _failure(
                case_id,
                reason=problem,
                transformation_id=_attempt_label(
                    attempt,
                    _current_transformation_id(self._transformation),
                ),
                latency_ms=elapsed,
                observations=None,
            )
        if attempt.outcome == "error":
            return _failure(
                case_id,
                reason=attempt.reason.strip(),
                transformation_id=attempt.transformation_id.strip(),
                latency_ms=elapsed,
                observations=_observations(attempt),
            )
        delegated = (
            attempt.output
            if attempt.outcome == "transformed"
            else _isolated(input_data)
        )
        return self._delegate(
            case_id=case_id,
            payload=_isolated(delegated),
            started=started,
            decided=decided,
            transformation_id=attempt.transformation_id.strip(),
            outcome=attempt.outcome,
            reason=attempt.reason.strip(),
            observations=_observations(attempt),
        )

    def _delegate(
        self,
        *,
        case_id: str,
        payload: JsonValue,
        started: float,
        decided: float,
        transformation_id: str,
        outcome: TransformationOutcome,
        reason: str,
        observations: Mapping[str, JsonValue] | None,
    ) -> ExecutionResult:
        downstream_started = self._clock()
        try:
            raw = self._downstream.execute(case_id=case_id, input_data=payload)
        except TimeoutError:
            finished = self._clock()
            return _downstream_boundary(
                case_id,
                status="timeout",
                message=_DOWNSTREAM_TIMED_OUT,
                transformation_id=transformation_id,
                outcome=outcome,
                reason=reason,
                transform_ms=_elapsed_ms(started, decided),
                downstream_ms=_elapsed_ms(downstream_started, finished),
                total_ms=_elapsed_ms(started, finished),
                observations=observations,
            )
        except Exception:
            finished = self._clock()
            return _downstream_boundary(
                case_id,
                status="error",
                message=_DOWNSTREAM_FAILED,
                transformation_id=transformation_id,
                outcome=outcome,
                reason=reason,
                transform_ms=_elapsed_ms(started, decided),
                downstream_ms=_elapsed_ms(downstream_started, finished),
                total_ms=_elapsed_ms(started, finished),
                observations=observations,
            )
        finished = self._clock()
        accepted = _validated_downstream(raw)
        transform_ms = _elapsed_ms(started, decided)
        downstream_ms = _elapsed_ms(downstream_started, finished)
        total_ms = _elapsed_ms(started, finished)
        if accepted is None:
            return _downstream_boundary(
                case_id,
                status="error",
                message=_DOWNSTREAM_FAILED,
                transformation_id=transformation_id,
                outcome=outcome,
                reason=reason,
                transform_ms=transform_ms,
                downstream_ms=downstream_ms,
                total_ms=total_ms,
                observations=observations,
            )
        if accepted.case_id != case_id:
            return _downstream_boundary(
                case_id,
                status="error",
                message=_DOWNSTREAM_CASE_MISMATCH,
                transformation_id=transformation_id,
                outcome=outcome,
                reason=reason,
                transform_ms=transform_ms,
                downstream_ms=downstream_ms,
                total_ms=total_ms,
                observations=observations,
                metrics=accepted.metrics,
                downstream_trace=accepted.trace,
            )
        return ExecutionResult(
            case_id=accepted.case_id,
            status=accepted.status,
            output=_isolated(accepted.output),
            error_message=accepted.error_message,
            metrics=_with_latency(accepted.metrics, total_ms),
            trace=_trace(
                transformation_id=transformation_id,
                outcome=outcome,
                reason=reason,
                path=outcome,
                transform_ms=transform_ms,
                downstream_count=1,
                downstream_ms=downstream_ms,
                observations=observations,
                downstream_trace=accepted.trace,
            ),
        )


def _isolated(value: JsonValue) -> JsonValue:
    encoded = json.dumps(value, allow_nan=False)
    loaded = json.loads(encoded)
    if not isinstance(loaded, (dict, list, str, int, float, bool, type(None))):
        raise ValueError("input copy is not JSON")
    return loaded


def _attempt_problem(attempt: object) -> str | None:
    if not isinstance(attempt, TransformationAttempt):
        return "invalid-transformation-attempt"
    if attempt.outcome not in _OUTCOMES:
        return "invalid-transformation-outcome"
    if not isinstance(attempt.reason, str) or attempt.reason.strip() == "":
        return "invalid-transformation-reason"
    identifier = attempt.transformation_id
    if not isinstance(identifier, str) or identifier.strip() == "":
        return "invalid-transformation-identifier"
    if attempt.outcome == "transformed":
        if attempt.output is None or not _json_compatible(attempt.output):
            return "transformed-output-invalid"
    elif attempt.output is not None:
        return "partial-output-rejected"
    observations = attempt.observations
    if observations is not None and not _observations_ok(observations):
        return "invalid-transformation-observations"
    return None


def _observations(attempt: TransformationAttempt) -> dict[str, JsonValue] | None:
    if attempt.observations is None:
        return None
    copied = _isolated(attempt.observations)
    if not isinstance(copied, dict):
        return None
    return copied


def _observations_ok(observations: object) -> bool:
    if not isinstance(observations, dict):
        return False
    return all(isinstance(key, str) for key in observations) and _json_compatible(
        observations
    )


def _json_compatible(value: object) -> bool:
    try:
        encoded = json.dumps(value, allow_nan=False)
        json.loads(encoded)
    except (TypeError, ValueError):
        return False
    return True


def _current_transformation_id(transformation: InputTransformation) -> str:
    try:
        value = transformation.transformation_id
    except Exception:
        return _UNKNOWN_TRANSFORMATION
    return _safe_text(value) or _UNKNOWN_TRANSFORMATION


def _attempt_label(attempt: object, fallback: str) -> str:
    if isinstance(attempt, TransformationAttempt):
        label = _safe_text(attempt.transformation_id)
        if label is not None:
            return label
    return _safe_text(fallback) or _UNKNOWN_TRANSFORMATION


def _safe_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if stripped == "":
        return None
    return stripped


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
    transformation_id: str,
    latency_ms: float,
    observations: Mapping[str, JsonValue] | None,
) -> ExecutionResult:
    return ExecutionResult(
        case_id=case_id,
        status="error",
        output=None,
        error_message=_TRANSFORMATION_FAILED,
        metrics=_unknown_metrics(latency_ms),
        trace=_trace(
            transformation_id=transformation_id,
            outcome="error",
            reason=reason,
            path="error",
            transform_ms=latency_ms,
            downstream_count=0,
            downstream_ms=None,
            observations=observations,
            downstream_trace=None,
        ),
    )


def _downstream_boundary(
    case_id: str,
    *,
    status: ExecutionStatus,
    message: str,
    transformation_id: str,
    outcome: TransformationOutcome,
    reason: str,
    transform_ms: float,
    downstream_ms: float,
    total_ms: float,
    observations: Mapping[str, JsonValue] | None,
    metrics: MetricResult | None = None,
    downstream_trace: ExecutionTrace | None = None,
) -> ExecutionResult:
    recorded = (
        _unknown_metrics(total_ms)
        if metrics is None
        else _with_latency(metrics, total_ms)
    )
    return ExecutionResult(
        case_id=case_id,
        status=status,
        output=None,
        error_message=message,
        metrics=recorded,
        trace=_trace(
            transformation_id=transformation_id,
            outcome=outcome,
            reason=reason,
            path=outcome,
            transform_ms=transform_ms,
            downstream_count=1,
            downstream_ms=downstream_ms,
            observations=observations,
            downstream_trace=downstream_trace,
        ),
    )


def _validated_downstream(raw: object) -> ExecutionResult | None:
    if not isinstance(raw, ExecutionResult):
        return None
    try:
        return ExecutionResult.model_validate(raw)
    except Exception:
        return None


def _trace(
    *,
    transformation_id: str,
    outcome: str,
    reason: str,
    path: str,
    transform_ms: float,
    downstream_count: int,
    downstream_ms: float | None,
    observations: Mapping[str, JsonValue] | None,
    downstream_trace: ExecutionTrace | None,
) -> ExecutionTrace:
    events = [
        TraceEvent(
            sequence=1,
            event_type="transformation",
            name=transformation_id,
            duration_ms=transform_ms,
            status=outcome,
        ),
        TraceEvent(
            sequence=2,
            event_type="transformation_reason",
            name=reason,
            status=path,
        ),
        TraceEvent(
            sequence=3,
            event_type="downstream_invocation",
            name="downstream",
            duration_ms=downstream_ms,
            status=str(downstream_count),
        ),
    ]
    events.extend(_observation_events(observations, start=len(events) + 1))
    if downstream_trace is not None:
        for event in downstream_trace.events:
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


def _observation_events(
    observations: Mapping[str, JsonValue] | None,
    *,
    start: int,
) -> list[TraceEvent]:
    if observations is None:
        return []
    events: list[TraceEvent] = []
    sequence = start
    for name in ("original", "retained", "removed"):
        count_key = {
            "original": "original_document_count",
            "retained": "retained_document_count",
            "removed": "removed_document_count",
        }[name]
        count = observations.get(count_key)
        if isinstance(count, bool) or not isinstance(count, int):
            continue
        events.append(
            TraceEvent(
                sequence=sequence,
                event_type="context_documents",
                name=name,
                status=str(count),
            )
        )
        sequence += 1
    for name, key in (
        ("original", "original_context_characters"),
        ("retained", "retained_context_characters"),
    ):
        count = observations.get(key)
        if isinstance(count, bool) or not isinstance(count, int):
            continue
        events.append(
            TraceEvent(
                sequence=sequence,
                event_type="context_characters",
                name=name,
                status=str(count),
            )
        )
        sequence += 1
    for key, label in (
        ("selected_document_ids", "retained"),
        ("removed_document_ids", "removed"),
    ):
        identifiers = observations.get(key)
        if not isinstance(identifiers, list):
            continue
        for identifier in identifiers:
            if not isinstance(identifier, str) or identifier.strip() == "":
                continue
            events.append(
                TraceEvent(
                    sequence=sequence,
                    event_type="context_document",
                    name=identifier.strip(),
                    status=label,
                )
            )
            sequence += 1
    return events


def _elapsed_ms(started: float, finished: float) -> float:
    return max(0.0, (finished - started) * 1000.0)
