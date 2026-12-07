"""Ordered composition of existing optimization and execution stages.

The engine copies every input before a stage sees it. A resolved stage
short-circuits later work. A stage error stops the pipeline. Provider token
counts come only from the one downstream execution, and the reported latency
is the outer elapsed time rather than a sum of nested measurements.
"""

import time
from collections.abc import Callable, Mapping
from decimal import Decimal
from typing import Protocol

from pydantic import TypeAdapter

from agent_optimizer_lab.adapters import AgentAdapter
from agent_optimizer_lab.composition.contract import CompositionConfig, StageOutcome
from agent_optimizer_lab.contracts import (
    ExecutionResult,
    ExecutionStatus,
    ExecutionTrace,
    JsonData,
    JsonValue,
    MetricResult,
    TraceEvent,
)
from agent_optimizer_lab.routing.contract import TaskRequirements
from agent_optimizer_lab.routing.registry import ModelRegistry, profile_meets
from agent_optimizer_lab.strategies.contract import OptimizationStrategy
from agent_optimizer_lab.transforms.contract import InputTransformation

_STAGE_FAILED = "composition stage failed"
_EXECUTION_FAILED = "downstream execution failed"
_EXECUTION_TIMED_OUT = "downstream execution timed out"
_CASE_MISMATCH = "downstream adapter returned a mismatched case_id"
_INVALID_EXECUTION = "downstream adapter returned an invalid execution"
_JSON = TypeAdapter[JsonValue](JsonData)


class PromptRenderer(Protocol):
    """Render one prompt onto a copy of the visible task. It does not see gold."""

    @property
    def prompt_id(self) -> str: ...

    def render(self, *, input_data: JsonValue) -> JsonValue: ...


class ModelChoice:
    """A model-selection decision. ``applied`` carries one model id."""

    __slots__ = ("model_id", "outcome", "reason")

    def __init__(
        self,
        *,
        outcome: StageOutcome,
        reason: str,
        model_id: str | None = None,
    ) -> None:
        self.outcome = outcome
        self.reason = reason
        self.model_id = model_id


class ModelSelector(Protocol):
    """Choose one configured model from the visible task, or abstain."""

    @property
    def selector_id(self) -> str: ...

    def select(self, *, input_data: JsonValue) -> ModelChoice: ...


class _StageRecord:
    __slots__ = ("duration_ms", "kind", "name", "outcome")

    def __init__(
        self,
        *,
        kind: str,
        name: str,
        outcome: str,
        duration_ms: float,
    ) -> None:
        self.kind = kind
        self.name = name
        self.outcome = outcome
        self.duration_ms = duration_ms


class CompositionEngine:
    """Run the configured stages in order and at most one adapter call."""

    def __init__(
        self,
        *,
        config: CompositionConfig,
        executor: AgentAdapter,
        strategy: OptimizationStrategy | None = None,
        transformations: Mapping[str, InputTransformation] | None = None,
        prompts: Mapping[str, PromptRenderer] | None = None,
        selector: ModelSelector | None = None,
        executors: Mapping[str, AgentAdapter] | None = None,
        model_registry: ModelRegistry | None = None,
        requirements: TaskRequirements | None = None,
        default_model_id: str | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._config = CompositionConfig.model_validate(config)
        self._executor = executor
        self._strategy = strategy
        self._transformations = dict(transformations or {})
        self._prompts = dict(prompts or {})
        self._selector = selector
        self._executors = dict(executors or {})
        if requirements is not None and model_registry is None:
            raise ValueError("model requirements need a model registry")
        self._registry = model_registry
        self._requirements = TaskRequirements.model_validate(
            requirements.model_dump() if requirements is not None else {}
        )
        self._default_model_id = default_model_id
        self._clock = time.perf_counter if clock is None else clock

    def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
        """Compose one case without mutating ``input_data``."""
        started = self._clock()
        records: list[_StageRecord] = []
        try:
            working = _isolated(input_data)
        except (ValueError, RecursionError):
            return self._finish(
                case_id,
                started=started,
                records=records,
                output=None,
                metrics_from=None,
                status="error",
                message="composition input is not valid JSON",
            )
        selected = self._executor
        model_id = self._default_model_id
        halted = False
        resolved_output: JsonValue | None = None
        for stage in self._config.stages:
            if halted:
                records.append(_record(stage.kind, stage.stage_id, "skipped", 0.0))
                continue
            if stage.kind == "resolve":
                outcome, output = self._resolve(stage.stage_id, working, records)
                if outcome == "resolved":
                    resolved_output = output
                    halted = True
                elif outcome == "error":
                    halted = True
            elif stage.kind == "transform":
                outcome, working = self._transform(stage.stage_id, working, records)
                halted = outcome == "error"
            elif stage.kind == "prompt":
                outcome, working = self._prompt(stage.stage_id, working, records)
                halted = outcome == "error"
            elif stage.kind == "model":
                outcome, chosen = self._model(stage.stage_id, working, records)
                if outcome == "applied" and chosen is not None:
                    selected = self._executors[chosen]
                    model_id = chosen
                else:
                    halted = True
            else:
                if not self._allows_model(model_id):
                    records.append(_record("execute", stage.stage_id, "error", 0.0))
                    break
                return self._run_executor(
                    case_id,
                    stage.stage_id,
                    working,
                    selected,
                    started=started,
                    records=records,
                )
        if resolved_output is not None:
            return self._finish(
                case_id,
                started=started,
                records=records,
                output=resolved_output,
                metrics_from="local",
                status="success",
                message=None,
            )
        return self._finish(
            case_id,
            started=started,
            records=records,
            output=None,
            metrics_from=None,
            status="error",
            message=_STAGE_FAILED,
        )

    def _resolve(
        self,
        stage_id: str,
        working: JsonValue,
        records: list[_StageRecord],
    ) -> tuple[StageOutcome, JsonValue | None]:
        started = self._clock()
        try:
            if self._strategy is None or self._strategy.strategy_id != stage_id:
                raise ValueError("resolve stage has no matching strategy")
            attempt = self._strategy.attempt(input_data=_isolated(working))
            if attempt.strategy_id != stage_id:
                raise ValueError("strategy attempt identifier differs from the stage")
            output = _isolated(attempt.output)
        except Exception:
            records.append(
                _record(
                    "resolve",
                    stage_id,
                    "error",
                    _elapsed(started, self._clock()),
                )
            )
            return "error", None
        elapsed = _elapsed(started, self._clock())
        if attempt.outcome == "resolved" and output is not None:
            records.append(_record("resolve", stage_id, "resolved", elapsed))
            return "resolved", output
        if attempt.outcome == "abstained" and output is None:
            records.append(_record("resolve", stage_id, "abstained", elapsed))
            return "abstained", None
        records.append(_record("resolve", stage_id, "error", elapsed))
        return "error", None

    def _transform(
        self,
        stage_id: str,
        working: JsonValue,
        records: list[_StageRecord],
    ) -> tuple[StageOutcome, JsonValue]:
        started = self._clock()
        transformation = self._transformations.get(stage_id)
        try:
            if transformation is None or transformation.transformation_id != stage_id:
                raise ValueError("transform stage has no matching transformation")
            attempt = transformation.attempt(input_data=_isolated(working))
            if attempt.transformation_id != stage_id:
                raise ValueError(
                    "transformation attempt identifier differs from the stage"
                )
            output = _isolated(attempt.output)
            observations = _isolated(attempt.observations)
            if observations is not None and not isinstance(observations, dict):
                raise ValueError("transformation observations must be an object")
        except Exception:
            records.append(
                _record(
                    "transform", stage_id, "error", _elapsed(started, self._clock())
                )
            )
            return "error", working
        elapsed = _elapsed(started, self._clock())
        if attempt.outcome == "transformed" and output is not None:
            records.append(_record("transform", stage_id, "applied", elapsed))
            _record_retention(records, stage_id, observations)
            return "applied", output
        if attempt.outcome == "preserved" and output is None:
            records.append(_record("transform", stage_id, "preserved", elapsed))
            _record_retention(records, stage_id, observations)
            return "preserved", working
        records.append(_record("transform", stage_id, "error", elapsed))
        return "error", working

    def _prompt(
        self,
        stage_id: str,
        working: JsonValue,
        records: list[_StageRecord],
    ) -> tuple[StageOutcome, JsonValue]:
        started = self._clock()
        prompt = self._prompts.get(stage_id)
        try:
            if prompt is None or prompt.prompt_id != stage_id:
                raise ValueError("prompt stage has no matching renderer")
            rendered = _isolated(prompt.render(input_data=_isolated(working)))
        except Exception:
            records.append(
                _record("prompt", stage_id, "error", _elapsed(started, self._clock()))
            )
            return "error", working
        records.append(
            _record("prompt", stage_id, "applied", _elapsed(started, self._clock()))
        )
        return "applied", rendered

    def _model(
        self,
        stage_id: str,
        working: JsonValue,
        records: list[_StageRecord],
    ) -> tuple[StageOutcome, str | None]:
        started = self._clock()
        try:
            if self._selector is None or self._selector.selector_id != stage_id:
                raise ValueError("model stage has no matching selector")
            choice = self._selector.select(input_data=_isolated(working))
            if not isinstance(choice, ModelChoice):
                raise ValueError("expected a ModelChoice")
        except Exception:
            records.append(
                _record("model", stage_id, "error", _elapsed(started, self._clock()))
            )
            return "error", None
        elapsed = _elapsed(started, self._clock())
        if (
            choice.outcome == "applied"
            and isinstance(choice.model_id, str)
            and choice.model_id in self._executors
            and self._allows_model(choice.model_id)
        ):
            records.append(_record("model", choice.model_id, "applied", elapsed))
            return "applied", choice.model_id
        outcome: StageOutcome = (
            "abstained"
            if choice.outcome == "abstained" and choice.model_id is None
            else "error"
        )
        records.append(_record("model", stage_id, outcome, elapsed))
        return outcome, None

    def _allows_model(self, model_id: str | None) -> bool:
        if self._registry is None:
            return True
        if model_id is None:
            return False
        try:
            profile = self._registry.get(model_id)
        except KeyError:
            return False
        return profile_meets(profile, self._requirements)

    def _run_executor(
        self,
        case_id: str,
        stage_id: str,
        working: JsonValue,
        executor: AgentAdapter,
        *,
        started: float,
        records: list[_StageRecord],
    ) -> ExecutionResult:
        stage_started = self._clock()
        try:
            raw = executor.execute(case_id=case_id, input_data=_isolated(working))
        except TimeoutError:
            records.append(
                _record(
                    "execute",
                    stage_id,
                    "error",
                    _elapsed(stage_started, self._clock()),
                )
            )
            return self._finish(
                case_id,
                started=started,
                records=records,
                output=None,
                metrics_from=None,
                status="timeout",
                message=_EXECUTION_TIMED_OUT,
            )
        except Exception:
            records.append(
                _record(
                    "execute",
                    stage_id,
                    "error",
                    _elapsed(stage_started, self._clock()),
                )
            )
            return self._finish(
                case_id,
                started=started,
                records=records,
                output=None,
                metrics_from=None,
                status="error",
                message=_EXECUTION_FAILED,
            )
        try:
            if not isinstance(raw, ExecutionResult):
                raise ValueError("expected an ExecutionResult")
            raw = ExecutionResult.model_validate(raw)
        except Exception:
            records.append(
                _record(
                    "execute", stage_id, "error", _elapsed(stage_started, self._clock())
                )
            )
            return self._finish(
                case_id,
                started=started,
                records=records,
                output=None,
                metrics_from=None,
                status="error",
                message=_INVALID_EXECUTION,
            )
        if raw.case_id != case_id:
            records.append(
                _record(
                    "execute",
                    stage_id,
                    "error",
                    _elapsed(stage_started, self._clock()),
                )
            )
            return self._finish(
                case_id,
                started=started,
                records=records,
                output=None,
                metrics_from=None,
                status="error",
                message=_CASE_MISMATCH,
            )
        records.append(
            _record(
                "execute",
                stage_id,
                "applied" if raw.status == "success" else "error",
                _elapsed(stage_started, self._clock()),
            )
        )
        return self._finish(
            case_id,
            started=started,
            records=records,
            output=raw.output,
            metrics_from=raw,
            status=raw.status,
            message=raw.error_message,
            downstream_trace=raw.trace,
        )

    def _finish(
        self,
        case_id: str,
        *,
        started: float,
        records: list[_StageRecord],
        output: JsonValue | None,
        metrics_from: ExecutionResult | str | None,
        status: ExecutionStatus,
        message: str | None,
        downstream_trace: ExecutionTrace | None = None,
    ) -> ExecutionResult:
        total = _elapsed(started, self._clock())
        if metrics_from == "local":
            metrics = MetricResult(
                latency_ms=total,
                input_tokens=0,
                output_tokens=0,
                cost_usd=Decimal(0),
                tool_calls=0,
                model_calls=0,
            )
        elif isinstance(metrics_from, ExecutionResult):
            metrics = MetricResult(
                latency_ms=total,
                input_tokens=metrics_from.metrics.input_tokens,
                output_tokens=metrics_from.metrics.output_tokens,
                cost_usd=metrics_from.metrics.cost_usd,
                tool_calls=metrics_from.metrics.tool_calls,
                model_calls=metrics_from.metrics.model_calls,
            )
        else:
            metrics = MetricResult(latency_ms=total)
        events = [
            TraceEvent(
                sequence=index,
                event_type=record.kind,
                name=record.name,
                duration_ms=record.duration_ms,
                status=record.outcome,
            )
            for index, record in enumerate(records, start=1)
        ]
        if downstream_trace is not None:
            next_sequence = len(events) + 1
            for offset, event in enumerate(downstream_trace.events):
                events.append(
                    TraceEvent(
                        sequence=next_sequence + offset,
                        event_type=event.event_type,
                        name=event.name,
                        duration_ms=event.duration_ms,
                        status=event.status,
                    )
                )
        return ExecutionResult(
            case_id=case_id,
            status=status,
            output=output,
            metrics=metrics,
            trace=ExecutionTrace(events=tuple(events)),
            error_message=None if status == "success" else message,
        )


def _record(kind: str, name: str, outcome: str, duration_ms: float) -> _StageRecord:
    return _StageRecord(kind=kind, name=name, outcome=outcome, duration_ms=duration_ms)


def _record_retention(
    records: list[_StageRecord],
    stage_id: str,
    observations: dict[str, JsonValue] | None,
) -> None:
    if not observations:
        return
    retained = observations.get("retained_chars")
    source = observations.get("source_chars")
    if isinstance(retained, bool) or isinstance(source, bool):
        return
    if (
        isinstance(retained, int)
        and isinstance(source, int)
        and 0 <= retained <= source
    ):
        records.append(
            _record("context_retention", stage_id, f"{retained}/{source}", 0.0)
        )


def _isolated(value: JsonValue) -> JsonValue:
    return _JSON.validate_python(value)


def _elapsed(started: float, finished: float) -> float:
    return max(0.0, (finished - started) * 1000.0)
