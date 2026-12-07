from pathlib import Path

import pytest

from agent_optimizer_lab.composition.contract import CompositionConfig
from agent_optimizer_lab.composition.engine import CompositionEngine, ModelChoice
from agent_optimizer_lab.contracts import (
    ExecutionResult,
    ExecutionTrace,
    JsonValue,
    MetricResult,
    TraceEvent,
)
from agent_optimizer_lab.routing.contract import ModelProfile, TaskRequirements
from agent_optimizer_lab.routing.registry import ModelRegistry
from agent_optimizer_lab.strategies.contract import StrategyAttempt
from agent_optimizer_lab.transforms.contract import TransformationAttempt


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        self.value += 0.01
        return self.value


class _Strategy:
    strategy_id = "local-resolver"

    def __init__(self, outcome: str) -> None:
        self._outcome = outcome

    def attempt(self, *, input_data: JsonValue) -> StrategyAttempt:
        if self._outcome == "boom":
            raise RuntimeError("strategy failed")
        if self._outcome == "resolved":
            return StrategyAttempt(
                strategy_id=self.strategy_id,
                outcome="resolved",
                reason="known-pattern",
                output={"answer": "A"},
            )
        if self._outcome == "abstained":
            return StrategyAttempt(
                strategy_id=self.strategy_id,
                outcome="abstained",
                reason="not-applicable",
            )
        return StrategyAttempt(
            strategy_id=self.strategy_id,
            outcome="error",
            reason="bad-input",
        )


class _Transform:
    def __init__(self, stage_id: str, outcome: str) -> None:
        self.transformation_id = stage_id
        self._outcome = outcome
        self.seen: JsonValue | None = None

    def attempt(self, *, input_data: JsonValue) -> TransformationAttempt:
        self.seen = input_data
        if self._outcome == "boom":
            raise RuntimeError("transform failed")
        if self._outcome == "transformed":
            assert isinstance(input_data, dict)
            output = dict(input_data)
            output["context"] = "kept"
            return TransformationAttempt(
                transformation_id=self.transformation_id,
                outcome="transformed",
                reason="selected",
                output=output,
                observations={"retained_chars": 4, "source_chars": 10},
            )
        if self._outcome == "preserved":
            return TransformationAttempt(
                transformation_id=self.transformation_id,
                outcome="preserved",
                reason="unchanged",
            )
        return TransformationAttempt(
            transformation_id=self.transformation_id,
            outcome="error",
            reason="bad-transform",
        )


class _Prompt:
    prompt_id = "baseline"

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def render(self, *, input_data: JsonValue) -> JsonValue:
        if self.fail:
            raise RuntimeError("prompt failed")
        assert isinstance(input_data, dict)
        rendered = dict(input_data)
        rendered["prompt"] = "Answer with the JSON object."
        return rendered


class _Selector:
    selector_id = "fixed-selector"

    def __init__(self, model_id: str | None) -> None:
        self._model_id = model_id

    def select(self, *, input_data: JsonValue) -> ModelChoice:
        del input_data
        if self._model_id is None:
            return ModelChoice(outcome="abstained", reason="no-model")
        return ModelChoice(
            outcome="applied", reason="configured", model_id=self._model_id
        )


class _Executor:
    def __init__(self) -> None:
        self.calls: list[JsonValue] = []

    def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
        self.calls.append(input_data)
        return ExecutionResult(
            case_id=case_id,
            status="success",
            output={"answer": "B"},
            metrics=MetricResult(
                latency_ms=5,
                input_tokens=10,
                output_tokens=2,
                cost_usd="0.01",
                tool_calls=0,
                model_calls=1,
            ),
            trace=ExecutionTrace(
                events=(
                    TraceEvent(
                        sequence=1,
                        event_type="provider",
                        name="response",
                        duration_ms=5,
                        status="success",
                    ),
                )
            ),
        )


def _config(*kinds: tuple[str, str]) -> CompositionConfig:
    return CompositionConfig(
        composition_id="test",
        stages=tuple({"stage_id": stage_id, "kind": kind} for stage_id, kind in kinds),
    )


def test_stages_follow_configuration_and_tokens_are_not_doubled() -> None:
    first = _Transform("context", "transformed")
    second = _Transform("later", "preserved")
    executor = _Executor()
    engine = CompositionEngine(
        config=_config(
            ("context", "transform"),
            ("later", "transform"),
            ("baseline", "prompt"),
            ("execute", "execute"),
        ),
        executor=executor,
        transformations={"context": first, "later": second},
        prompts={"baseline": _Prompt()},
        clock=_Clock(),
    )
    original = {"question": "Where?", "context": "full text"}
    result = engine.execute(case_id="case-1", input_data=original)
    assert original == {"question": "Where?", "context": "full text"}
    assert result.status == "success"
    assert result.metrics.input_tokens == 10
    assert result.metrics.output_tokens == 2
    assert result.metrics.model_calls == 1
    assert result.metrics.latency_ms != 5
    assert executor.calls[0]["context"] == "kept"
    assert executor.calls[0]["prompt"] == "Answer with the JSON object."
    assert result.trace is not None
    assert [event.status for event in result.trace.events[:4]] == [
        "applied",
        "4/10",
        "preserved",
        "applied",
    ]
    assert result.trace.events[4].status == "applied"
    assert result.trace.events[5].event_type == "provider"


def test_resolution_short_circuits_before_execution() -> None:
    executor = _Executor()
    engine = CompositionEngine(
        config=_config(("local-resolver", "resolve"), ("execute", "execute")),
        executor=executor,
        strategy=_Strategy("resolved"),
        clock=_Clock(),
    )
    result = engine.execute(case_id="case-1", input_data={"question": "Q"})
    assert result.output == {"answer": "A"}
    assert result.metrics.model_calls == 0
    assert result.metrics.input_tokens == 0
    assert executor.calls == []
    assert result.trace is not None
    assert [event.status for event in result.trace.events] == ["resolved", "skipped"]


def test_stage_error_preserves_input_and_skips_execution() -> None:
    executor = _Executor()
    source = {"context": "unchanged"}
    engine = CompositionEngine(
        config=_config(("context", "transform"), ("execute", "execute")),
        executor=executor,
        transformations={"context": _Transform("context", "error")},
        clock=_Clock(),
    )
    result = engine.execute(case_id="case-1", input_data=source)
    assert result.status == "error"
    assert result.metrics.input_tokens is None
    assert executor.calls == []
    assert source == {"context": "unchanged"}
    assert result.trace is not None
    assert [event.status for event in result.trace.events] == ["error", "skipped"]


def test_model_abstention_does_not_dispatch(tmp_path: Path) -> None:
    del tmp_path
    executor = _Executor()
    other = _Executor()
    engine = CompositionEngine(
        config=_config(("fixed-selector", "model"), ("execute", "execute")),
        executor=executor,
        selector=_Selector(None),
        executors={"economical": other},
        clock=_Clock(),
    )
    result = engine.execute(case_id="case-1", input_data={"question": "Q"})
    assert result.status == "error"
    assert executor.calls == []
    assert other.calls == []


def test_selected_model_is_used_once() -> None:
    fallback = _Executor()
    selected = _Executor()
    engine = CompositionEngine(
        config=_config(("fixed-selector", "model"), ("execute", "execute")),
        executor=fallback,
        selector=_Selector("economical"),
        executors={"economical": selected},
        clock=_Clock(),
    )
    result = engine.execute(case_id="case-1", input_data={"question": "Q"})
    assert result.status == "success"
    assert fallback.calls == []
    assert len(selected.calls) == 1
    assert result.metrics.model_calls == 1


def test_prompt_failure_does_not_dispatch() -> None:
    executor = _Executor()
    engine = CompositionEngine(
        config=_config(("baseline", "prompt"), ("execute", "execute")),
        executor=executor,
        prompts={"baseline": _Prompt(fail=True)},
        clock=_Clock(),
    )
    result = engine.execute(case_id="case-1", input_data={"question": "Q"})
    assert result.status == "error"
    assert executor.calls == []


def test_configuration_rejects_duplicate_or_misordered_execution() -> None:
    with pytest.raises(ValueError, match="unique"):
        _config(("execute", "execute"), ("execute", "transform"))
    with pytest.raises(ValueError, match="last"):
        CompositionConfig(
            composition_id="bad",
            stages=(
                {"stage_id": "execute", "kind": "execute"},
                {"stage_id": "context", "kind": "transform"},
            ),
        )


def test_invalid_renderer_output_is_traced_without_dispatch() -> None:
    class InvalidPrompt:
        prompt_id = "invalid"

        def render(self, *, input_data: JsonValue) -> JsonValue:
            del input_data
            return {"bad": float("nan")}

    executor = _Executor()
    result = CompositionEngine(
        config=_config(("invalid", "prompt"), ("dispatch", "execute")),
        prompts={"invalid": InvalidPrompt()},
        executor=executor,
    ).execute(case_id="case-1", input_data={"question": "Q"})
    assert result.status == "error"
    assert executor.calls == []
    assert result.trace is not None
    assert [(event.name, event.status) for event in result.trace.events] == [
        ("invalid", "error"),
        ("dispatch", "skipped"),
    ]


def test_invalid_configuration_and_resolver_identity_are_rejected() -> None:
    config = _config(("actual", "resolve"), ("dispatch", "execute"))
    executor = _Executor()
    with pytest.raises(ValueError, match="last"):
        CompositionEngine(
            config=config.model_copy(update={"stages": config.stages[::-1]}),
            executor=executor,
        )
    result = CompositionEngine(
        config=config, executor=executor, strategy=_Strategy("resolved")
    ).execute(case_id="case-1", input_data={})
    assert result.status == "error"
    assert result.trace is not None
    assert result.trace.events[0].name == "actual"
    assert executor.calls == []


def test_profile_requirements_gate_model_selection() -> None:
    profile = ModelProfile.model_validate(
        {
            "model_id": "economical",
            "provider_id": "fixture",
            "capabilities": {
                "text_input": True,
                "text_output": True,
                "structured_output": True,
                "max_context_tokens": 128,
                "tool_calling": False,
                "reasoning": False,
                "modalities": ["text"],
            },
            "pricing": {
                "input_per_million": "1",
                "cached_input_per_million": "1",
                "cache_write_per_million": "1",
                "output_per_million": "1",
                "price_origin": "offline-fixture",
            },
            "availability": {"eligible": True},
        }
    )
    selected = _Executor()
    default = _Executor()
    result = CompositionEngine(
        config=_config(("fixed-selector", "model"), ("dispatch", "execute")),
        selector=_Selector("economical"),
        executor=default,
        executors={"economical": selected},
        model_registry=ModelRegistry((profile,)),
        requirements=TaskRequirements(tool_calling=True),
    ).execute(case_id="case-1", input_data={})
    assert result.status == "error"
    assert not selected.calls and not default.calls
    assert result.trace is not None
    assert [event.status for event in result.trace.events] == ["error", "skipped"]


@pytest.mark.parametrize("failure", ["invalid", "timeout", "returned-error", "none"])
def test_executor_boundary_preserves_tool_metrics_and_result_status(
    failure: str,
) -> None:
    class ToolAdapter:
        def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
            del input_data
            if failure == "invalid":
                return ExecutionResult.model_construct(
                    case_id=case_id, status="success"
                )
            if failure == "timeout":
                raise TimeoutError
            return ExecutionResult(
                case_id=case_id,
                status="error" if failure == "returned-error" else "success",
                error_message="tool failed" if failure == "returned-error" else None,
                metrics=MetricResult(model_calls=2, tool_calls=1, input_tokens=13),
                trace=ExecutionTrace(
                    events=(TraceEvent(sequence=4, event_type="tool", name="mock"),)
                ),
            )

    result = CompositionEngine(
        config=_config(("dispatch", "execute")), executor=ToolAdapter(), clock=_Clock()
    ).execute(case_id="case-1", input_data={})
    assert result.trace is not None
    event = result.trace.events[0]
    assert (event.event_type, event.name) == ("execute", "dispatch")
    assert event.status == ("applied" if failure == "none" else "error")
    if failure in {"none", "returned-error"}:
        assert result.metrics.model_calls == 2
        assert result.metrics.tool_calls == 1
        assert result.metrics.input_tokens == 13
        assert result.trace.events[1].sequence == 2
        assert result.trace.events[1].event_type == "tool"
        assert result.status == ("success" if failure == "none" else "error")
    else:
        assert result.metrics.model_calls is None
        assert result.status == ("timeout" if failure == "timeout" else "error")
