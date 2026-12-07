"""Structural tests for the agent adapter protocol.

The doubles in this module are synthetic. They do not call a network or an
external service.
"""

import inspect

import agent_optimizer_lab
from agent_optimizer_lab import AgentAdapter
from agent_optimizer_lab.adapters import AgentAdapter as AdapterProtocol
from agent_optimizer_lab.contracts import (
    ExecutionResult,
    ExecutionTrace,
    JsonValue,
    MetricResult,
    TraceEvent,
)


class EchoAdapter:
    """Returns the supplied input, with synthetic metrics and a trace."""

    def execute(
        self,
        *,
        case_id: str,
        input_data: JsonValue,
    ) -> ExecutionResult:
        """Record the call and return a successful execution."""
        self.last_case_id = case_id
        self.last_input = input_data
        return ExecutionResult(
            case_id=case_id,
            status="success",
            output=input_data,
            metrics=MetricResult(
                latency_ms=5,
                input_tokens=2,
                output_tokens=1,
                tool_calls=0,
                model_calls=1,
            ),
            trace=ExecutionTrace(
                events=(
                    TraceEvent(sequence=0, event_type="start", name="run"),
                    TraceEvent(
                        sequence=1,
                        event_type="model",
                        name="respond",
                        duration_ms=5,
                    ),
                )
            ),
        )


class FailingAdapter:
    """Returns an execution error without an evaluation verdict."""

    def execute(
        self,
        *,
        case_id: str,
        input_data: JsonValue,
    ) -> ExecutionResult:
        """Record the call and return a failed execution."""
        self.last_case_id = case_id
        self.last_input = input_data
        return ExecutionResult(
            case_id=case_id,
            status="error",
            output=None,
            metrics=MetricResult(),
            trace=None,
            error_message="synthetic failure",
        )


def _invoke(
    adapter: AgentAdapter,
    *,
    case_id: str,
    input_data: JsonValue,
) -> ExecutionResult:
    return adapter.execute(case_id=case_id, input_data=input_data)


def test_compatible_adapter_does_not_inherit_protocol() -> None:
    assert AgentAdapter not in EchoAdapter.__mro__
    assert AgentAdapter not in FailingAdapter.__mro__


def test_adapter_receives_only_case_id_and_input_data() -> None:
    parameters = inspect.signature(EchoAdapter.execute).parameters

    assert list(parameters) == ["self", "case_id", "input_data"]
    assert parameters["case_id"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["input_data"].kind is inspect.Parameter.KEYWORD_ONLY
    protocol_parameters = inspect.signature(AdapterProtocol.execute).parameters
    assert list(protocol_parameters) == ["self", "case_id", "input_data"]


def test_echo_adapter_returns_execution_result_with_metrics_and_trace() -> None:
    adapter = EchoAdapter()
    result = _invoke(adapter, case_id="case-1", input_data={"label": "sample-input"})

    assert isinstance(result, ExecutionResult)
    assert result.case_id == "case-1"
    assert result.status == "success"
    assert result.output == {"label": "sample-input"}
    assert adapter.last_case_id == "case-1"
    assert adapter.last_input == {"label": "sample-input"}
    assert result.metrics.input_tokens == 2
    assert result.metrics.model_calls == 1
    assert result.trace is not None
    assert [event.name for event in result.trace.events] == ["run", "respond"]
    assert not hasattr(result, "passed")


def test_different_adapters_share_the_typed_interface() -> None:
    adapters: list[AgentAdapter] = [EchoAdapter(), FailingAdapter()]
    results = [
        _invoke(adapter, case_id="case-2", input_data=["sample-input"])
        for adapter in adapters
    ]

    assert results[0].status == "success"
    assert results[0].output == ["sample-input"]
    assert results[1].status == "error"
    assert results[1].error_message == "synthetic failure"
    assert results[1].output is None
    assert not hasattr(results[1], "passed")


def test_adapter_is_exported_from_the_package() -> None:
    assert agent_optimizer_lab.AgentAdapter is AgentAdapter
    assert "AgentAdapter" in agent_optimizer_lab.__all__
