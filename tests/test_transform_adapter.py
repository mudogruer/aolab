"""The transforming adapter is tested with fakes, not a provider client."""

import json
from decimal import Decimal

from agent_optimizer_lab.contracts import (
    ExecutionResult,
    ExecutionTrace,
    MetricResult,
    TraceEvent,
)
from agent_optimizer_lab.transforms.adapter import TransformingExecutionAdapter
from agent_optimizer_lab.transforms.contract import TransformationAttempt


class _Clock:
    def __init__(self, values: list[float]) -> None:
        self._values = values
        self._index = 0

    def __call__(self) -> float:
        value = self._values[self._index]
        self._index += 1
        return value


class _Downstream:
    def __init__(self, result: ExecutionResult | Exception) -> None:
        self.result = result
        self.calls: list[dict] = []

    def execute(self, *, case_id: str, input_data: object) -> ExecutionResult:
        self.calls.append({"case_id": case_id, "input_data": input_data})
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class _Transformation:
    def __init__(self, attempt: TransformationAttempt | Exception) -> None:
        self.attempt_value = attempt
        self.seen: list[object] = []

    @property
    def transformation_id(self) -> str:
        return "fake-transform"

    def attempt(self, *, input_data: object) -> TransformationAttempt:
        self.seen.append(input_data)
        if isinstance(self.attempt_value, Exception):
            raise self.attempt_value
        return self.attempt_value


def _result(case_id: str = "case-1") -> ExecutionResult:
    return ExecutionResult(
        case_id=case_id,
        status="success",
        output={"answer": "kept"},
        metrics=MetricResult(
            latency_ms=4.0,
            input_tokens=None,
            output_tokens=2,
            cost_usd=Decimal("0.25"),
            tool_calls=0,
            model_calls=1,
        ),
        trace=ExecutionTrace(
            events=(
                TraceEvent(
                    sequence=1,
                    event_type="provider",
                    name="responses",
                    status="completed",
                ),
            )
        ),
    )


def _run(
    attempt: TransformationAttempt | Exception,
    downstream: ExecutionResult | Exception,
    clock: list[float] | None = None,
    payload: dict | None = None,
) -> tuple[ExecutionResult, _Downstream, dict]:
    original = payload if payload is not None else {"question": "q", "nested": [1]}
    snapshot = json.loads(json.dumps(original))
    adapter = TransformingExecutionAdapter(
        transformation=_Transformation(attempt),
        downstream=_Downstream(downstream),
        clock=_Clock(clock or [0.0, 0.125, 0.25, 0.5]),
    )
    result = adapter.execute(case_id="case-1", input_data=original)
    assert original == snapshot
    sink = adapter._downstream
    assert isinstance(sink, _Downstream)
    return result, sink, original


def test_transformed_and_preserved_each_call_downstream_once() -> None:
    transformed, transformed_sink, original = _run(
        TransformationAttempt(
            transformation_id="fake-transform",
            outcome="transformed",
            reason="scope-selected",
            output={"question": "q", "documents": [{"document_id": "DOC-1"}]},
            observations={
                "original_document_count": 2,
                "retained_document_count": 1,
                "removed_document_count": 1,
                "original_context_characters": 20,
                "retained_context_characters": 8,
                "selected_document_ids": ["DOC-1"],
                "removed_document_ids": ["DOC-2"],
            },
        ),
        _result(),
    )
    preserved, preserved_sink, _original = _run(
        TransformationAttempt(
            transformation_id="fake-transform",
            outcome="preserved",
            reason="multiple-scope",
        ),
        _result(),
    )

    assert len(transformed_sink.calls) == 1
    assert transformed_sink.calls[0]["input_data"]["documents"] == [
        {"document_id": "DOC-1"}
    ]
    assert transformed_sink.calls[0]["input_data"] is not original
    assert len(preserved_sink.calls) == 1
    assert preserved_sink.calls[0]["input_data"] == original
    assert preserved_sink.calls[0]["input_data"] is not original
    assert transformed.metrics.model_calls == 1
    assert transformed.metrics.input_tokens is None
    assert transformed.metrics.output_tokens == 2
    assert transformed.metrics.cost_usd == Decimal("0.25")
    assert transformed.metrics.tool_calls == 0
    assert transformed.metrics.latency_ms == 500.0
    kinds = [event.event_type for event in transformed.trace.events]
    assert kinds[:3] == [
        "transformation",
        "transformation_reason",
        "downstream_invocation",
    ]
    assert "provider" in kinds
    assert transformed.trace.events[0].duration_ms == 125.0
    assert transformed.trace.events[2].duration_ms == 250.0
    assert transformed.trace.events[2].status == "1"
    retained = [
        event.name
        for event in transformed.trace.events
        if event.event_type == "context_document" and event.status == "retained"
    ]
    removed = [
        event.name
        for event in transformed.trace.events
        if event.event_type == "context_document" and event.status == "removed"
    ]
    assert retained == ["DOC-1"]
    assert removed == ["DOC-2"]
    assert preserved.status == "success"


def test_errors_do_not_call_downstream_or_invent_usage() -> None:
    cases = [
        TransformationAttempt(
            transformation_id="fake-transform",
            outcome="error",
            reason="internal-failure",
        ),
        RuntimeError("boom"),
        object(),
    ]
    for attempt in cases:
        result, sink, _original = _run(attempt, _result())
        assert sink.calls == []
        assert result.status == "error"
        assert result.error_message == "input transformation failed"
        assert result.metrics.input_tokens is None
        assert result.metrics.model_calls is None
        assert result.metrics.latency_ms == 125.0
        assert result.trace.events[2].status == "0"


def test_downstream_timeout_mismatch_and_invalid_result() -> None:
    timeout, timeout_sink, _original = _run(
        TransformationAttempt(
            transformation_id="fake-transform",
            outcome="preserved",
            reason="scope-unspecified",
        ),
        TimeoutError(),
    )
    mismatch, _mismatch_sink, _original = _run(
        TransformationAttempt(
            transformation_id="fake-transform",
            outcome="preserved",
            reason="scope-unspecified",
        ),
        _result("other-case"),
    )
    invalid, _invalid_sink, _original = _run(
        TransformationAttempt(
            transformation_id="fake-transform",
            outcome="transformed",
            reason="scope-selected",
            output={"ok": True},
        ),
        "not-a-result",
    )

    assert timeout.status == "timeout"
    assert timeout.error_message == "downstream adapter timed out"
    assert len(timeout_sink.calls) == 1
    assert timeout.metrics.input_tokens is None
    assert mismatch.status == "error"
    assert mismatch.error_message == "downstream adapter returned a mismatched case_id"
    assert mismatch.metrics.model_calls == 1
    assert mismatch.metrics.input_tokens is None
    assert invalid.status == "error"
    assert invalid.error_message == "downstream execution failed"
    assert invalid.metrics.model_calls is None


def test_malformed_outcomes_do_not_call_downstream() -> None:
    preserved = TransformationAttempt(
        transformation_id="fake-transform",
        outcome="preserved",
        reason="scope-unspecified",
        output={"question": "partial"},
    )
    transformed = TransformationAttempt(
        transformation_id="fake-transform",
        outcome="transformed",
        reason="scope-selected",
        output=None,
    )

    for attempt, reason in (
        (preserved, "partial-output-rejected"),
        (transformed, "transformed-output-invalid"),
    ):
        result, sink, _original = _run(attempt, _result())
        assert sink.calls == []
        assert result.status == "error"
        assert result.error_message == "input transformation failed"
        assert result.metrics.model_calls is None
        assert result.trace.events[1].name == reason
        assert result.trace.events[2].status == "0"


def test_downstream_runtime_error_is_not_a_second_provider_call() -> None:
    result, sink, _original = _run(
        TransformationAttempt(
            transformation_id="fake-transform",
            outcome="transformed",
            reason="scope-selected",
            output={"question": "q", "documents": [{"text": "alpha"}]},
        ),
        RuntimeError("boom"),
    )

    assert len(sink.calls) == 1
    assert result.status == "error"
    assert result.error_message == "downstream execution failed"
    assert result.metrics.model_calls is None
    assert result.metrics.input_tokens is None
    assert result.trace.events[2].status == "1"


def test_returned_downstream_error_keeps_its_measurements() -> None:
    downstream = ExecutionResult(
        case_id="case-1",
        status="error",
        output=None,
        error_message="model failed",
        metrics=MetricResult(model_calls=1, input_tokens=None, output_tokens=2),
    )

    result, sink, _original = _run(
        TransformationAttempt(
            transformation_id="fake-transform",
            outcome="preserved",
            reason="scope-unspecified",
        ),
        downstream,
    )

    assert len(sink.calls) == 1
    assert result.status == "error"
    assert result.error_message == "model failed"
    assert result.metrics.model_calls == 1
    assert result.metrics.input_tokens is None
    assert result.trace.events[2].status == "1"


def test_nested_mutation_of_a_transformed_input_stays_local() -> None:
    payload = {"question": "q", "documents": [{"text": "alpha"}]}
    produced = {"question": "q", "documents": [{"text": "alpha"}]}

    class _Mutating:
        def execute(self, *, case_id: str, input_data: dict) -> ExecutionResult:
            del case_id
            input_data["documents"][0]["text"] = "changed"
            input_data["documents"].append({"text": "extra"})
            return _result()

    original = json.loads(json.dumps(payload))
    attempt = TransformationAttempt(
        transformation_id="fake-transform",
        outcome="transformed",
        reason="scope-selected",
        output=produced,
    )
    adapter = TransformingExecutionAdapter(
        transformation=_Transformation(attempt),
        downstream=_Mutating(),
        clock=_Clock([0.0, 0.125, 0.25, 0.5]),
    )

    adapter.execute(case_id="case-1", input_data=payload)

    assert payload == original
    assert produced == {"question": "q", "documents": [{"text": "alpha"}]}


def test_nested_downstream_mutation_does_not_change_the_caller() -> None:
    payload = {"question": "q", "rows": [{"text": "alpha"}]}

    class _Mutating:
        def execute(self, *, case_id: str, input_data: dict) -> ExecutionResult:
            del case_id
            input_data["rows"].append({"text": "extra"})
            input_data["rows"][0]["text"] = "changed"
            return _result()

    original = json.loads(json.dumps(payload))
    adapter = TransformingExecutionAdapter(
        transformation=_Transformation(
            TransformationAttempt(
                transformation_id="fake-transform",
                outcome="preserved",
                reason="multiple-scope",
            )
        ),
        downstream=_Mutating(),
        clock=_Clock([0.0, 0.001, 0.002, 0.003]),
    )

    adapter.execute(case_id="case-1", input_data=payload)

    assert payload == original
