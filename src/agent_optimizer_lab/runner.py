"""Sequential benchmark runner.

The runner connects an ``AgentAdapter`` to an ``Evaluator``. It revalidates
data at each boundary and copies JSON values before handing them to either
component. Copying stops those components from changing the runner's own
snapshots. It is not process isolation or a security sandbox.

A caught ``TimeoutError`` is recorded as ``status="timeout"``. This runner
does not enforce a time limit. ``KeyboardInterrupt`` and ``SystemExit`` are
not caught.

Invalid benchmark input and duplicate case IDs are caller errors. They are
raised before any adapter call. Adapter and evaluator failures become
per-case results so a later case can still run.

Generated error text is a fixed phrase. It does not include exception text,
credentials, or task payloads.

An ordinary exception while checking, serializing, or copying a returned
execution or verdict becomes that case's invalid-result error. Invalid
benchmark input still raises before the adapter runs. The handlers do not
cover the rest of the runner.
"""

import copy
from collections.abc import Sequence

from agent_optimizer_lab.adapters import AgentAdapter
from agent_optimizer_lab.contracts import (
    BenchmarkCase,
    CaseRunResult,
    EvaluationResult,
    ExecutionResult,
    ExecutionStatus,
    JsonValue,
    MetricResult,
)
from agent_optimizer_lab.evaluators import Evaluator

_ADAPTER_FAILED = "adapter execution failed"
_ADAPTER_TIMED_OUT = "adapter timed out"
_ADAPTER_INVALID = "adapter returned an invalid execution result"
_ADAPTER_CASE_MISMATCH = "adapter returned a mismatched case_id"
_EVALUATOR_FAILED = "evaluator failed"
_EVALUATOR_INVALID = "evaluator returned an invalid result"
_EVALUATOR_CASE_MISMATCH = "evaluator returned a mismatched case_id"


class BenchmarkRunner:
    """Run benchmark cases one at a time through an adapter and an evaluator."""

    def __init__(self, adapter: AgentAdapter, evaluator: Evaluator) -> None:
        """Store the collaborators that perform execution and scoring."""
        self._adapter = adapter
        self._evaluator = evaluator

    def run_case(self, case: BenchmarkCase) -> CaseRunResult:
        """Validate one case, execute it, and evaluate it when the run succeeded."""
        return self._run_prepared(_snapshot_case(case))

    def run(self, cases: Sequence[BenchmarkCase]) -> tuple[CaseRunResult, ...]:
        """Validate the batch, then run each case in order.

        An empty batch returns an empty tuple. Duplicate case IDs and invalid
        cases raise before the adapter is called.
        """
        prepared = tuple(_snapshot_case(case) for case in cases)
        seen: set[str] = set()
        for case in prepared:
            if case.case_id in seen:
                raise ValueError("duplicate case_id in benchmark batch")
            seen.add(case.case_id)
        return tuple(self._run_prepared(case) for case in prepared)

    def _run_prepared(self, case: BenchmarkCase) -> CaseRunResult:
        execution = self._execute(case)
        if execution.status != "success":
            return CaseRunResult(execution=execution)
        return self._evaluate(case, execution)

    def _execute(self, case: BenchmarkCase) -> ExecutionResult:
        agent_input = _copy_json(case.input)
        try:
            raw = self._adapter.execute(case_id=case.case_id, input_data=agent_input)
        except TimeoutError:
            return _failed_execution(case.case_id, "timeout", _ADAPTER_TIMED_OUT)
        except Exception:
            return _failed_execution(case.case_id, "error", _ADAPTER_FAILED)
        if not isinstance(raw, ExecutionResult):
            return _failed_execution(case.case_id, "error", _ADAPTER_INVALID)
        try:
            validated = ExecutionResult.model_validate(raw)
            if validated.case_id != case.case_id:
                return _failed_execution(
                    case.case_id,
                    "error",
                    _ADAPTER_CASE_MISMATCH,
                )
            snapshot = copy.deepcopy(validated.model_dump())
            return ExecutionResult.model_validate(snapshot)
        except Exception:
            return _failed_execution(case.case_id, "error", _ADAPTER_INVALID)

    def _evaluate(
        self,
        case: BenchmarkCase,
        execution: ExecutionResult,
    ) -> CaseRunResult:
        case_copy = _snapshot_case(case)
        execution_copy = ExecutionResult.model_validate(
            copy.deepcopy(execution.model_dump())
        )
        try:
            raw = self._evaluator.evaluate(case=case_copy, execution=execution_copy)
        except Exception:
            return CaseRunResult(
                execution=execution,
                evaluation_error=_EVALUATOR_FAILED,
            )
        if not isinstance(raw, EvaluationResult):
            return CaseRunResult(
                execution=execution,
                evaluation_error=_EVALUATOR_INVALID,
            )
        try:
            validated = EvaluationResult.model_validate(raw)
            if validated.case_id != execution.case_id:
                return CaseRunResult(
                    execution=execution,
                    evaluation_error=_EVALUATOR_CASE_MISMATCH,
                )
            verdict = EvaluationResult.model_validate(
                copy.deepcopy(validated.model_dump())
            )
        except Exception:
            return CaseRunResult(
                execution=execution,
                evaluation_error=_EVALUATOR_INVALID,
            )
        return CaseRunResult(execution=execution, evaluation=verdict)


def _snapshot_case(case: BenchmarkCase) -> BenchmarkCase:
    return BenchmarkCase.model_validate(copy.deepcopy(case.model_dump()))


def _copy_json(value: JsonValue) -> JsonValue:
    return copy.deepcopy(value)


def _failed_execution(
    case_id: str,
    status: ExecutionStatus,
    message: str,
) -> ExecutionResult:
    return ExecutionResult(
        case_id=case_id,
        status=status,
        output=None,
        metrics=MetricResult(),
        trace=None,
        error_message=message,
    )
