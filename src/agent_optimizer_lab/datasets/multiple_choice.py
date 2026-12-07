"""Exact scoring for one explicit multiple-choice JSON object.

This scorer does not search free text. The official LongBench v2 evaluator
looks for ``The correct answer is`` and can leave the prediction empty.
"""

from agent_optimizer_lab.contracts import (
    BenchmarkCase,
    EvaluationResult,
    ExecutionResult,
    JsonValue,
)
from agent_optimizer_lab.evaluators import ExactMatchEvaluator

_CHOICES = frozenset({"A", "B", "C", "D"})
_EXACT = ExactMatchEvaluator()


def _choice_object(value: JsonValue) -> str | None:
    if not isinstance(value, dict) or set(value) != {"answer"}:
        return None
    answer = value.get("answer")
    if not isinstance(answer, str) or answer not in _CHOICES:
        return None
    return answer


class MultipleChoiceEvaluator:
    """Pass only ``{"answer": "A"|"B"|"C"|"D"}`` when it matches exactly."""

    def evaluate(
        self,
        *,
        case: BenchmarkCase,
        execution: ExecutionResult,
    ) -> EvaluationResult:
        """Return an exact-match verdict for the multiple-choice contract."""
        if case.case_id != execution.case_id:
            raise ValueError("case_id does not match the benchmark case")
        if _choice_object(case.expected_output) is None:
            return _fail(case.case_id, "expected answer contract is invalid")
        if execution.status != "success":
            return _fail(case.case_id, f"execution status is {execution.status}")
        if execution.output is None:
            return _fail(case.case_id, "execution output is unavailable")
        if _choice_object(execution.output) is None:
            return _fail(case.case_id, "output does not meet the answer contract")
        verdict = _EXACT.evaluate(case=case, execution=execution)
        if verdict.passed:
            return EvaluationResult(
                case_id=case.case_id,
                passed=True,
                score=1.0,
                reason="answer matches expected answer",
            )
        return _fail(case.case_id, "answer does not match expected answer")


def _fail(case_id: str, reason: str) -> EvaluationResult:
    return EvaluationResult(
        case_id=case_id,
        passed=False,
        score=0.0,
        reason=reason,
    )
