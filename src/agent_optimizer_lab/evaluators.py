"""Independent evaluation of an execution against a benchmark case.

``Evaluator`` is structural typing. A compatible object implements
``evaluate`` and does not inherit from this protocol. The protocol does not
execute agents, modify the case, validate a trust boundary, or authorize the
caller.

The evaluator receives the benchmark case, including ``expected_output``.
That value stays here and is not an agent input.

``ExactMatchEvaluator`` applies its own pass rule: a JSON match scores 1.0
and passes, and every other accepted outcome scores 0.0 and fails. That rule
belongs to this evaluator. The package does not define a universal passing
score.

``ExecutionResult.output is None`` means the output is unavailable. This
evaluator fails closed in that case, including when ``expected_output`` is
JSON null. The execution contract cannot tell a missing output from an
explicit top-level JSON null. Nested JSON null remains comparable.

The future Benchmark Runner owns boundary revalidation, exception handling,
and orchestration. This module does not implement that runner.
"""

from typing import Protocol

from agent_optimizer_lab.contracts import (
    BenchmarkCase,
    EvaluationResult,
    ExecutionResult,
    JsonValue,
)


class Evaluator(Protocol):
    """Synchronous scoring surface for one finished execution.

    Concrete evaluators are not required to inherit from this protocol.
    Satisfying the method shape is enough for type checkers. The protocol is
    not runtime validation, isolation, or authorization.
    """

    def evaluate(
        self,
        *,
        case: BenchmarkCase,
        execution: ExecutionResult,
    ) -> EvaluationResult:
        """Score one execution against one benchmark case.

        This method does not call an agent and does not change ``case``.
        """
        ...


def _json_equal(left: JsonValue, right: JsonValue) -> bool:
    """Compare JSON values without treating booleans as numbers."""
    left_is_bool = type(left) is bool
    right_is_bool = type(right) is bool
    if left_is_bool or right_is_bool:
        return left_is_bool and right_is_bool and left == right
    if isinstance(left, int | float) and isinstance(right, int | float):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return False
        return all(
            _json_equal(item, other) for item, other in zip(left, right, strict=True)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            return False
        return all(_json_equal(left[key], right[key]) for key in left)
    return left is None and right is None


class ExactMatchEvaluator:
    """Pass only a successful execution whose output matches exactly.

    Scores are 1.0 for a match and 0.0 otherwise. Reasons name the outcome
    and do not include the compared values.
    """

    def evaluate(
        self,
        *,
        case: BenchmarkCase,
        execution: ExecutionResult,
    ) -> EvaluationResult:
        """Return this evaluator's verdict for one case and one execution."""
        if case.case_id != execution.case_id:
            raise ValueError("case_id does not match the benchmark case")
        if execution.status != "success":
            return self._fail(case.case_id, f"execution status is {execution.status}")
        if execution.output is None:
            return self._fail(case.case_id, "execution output is unavailable")
        if _json_equal(execution.output, case.expected_output):
            return EvaluationResult(
                case_id=case.case_id,
                passed=True,
                score=1.0,
                reason="output matches expected output",
            )
        return self._fail(case.case_id, "output does not match expected output")

    @staticmethod
    def _fail(case_id: str, reason: str) -> EvaluationResult:
        return EvaluationResult(
            case_id=case_id,
            passed=False,
            score=0.0,
            reason=reason,
        )
