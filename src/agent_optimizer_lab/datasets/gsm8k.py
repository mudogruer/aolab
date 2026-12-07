"""Exact final-number scoring for the GSM8K main dataset.

The gold solution must end with the publisher's ``#### <number>`` line. AOLAB
accepts the same final line from a prediction or a single scalar decimal answer.
Grouping commas and insignificant decimal zeros have no effect. Scientific
notation, fractions, units, compounds and binary floating-point values are
outside this protocol. Score expression text using a separate evaluator.
"""

import re
from decimal import Decimal

from agent_optimizer_lab.contracts import (
    BenchmarkCase,
    EvaluationResult,
    ExecutionResult,
    JsonValue,
)

GSM8K_EVALUATOR_ID = "aolab-gsm8k-final-answer-v1"
_FINAL_MARKER = "####"
_MARKED_LINE = re.compile(r"[ \t]*####[ \t]+(?P<answer>.+)")
_DIGITS = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
_NUMBER = re.compile(rf"[+-]?(?:{_DIGITS}(?:\.[0-9]+)?|\.[0-9]+)")


def _marked_number(value: str) -> str | None:
    if value.count(_FINAL_MARKER) != 1:
        return None
    final_line = value.rstrip().rpartition("\n")[2]
    match = _MARKED_LINE.fullmatch(final_line)
    return match["answer"] if match is not None else None


def _decimal(value: str) -> Decimal | None:
    value = value.strip()
    if _NUMBER.fullmatch(value) is None:
        return None
    return Decimal(value.replace(",", ""))


def extract_gsm8k_gold(solution: str) -> Decimal:
    """Parse a publisher-format answer without rounding or evaluating expressions."""
    value = _marked_number(solution)
    if value is None or (number := _decimal(value)) is None:
        raise ValueError("GSM8K gold solution requires one final numeric marker line")
    return number


def _prediction(value: JsonValue) -> Decimal | None:
    if type(value) is int:
        return Decimal(value)
    if not isinstance(value, str):
        return None
    if _FINAL_MARKER in value:
        marked = _marked_number(value)
        return _decimal(marked) if marked is not None else None
    return _decimal(value)


class GSM8KFinalAnswerEvaluator:
    """Compare a successful prediction with the exact marked gold number."""

    def evaluate(
        self, *, case: BenchmarkCase, execution: ExecutionResult
    ) -> EvaluationResult:
        if case.case_id != execution.case_id:
            raise ValueError("case_id does not match the benchmark case")
        if not isinstance(case.expected_output, str):
            raise ValueError("GSM8K gold solution must be text")
        gold = extract_gsm8k_gold(case.expected_output)
        predicted = _prediction(execution.output)
        passed = execution.status == "success" and predicted == gold
        if execution.status != "success":
            reason = "execution-unsuccessful"
        elif predicted is None:
            reason = "invalid-final-number"
        else:
            reason = "correct-final-number" if passed else "incorrect-final-number"
        return EvaluationResult(
            case_id=case.case_id, passed=passed, score=float(passed), reason=reason
        )
