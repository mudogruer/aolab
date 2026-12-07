"""Tests for independent evaluation.

Fixtures are synthetic. These tests do not call a network or an external
service.
"""

from typing import cast

import pytest

import agent_optimizer_lab
from agent_optimizer_lab import Evaluator, ExactMatchEvaluator
from agent_optimizer_lab.contracts import (
    BenchmarkCase,
    EvaluationResult,
    ExecutionResult,
    ExecutionStatus,
    JsonValue,
    MetricResult,
)


class FixedVerdict:
    """Synthetic evaluator that does not inherit from the protocol."""

    def evaluate(
        self,
        *,
        case: BenchmarkCase,
        execution: ExecutionResult,
    ) -> EvaluationResult:
        """Return a fixed verdict without reading the output."""
        del execution
        return EvaluationResult(
            case_id=case.case_id,
            passed=False,
            score=None,
            reason="fixed synthetic verdict",
        )


def _score(
    evaluator: Evaluator,
    *,
    case: BenchmarkCase,
    execution: ExecutionResult,
) -> EvaluationResult:
    return evaluator.evaluate(case=case, execution=execution)


def _case(expected: JsonValue, case_id: str = "case-1") -> BenchmarkCase:
    return BenchmarkCase(
        case_id=case_id,
        input={"label": "sample-input"},
        expected_output=expected,
    )


def _execution(
    output: JsonValue | None,
    *,
    status: ExecutionStatus = "success",
    case_id: str = "case-1",
) -> ExecutionResult:
    return ExecutionResult(
        case_id=case_id,
        status=status,
        output=output,
        metrics=MetricResult(),
        error_message=None if status == "success" else "synthetic failure",
    )


def test_evaluators_do_not_inherit_protocol() -> None:
    assert Evaluator not in ExactMatchEvaluator.__mro__
    assert Evaluator not in FixedVerdict.__mro__


def test_exact_match_and_another_evaluator_share_the_interface() -> None:
    case = _case("sample-output")
    execution = _execution("sample-output")
    evaluators: list[Evaluator] = [ExactMatchEvaluator(), FixedVerdict()]
    results = [
        _score(evaluator, case=case, execution=execution) for evaluator in evaluators
    ]

    assert results[0].passed is True
    assert results[0].score == 1.0
    assert results[1].passed is False
    assert results[1].score is None


def test_exact_match_accepts_equal_output_and_rejects_a_different_one() -> None:
    evaluator = ExactMatchEvaluator()

    match = evaluator.evaluate(
        case=_case("sample-output"),
        execution=_execution("sample-output"),
    )
    mismatch = evaluator.evaluate(
        case=_case("sample-output"),
        execution=_execution("other-output"),
    )

    assert match.passed is True
    assert match.score == 1.0
    assert match.reason == "output matches expected output"
    assert mismatch.passed is False
    assert mismatch.score == 0.0
    assert mismatch.reason == "output does not match expected output"


def test_successful_execution_with_wrong_answer_fails() -> None:
    result = ExactMatchEvaluator().evaluate(
        case=_case({"answer": "alpha"}),
        execution=_execution({"answer": "beta"}),
    )

    assert result.passed is False
    assert result.score == 0.0
    assert result.case_id == "case-1"


def test_failed_execution_fails_even_when_output_matches() -> None:
    evaluator = ExactMatchEvaluator()
    case = _case("sample-output")

    statuses: tuple[ExecutionStatus, ...] = ("error", "timeout")
    for status in statuses:
        result = evaluator.evaluate(
            case=case,
            execution=_execution("sample-output", status=status),
        )
        assert result.passed is False
        assert result.score == 0.0
        assert result.reason == f"execution status is {status}"


def test_missing_output_fails_closed() -> None:
    result = ExactMatchEvaluator().evaluate(
        case=_case("sample-output"),
        execution=_execution(None),
    )

    assert result.passed is False
    assert result.score == 0.0
    assert result.reason == "execution output is unavailable"


def test_top_level_null_expected_output_is_unavailable() -> None:
    result = ExactMatchEvaluator().evaluate(
        case=_case(None),
        execution=_execution(None),
    )

    assert result.passed is False
    assert result.reason == "execution output is unavailable"


def test_mismatched_case_ids_raise() -> None:
    evaluator = ExactMatchEvaluator()

    with pytest.raises(ValueError, match="case_id does not match the benchmark case"):
        evaluator.evaluate(
            case=_case("sample-output", case_id="case-1"),
            execution=_execution("sample-output", case_id="case-2"),
        )


def test_booleans_do_not_equal_numbers() -> None:
    evaluator = ExactMatchEvaluator()

    true_versus_one = evaluator.evaluate(case=_case(True), execution=_execution(1))
    false_versus_zero = evaluator.evaluate(case=_case(False), execution=_execution(0))
    one_versus_true = evaluator.evaluate(case=_case(1), execution=_execution(True))

    assert true_versus_one.passed is False
    assert false_versus_zero.passed is False
    assert one_versus_true.passed is False


def test_integers_and_floats_match_numerically() -> None:
    result = ExactMatchEvaluator().evaluate(case=_case(1), execution=_execution(1.0))

    assert result.passed is True
    assert result.score == 1.0


def test_strings_are_case_and_whitespace_sensitive() -> None:
    evaluator = ExactMatchEvaluator()

    case_difference = evaluator.evaluate(
        case=_case("Sample"),
        execution=_execution("sample"),
    )
    space_difference = evaluator.evaluate(
        case=_case("sample"),
        execution=_execution("sample "),
    )

    assert case_difference.passed is False
    assert space_difference.passed is False


def test_nested_json_order_rules() -> None:
    evaluator = ExactMatchEvaluator()
    expected = cast(
        JsonValue,
        {
            "items": [{"flag": True, "count": 1}, None, "sample"],
            "label": "sample-output",
        },
    )
    reordered_keys = cast(
        JsonValue,
        {
            "label": "sample-output",
            "items": [{"count": 1.0, "flag": True}, None, "sample"],
        },
    )
    reordered_array = cast(
        JsonValue,
        {
            "label": "sample-output",
            "items": [None, {"count": 1, "flag": True}, "sample"],
        },
    )

    assert (
        evaluator.evaluate(
            case=_case(expected),
            execution=_execution(reordered_keys),
        ).passed
        is True
    )
    assert (
        evaluator.evaluate(
            case=_case(expected),
            execution=_execution(reordered_array),
        ).passed
        is False
    )


def test_evaluation_does_not_mutate_inputs() -> None:
    case = _case({"b": 1, "a": ["sample", None]})
    execution = _execution({"a": ["sample", None], "b": 1.0})
    case_before = case.model_dump()
    execution_before = execution.model_dump()

    ExactMatchEvaluator().evaluate(case=case, execution=execution)

    assert case.model_dump() == case_before
    assert execution.model_dump() == execution_before


def test_evaluators_are_exported() -> None:
    assert agent_optimizer_lab.Evaluator is Evaluator
    assert agent_optimizer_lab.ExactMatchEvaluator is ExactMatchEvaluator
    assert "Evaluator" in agent_optimizer_lab.__all__
    assert "ExactMatchEvaluator" in agent_optimizer_lab.__all__
