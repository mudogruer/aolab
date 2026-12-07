"""Offline evaluator tests with fictional answers."""

from decimal import Decimal, localcontext

import pytest

from agent_optimizer_lab.contracts import (
    BenchmarkCase,
    ExecutionResult,
    JsonValue,
    MetricResult,
)
from agent_optimizer_lab.datasets.catalog import default_benchmark_registry
from agent_optimizer_lab.datasets.gsm8k import (
    GSM8K_EVALUATOR_ID,
    GSM8KFinalAnswerEvaluator,
    extract_gsm8k_gold,
)
from agent_optimizer_lab.evaluators import Evaluator
from agent_optimizer_lab.runner import BenchmarkRunner


def _case(
    gold: JsonValue = "Compute from the fictional inputs.\n#### 1,250.50",
) -> BenchmarkCase:
    return BenchmarkCase(
        case_id="math-fixture",
        input={"text": "Fictional math exercise."},
        expected_output=gold,
    )


def _result(value: JsonValue) -> ExecutionResult:
    return ExecutionResult(
        case_id="math-fixture", status="success", output=value, metrics=MetricResult()
    )


@pytest.mark.parametrize(
    "value", ["1250.5", " +1,250.500 ", "Fictional explanation.\r\n#### 1250.5\r\n"]
)
def test_decimal_predictions_normalize_to_the_marked_gold(value: str) -> None:
    verdict = GSM8KFinalAnswerEvaluator().evaluate(
        case=_case(), execution=_result(value)
    )
    assert verdict.passed
    assert verdict.score == 1.0


def test_decimal_comparison_ignores_the_active_precision_context() -> None:
    value = "9,007,199,254,740,993.000000000000001"
    case = _case(f"#### {value}")
    evaluator = GSM8KFinalAnswerEvaluator()
    with localcontext() as context:
        context.prec = 2
        correct = evaluator.evaluate(case=case, execution=_result(value))
        wrong = evaluator.evaluate(
            case=case, execution=_result("9007199254740993.000000000000000")
        )
    assert correct.passed
    assert not wrong.passed
    assert wrong.reason == "incorrect-final-number"


@pytest.mark.parametrize(
    "value",
    [
        None,
        False,
        1250.5,
        {"answer": 1250.5},
        [1250.5],
        "answer: 1250.5",
        "$1250.5",
        "1250.5%",
        "2501/2",
        "1.2505e3",
        "1,25,0.5",
        "1_250.5",
        "１２５０.５",
        "#### 1250.5\nExtra text",
        "#### 0\n#### 1250.5",
        "Computation #### 1250.5",
    ],
)
def test_invalid_predictions_do_not_search_for_a_plausible_number(
    value: JsonValue,
) -> None:
    verdict = GSM8KFinalAnswerEvaluator().evaluate(
        case=_case(), execution=_result(value)
    )
    assert not verdict.passed
    assert verdict.score == 0.0
    assert verdict.reason == "invalid-final-number"


@pytest.mark.parametrize(
    "value",
    ["42", "#### NaN", "#### 42\nExtra", "#### 1\n#### 42"],
)
def test_invalid_gold_is_a_protocol_error(value: str) -> None:
    with pytest.raises(ValueError, match="requires one final numeric marker line"):
        extract_gsm8k_gold(value)


def test_exact_integer_and_zero_are_accepted() -> None:
    evaluator = GSM8KFinalAnswerEvaluator()
    assert evaluator.evaluate(case=_case("#### 42.0"), execution=_result(42)).passed
    assert extract_gsm8k_gold("Computation\n\t#### -0.00   ") == Decimal(0)


def test_status_and_case_identity_are_checked() -> None:
    evaluator = GSM8KFinalAnswerEvaluator()
    failed = ExecutionResult(
        case_id="math-fixture",
        status="error",
        error_message="fixture-error",
        output="1250.5",
        metrics=MetricResult(),
    )
    verdict = evaluator.evaluate(case=_case(), execution=failed)
    assert not verdict.passed
    assert verdict.reason == "execution-unsuccessful"
    with pytest.raises(ValueError, match="case_id"):
        evaluator.evaluate(
            case=_case().model_copy(update={"case_id": "other"}), execution=failed
        )


def test_evaluator_runs_with_catalogue_id_and_keeps_gold_out_of_adapter() -> None:
    class Adapter:
        def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
            assert case_id == "math-fixture"
            assert input_data == {"text": "Fictional math exercise."}
            return _result("1250.5")

    evaluator: Evaluator = GSM8KFinalAnswerEvaluator()
    result = BenchmarkRunner(Adapter(), evaluator).run([_case()])[0]
    assert result.evaluation is not None and result.evaluation.passed
    manifest = default_benchmark_registry().get("gsm8k", "main-parquet-v1")
    assert manifest.evaluator_id == GSM8K_EVALUATOR_ID
