"""Typed answer checks for H004. They do not call a model.

Normalization trims and collapses whitespace. It does not casefold. Equal
decimal numbers match, including ``12`` and ``12.0``. A different number, unit,
identifier, material condition, or null does not match. ``after``, ``every``,
and ``at_least`` are different relations. Source-id equality is evidence
identity. It is not source entailment. Entailment stays unassessed.
"""

from decimal import Decimal, InvalidOperation
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

_CONFIG = ConfigDict(extra="forbid", frozen=True)
AnswerKind = Literal["text", "number", "boolean", "category", "null"]
ConditionRelation = Literal[
    "at_least",
    "at_most",
    "exactly",
    "after",
    "before",
    "during",
    "every",
    "unless",
    "when",
]


class MaterialCondition(BaseModel):
    """One explicit condition. A missing condition is not implied."""

    model_config = _CONFIG

    subject: str = Field(min_length=1, max_length=200)
    relation: ConditionRelation
    value: str = Field(min_length=1, max_length=200)
    unit: str | None = None


class TypedAnswer(BaseModel):
    """One grounded answer. ``source_ids`` name the cited registered sources."""

    model_config = _CONFIG

    kind: AnswerKind
    value: str | bool | None
    unit: str | None = None
    source_ids: tuple[str, ...] = ()
    conditions: tuple[MaterialCondition, ...] = ()


class AnswerScore(BaseModel):
    """Separate the checks a later protocol may gate independently."""

    model_config = _CONFIG

    answer_correct: bool
    material_conditions_correct: bool
    grounding_correct: bool
    evidence_identity_correct: bool
    entailment_status: Literal["unassessed"]
    unsupported_claim: bool
    wrong_supported_answer: bool
    joint_correct: bool
    strict_exact_match: bool


def score_typed_answer(output: object, expected: TypedAnswer) -> AnswerScore:
    """Score one object. Malformed output fails closed and is not coerced."""
    strict = _strict(output, expected)
    parsed = _parse(output)
    if parsed is None:
        return AnswerScore(
            answer_correct=False,
            material_conditions_correct=False,
            grounding_correct=False,
            evidence_identity_correct=False,
            entailment_status="unassessed",
            unsupported_claim=False,
            wrong_supported_answer=False,
            joint_correct=False,
            strict_exact_match=strict,
        )
    material = _conditions_equal(parsed.conditions, expected.conditions)
    value_ok = _value_equal(parsed, expected)
    answer = value_ok and material
    identity = parsed.source_ids == expected.source_ids
    claim = parsed.kind != "null"
    unsupported = claim and (expected.kind == "null" or not identity)
    wrong_supported = identity and not answer and claim and expected.kind != "null"
    return AnswerScore(
        answer_correct=answer,
        material_conditions_correct=material,
        grounding_correct=identity,
        evidence_identity_correct=identity,
        entailment_status="unassessed",
        unsupported_claim=unsupported,
        wrong_supported_answer=wrong_supported,
        joint_correct=answer and identity,
        strict_exact_match=strict,
    )


def _parse(output: object) -> TypedAnswer | None:
    if not isinstance(output, dict):
        return None
    try:
        return TypedAnswer.model_validate(output)
    except ValueError:
        return None


def _value_equal(parsed: TypedAnswer, expected: TypedAnswer) -> bool:
    if parsed.kind != expected.kind:
        return False
    if expected.kind == "null":
        return parsed.value is None and expected.value is None
    if expected.kind == "boolean":
        return parsed.value is expected.value
    if expected.kind == "number":
        return _number(parsed.value) == _number(expected.value) and _unit(
            parsed.unit
        ) == _unit(expected.unit)
    if not isinstance(parsed.value, str) or not isinstance(expected.value, str):
        return False
    return _text(parsed.value) == _text(expected.value) and _unit(parsed.unit) == _unit(
        expected.unit
    )


def _conditions_equal(
    parsed: tuple[MaterialCondition, ...],
    expected: tuple[MaterialCondition, ...],
) -> bool:
    return _condition_keys(parsed) == _condition_keys(expected)


def _condition_keys(
    conditions: tuple[MaterialCondition, ...],
) -> tuple[tuple[str, str, str, str | None], ...]:
    keys: list[tuple[str, str, str, str | None]] = []
    for condition in conditions:
        number = _number(condition.value)
        normalized = (
            _canonical_number(number) if number is not None else _text(condition.value)
        )
        keys.append(
            (
                _text(condition.subject),
                condition.relation,
                normalized,
                _unit(condition.unit),
            )
        )
    return tuple(sorted(keys))


def _canonical_number(number: Decimal) -> str:
    text = format(number, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in {"", "-"}:
        return "0"
    return text


def _number(value: object) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, str):
        return None
    try:
        parsed = Decimal(value.strip())
    except InvalidOperation:
        return None
    if not parsed.is_finite():
        return None
    return parsed


def _text(value: str) -> str:
    return " ".join(value.split())


def _unit(value: str | None) -> str | None:
    if value is None:
        return None
    collapsed = " ".join(value.split())
    return collapsed or None


def _strict(output: object, expected: TypedAnswer) -> bool:
    if not isinstance(output, dict):
        return False
    expected_payload = expected.model_dump(mode="json")
    return output == expected_payload
