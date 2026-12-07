"""Deterministic features from the task payload only.

Generic features are character length, operation count, constraint count,
requested field count, and the explicit requirement flags. Record count
and the insufficient-information flag are experimental features of this
benchmark's payload shape. None of these counts is a claim that the task
is difficult to reason about.

Gold, case identifiers, split names, and difficulty labels are rejected
when they appear in the task object.
"""

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from agent_optimizer_lab.contracts import JsonValue
from agent_optimizer_lab.routing.contract import TaskFeatures, TaskRequirements

_CONFIG = ConfigDict(extra="forbid", frozen=True)
EXTRACTOR_VERSION = "h005-features-v1"
_REQUIREMENT_KEYS = frozenset(
    {
        "text_input",
        "text_output",
        "structured_output",
        "tool_calling",
        "reasoning",
        "modalities",
        "min_context_tokens",
    }
)
_FORBIDDEN_FIELDS = frozenset(
    {
        "expected_output",
        "case_id",
        "difficulty",
        "split",
        "gold",
        "hidden_difficulty",
    }
)


class ExtractionResult(BaseModel):
    """A feature read, or a machine-readable reason it could not be made."""

    model_config = _CONFIG

    ok: bool
    reason: Literal[
        "ok",
        "unreadable_task",
        "forbidden_task_field",
        "unknown_requirement",
        "invalid_requirement",
    ]
    features: TaskFeatures | None = None
    requirements: TaskRequirements | None = None


def canonical_json(value: JsonValue) -> str:
    """Serialize JSON with sorted keys so character counts stay stable."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def extract_task(value: JsonValue) -> ExtractionResult:
    """Read requirements and features. Do not read an expected answer."""
    if not isinstance(value, dict):
        return _fail("unreadable_task")
    if set(value) & _FORBIDDEN_FIELDS:
        return _fail("forbidden_task_field")
    raw_requirements = value.get("requirements")
    if not isinstance(raw_requirements, dict):
        return _fail("invalid_requirement")
    if set(raw_requirements) - _REQUIREMENT_KEYS:
        return _fail("unknown_requirement")
    try:
        requirements = TaskRequirements.model_validate(raw_requirements)
    except ValidationError:
        return _fail("invalid_requirement")
    payload = value.get("payload")
    contract = value.get("output_contract")
    if not isinstance(payload, dict) or not isinstance(contract, dict):
        return _fail("unreadable_task")
    encoded = canonical_json(value).encode("utf-8")
    features = TaskFeatures(
        input_chars=len(encoded),
        operation_count=_list_len(payload.get("operations")),
        constraint_count=_list_len(payload.get("conditions"))
        + _list_len(payload.get("rules")),
        requested_field_count=_list_len(contract.get("required_fields")),
        structured_output_required=requirements.structured_output,
        insufficient_information=payload.get("facts_complete") is False,
        record_count=_list_len(payload.get("records")),
        tool_calling_required=requirements.tool_calling,
        min_context_tokens=requirements.min_context_tokens,
        modalities=requirements.modalities,
    )
    return ExtractionResult(
        ok=True,
        reason="ok",
        features=features,
        requirements=requirements,
    )


def feature_snapshot(features: TaskFeatures) -> dict[str, JsonValue]:
    """Copy the counts a trace may keep. Task text is not included."""
    return {
        "input_chars": features.input_chars,
        "operation_count": features.operation_count,
        "constraint_count": features.constraint_count,
        "requested_field_count": features.requested_field_count,
        "structured_output_required": features.structured_output_required,
        "insufficient_information": features.insufficient_information,
        "record_count": features.record_count,
    }


def _list_len(value: object) -> int:
    if isinstance(value, list):
        return len(value)
    return 0


def _fail(
    reason: Literal[
        "unreadable_task",
        "forbidden_task_field",
        "unknown_requirement",
        "invalid_requirement",
    ],
) -> ExtractionResult:
    return ExtractionResult(ok=False, reason=reason)
