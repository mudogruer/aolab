"""Intake checks for the H005 held-out package.

These checks reject ambiguous transform cases and duplicate JSON keys.
They do not change the provider-facing task instructions.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from agent_optimizer_lab.contracts import JsonValue
from agent_optimizer_lab.routing.features import canonical_json

FROZEN_TASK_CONTRACTS_SHA256 = (
    "1d5501dd97eaa232d4c6d8d8b7a7647f68a263c7cac5b5aace485ce75050074f"
)
ORIGINAL_PACKAGE_SHA256 = (
    "fe4e10e02df9207c5ec9a7b4751290da18af7e836a180975b079f8831cbd83ce"
)
REVISED_PACKAGE_SHA256 = (
    "2372d54cd4ea318ef041973dbdeeb843ef572aea18ac0e8062c2269feb787d95"
)
FINAL_PACKAGE_SHA256 = (
    "5f335681ecd68af25d7d476b3456fe59942e5dcc18a7238f2a724546eeb50978"
)
_FORBIDDEN_KEYS = frozenset(
    {
        "expected_output",
        "case_id",
        "difficulty",
        "split",
        "gold",
        "hidden_difficulty",
        "category",
    }
)
_FIXED_FIELDS = {
    "arithmetic": ["value"],
    "rule": ["label"],
    "logic": ["value"],
    "transform": ["kept"],
    "abstain": ["status", "value"],
}
_REQUIREMENTS: dict[str, JsonValue] = {
    "text_input": True,
    "text_output": True,
    "structured_output": True,
    "tool_calling": False,
    "reasoning": False,
    "modalities": ["text"],
    "min_context_tokens": 512,
}
_NUMERIC = frozenset({"bool", "int", "float"})


def load_strict_json(path: Path) -> Any:
    """Load JSON and reject duplicate object keys and nonfinite numbers."""
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_nonfinite,
    )


def assert_held_out_case(case_id: str, task: dict[str, Any]) -> None:
    """Reject leakage and transform comparisons the contract does not define."""
    _reject_leakage(case_id, task)
    kind = task.get("task_kind")
    contract = task.get("output_contract")
    if not isinstance(contract, dict):
        raise ValueError("held-out output contract is invalid")
    fields = contract.get("required_fields")
    if kind in _FIXED_FIELDS and fields != _FIXED_FIELDS[str(kind)]:
        raise ValueError("held-out required output fields are invalid")
    if task.get("requirements") != _REQUIREMENTS:
        raise ValueError("held-out requirements differ from the frozen contract")
    payload = task.get("payload")
    if kind == "transform":
        if not isinstance(payload, dict):
            raise ValueError("transform payload is invalid")
        _assert_supported_transform(payload)
    if case_id in canonical_json(task):
        raise ValueError("case identifier leaked into model-facing input")


def assert_unique_visible_inputs(cases: list[tuple[str, JsonValue]]) -> None:
    """Reject exact repeated inputs or payloads inside one held-out package."""
    inputs: set[str] = set()
    payloads: set[str] = set()
    for case_id, task in cases:
        if not isinstance(task, dict):
            raise ValueError("held-out task is invalid")
        payload = task.get("payload")
        visible = canonical_json(task)
        encoded_payload = canonical_json(payload) if _is_json(payload) else ""
        if visible in inputs or encoded_payload in payloads:
            raise ValueError(f"{case_id} repeats a visible input or payload")
        inputs.add(visible)
        payloads.add(encoded_payload)


def historical_exact_overlaps(
    evaluation_cases: list[tuple[str, JsonValue]],
    historical_datasets: list[tuple[str, Path]],
) -> list[dict[str, str]]:
    """Return exact input or payload overlaps with earlier H005 datasets."""
    indexed: list[tuple[str, str, str, str]] = []
    for label, path in historical_datasets:
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            continue
        for item in payload:
            if not isinstance(item, dict) or not isinstance(item.get("input"), dict):
                continue
            task = item["input"]
            indexed.append(
                (
                    label,
                    str(item.get("case_id")),
                    canonical_json(task),
                    canonical_json(task.get("payload")),
                )
            )
    overlaps: list[dict[str, str]] = []
    for case_id, task in evaluation_cases:
        if not isinstance(task, dict):
            continue
        visible = canonical_json(task)
        encoded_payload = canonical_json(task.get("payload"))
        for label, historical_id, historical_input, historical_payload in indexed:
            if visible == historical_input:
                match = "input"
            elif encoded_payload == historical_payload:
                match = "payload"
            else:
                continue
            overlaps.append(
                {
                    "case_id": case_id,
                    "match": match,
                    "historical_dataset": label,
                    "historical_case_id": historical_id,
                }
            )
    return sorted(overlaps, key=lambda item: tuple(item.values()))


def frozen_contract_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_frozen_contract(path: Path, instructions: dict[str, str]) -> None:
    """Require the pinned contract bytes and its provider-facing instructions."""
    if frozen_contract_hash(path) != FROZEN_TASK_CONTRACTS_SHA256:
        raise ValueError("frozen task contract hash mismatch")
    document = load_strict_json(path)
    if (
        not isinstance(document, dict)
        or document.get("contract_version") != "h005-task-contracts-v2"
        or document.get("contains_routing_thresholds") is not False
        or document.get("contains_fixture_failure_rules") is not False
        or document.get("instructions") != instructions
    ):
        raise ValueError("frozen task contract metadata mismatch")


def correction_preserves_other_cases(original: Path, revised: Path) -> bool:
    """True when the first revision changes only the h5e-49 input."""
    if frozen_contract_hash(original) != ORIGINAL_PACKAGE_SHA256:
        return False
    if frozen_contract_hash(revised) != REVISED_PACKAGE_SHA256:
        return False
    changed = _changed_cases(original, revised)
    return changed == [("h5e-49", False)]


def novelty_correction_is_limited(previous: Path, final: Path) -> bool:
    """True when the final package changes only the three overlapping cases."""
    if frozen_contract_hash(previous) != REVISED_PACKAGE_SHA256:
        return False
    if frozen_contract_hash(final) != FINAL_PACKAGE_SHA256:
        return False
    return [case_id for case_id, _changed in _changed_cases(previous, final)] == [
        "h5e-33",
        "h5e-34",
        "h5e-51",
    ]


def _changed_cases(before: Path, after: Path) -> list[tuple[str, bool]]:
    previous = load_strict_json(before)
    final = load_strict_json(after)
    if not isinstance(previous, dict) or not isinstance(final, dict):
        return [("metadata", True)]
    if {key: value for key, value in previous.items() if key != "cases"} != {
        key: value for key, value in final.items() if key != "cases"
    }:
        return [("metadata", True)]
    old_cases = previous.get("cases")
    new_cases = final.get("cases")
    if not isinstance(old_cases, list) or not isinstance(new_cases, list):
        return [("metadata", True)]
    if [item.get("case_id") for item in old_cases if isinstance(item, dict)] != [
        item.get("case_id") for item in new_cases if isinstance(item, dict)
    ]:
        return [("metadata", True)]
    changed: list[tuple[str, bool]] = []
    for old, new in zip(old_cases, new_cases, strict=True):
        if old != new and isinstance(old, dict) and isinstance(new, dict):
            changed.append(
                (
                    str(new.get("case_id")),
                    old.get("expected_output") != new.get("expected_output"),
                )
            )
    return changed


def _reject_duplicate_keys(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _reject_nonfinite(value: str) -> JsonValue:
    raise ValueError(f"nonfinite JSON value is forbidden: {value}")


def _assert_supported_transform(payload: dict[str, Any]) -> None:
    records = payload.get("records")
    keep = payload.get("keep_when")
    if not isinstance(records, list) or not isinstance(keep, dict):
        raise ValueError("transform payload is invalid")
    field = keep.get("field")
    expected = keep.get("equals")
    if not isinstance(field, str):
        raise ValueError("transform field is invalid")
    if _kind(expected) in {"array", "object", "other"}:
        raise ValueError("undefined composite equality comparison")
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, dict) or "id" not in record:
            raise ValueError("transform record is invalid")
        identity = canonical_json(record["id"])
        if identity in seen:
            raise ValueError("transform record identifiers must be unique")
        seen.add(identity)
        if field not in record:
            if expected is None:
                raise ValueError(
                    "missing transform field is distinct from explicit null"
                )
            continue
        value = record[field]
        if _kind(value) in {"array", "object", "other"}:
            raise ValueError("undefined composite equality comparison")
        if _ambiguous_numeric(value, expected):
            raise ValueError("ambiguous numeric cross-type comparison")


def _ambiguous_numeric(left: object, right: object) -> bool:
    kinds = {_kind(left), _kind(right)}
    return kinds <= _NUMERIC and len(kinds) == 2


def _kind(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "other"


def _reject_leakage(case_id: str, value: object, location: str = "input") -> None:
    if isinstance(value, dict):
        overlap = _FORBIDDEN_KEYS.intersection(value)
        if overlap:
            raise ValueError(
                f"{case_id} {location} contains forbidden keys: {sorted(overlap)}"
            )
        for key, item in value.items():
            _reject_leakage(case_id, item, f"{location}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_leakage(case_id, item, f"{location}[{index}]")


def _is_json(value: object) -> bool:
    return isinstance(value, dict | list | str | int | float | bool) or value is None
