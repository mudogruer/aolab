"""Offline fixture solver for H005 development tasks.

The strong fixture applies the reference rules below. The economical
fixture applies a smaller subset. Neither fixture reads gold or a case id.
The rules describe the fixture. They are not a claim about a live model.

Extract: copy ``required_fields`` from ``payload.record``. If a field is
absent, return the abstain object. The economical fixture drops the last
field when at least three fields are present and complete.

Arithmetic: fold ``payload.operations`` onto ``payload.start`` from left
to right. The economical fixture keeps only the first operation when two
or more are present.

Rules: the first matching inclusive range wins. The economical fixture
uses the last match when three or more rules are present.

Logic: ``mode`` is ``all`` or ``any``. The economical fixture uses ``any``
when ``all`` was requested and at least three conditions are present.

Transform: keep record ids whose ``keep_when`` field equals the given
value, in input order. The economical fixture keeps only the first match
when three or more records are present.

Abstain: when ``task_kind`` is ``abstain``, the reference returns the
abstain object. The economical fixture returns ``payload.decoy``.
"""

from agent_optimizer_lab.contracts import JsonValue
from agent_optimizer_lab.routing.contract import ModelCompletion, TokenUsage
from agent_optimizer_lab.routing.features import canonical_json

STRONG_MODEL_ID = "fixture-strong"
ECONOMICAL_MODEL_ID = "fixture-economical"


def _abstain_object() -> dict[str, JsonValue]:
    return {"status": "abstain", "value": None}


class FixtureExecutor:
    """Deterministic stand-in. One call returns usage derived from the input."""

    def execute(
        self,
        *,
        model_id: str,
        task_input: JsonValue,
    ) -> ModelCompletion:
        if model_id not in {STRONG_MODEL_ID, ECONOMICAL_MODEL_ID}:
            raise RuntimeError("fixture model is unknown")
        if not isinstance(task_input, dict):
            raise RuntimeError("fixture task is unreadable")
        output = solve(model_id, task_input)
        encoded = canonical_json(task_input).encode("utf-8")
        return ModelCompletion(
            model_id=model_id,
            output=output,
            usage=TokenUsage(
                input_tokens=max(1, len(encoded) // 4),
                output_tokens=24,
                cached_input_tokens=0,
                cache_write_tokens=0,
                reasoning_tokens=0,
            ),
        )


def solve(model_id: str, task_input: JsonValue) -> JsonValue:
    """Apply the fixture rule for one visible task."""
    if not isinstance(task_input, dict):
        raise ValueError("fixture task is unreadable")
    kind = task_input.get("task_kind")
    payload = task_input.get("payload")
    contract = task_input.get("output_contract")
    if not isinstance(payload, dict) or not isinstance(contract, dict):
        raise ValueError("fixture task is unreadable")
    fields = contract.get("required_fields")
    if not isinstance(fields, list):
        raise ValueError("fixture output contract is unreadable")
    names = [field for field in fields if isinstance(field, str)]
    if len(names) != len(fields):
        raise ValueError("fixture output contract is unreadable")
    economical = model_id == ECONOMICAL_MODEL_ID
    if kind == "extract":
        return _extract(payload, names, economical=economical)
    if kind == "arithmetic":
        return _arithmetic(payload, economical=economical)
    if kind == "rule":
        return _rules(payload, economical=economical)
    if kind == "logic":
        return _logic(payload, economical=economical)
    if kind == "transform":
        return _transform(payload, economical=economical)
    if kind == "abstain":
        return _abstain(payload, economical=economical)
    raise ValueError("fixture task kind is unsupported")


def _extract(
    payload: dict[str, JsonValue],
    fields: list[str],
    *,
    economical: bool,
) -> JsonValue:
    record = payload.get("record")
    if not isinstance(record, dict):
        return _abstain_object()
    if any(field not in record for field in fields):
        return _abstain_object()
    selected = fields[:-1] if economical and len(fields) >= 3 else fields
    return {field: record[field] for field in selected}


def _arithmetic(payload: dict[str, JsonValue], *, economical: bool) -> JsonValue:
    start = payload.get("start")
    operations = payload.get("operations")
    if isinstance(start, bool) or not isinstance(start, int):
        raise ValueError("fixture arithmetic start is invalid")
    if not isinstance(operations, list):
        raise ValueError("fixture arithmetic operations are invalid")
    chosen = operations[:1] if economical and len(operations) >= 2 else operations
    value = start
    for item in chosen:
        if not isinstance(item, dict):
            raise ValueError("fixture arithmetic operation is invalid")
        step = item.get("value")
        if isinstance(step, bool) or not isinstance(step, int):
            raise ValueError("fixture arithmetic step is invalid")
        operation = item.get("op")
        if operation == "add":
            value += step
        elif operation == "sub":
            value -= step
        elif operation == "mul":
            value *= step
        else:
            raise ValueError("fixture arithmetic operator is invalid")
    return {"value": value}


def _rules(payload: dict[str, JsonValue], *, economical: bool) -> JsonValue:
    amount = payload.get("amount")
    rules = payload.get("rules")
    if isinstance(amount, bool) or not isinstance(amount, int):
        raise ValueError("fixture rule amount is invalid")
    if not isinstance(rules, list):
        raise ValueError("fixture rules are invalid")
    matches: list[str] = []
    for rule in rules:
        if not isinstance(rule, dict):
            raise ValueError("fixture rule is invalid")
        low = rule.get("min")
        high = rule.get("max")
        label = rule.get("label")
        if (
            isinstance(low, bool)
            or isinstance(high, bool)
            or not isinstance(low, int)
            or not isinstance(high, int)
            or not isinstance(label, str)
        ):
            raise ValueError("fixture rule bounds are invalid")
        if low <= amount <= high:
            matches.append(label)
    if not matches:
        return _abstain_object()
    label = matches[-1] if economical and len(rules) >= 3 else matches[0]
    return {"label": label}


def _logic(payload: dict[str, JsonValue], *, economical: bool) -> JsonValue:
    conditions = payload.get("conditions")
    mode = payload.get("mode")
    if not isinstance(conditions, list) or any(
        type(item) is not bool for item in conditions
    ):
        raise ValueError("fixture conditions are invalid")
    if mode not in {"all", "any"}:
        raise ValueError("fixture logic mode is invalid")
    if economical and len(conditions) >= 3 and mode == "all":
        return {"value": any(conditions)}
    if mode == "all":
        return {"value": all(conditions)}
    return {"value": any(conditions)}


def _transform(payload: dict[str, JsonValue], *, economical: bool) -> JsonValue:
    records = payload.get("records")
    keep = payload.get("keep_when")
    if not isinstance(records, list) or not isinstance(keep, dict):
        raise ValueError("fixture transform payload is invalid")
    field = keep.get("field")
    expected = keep.get("equals")
    if not isinstance(field, str):
        raise ValueError("fixture transform field is invalid")
    kept: list[JsonValue] = []
    for record in records:
        if not isinstance(record, dict) or "id" not in record:
            raise ValueError("fixture transform record is invalid")
        if record.get(field) == expected:
            kept.append(record["id"])
    if economical and len(records) >= 3:
        kept = kept[:1]
    return {"kept": kept}


def _abstain(payload: dict[str, JsonValue], *, economical: bool) -> JsonValue:
    if economical:
        return {"status": "value", "value": payload.get("decoy")}
    return _abstain_object()
