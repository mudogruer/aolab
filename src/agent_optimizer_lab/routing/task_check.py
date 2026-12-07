"""Independent checks for the stated H005 task contracts.

This module does not import the integration fixture solver. It applies the
rules written in the provider-facing instructions: copy named fields, fold
arithmetic left to right, take the first matching range, evaluate ``all``
or ``any``, keep matching ids in input order, and abstain when the task
says the facts are incomplete.
"""

from agent_optimizer_lab.contracts import JsonValue

_ABSTAIN: dict[str, JsonValue] = {"status": "abstain", "value": None}


def reference_answer(task: JsonValue) -> JsonValue:
    """Return the answer required by the written contract."""
    if not isinstance(task, dict):
        raise ValueError("task is unreadable")
    kind = task.get("task_kind")
    payload = task.get("payload")
    contract = task.get("output_contract")
    if not isinstance(payload, dict) or not isinstance(contract, dict):
        raise ValueError("task is unreadable")
    fields = contract.get("required_fields")
    if not isinstance(fields, list) or any(
        not isinstance(field, str) for field in fields
    ):
        raise ValueError("output contract is unreadable")
    names = [field for field in fields if isinstance(field, str)]
    if kind == "extract":
        return _extract(payload, names)
    if kind == "arithmetic":
        return {"value": _fold(payload)}
    if kind == "rule":
        return {"label": _first_label(payload)}
    if kind == "logic":
        return {"value": _logic(payload)}
    if kind == "transform":
        return {"kept": _kept(payload)}
    if kind == "abstain":
        if payload.get("facts_complete") is False:
            return dict(_ABSTAIN)
        raise ValueError("abstain contract requires facts_complete false")
    raise ValueError("task kind is unsupported")


def _extract(payload: dict[str, JsonValue], fields: list[str]) -> JsonValue:
    record = payload.get("record")
    if not isinstance(record, dict) or any(field not in record for field in fields):
        return dict(_ABSTAIN)
    return {field: record[field] for field in fields}


def _fold(payload: dict[str, JsonValue]) -> int:
    start = payload.get("start")
    operations = payload.get("operations")
    if isinstance(start, bool) or not isinstance(start, int):
        raise ValueError("arithmetic start is invalid")
    if not isinstance(operations, list):
        raise ValueError("arithmetic operations are invalid")
    value = start
    for item in operations:
        if not isinstance(item, dict):
            raise ValueError("arithmetic operation is invalid")
        step = item.get("value")
        if isinstance(step, bool) or not isinstance(step, int):
            raise ValueError("arithmetic step is invalid")
        operation = item.get("op")
        if operation == "add":
            value += step
        elif operation == "sub":
            value -= step
        elif operation == "mul":
            value *= step
        else:
            raise ValueError("arithmetic operator is invalid")
    return value


def _first_label(payload: dict[str, JsonValue]) -> str:
    amount = payload.get("amount")
    rules = payload.get("rules")
    if isinstance(amount, bool) or not isinstance(amount, int):
        raise ValueError("rule amount is invalid")
    if not isinstance(rules, list):
        raise ValueError("rules are invalid")
    for rule in rules:
        if not isinstance(rule, dict):
            raise ValueError("rule is invalid")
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
            raise ValueError("rule bounds are invalid")
        if low <= amount <= high:
            return label
    raise ValueError("no rule matches")


def _logic(payload: dict[str, JsonValue]) -> bool:
    conditions = payload.get("conditions")
    mode = payload.get("mode")
    if not isinstance(conditions, list) or any(
        type(item) is not bool for item in conditions
    ):
        raise ValueError("conditions are invalid")
    if mode == "all":
        return all(conditions)
    if mode == "any":
        return any(conditions)
    raise ValueError("logic mode is invalid")


def _kept(payload: dict[str, JsonValue]) -> list[JsonValue]:
    records = payload.get("records")
    keep = payload.get("keep_when")
    if not isinstance(records, list) or not isinstance(keep, dict):
        raise ValueError("transform payload is invalid")
    field = keep.get("field")
    expected = keep.get("equals")
    if not isinstance(field, str):
        raise ValueError("transform field is invalid")
    kept: list[JsonValue] = []
    for record in records:
        if not isinstance(record, dict) or "id" not in record:
            raise ValueError("transform record is invalid")
        if record.get(field) == expected:
            kept.append(record["id"])
    return kept
