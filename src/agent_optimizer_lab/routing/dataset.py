"""Development-split loading for the H005 routing benchmark.

The loader accepts only the versioned development file. It validates the
visible task shape and rejects answer fields inside that task.
"""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from agent_optimizer_lab.contracts import BenchmarkCase, JsonData, RequiredText
from agent_optimizer_lab.routing.contract import TaskRequirements

_CONFIG = ConfigDict(extra="forbid", frozen=True)
DEVELOPMENT_CASE_COUNT = 32
TaskKind = Literal[
    "extract",
    "arithmetic",
    "rule",
    "logic",
    "transform",
    "abstain",
]


class OutputContract(BaseModel):
    """The object shape the task asks the model to return."""

    model_config = _CONFIG

    kind: Literal["object"]
    required_fields: tuple[RequiredText, ...]


class RoutingTask(BaseModel):
    """The production-visible task. Gold is not a field of this model."""

    model_config = _CONFIG

    instruction: RequiredText
    task_kind: TaskKind
    payload: dict[str, JsonData]
    output_contract: OutputContract
    requirements: TaskRequirements


def load_development_cases(path: Path) -> tuple[BenchmarkCase, ...]:
    """Load the 32-case development split and reject every other file."""
    if path.name != "development.json" or path.parent.name != "v1":
        raise ValueError("H005 development loader accepts only model_routing/v1")
    if path.parent.parent.name != "model_routing":
        raise ValueError("H005 development loader accepts only model_routing/v1")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("development dataset must be a JSON array")
    cases = tuple(BenchmarkCase.model_validate(item) for item in payload)
    expected = tuple(
        f"h5d-{index:02d}" for index in range(1, DEVELOPMENT_CASE_COUNT + 1)
    )
    identifiers = tuple(case.case_id for case in cases)
    if identifiers != expected:
        raise ValueError("development case ids are not the v1 sequence")
    for case in cases:
        RoutingTask.model_validate(case.input)
    return cases


def load_integration_cases(path: Path) -> tuple[BenchmarkCase, ...]:
    """Load the corrected v2 integration fixture. Routing still sees only input."""
    if path.name != "integration.json" or path.parent.name != "v2":
        raise ValueError("H005 integration loader accepts only model_routing/v2")
    if path.parent.parent.name != "model_routing":
        raise ValueError("H005 integration loader accepts only model_routing/v2")
    return _load_h5d_cases(path)


def _load_h5d_cases(path: Path) -> tuple[BenchmarkCase, ...]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("fixture must be a JSON array")
    cases = tuple(BenchmarkCase.model_validate(item) for item in payload)
    expected = tuple(
        f"h5d-{index:02d}" for index in range(1, DEVELOPMENT_CASE_COUNT + 1)
    )
    identifiers = tuple(case.case_id for case in cases)
    if identifiers != expected:
        raise ValueError("fixture case ids are not the h5d sequence")
    for case in cases:
        RoutingTask.model_validate(case.input)
    return cases


def load_research_development_cases(path: Path) -> tuple[BenchmarkCase, ...]:
    """Load the 36-case model-assisted development set. Not the fixture."""
    if path.name != "research-development.json" or path.parent.name != "v2":
        raise ValueError("H005 research loader accepts only model_routing/v2")
    if path.parent.parent.name != "model_routing":
        raise ValueError("H005 research loader accepts only model_routing/v2")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("research development dataset must be a JSON array")
    cases = tuple(BenchmarkCase.model_validate(item) for item in payload)
    expected = tuple(f"h5m-{index:02d}" for index in range(1, 37))
    if tuple(case.case_id for case in cases) != expected:
        raise ValueError("research development ids are not h5m-01 through h5m-36")
    for case in cases:
        RoutingTask.model_validate(case.input)
    return cases


def _evaluation_repository(path: Path) -> Path | None:
    if (
        path.name == "evaluation.json"
        and path.parent.name == "v3"
        and path.parent.parent.name == "model_routing"
        and path.parent.parent.parent.name == "benchmarks"
    ):
        return path.parents[3]
    return None


def load_categories(path: Path) -> dict[str, str]:
    """Load offline category labels. Routing does not call this."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("category file must be an object")
    categories: dict[str, str] = {}
    for key, value in payload.items():
        if (
            not isinstance(key, str)
            or not isinstance(value, str)
            or value.strip() == ""
        ):
            raise ValueError("category file has an invalid entry")
        categories[key] = value
    return categories


INDEPENDENT_CASE_COUNT = 36
EVALUATION_CASE_COUNT = 60
INDEPENDENT_CATEGORIES = (
    "extract",
    "arithmetic",
    "rule",
    "logic",
    "transform",
    "abstain",
)


def validate_independent_development(
    path: Path,
    instructions: dict[str, str],
) -> dict[str, object]:
    """Check a future development file. An empty package is not authored.

    Gold is checked with ``reference_answer``, not with the fixture solver.
    The instructions argument is the provider-facing contract text.
    """
    from agent_optimizer_lab.routing.task_check import reference_answer

    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("role") != "independent-development"
    ):
        raise ValueError("independent development file has the wrong role")
    cases = payload.get("cases")
    if not isinstance(cases, list):
        raise ValueError("independent development cases must be a list")
    if payload.get("status") == "not_authored" or cases == []:
        if cases:
            raise ValueError("not_authored package must not contain cases")
        return {"status": "not_authored", "valid": True, "cases": 0}
    if len(cases) != INDEPENDENT_CASE_COUNT:
        raise ValueError("independent development set must contain 36 cases")
    loaded = tuple(BenchmarkCase.model_validate(item) for item in cases)
    expected_ids = tuple(
        f"h5m-{index:02d}" for index in range(1, INDEPENDENT_CASE_COUNT + 1)
    )
    if tuple(case.case_id for case in loaded) != expected_ids:
        raise ValueError("independent development ids are not h5m-01 through h5m-36")
    labels = payload.get("categories")
    if not isinstance(labels, dict):
        raise ValueError("independent development categories are missing")
    counts = {name: 0 for name in INDEPENDENT_CATEGORIES}
    for case in loaded:
        task = RoutingTask.model_validate(case.input)
        label = labels.get(case.case_id)
        if label not in counts:
            raise ValueError("independent development category is missing")
        counts[str(label)] += 1
        if task.instruction != instructions[task.task_kind]:
            raise ValueError("task instruction does not match the contract")
        if task.task_kind != label:
            raise ValueError("category does not match task_kind")
        if case.expected_output != reference_answer(case.input):
            raise ValueError("gold does not match the written contract")
    if any(count != 6 for count in counts.values()):
        raise ValueError("each category needs six cases")
    return {"status": "authored", "valid": True, "cases": INDEPENDENT_CASE_COUNT}


def validate_independent_evaluation(
    path: Path,
    instructions: dict[str, str],
) -> dict[str, object]:
    """Validate an imported held-out package without exposing routing policy."""
    from agent_optimizer_lab.routing.evaluation_integrity import (
        assert_frozen_contract,
        assert_held_out_case,
        assert_unique_visible_inputs,
        load_strict_json,
    )
    from agent_optimizer_lab.routing.task_check import reference_answer

    repository = _evaluation_repository(path)
    if repository is not None:
        contracts = (
            repository
            / "experiments"
            / "H005"
            / "independent-development"
            / "task-contracts.json"
        )
        assert_frozen_contract(contracts, instructions)
    payload = load_strict_json(path)
    if (
        not isinstance(payload, dict)
        or payload.get("role") != "independent-held-out-evaluation"
    ):
        raise ValueError("held-out evaluation file has the wrong role")
    cases = payload.get("cases")
    labels = payload.get("categories")
    if not isinstance(cases, list) or not isinstance(labels, dict):
        raise ValueError("held-out evaluation cases or categories are missing")
    if payload.get("status") == "not_authored" or cases == []:
        if cases or labels:
            raise ValueError("not_authored evaluation package must be empty")
        return {"status": "not_authored", "valid": True, "cases": 0}
    if payload.get("status") != "authored" or len(cases) != EVALUATION_CASE_COUNT:
        raise ValueError("held-out evaluation set must contain 60 cases")
    loaded = tuple(BenchmarkCase.model_validate(item) for item in cases)
    expected_ids = tuple(
        f"h5e-{index:02d}" for index in range(1, EVALUATION_CASE_COUNT + 1)
    )
    if tuple(case.case_id for case in loaded) != expected_ids:
        raise ValueError("held-out evaluation ids are not h5e-01 through h5e-60")
    if set(labels) != set(expected_ids):
        raise ValueError("held-out evaluation category keys do not match cases")
    counts = {name: 0 for name in INDEPENDENT_CATEGORIES}
    for case in loaded:
        task = RoutingTask.model_validate(case.input)
        label = labels.get(case.case_id)
        if label not in counts or task.task_kind != label:
            raise ValueError("held-out evaluation category is invalid")
        counts[str(label)] += 1
        if task.instruction != instructions[task.task_kind]:
            raise ValueError("held-out instruction does not match the contract")
        assert_held_out_case(case.case_id, task.model_dump(mode="json"))
        if case.expected_output != reference_answer(case.input):
            raise ValueError("held-out gold does not match the written contract")
    assert_unique_visible_inputs([(case.case_id, case.input) for case in loaded])
    if any(count != 10 for count in counts.values()):
        raise ValueError("each held-out category needs ten cases")
    return {"status": "authored", "valid": True, "cases": EVALUATION_CASE_COUNT}


def load_research_evaluation_cases(
    path: Path,
    instructions: dict[str, str],
) -> tuple[BenchmarkCase, ...]:
    """Load a fully authored and validated held-out evaluation package."""
    from agent_optimizer_lab.routing.evaluation_integrity import load_strict_json

    result = validate_independent_evaluation(path, instructions)
    if result["status"] != "authored":
        raise ValueError("held-out evaluation dataset is not authored")
    payload = load_strict_json(path)
    return tuple(BenchmarkCase.model_validate(item) for item in payload["cases"])
