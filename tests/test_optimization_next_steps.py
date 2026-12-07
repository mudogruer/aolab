"""Next steps when valid candidates were evaluated but none was recommended."""

from pathlib import Path
from typing import Any

from agent_optimizer_lab.optimization.selection import SelectionPolicy
from agent_optimizer_lab.service.optimization_diagnostics import (
    _BASELINE_STEP,
    _QUALITY_STEP,
    diagnose,
)
from agent_optimizer_lab.service.provider_fixture import OPTIMIZATION_PROJECT
from test_provider_optimization import BLANK, Fixture, draft, run


def _worse(document: dict[str, Any]) -> dict[str, Any]:
    count = len(document["development_evidence"])
    return {
        **BLANK,
        "operation": "revise-instructions",
        "system_prompt": f"Answer in JSON, variant {count}.",
        "rationale": "Try a neutral wording.",
    }


def _run(tmp_path: Path, min_quality: float):
    fixture = Fixture(tmp_path, _worse)
    value = draft(
        limits={
            "max_iterations": 1,
            "candidates_per_iteration": 2,
            "max_candidates": 2,
        },
        selection=SelectionPolicy(
            profile="quality-first", min_quality=min_quality, min_reliability=1
        ),
    )
    _, report = run(fixture.host, value)
    plan = fixture.host.optimizations.plan(OPTIMIZATION_PROJECT, value.optimization_id)
    return plan, report


def _safe(steps: tuple[str, ...]) -> None:
    # Never tune on held-out data, never relax a gate, never promise gains.
    for step in steps:
        lowered = step.lower()
        assert "held-out" not in lowered
        assert "lower the" not in lowered and "relax" not in lowered
        assert "will improve" not in lowered


def test_quality_below_minimum_points_to_failed_cases_with_gates_kept(
    tmp_path: Path,
) -> None:
    plan, report = _run(tmp_path, min_quality=0.5)
    assert report.recommendation == "abstain"
    assert all(
        "quality-below-minimum" in row.eligibility_reasons for row in report.candidates
    )
    diagnosis = diagnose(plan, report)
    assert diagnosis.outcome == "evaluated-not-recommended"
    assert diagnosis.next_steps.count(_QUALITY_STEP) == 1
    assert "gates unchanged" in _QUALITY_STEP
    # The baseline failed the policy too, so it is not called the best.
    assert _BASELINE_STEP not in diagnosis.next_steps
    _safe(diagnosis.next_steps)


def test_preserved_baseline_is_named_the_best_measured_configuration(
    tmp_path: Path,
) -> None:
    plan, report = _run(tmp_path, min_quality=0)
    assert report.recommendation == "preserve-baseline"
    diagnosis = diagnose(plan, report)
    assert diagnosis.outcome == "evaluated-not-recommended"
    assert diagnosis.next_steps.count(_BASELINE_STEP) == 1
    _safe(diagnosis.next_steps)
    # Without a preserved baseline the same reasons do not claim it is best.
    abstained = report.model_copy(
        update={
            "selection": report.selection.model_copy(
                update={"action": "abstain", "candidate_id": None}
            ),
            "recommendation": "abstain",
        }
    )
    assert _BASELINE_STEP not in diagnose(plan, abstained).next_steps


def test_resource_ceilings_are_explained_as_owner_policy_once(tmp_path: Path) -> None:
    plan, report = _run(tmp_path, min_quality=0)
    reasons = (
        ("cost-limit-exceeded", "token-limit-exceeded"),
        ("cost-limit-exceeded",),
    )
    rows = tuple(
        row.model_copy(update={"eligibility_reasons": reason})
        for row, reason in zip(report.candidates, reasons, strict=True)
    )
    changed = report.model_copy(
        update={
            "candidates": rows,
            "selection": report.selection.model_copy(
                update={"action": "abstain", "candidate_id": None}
            ),
            "recommendation": "abstain",
        }
    )
    steps = diagnose(plan, changed).next_steps
    cost = [step for step in steps if "cost ceiling" in step]
    token = [step for step in steps if "token ceiling" in step]
    assert len(cost) == 1 and len(token) == 1
    assert "ceilings are owner policy" in cost[0]
    assert "Review the trade-off shown in the report" in cost[0]
    _safe(steps)
