"""Deterministic decision rules, including the H005 baseline regression."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from agent_optimizer_lab.control import ControlPolicy, ModelAccess
from agent_optimizer_lab.decision import DecisionTask, StrategyOption, recommend
from agent_optimizer_lab.memory import ExperimentRecord, SQLiteExperimentMemory
from agent_optimizer_lab.routing.contract import ModelProfile, TaskRequirements

_TIME = datetime(2026, 11, 28, 12, tzinfo=UTC)


def _profile(model_id: str) -> ModelProfile:
    return ModelProfile.model_validate(
        {
            "provider_id": "example",
            "model_id": model_id,
            "capabilities": {
                "text_input": True,
                "text_output": True,
                "structured_output": True,
                "max_context_tokens": 500,
                "tool_calling": False,
                "reasoning": False,
                "modalities": ["text"],
            },
            "pricing": {
                "input_per_million": "1",
                "cached_input_per_million": "1",
                "cache_write_per_million": "1",
                "output_per_million": "1",
                "price_origin": "offline-fixture",
            },
            "availability": {"eligible": True},
        }
    )


def _option(
    strategy_id: str,
    *,
    kind: str = "context",
    cost: str = "0.2",
    model_id: str = "economical",
) -> StrategyOption:
    return StrategyOption.model_validate(
        {
            "strategy_id": strategy_id,
            "version": "v1",
            "kind": kind,
            "configuration_sha256": "b" * 64,
            "task_families": ["qa"],
            "profile": _profile(model_id),
            "estimated_cost_usd": cost,
            "estimated_latency_ms": 9,
        }
    )


def _task() -> DecisionTask:
    return DecisionTask(
        task_family="qa",
        scope="offline",
        dataset_id="test-v1",
        dataset_sha256="c" * 64,
        evaluator_sha256="a" * 64,
        min_quality=0.8,
    )


def _policy() -> ControlPolicy:
    return ControlPolicy(
        version="v1",
        scopes=frozenset({"offline"}),
        strategy_ids=frozenset({"context", "baseline", "router", "local"}),
        allowed_models=tuple(
            ModelAccess(provider_id="example", model_id=model)
            for model in ("economical", "strong")
        ),
        evaluator_sha256="a" * 64,
        max_cost_usd=Decimal(1),
        max_requests=2,
        max_iterations=1,
        deadline=_TIME + timedelta(minutes=10),
        call_timeout_seconds=60,
    )


def _record(
    id_: str, option: StrategyOption, *, outcome: str = "PASS", days_old: int = 1
) -> ExperimentRecord:
    """A typed unit-test input representing a hypothetical verified record."""
    return ExperimentRecord.model_validate(
        {
            "experiment_id": id_,
            "version": 1,
            "observed_on": (_TIME - timedelta(days=days_old)).date(),
            "hypothesis": "unit-test evidence fixture",
            "strategy_id": option.strategy_id,
            "strategy_version": option.version,
            "scope": {
                "task_family": "qa",
                "scope": "offline",
                "dataset_id": "test-v1",
                "dataset_sha256": "c" * 64,
                "provider_id": option.profile.provider_id,
                "model_id": option.profile.model_id,
                "configuration_sha256": option.configuration_sha256,
            },
            "baseline_strategy_id": "baseline",
            "evaluation_protocol_id": "exact",
            "evaluation_protocol_sha256": "a" * 64,
            "metrics": {"evaluated": 20, "passed": 20, "quality_lower_bound": 0.9},
            "outcome": outcome,
            "source": "empirical",
            "strength": "strong",
            "owner_approval": "approved",
            "limitations": ["configuration-specific"],
            "artifacts": [
                {
                    "artifact_id": "run",
                    "role": "run",
                    "sha256": "d" * 64,
                    "availability": "verified",
                }
            ],
        }
    )


def test_applicable_evidence_and_exact_scope_requirements(tmp_path: Path) -> None:
    memory = SQLiteExperimentMemory(tmp_path / "evidence.sqlite")
    option = _option("context")
    memory.insert(_record("pass", option))
    task, policy = _task(), _policy()
    choice = recommend(task, (option,), memory=memory, policy=policy, at=_TIME)
    assert choice.kind == "context"
    assert choice.evidence == (("pass", 1),)
    assert choice.configuration_sha256 == option.configuration_sha256
    assert choice.estimated_cost_usd == Decimal("0.2")
    assert choice.policy_max_requests == 2
    for change in (
        {"dataset_sha256": "e" * 64},
        {"dataset_revision": "new"},
        {"min_quality": 0.95},
    ):
        rejected = recommend(
            task.model_copy(update=change),
            (option,),
            memory=memory,
            policy=policy,
            at=_TIME,
        )
        assert rejected.kind == "abstain"
        assert "insufficient-evidence" in rejected.reason_codes
    other = option.model_copy(update={"profile": _profile("strong")})
    assert (
        recommend(task, (other,), memory=memory, policy=policy, at=_TIME).kind
        == "abstain"
    )


@pytest.mark.parametrize(
    ("records", "code"),
    [
        (("stale",), "stale-evidence"),
        (("fresh", "failure"), "contradictory-evidence"),
        (("failure",), "negative-evidence"),
        (("inconclusive",), "negative-evidence"),
        ((), "insufficient-evidence"),
    ],
)
def test_negative_stale_or_missing_evidence_does_not_promote(
    tmp_path: Path, records: tuple[str, ...], code: str
) -> None:
    memory = SQLiteExperimentMemory(tmp_path / "evidence.sqlite")
    option = _option("context")
    for name in records:
        outcome = {"failure": "FAIL", "inconclusive": "INCONCLUSIVE"}.get(name, "PASS")
        memory.insert(
            _record(
                name, option, outcome=outcome, days_old=100 if name == "stale" else 1
            )
        )
    choice = recommend(_task(), (option,), memory=memory, policy=_policy(), at=_TIME)
    assert choice.kind == "abstain"
    assert code in choice.reason_codes
    assert len(choice.evidence) == len(records)


def test_h005_economical_baseline_wins_despite_routing_option(tmp_path: Path) -> None:
    memory = SQLiteExperimentMemory(tmp_path / "evidence.sqlite")
    baseline = _option("baseline", kind="no-optimization", cost="0.02")
    route = _option("router", kind="model-selection", cost="0.18", model_id="strong")
    memory.insert(_record("economical-baseline", baseline))
    memory.insert(_record("routing-ceiling", route, outcome="FAIL"))
    choice = recommend(
        _task(), (route, baseline), memory=memory, policy=_policy(), at=_TIME
    )
    assert choice.kind == "no-optimization"
    assert choice.strategy_id == "baseline"
    assert "economical-baseline-satisfies-constraints" not in choice.reason_codes
    assert "negative-evidence" in choice.reason_codes


@pytest.mark.parametrize(
    ("routing_status", "reason"),
    [
        ("eligible", "economical-baseline-satisfies-constraints"),
        ("capability", "capability-mismatch"),
        ("evidence", "insufficient-evidence"),
        ("policy", "strategy-not-permitted"),
        ("scope", "unsupported-task"),
        ("absent", None),
    ],
)
def test_economical_baseline_reason_requires_eligible_routing_alternative(
    tmp_path: Path, routing_status: str, reason: str | None
) -> None:
    memory = SQLiteExperimentMemory(tmp_path / "evidence.sqlite")
    baseline = _option("baseline", kind="no-optimization", cost="0.02")
    route = _option("router", kind="model-selection", cost="0.18", model_id="strong")
    task, policy = _task(), _policy()
    if routing_status == "capability":
        task = task.model_copy(
            update={"requirements": TaskRequirements(tool_calling=True)}
        )
        capabilities = baseline.profile.capabilities.model_copy(
            update={"tool_calling": True}
        )
        baseline = baseline.model_copy(
            update={
                "profile": baseline.profile.model_copy(
                    update={"capabilities": capabilities}
                ),
            }
        )
    elif routing_status == "policy":
        policy = policy.model_copy(update={"strategy_ids": frozenset({"baseline"})})
    elif routing_status == "scope":
        route = route.model_copy(update={"task_families": frozenset({"other"})})
    assert memory.insert(_record("baseline-pass", baseline))
    if routing_status != "evidence":
        assert memory.insert(_record("router-pass", route))
    options = (baseline,) if routing_status == "absent" else (route, baseline)
    choice = recommend(task, options, memory=memory, policy=policy, at=_TIME)
    assert choice.strategy_id == "baseline"
    expected = (
        ("applicable-empirical-evidence", reason)
        if reason
        else ("applicable-empirical-evidence",)
    )
    assert choice.reason_codes == expected


def test_capability_policy_and_verified_local_contract(tmp_path: Path) -> None:
    memory = SQLiteExperimentMemory(tmp_path / "evidence.sqlite")
    task, policy = _task(), _policy()
    local = _option("local", kind="deterministic", cost="0").model_copy(
        update={"verified_deterministic_contract": True}
    )
    local_task = task.model_copy(
        update={"deterministic_match": True, "min_quality": None}
    )
    assert (
        recommend(local_task, (local,), memory=memory, policy=policy, at=_TIME).kind
        == "deterministic"
    )
    too_hard = local_task.model_copy(
        update={"requirements": TaskRequirements(tool_calling=True)}
    )
    assert recommend(
        too_hard, (local,), memory=memory, policy=policy, at=_TIME
    ).reason_codes == ("capability-mismatch",)
    unrelated = local_task.model_copy(update={"task_family": "unsupported"})
    assert recommend(
        unrelated, (local,), memory=memory, policy=policy, at=_TIME
    ).reason_codes == ("unsupported-task",)
    denied = local_task.model_copy(update={"scope": "live"})
    assert recommend(
        denied, (local,), memory=memory, policy=policy, at=_TIME
    ).reason_codes == ("policy-refused",)
