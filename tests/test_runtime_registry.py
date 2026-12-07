from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from threading import Barrier

import pytest

from agent_optimizer_lab.composition.contract import CompositionConfig, StageSpec
from agent_optimizer_lab.control import ModelAccess
from agent_optimizer_lab.decision import (
    DecisionTask,
    StrategyOption,
    configuration_digest,
)
from agent_optimizer_lab.optimization.candidates import RegisteredConfiguration
from agent_optimizer_lab.routing.contract import ModelProfile
from agent_optimizer_lab.runtime.registry import (
    DeploymentScope,
    ProjectDefinition,
    ProjectLimits,
    RegistryConflict,
    SQLiteRuntimeRegistry,
    StrategyDefinition,
    StrategyRef,
    StrategyState,
    TaskDefinition,
)

_BASELINE = StrategyRef(strategy_id="standard", version="v1")
_COMPACT = StrategyRef(strategy_id="compact", version="v2")
_FAST = StrategyRef(strategy_id="fast", version="v1")
_MODEL = ModelAccess(provider_id="offline-fixture", model_id="registered-model")


def _project() -> ProjectDefinition:
    return ProjectDefinition(
        project_id="example",
        version=1,
        adapter_ids=("existing-adapter",),
        task_families=("demo-task",),
        baseline=_BASELINE,
        allowed_strategies=(_BASELINE, _COMPACT, _FAST),
        allowed_models=(_MODEL,),
        limits=ProjectLimits(
            max_requests=20, max_cost_usd=Decimal("1"), max_model_calls=20
        ),
        optimization_policies=("balanced",),
    )


def _task(project: ProjectDefinition) -> TaskDefinition:
    return TaskDefinition(
        scope=DeploymentScope(
            project_id=project.project_id,
            project_version=project.version,
            task_id="classify",
            task_version=1,
        ),
        decision=DecisionTask(
            task_family="demo-task",
            scope="example-evidence",
            dataset_id="fixture-v1",
            dataset_sha256="a" * 64,
            evaluator_sha256="b" * 64,
        ),
        input_contract_id="registered-input",
        output_contract_id="registered-output",
    )


def _strategy(project: ProjectDefinition, ref: StrategyRef) -> StrategyDefinition:
    profile = ModelProfile.model_validate(
        {
            **_MODEL.model_dump(),
            "capabilities": {
                "text_input": True,
                "text_output": True,
                "structured_output": True,
                "tool_calling": False,
                "reasoning": False,
                "max_context_tokens": 256,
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
    config = CompositionConfig(
        composition_id=f"{ref.strategy_id}-{ref.version}",
        stages=(StageSpec(kind="execute", stage_id=ref.strategy_id),),
    )
    return StrategyDefinition(
        project_id=project.project_id,
        project_version=project.version,
        adapter_id="existing-adapter",
        registration=RegisteredConfiguration(
            option=StrategyOption(
                strategy_id=ref.strategy_id,
                version=ref.version,
                kind="standard" if ref == project.baseline else "composition",
                configuration_sha256=configuration_digest(config, profile),
                task_families=frozenset({"demo-task"}),
                profile=profile,
                estimated_cost_usd=Decimal("0.02"),
                estimated_latency_ms=5,
            ),
            config=config,
            variant="baseline" if ref == project.baseline else "composition",
        ),
    )


@pytest.fixture
def registered(
    tmp_path: Path,
) -> tuple[SQLiteRuntimeRegistry, ProjectDefinition, TaskDefinition]:
    registry = SQLiteRuntimeRegistry(tmp_path / "runtime.sqlite")
    project = _project()
    task = _task(project)
    assert registry.register_project(project)
    assert registry.register_task(task)
    for ref in project.allowed_strategies:
        assert registry.register_strategy(_strategy(project, ref))
    return registry, project, task


def _approved(
    registry: SQLiteRuntimeRegistry, scope: DeploymentScope, ref: StrategyRef
) -> None:
    lifecycle: tuple[StrategyState, ...] = (
        "draft",
        "experimental",
        "evaluated",
        "eligible-for-review",
        "approved",
    )
    for previous, state in zip(lifecycle[:-1], lifecycle[1:], strict=True):
        event = registry.transition_strategy(
            scope,
            ref,
            expected_state=previous,
            state=state,
            action_id=f"{ref.strategy_id}-{state}",
            reason="synthetic host action",
        )
        assert event.previous_state == previous
        assert event.state == state


def test_versions_are_append_only_and_persist_across_instances(registered) -> None:
    registry, project, task = registered
    assert registry.register_project(project) is False
    assert registry.register_task(task) is False
    assert registry.register_strategy(_strategy(project, _BASELINE)) is False
    with pytest.raises(RegistryConflict, match="revisions cannot be modified"):
        registry.register_project(project.model_copy(update={"retention_days": 10}))
    with pytest.raises(RegistryConflict, match="revisions cannot be modified"):
        registry.register_task(
            task.model_copy(update={"output_contract_id": "different-output"})
        )
    next_project = project.model_copy(update={"version": 2, "retention_days": 10})
    next_task = _task(next_project)
    assert registry.register_project(next_project)
    assert registry.register_task(next_task)
    reopened = SQLiteRuntimeRegistry(registry.path)
    assert reopened.list_projects(project_id=project.project_id) == (
        project,
        next_project,
    )
    assert reopened.get_project(project.project_id, 2) == next_project
    assert reopened.list_tasks(project.project_id, 1) == (task,)
    assert reopened.get_task(next_task.scope) == next_task
    assert reopened.get_strategy(project.project_id, 2, _BASELINE) is None
    assert tuple(
        row.ref for row in reopened.list_strategies(project.project_id, 1)
    ) == (_COMPACT, _FAST, _BASELINE)


def test_registration_checks_exact_project_permissions(registered) -> None:
    registry, project, task = registered
    other_ref = StrategyRef(strategy_id="standard", version="v5")
    with pytest.raises(RegistryConflict, match="permissions"):
        registry.register_strategy(_strategy(project, other_ref))
    bad_adapter = _strategy(project, _COMPACT).model_copy(
        update={"adapter_id": "unregistered"}
    )
    with pytest.raises(RegistryConflict, match="permissions"):
        registry.register_strategy(bad_adapter)
    revised_project = project.model_copy(
        update={
            "version": 2,
            "allowed_models": (
                _MODEL.model_copy(update={"model_id": "another-model"}),
            ),
        }
    )
    assert registry.register_project(revised_project)
    with pytest.raises(RegistryConflict, match="permissions"):
        registry.register_strategy(_strategy(revised_project, _COMPACT))
    with pytest.raises(RegistryConflict, match="task family"):
        registry.register_task(
            task.model_copy(
                update={
                    "decision": task.decision.model_copy(
                        update={"task_family": "other"}
                    )
                }
            )
        )


def test_scoped_activation_and_revocation_keep_history(registered) -> None:
    registry, _, task = registered
    scope = task.scope
    assert registry.strategy_state(scope, _BASELINE) == "draft"
    assert registry.active_strategy(scope) is None
    with pytest.raises(RegistryConflict, match="requires an approved"):
        registry.set_active_strategy(
            scope, _COMPACT, expected_current=None, action_id="too-soon", reason="test"
        )
    with pytest.raises(RegistryConflict, match="transition is invalid"):
        registry.transition_strategy(
            scope,
            _COMPACT,
            expected_state="draft",
            state="approved",
            action_id="skip",
            reason="test",
        )
    _approved(registry, scope, _COMPACT)
    _approved(registry, scope, _FAST)
    first = registry.set_active_strategy(
        scope, _COMPACT, expected_current=None, action_id="active-first", reason="test"
    )
    second = registry.set_active_strategy(
        scope,
        _FAST,
        expected_current=_COMPACT,
        action_id="active-second",
        reason="test",
    )
    assert registry.strategy_state(scope, _COMPACT) == "approved"
    assert registry.strategy_state(scope, _FAST) == "active"
    assert registry.active_deployment(scope) == second
    assert registry.deployment_history(scope) == (first, second)
    assert second.previous == _COMPACT
    revocation = registry.transition_strategy(
        scope,
        _FAST,
        expected_state="active",
        state="revoked",
        action_id="revoke",
        reason="test",
    )
    cleared = registry.active_deployment(scope)
    assert cleared is not None
    assert (cleared.previous, cleared.strategy, cleared.action_id) == (
        _FAST,
        None,
        revocation.action_id,
    )
    assert registry.active_strategy(scope) is None
    assert registry.strategy_state(scope, _FAST) == "revoked"
    assert registry.lifecycle_history(scope, _FAST)[-1] == revocation
    with pytest.raises(RegistryConflict, match="requires an approved"):
        registry.set_active_strategy(
            scope,
            _FAST,
            expected_current=None,
            action_id="after-revocation",
            reason="test",
        )
    second_task_scope = scope.model_copy(update={"task_version": 2})
    assert registry.register_task(task.model_copy(update={"scope": second_task_scope}))
    assert registry.strategy_state(second_task_scope, _FAST) == "draft"
    assert registry.active_strategy(second_task_scope) is None


def test_shared_transaction_rolls_back_and_active_compare_and_set_serializes(
    registered,
) -> None:
    registry, _, task = registered
    scope = task.scope
    _approved(registry, scope, _COMPACT)
    _approved(registry, scope, _FAST)
    with (
        pytest.raises(RuntimeError, match="forced rollback"),
        registry.transaction() as connection,
    ):
        registry.set_active_strategy(
            scope,
            _COMPACT,
            expected_current=None,
            action_id="rollback",
            reason="test",
            connection=connection,
        )
        assert registry.active_strategy(scope, connection=connection) == _COMPACT
        raise RuntimeError("forced rollback")
    assert registry.deployment_history(scope) == ()
    barrier = Barrier(2)

    def activate(ref: StrategyRef) -> StrategyRef | None:
        concurrent = SQLiteRuntimeRegistry(registry.path)
        barrier.wait(timeout=5)
        try:
            concurrent.set_active_strategy(
                scope,
                ref,
                expected_current=None,
                action_id=ref.strategy_id,
                reason="test",
            )
        except RegistryConflict:
            return None
        return ref

    with ThreadPoolExecutor(max_workers=2) as workers:
        attempted = tuple(workers.map(activate, (_COMPACT, _FAST)))
    assert attempted.count(None) == 1
    assert registry.active_strategy(scope) in attempted
    assert len(registry.deployment_history(scope)) == 1
