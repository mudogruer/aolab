"""Versioned project, task, and strategy definitions for a single-host runtime."""

import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from agent_optimizer_lab.contracts import CostUsd, Count, NonNegativeFloat, RequiredText
from agent_optimizer_lab.control import ModelAccess, input_digest
from agent_optimizer_lab.decision import DecisionTask
from agent_optimizer_lab.optimization.candidates import RegisteredConfiguration
from agent_optimizer_lab.providers.catalog import ProviderStrategy

_CONFIG = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
_SCHEMA = 1
type PositiveCount = Annotated[Count, Field(gt=0, le=2**63 - 1)]
type StrategyState = Literal[
    "draft",
    "experimental",
    "evaluated",
    "eligible-for-review",
    "approved",
    "active",
    "rejected",
    "deprecated",
    "revoked",
]
_TRANSITIONS: dict[StrategyState, frozenset[StrategyState]] = {
    "draft": frozenset({"experimental", "deprecated", "revoked"}),
    "experimental": frozenset({"evaluated", "rejected", "deprecated", "revoked"}),
    "evaluated": frozenset(
        {"eligible-for-review", "rejected", "deprecated", "revoked"}
    ),
    "eligible-for-review": frozenset({"approved", "rejected", "deprecated", "revoked"}),
    "approved": frozenset({"deprecated", "revoked"}),
    "active": frozenset({"deprecated", "revoked"}),
    "rejected": frozenset({"revoked"}),
    "deprecated": frozenset({"revoked"}),
    "revoked": frozenset(),
}


class StrategyRef(BaseModel):
    """Exact strategy version within a project revision."""

    model_config = _CONFIG

    strategy_id: RequiredText
    version: RequiredText


class DeploymentScope(BaseModel):
    """Exact project and task revisions in which a strategy can be deployed."""

    model_config = _CONFIG

    project_id: RequiredText
    project_version: PositiveCount
    task_id: RequiredText
    task_version: PositiveCount

    @property
    def digest(self) -> str:
        return input_digest(self.model_dump(mode="json"))


class ProjectLimits(BaseModel):
    """Project ceilings. Each authorization can reserve a smaller allowance."""

    model_config = _CONFIG

    max_requests: PositiveCount
    max_cost_usd: CostUsd
    max_model_calls: Count = 0
    max_tool_calls: Count = 0
    call_timeout_seconds: Annotated[NonNegativeFloat, Field(gt=0)] = 10.0
    max_input_bytes: PositiveCount = 65_536


class ProjectDefinition(BaseModel):
    """Configuration for one project revision, with an explicit standard baseline."""

    model_config = _CONFIG

    project_id: RequiredText
    version: PositiveCount
    task_families: tuple[RequiredText, ...] = Field(min_length=1)
    adapter_ids: tuple[RequiredText, ...] = Field(min_length=1)
    baseline: StrategyRef
    allowed_strategies: tuple[StrategyRef, ...] = Field(min_length=1)
    allowed_models: tuple[ModelAccess, ...] = Field(min_length=1)
    limits: ProjectLimits
    data_handling: Literal["metadata-only"] = "metadata-only"
    retention_days: PositiveCount = 90
    optimization_policies: tuple[RequiredText, ...] = ()

    @model_validator(mode="after")
    def _validate_permissions(self) -> Self:
        groups = (
            self.task_families,
            self.adapter_ids,
            self.allowed_strategies,
            self.allowed_models,
            self.optimization_policies,
        )
        if any(len(set(group)) != len(group) for group in groups):
            raise ValueError("project permissions must be unique")
        if self.baseline not in self.allowed_strategies:
            raise ValueError("the baseline must be an allowed strategy version")
        return self


class TaskDefinition(BaseModel):
    """Task requirements and its host-installed input and output contract IDs."""

    model_config = _CONFIG

    scope: DeploymentScope
    input_contract_id: RequiredText
    output_contract_id: RequiredText
    decision: DecisionTask


class StrategyDefinition(BaseModel):
    """A strategy/configuration and its host-installed adapter's identifier."""

    model_config = _CONFIG

    project_id: RequiredText
    project_version: PositiveCount
    adapter_id: RequiredText
    registration: RegisteredConfiguration
    provider: ProviderStrategy | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @property
    def ref(self) -> StrategyRef:
        option = self.registration.option
        return StrategyRef(strategy_id=option.strategy_id, version=option.version)


class LifecycleEvent(BaseModel):
    model_config = _CONFIG

    sequence: PositiveCount
    scope: DeploymentScope
    strategy: StrategyRef
    previous_state: StrategyState
    state: StrategyState
    action_id: RequiredText
    reason: RequiredText
    at: AwareDatetime


class DeploymentEvent(BaseModel):
    model_config = _CONFIG

    sequence: PositiveCount
    scope: DeploymentScope
    previous: StrategyRef | None
    strategy: StrategyRef | None
    action_id: RequiredText
    reason: RequiredText
    at: AwareDatetime


class RegistryConflict(ValueError):
    """A registry mutation failed a scope, identity, or lifecycle condition."""


_CREATE = (
    """CREATE TABLE IF NOT EXISTS runtime_registry_schema (
        singleton INTEGER PRIMARY KEY CHECK (singleton = 1), version INTEGER NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS runtime_registry_projects (
        project_id TEXT NOT NULL, version INTEGER NOT NULL, payload TEXT NOT NULL,
        PRIMARY KEY (project_id, version)
    )""",
    """CREATE TABLE IF NOT EXISTS runtime_registry_tasks (
        project_id TEXT NOT NULL, project_version INTEGER NOT NULL,
        task_id TEXT NOT NULL, version INTEGER NOT NULL, payload TEXT NOT NULL,
        PRIMARY KEY (project_id, project_version, task_id, version),
        FOREIGN KEY (project_id, project_version)
            REFERENCES runtime_registry_projects(project_id, version)
    )""",
    """CREATE TABLE IF NOT EXISTS runtime_registry_strategies (
        project_id TEXT NOT NULL, project_version INTEGER NOT NULL,
        strategy_id TEXT NOT NULL, version TEXT NOT NULL, payload TEXT NOT NULL,
        PRIMARY KEY (project_id, project_version, strategy_id, version),
        FOREIGN KEY (project_id, project_version)
            REFERENCES runtime_registry_projects(project_id, version)
    )""",
    """CREATE TABLE IF NOT EXISTS runtime_registry_lifecycle (
        sequence INTEGER PRIMARY KEY, scope_sha256 TEXT NOT NULL,
        strategy_id TEXT NOT NULL, version TEXT NOT NULL,
        action_id TEXT NOT NULL UNIQUE, payload TEXT NOT NULL
    )""",
    """CREATE INDEX IF NOT EXISTS runtime_registry_lifecycle_scope
        ON runtime_registry_lifecycle (scope_sha256, strategy_id, version, sequence)""",
    """CREATE TABLE IF NOT EXISTS runtime_registry_deployments (
        sequence INTEGER PRIMARY KEY, scope_sha256 TEXT NOT NULL,
        action_id TEXT NOT NULL UNIQUE, payload TEXT NOT NULL
    )""",
    """CREATE INDEX IF NOT EXISTS runtime_registry_deployment_scope
        ON runtime_registry_deployments (scope_sha256, sequence)""",
)


class SQLiteRuntimeRegistry:
    """SQLite registry for trusted host operations and transactional admission reads.

    A host promotion service verifies evidence and the owner's authorization before
    recording approvals here. Callers supplying a connection own its transaction.
    """

    def __init__(
        self, path: Path, *, now: Callable[[], datetime] | None = None
    ) -> None:
        if str(path) == ":memory:":
            raise ValueError("runtime registry needs a persistent path")
        self.path = path.resolve()
        self._now = now if now is not None else lambda: datetime.now(UTC)
        with self.transaction() as connection:
            connection.execute(_CREATE[0])
            found = connection.execute(
                "SELECT version FROM runtime_registry_schema WHERE singleton = 1"
            ).fetchone()
            if found is not None and found[0] != _SCHEMA:
                raise RuntimeError("unsupported runtime registry schema version")
            for statement in _CREATE[1:]:
                connection.execute(statement)
            if found is None:
                connection.execute(
                    "INSERT INTO runtime_registry_schema VALUES (1, ?)", (_SCHEMA,)
                )

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Own one write transaction, shareable with other runtime stores."""
        with closing(sqlite3.connect(self.path, timeout=5)) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA synchronous = FULL")
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                yield connection

    @contextmanager
    def _using(
        self, connection: sqlite3.Connection | None, *, write: bool = False
    ) -> Iterator[sqlite3.Connection]:
        if connection is not None:
            if write and not connection.in_transaction:
                raise ValueError("registry writes need the caller's active transaction")
            yield connection
        elif write:
            with self.transaction() as connection:
                yield connection
        else:
            with closing(sqlite3.connect(self.path, timeout=5)) as connection:
                yield connection

    def register_project(
        self,
        project: ProjectDefinition,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> bool:
        project = ProjectDefinition.model_validate(project)
        with self._using(connection, write=True) as conn:
            previous = self.get_project(
                project.project_id, project.version, connection=conn
            )
            return _insert_version(
                conn,
                project,
                previous,
                "INSERT INTO runtime_registry_projects VALUES (?, ?, ?)",
                (project.project_id, project.version),
            )

    def register_task(
        self, task: TaskDefinition, *, connection: sqlite3.Connection | None = None
    ) -> bool:
        task = TaskDefinition.model_validate(task)
        scope = task.scope
        with self._using(connection, write=True) as conn:
            project = self.get_project(
                scope.project_id, scope.project_version, connection=conn
            )
            if (
                project is None
                or task.decision.task_family not in project.task_families
            ):
                raise RegistryConflict(
                    "task family is unavailable in the project revision"
                )
            return _insert_version(
                conn,
                task,
                self.get_task(scope, connection=conn),
                "INSERT INTO runtime_registry_tasks VALUES (?, ?, ?, ?, ?)",
                (
                    scope.project_id,
                    scope.project_version,
                    scope.task_id,
                    scope.task_version,
                ),
            )

    def register_strategy(
        self,
        strategy: StrategyDefinition,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> bool:
        strategy = StrategyDefinition.model_validate(strategy)
        option = strategy.registration.option
        model = ModelAccess(
            provider_id=option.profile.provider_id, model_id=option.profile.model_id
        )
        ref = strategy.ref
        with self._using(connection, write=True) as conn:
            project = self.get_project(
                strategy.project_id, strategy.project_version, connection=conn
            )
            if (
                project is None
                or ref not in project.allowed_strategies
                or strategy.adapter_id not in project.adapter_ids
                or model not in project.allowed_models
                or not option.task_families.issubset(project.task_families)
            ):
                raise RegistryConflict(
                    "strategy exceeds the project revision's permissions"
                )
            if ref == project.baseline and strategy.registration.variant != "baseline":
                raise RegistryConflict(
                    "project baseline must use a baseline registration"
                )
            return _insert_version(
                conn,
                strategy,
                self.get_strategy(
                    strategy.project_id, strategy.project_version, ref, connection=conn
                ),
                "INSERT INTO runtime_registry_strategies VALUES (?, ?, ?, ?, ?)",
                (
                    strategy.project_id,
                    strategy.project_version,
                    ref.strategy_id,
                    ref.version,
                ),
            )

    def get_project(
        self,
        project_id: str,
        version: int,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> ProjectDefinition | None:
        with self._using(connection) as conn:
            return _record(
                ProjectDefinition,
                conn.execute(
                    "SELECT payload FROM runtime_registry_projects "
                    "WHERE project_id = ? AND version = ?",
                    (project_id, version),
                ),
            )

    def list_projects(
        self, *, project_id: str | None = None
    ) -> tuple[ProjectDefinition, ...]:
        with self._using(None) as conn:
            if project_id is None:
                rows = conn.execute(
                    "SELECT payload FROM runtime_registry_projects "
                    "ORDER BY project_id, version"
                )
            else:
                rows = conn.execute(
                    "SELECT payload FROM runtime_registry_projects "
                    "WHERE project_id = ? ORDER BY version",
                    (project_id,),
                )
            return tuple(ProjectDefinition.model_validate_json(row[0]) for row in rows)

    def get_task(
        self, scope: DeploymentScope, *, connection: sqlite3.Connection | None = None
    ) -> TaskDefinition | None:
        scope = DeploymentScope.model_validate(scope)
        with self._using(connection) as conn:
            return _record(
                TaskDefinition,
                conn.execute(
                    "SELECT payload FROM runtime_registry_tasks WHERE project_id = ? "
                    "AND project_version = ? AND task_id = ? AND version = ?",
                    (
                        scope.project_id,
                        scope.project_version,
                        scope.task_id,
                        scope.task_version,
                    ),
                ),
            )

    def list_tasks(
        self, project_id: str, project_version: int
    ) -> tuple[TaskDefinition, ...]:
        with self._using(None) as conn:
            rows = conn.execute(
                "SELECT payload FROM runtime_registry_tasks WHERE project_id = ? "
                "AND project_version = ? ORDER BY task_id, version",
                (project_id, project_version),
            )
            return tuple(TaskDefinition.model_validate_json(row[0]) for row in rows)

    def get_strategy(
        self,
        project_id: str,
        project_version: int,
        ref: StrategyRef,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> StrategyDefinition | None:
        ref = StrategyRef.model_validate(ref)
        with self._using(connection) as conn:
            return _record(
                StrategyDefinition,
                conn.execute(
                    "SELECT payload FROM runtime_registry_strategies "
                    "WHERE project_id = ? AND project_version = ? "
                    "AND strategy_id = ? AND version = ?",
                    (project_id, project_version, ref.strategy_id, ref.version),
                ),
            )

    def list_strategies(
        self, project_id: str, project_version: int
    ) -> tuple[StrategyDefinition, ...]:
        with self._using(None) as conn:
            rows = conn.execute(
                "SELECT payload FROM runtime_registry_strategies WHERE project_id = ? "
                "AND project_version = ? ORDER BY strategy_id, version",
                (project_id, project_version),
            )
            return tuple(StrategyDefinition.model_validate_json(row[0]) for row in rows)

    def strategy_state(
        self,
        scope: DeploymentScope,
        ref: StrategyRef,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> StrategyState:
        scope = DeploymentScope.model_validate(scope)
        ref = StrategyRef.model_validate(ref)
        with self._using(connection) as conn:
            self._check_target(conn, scope, ref)
            return self._state(conn, scope, ref)

    def transition_strategy(
        self,
        scope: DeploymentScope,
        ref: StrategyRef,
        *,
        expected_state: StrategyState,
        state: StrategyState,
        action_id: str,
        reason: str,
        connection: sqlite3.Connection | None = None,
    ) -> LifecycleEvent:
        """Record a trusted host lifecycle action after its policy checks."""
        event = LifecycleEvent(
            sequence=1,
            scope=scope,
            strategy=ref,
            previous_state=expected_state,
            state=state,
            action_id=action_id,
            reason=reason,
            at=self._now(),
        )
        with self._using(connection, write=True) as conn:
            self._check_target(conn, event.scope, event.strategy)
            current = self._state(conn, event.scope, event.strategy)
            if current != event.previous_state or state not in _TRANSITIONS[current]:
                raise RegistryConflict(
                    "strategy lifecycle changed or transition is invalid"
                )
            inserted = _append_event(
                conn,
                event,
                "INSERT INTO runtime_registry_lifecycle "
                "(scope_sha256, strategy_id, version, action_id, payload) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    event.scope.digest,
                    event.strategy.strategy_id,
                    event.strategy.version,
                    event.action_id,
                ),
            )
            if current == "active":
                self._write_deployment(
                    conn,
                    event.scope,
                    None,
                    event.strategy,
                    event.action_id,
                    event.reason,
                )
            return inserted

    def lifecycle_history(
        self,
        scope: DeploymentScope,
        ref: StrategyRef,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> tuple[LifecycleEvent, ...]:
        scope = DeploymentScope.model_validate(scope)
        ref = StrategyRef.model_validate(ref)
        with self._using(connection) as conn:
            rows = conn.execute(
                "SELECT sequence, payload FROM runtime_registry_lifecycle "
                "WHERE scope_sha256 = ? AND strategy_id = ? AND version = ? "
                "ORDER BY sequence",
                (scope.digest, ref.strategy_id, ref.version),
            )
            return tuple(_event(LifecycleEvent, row) for row in rows)

    def active_strategy(
        self, scope: DeploymentScope, *, connection: sqlite3.Connection | None = None
    ) -> StrategyRef | None:
        event = self.active_deployment(scope, connection=connection)
        return event.strategy if event is not None else None

    def active_deployment(
        self, scope: DeploymentScope, *, connection: sqlite3.Connection | None = None
    ) -> DeploymentEvent | None:
        """Return the latest deployment event, including a recorded clear."""
        scope = DeploymentScope.model_validate(scope)
        with self._using(connection) as conn:
            return self._latest_deployment(conn, scope)

    def set_active_strategy(
        self,
        scope: DeploymentScope,
        ref: StrategyRef | None,
        *,
        expected_current: StrategyRef | None,
        action_id: str,
        reason: str,
        connection: sqlite3.Connection | None = None,
    ) -> DeploymentEvent:
        """Activate or clear a deployment using compare-and-set."""
        scope = DeploymentScope.model_validate(scope)
        if ref is not None:
            ref = StrategyRef.model_validate(ref)
        with self._using(connection, write=True) as conn:
            current = self._active(conn, scope)
            if current != expected_current or current == ref:
                raise RegistryConflict(
                    "active strategy changed or deployment is unchanged"
                )
            if ref is not None:
                self._check_target(conn, scope, ref)
                if self._state(conn, scope, ref) != "approved":
                    raise RegistryConflict(
                        "deployment requires an approved strategy version"
                    )
            return self._write_deployment(conn, scope, ref, current, action_id, reason)

    def deployment_history(
        self, scope: DeploymentScope, *, connection: sqlite3.Connection | None = None
    ) -> tuple[DeploymentEvent, ...]:
        scope = DeploymentScope.model_validate(scope)
        with self._using(connection) as conn:
            rows = conn.execute(
                "SELECT sequence, payload FROM runtime_registry_deployments "
                "WHERE scope_sha256 = ? ORDER BY sequence",
                (scope.digest,),
            )
            return tuple(_event(DeploymentEvent, row) for row in rows)

    def _check_target(
        self, connection: sqlite3.Connection, scope: DeploymentScope, ref: StrategyRef
    ) -> None:
        task = self.get_task(scope, connection=connection)
        strategy = self.get_strategy(
            scope.project_id, scope.project_version, ref, connection=connection
        )
        if (
            task is None
            or strategy is None
            or task.decision.task_family
            not in strategy.registration.option.task_families
        ):
            raise RegistryConflict(
                "strategy has no applicable registration in the task scope"
            )

    def _state(
        self, connection: sqlite3.Connection, scope: DeploymentScope, ref: StrategyRef
    ) -> StrategyState:
        if self._active(connection, scope) == ref:
            return "active"
        row = connection.execute(
            "SELECT sequence, payload FROM runtime_registry_lifecycle "
            "WHERE scope_sha256 = ? AND strategy_id = ? AND version = ? "
            "ORDER BY sequence DESC LIMIT 1",
            (scope.digest, ref.strategy_id, ref.version),
        ).fetchone()
        return _event(LifecycleEvent, row).state if row is not None else "draft"

    def _active(
        self, connection: sqlite3.Connection, scope: DeploymentScope
    ) -> StrategyRef | None:
        event = self._latest_deployment(connection, scope)
        return event.strategy if event is not None else None

    @staticmethod
    def _latest_deployment(
        connection: sqlite3.Connection, scope: DeploymentScope
    ) -> DeploymentEvent | None:
        row = connection.execute(
            "SELECT sequence, payload FROM runtime_registry_deployments "
            "WHERE scope_sha256 = ? ORDER BY sequence DESC LIMIT 1",
            (scope.digest,),
        ).fetchone()
        return _event(DeploymentEvent, row) if row is not None else None

    def _write_deployment(
        self,
        connection: sqlite3.Connection,
        scope: DeploymentScope,
        ref: StrategyRef | None,
        previous: StrategyRef | None,
        action_id: str,
        reason: str,
    ) -> DeploymentEvent:
        event = DeploymentEvent(
            sequence=1,
            scope=scope,
            previous=previous,
            strategy=ref,
            action_id=action_id,
            reason=reason,
            at=self._now(),
        )
        return _append_event(
            connection,
            event,
            "INSERT INTO runtime_registry_deployments "
            "(scope_sha256, action_id, payload) VALUES (?, ?, ?)",
            (scope.digest, event.action_id),
        )


def _insert_version[Record: BaseModel](
    connection: sqlite3.Connection,
    record: Record,
    previous: Record | None,
    statement: str,
    keys: tuple[int | str, ...],
) -> bool:
    if previous is not None:
        if previous != record:
            raise RegistryConflict("registered revisions cannot be modified")
        return False
    connection.execute(statement, (*keys, record.model_dump_json()))
    return True


def _record[Record: BaseModel](
    model: type[Record], cursor: sqlite3.Cursor
) -> Record | None:
    row = cursor.fetchone()
    return model.model_validate_json(row[0]) if row is not None else None


def _event[Event: (LifecycleEvent, DeploymentEvent)](
    model: type[Event], row: tuple[int, str]
) -> Event:
    return model.model_validate(json.loads(row[1]) | {"sequence": row[0]})


def _append_event[Event: (LifecycleEvent, DeploymentEvent)](
    connection: sqlite3.Connection, event: Event, statement: str, keys: tuple[str, ...]
) -> Event:
    try:
        cursor = connection.execute(
            statement, (*keys, event.model_dump_json(exclude={"sequence"}))
        )
    except sqlite3.IntegrityError as exc:
        raise RegistryConflict("registry action was already recorded") from exc
    if cursor.lastrowid is None:
        raise RuntimeError("SQLite did not return the new registry event sequence")
    return event.model_copy(update={"sequence": cursor.lastrowid})
