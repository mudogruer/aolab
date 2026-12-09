"""SQLite authority for scoped runtime admission and durable execution accounting."""

import hashlib
import math
import os
import re
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from agent_optimizer_lab.contracts import (
    CostUsd,
    Count,
    MetricResult,
    NonNegativeFloat,
    StrictBool,
)
from agent_optimizer_lab.control import ModelAccess, input_digest
from agent_optimizer_lab.providers.catalog import (
    ProviderIdentity,
    ProviderLimits,
    ProviderTelemetry,
    RecordRef,
)
from agent_optimizer_lab.research import (
    Digest,
    PublicId,
    ResearchModel,
    Timestamp,
    _add_reservation,
)

_SCHEMA_VERSION = 1
type Revalidate = Callable[[sqlite3.Connection], None]
type AuthorizationMode = Literal["runtime", "research"]
PositiveCount = Annotated[Count, Field(gt=0)]
type AttemptState = Literal[
    "admitted",
    "potentially_dispatched",
    "response_observed",
    "observation_stored",
    "settled",
    "uncertain",
    "cancelled",
]


class RuntimeLedgerError(RuntimeError):
    """Stable code for a refused transition or unavailable ledger."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class ProviderCapacityIssue(ResearchModel):
    scope: Literal["project", "connection"]
    identity: PublicId
    resource: Literal["requests", "model_calls", "cost_usd"]
    required: Count | CostUsd
    remaining: Count | CostUsd


class ProviderCapacityError(RuntimeLedgerError):
    def __init__(self, issues: tuple[ProviderCapacityIssue, ...]) -> None:
        self.issues = issues
        super().__init__(f"provider-{issues[0].scope}-quota-exhausted")


@dataclass
class _Capacity:
    requests: int = 0
    calls: int = 0
    cost: Decimal = Decimal(0)

    def add(self, cost: Decimal, calls: int) -> None:
        self.requests += 1
        self.calls += calls
        self.cost = _add_reservation(self.cost, cost)


def _capacity_rows(
    scope: Literal["project", "connection"],
    identity: str,
    resources: tuple[
        tuple[
            Literal["requests", "model_calls", "cost_usd"], int | Decimal, int | Decimal
        ],
        ...,
    ],
) -> list[tuple[ProviderCapacityIssue, bool]]:
    return [
        (
            ProviderCapacityIssue(
                scope=scope,
                identity=identity,
                resource=resource,
                required=required,
                remaining=max(remaining, Decimal(0) if resource == "cost_usd" else 0),
            ),
            required > remaining,
        )
        for resource, required, remaining in resources
    ]


class RuntimeBinding(ResearchModel):
    """One exact permitted task, strategy, configuration and backend."""

    task_id: PublicId
    task_version: Count = Field(gt=0)
    strategy_id: PublicId
    strategy_version: PublicId
    configuration_sha256: Digest
    model: ModelAccess
    provider: ProviderIdentity | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class RuntimeIntent(RuntimeBinding):
    """One immutable request and its worst-case resource reservation."""

    project_id: PublicId
    project_version: Count = Field(gt=0)
    request_id: PublicId
    operation: PublicId = "execute"
    mode: AuthorizationMode = "runtime"
    decision_reasons: tuple[PublicId, ...] = ()
    evidence_refs: tuple[tuple[PublicId, PositiveCount], ...] = ()
    input_sha256: Digest
    reservation_usd: CostUsd
    model_calls: Count
    tool_calls: Count
    deadline: Timestamp
    provider_request_sha256: Digest | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @property
    def digest(self) -> str:
        return input_digest(self.model_dump(mode="json"))

    @property
    def binding(self) -> RuntimeBinding:
        return RuntimeBinding.model_validate(
            self.model_dump(include=set(RuntimeBinding.model_fields))
        )


class RuntimeAuthorization(ResearchModel):
    """Owner-installed quota and exact authority for one project revision."""

    authorization_id: PublicId
    project_id: PublicId
    project_version: Count = Field(gt=0)
    bindings: tuple[RuntimeBinding, ...] = Field(min_length=1)
    operations: tuple[PublicId, ...] = Field(default=("execute",), min_length=1)
    mode: AuthorizationMode = "runtime"
    intent_sha256: Digest | None = None
    expires_at: Timestamp
    max_requests: Count = Field(gt=0)
    max_model_calls: Count
    max_tool_calls: Count
    max_cost_usd: CostUsd

    @model_validator(mode="after")
    def _claim_scope(self) -> Self:
        if len(set(self.bindings)) != len(self.bindings):
            raise ValueError("authorization bindings must be unique")
        if len(set(self.operations)) != len(self.operations):
            raise ValueError("authorization operations must be unique")
        if self.mode == "research":
            if self.intent_sha256 is None or self.max_requests != 1:
                raise ValueError("a research authorization binds one exact intent")
        elif self.intent_sha256 is not None:
            raise ValueError(
                "ordinary runtime authorization cannot bind a research run"
            )
        return self


class RuntimeUsage(ResearchModel):
    """Accounted consumption, including reservations that are still unresolved."""

    requests_used: Count = 0
    cost_usd: CostUsd = Decimal(0)
    model_calls: Count = 0
    tool_calls: Count = 0
    blocked: StrictBool = False
    revoked: StrictBool = False


class RuntimeObservation(ResearchModel):
    """Trusted result metadata with no request or response bodies."""

    dispatch_sha256: Digest
    status: Literal["success", "error", "timeout"]
    metrics: MetricResult
    output_valid: StrictBool | None = None
    provider: ProviderTelemetry | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class RuntimeAttempt(ResearchModel):
    authorization_id: PublicId
    intent: RuntimeIntent
    state: AttemptState = "admitted"
    created_at: Timestamp
    updated_at: Timestamp
    dispatch_sha256: Digest | None = None
    effective_timeout_seconds: NonNegativeFloat | None = None
    observation: RuntimeObservation | None = None
    cancel_requested: StrictBool = False
    artifact_state: Literal["pending", "published", "failed"] = "pending"
    artifact_sha256: Digest | None = None


class Admission(ResearchModel):
    attempt: RuntimeAttempt
    created: StrictBool


class RuntimeAuditEvent(ResearchModel):
    sequence: Count = Field(gt=0)
    occurred_at: Timestamp
    authorization_id: PublicId
    project_id: PublicId
    request_id: PublicId | None = None
    event: PublicId


def _accounted_provider_usage(attempt: RuntimeAttempt) -> tuple[Decimal, int]:
    if attempt.state == "cancelled" and attempt.dispatch_sha256 is None:
        return Decimal(0), 0
    cost = attempt.intent.reservation_usd
    calls = attempt.intent.model_calls
    observation = attempt.observation
    if (
        attempt.state == "settled"
        and observation is not None
        and observation.status != "timeout"
    ):
        if observation.metrics.cost_usd is not None:
            cost = observation.metrics.cost_usd
        if observation.metrics.model_calls is not None:
            calls = observation.metrics.model_calls
    return cost, calls


class SQLiteExecutionLedger:
    """Single-host, cooperative runtime authority.

    Register grants through a trusted owner boundary. The optional validation
    callback is host-owned and can check registry state in the same database
    transaction. A fresh admission may dispatch once. Reopening its receipt
    exposes durable progress but never confers permission to retry a call.
    """

    def __init__(
        self, path: Path, *, now: Callable[[], datetime] | None = None
    ) -> None:
        if str(path) == ":memory:":
            raise ValueError("execution ledger needs a persistent path")
        self._path = path.resolve()
        self._now = now or (lambda: datetime.now(UTC))
        self._dispatch_claims: dict[tuple[str, str], int] = {}
        self._migrate()

    @property
    def path(self) -> Path:
        """Canonical database path for an atomic registry and ledger deployment."""
        return self._path

    @contextmanager
    def _connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        try:
            connection = sqlite3.connect(self._path, timeout=5)
            try:
                connection.row_factory = sqlite3.Row
                connection.execute("PRAGMA foreign_keys = ON")
                if write:
                    connection.execute("PRAGMA synchronous = FULL")
                connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                with connection:
                    yield connection
            finally:
                connection.close()
        except sqlite3.DatabaseError as exc:
            raise RuntimeLedgerError("ledger-unavailable") from exc

    def _migrate(self) -> None:
        with self._connect(write=True) as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS runtime_ledger_schema (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                version INTEGER NOT NULL
            )""")
            row = connection.execute(
                "SELECT version FROM runtime_ledger_schema WHERE singleton = 1"
            ).fetchone()
            if row is not None:
                if row["version"] != _SCHEMA_VERSION:
                    raise RuntimeLedgerError("ledger-schema-unsupported")
                self._migrate_capacity(connection)
                return
            connection.execute("""CREATE TABLE runtime_authorizations (
                authorization_id TEXT PRIMARY KEY NOT NULL,
                grant_json TEXT NOT NULL,
                grant_sha256 TEXT NOT NULL,
                usage_json TEXT NOT NULL,
                usage_sha256 TEXT NOT NULL
            )""")
            connection.execute("""CREATE TABLE runtime_attempts (
                project_id TEXT NOT NULL,
                request_id TEXT NOT NULL,
                authorization_id TEXT NOT NULL
                    REFERENCES runtime_authorizations (authorization_id),
                snapshot_json TEXT NOT NULL,
                snapshot_sha256 TEXT NOT NULL,
                PRIMARY KEY (project_id, request_id)
            )""")
            connection.execute("""CREATE TABLE runtime_execution_audit (
                sequence INTEGER PRIMARY KEY,
                occurred_at TEXT NOT NULL,
                authorization_id TEXT NOT NULL,
                project_id TEXT NOT NULL,
                request_id TEXT,
                event TEXT NOT NULL
            )""")
            connection.execute("""CREATE INDEX runtime_execution_audit_by_project
                ON runtime_execution_audit (project_id, sequence)""")
            connection.execute(
                "INSERT INTO runtime_ledger_schema VALUES (1, ?)", (_SCHEMA_VERSION,)
            )
            self._migrate_capacity(connection)

    def _migrate_capacity(self, connection: sqlite3.Connection) -> None:
        """Backfill exact, digest-checked counters from existing receipts once."""
        connection.execute("""CREATE TABLE IF NOT EXISTS runtime_capacity_state (
            singleton INTEGER PRIMARY KEY CHECK (singleton = 1), dirty INTEGER NOT NULL
        )""")
        if connection.execute("SELECT 1 FROM runtime_capacity_state").fetchone():
            return
        connection.execute("""CREATE TABLE runtime_capacity_totals (
            scope TEXT NOT NULL, identity TEXT NOT NULL, usage_json TEXT NOT NULL,
            usage_sha256 TEXT NOT NULL, PRIMARY KEY (scope, identity)
        )""")
        connection.execute("INSERT INTO runtime_capacity_state VALUES (1, 0)")
        for project, request in connection.execute(
            "SELECT project_id, request_id FROM runtime_attempts"
        ):
            self._adjust_capacity(
                connection, None, self._require_attempt(connection, project, request)
            )
        # Unmediated edits must not leave the quota reader using stale totals.
        connection.execute("""CREATE TRIGGER runtime_capacity_after_insert
            AFTER INSERT ON runtime_attempts BEGIN
                UPDATE runtime_capacity_state SET dirty = 1 WHERE singleton = 1;
            END""")
        connection.execute("""CREATE TRIGGER runtime_capacity_after_update
            AFTER UPDATE ON runtime_attempts BEGIN
                UPDATE runtime_capacity_state SET dirty = 1 WHERE singleton = 1;
            END""")
        connection.execute("""CREATE TRIGGER runtime_capacity_after_delete
            AFTER DELETE ON runtime_attempts BEGIN
                UPDATE runtime_capacity_state SET dirty = 1 WHERE singleton = 1;
            END""")
        connection.execute("""CREATE TRIGGER runtime_capacity_totals_after_delete
            AFTER DELETE ON runtime_capacity_totals BEGIN
                UPDATE runtime_capacity_state SET dirty = 1 WHERE singleton = 1;
            END""")
        connection.execute("""CREATE TRIGGER runtime_capacity_totals_after_update
            AFTER UPDATE ON runtime_capacity_totals BEGIN
                UPDATE runtime_capacity_state SET dirty = 1 WHERE singleton = 1;
            END""")
        connection.execute("""CREATE TRIGGER runtime_capacity_totals_after_insert
            AFTER INSERT ON runtime_capacity_totals BEGIN
                UPDATE runtime_capacity_state SET dirty = 1 WHERE singleton = 1;
            END""")

    @staticmethod
    def _check_capacity_integrity(connection: sqlite3.Connection) -> None:
        row = connection.execute(
            "SELECT dirty FROM runtime_capacity_state WHERE singleton = 1"
        ).fetchone()
        if row is None or row[0] != 0:
            raise RuntimeLedgerError("ledger-capacity-integrity-error")

    @staticmethod
    def _capacity_usage(
        connection: sqlite3.Connection, scope: str, identity: str
    ) -> RuntimeUsage:
        row = connection.execute(
            "SELECT usage_json, usage_sha256 FROM runtime_capacity_totals "
            "WHERE scope = ? AND identity = ?",
            (scope, identity),
        ).fetchone()
        if row is None:
            return RuntimeUsage()
        try:
            return RuntimeUsage.model_validate_json(_verify_json(row[0], row[1]))
        except ValueError as exc:
            raise RuntimeLedgerError("ledger-capacity-integrity-error") from exc

    @staticmethod
    def _namespace(request_id: str) -> str | None:
        match = re.match(r"^(?:comparison|opt|hold|play)-[a-f0-9]{24}-", request_id)
        return match[0] if match else None

    @staticmethod
    def _contribution(
        attempt: RuntimeAttempt | None, *, namespace: bool
    ) -> tuple[int, Decimal, int, int]:
        if attempt is None:
            return 0, Decimal(0), 0, 0
        if (
            namespace
            and attempt.state == "cancelled"
            and attempt.dispatch_sha256 is None
        ):
            return 0, Decimal(0), 0, 0
        cost, calls = _accounted_provider_usage(attempt)
        return 1, cost, calls, attempt.intent.tool_calls

    def _adjust_capacity(
        self,
        connection: sqlite3.Connection,
        previous: RuntimeAttempt | None,
        updated: RuntimeAttempt,
    ) -> None:
        intent = updated.intent
        keys = [("project", intent.project_id)]
        if intent.provider is not None:
            keys.append(("connection", intent.provider.connection.identity))
        prefix = self._namespace(intent.request_id)
        if prefix is not None:
            keys.append(("namespace", intent.project_id + ":" + prefix))
        for scope, identity in keys:
            old_requests, old_cost, old_calls, old_tools = self._contribution(
                previous,
                namespace=scope == "namespace",
            )
            requests, cost, calls, tools = self._contribution(
                updated,
                namespace=scope == "namespace",
            )
            if (old_requests, old_cost, old_calls, old_tools) == (
                requests,
                cost,
                calls,
                tools,
            ):
                continue
            current = self._capacity_usage(connection, scope, identity)
            usage = RuntimeUsage(
                requests_used=current.requests_used + requests - old_requests,
                cost_usd=_add_reservation(
                    _add_reservation(current.cost_usd, old_cost.copy_negate()), cost
                ),
                model_calls=current.model_calls + calls - old_calls,
                tool_calls=current.tool_calls + tools - old_tools,
            )
            connection.execute(
                "INSERT INTO runtime_capacity_totals VALUES (?, ?, ?, ?) "
                "ON CONFLICT(scope, identity) DO UPDATE SET "
                "usage_json = excluded.usage_json, "
                "usage_sha256 = excluded.usage_sha256",
                (scope, identity, *_checked_json(usage)),
            )
        connection.execute(
            "UPDATE runtime_capacity_state SET dirty = 0 WHERE singleton = 1"
        )

    def register_authorization(self, authorization: RuntimeAuthorization) -> bool:
        """Register a new grant; an identical registration retains its ledger."""
        grant = RuntimeAuthorization.model_validate(authorization)
        with self._connect(write=True) as connection:
            previous = self._read_authorization(connection, grant.authorization_id)
            if previous is not None:
                if previous[0] != grant:
                    raise RuntimeLedgerError("authorization-identity-conflict")
                return False
            connection.execute(
                "INSERT INTO runtime_authorizations VALUES (?, ?, ?, ?, ?)",
                (
                    grant.authorization_id,
                    *_checked_json(grant),
                    *_checked_json(RuntimeUsage()),
                ),
            )
            self._audit(connection, grant, "authorization-registered")
        return True

    def get_authorization(self, authorization_id: str) -> RuntimeAuthorization | None:
        with self._connect() as connection:
            row = self._read_authorization(connection, authorization_id)
        return None if row is None else row[0]

    def list_authorizations(self, project_id: str) -> tuple[RuntimeAuthorization, ...]:
        """Read the public grant metadata for a single project."""
        with self._connect() as connection:
            identities = connection.execute(
                """SELECT authorization_id FROM runtime_authorizations
                WHERE json_extract(grant_json, '$.project_id') = ?
                ORDER BY authorization_id""",
                (project_id,),
            ).fetchall()
            return tuple(
                self._require_authorization(connection, row[0])[0] for row in identities
            )

    def authorization_usage(self, authorization_id: str) -> RuntimeUsage | None:
        with self._connect() as connection:
            row = self._read_authorization(connection, authorization_id)
        return None if row is None else row[1]

    def revoke_authorization(self, authorization_id: str) -> bool:
        """Prevent new admissions and dispatch without rewriting existing claims."""
        with self._connect(write=True) as connection:
            grant, usage = self._require_authorization(connection, authorization_id)
            if usage.revoked:
                return False
            self._save_usage(
                connection, authorization_id, usage.model_copy(update={"revoked": True})
            )
            self._audit(connection, grant, "authorization-revoked")
        return True

    def admit(
        self,
        authorization_id: str,
        intent: RuntimeIntent,
        *,
        validate: Revalidate | None = None,
    ) -> Admission:
        """Check scope, consume the request identity and reserve every quota."""
        intent = RuntimeIntent.model_validate(intent)
        with self._connect(write=True) as connection:
            grant, usage = self._require_authorization(connection, authorization_id)
            if (
                (intent.project_id, intent.project_version)
                != (grant.project_id, grant.project_version)
                or intent.mode != grant.mode
                or intent.operation not in grant.operations
                or intent.binding not in grant.bindings
            ):
                raise RuntimeLedgerError("intent-out-of-scope")
            if grant.mode == "research" and grant.intent_sha256 != intent.digest:
                raise RuntimeLedgerError("research-intent-mismatch")
            if usage.revoked:
                raise RuntimeLedgerError("authorization-revoked")
            previous = self._read_attempt(
                connection, intent.project_id, intent.request_id
            )
            if previous is not None:
                if (
                    previous.authorization_id != authorization_id
                    or previous.intent.digest != intent.digest
                ):
                    raise RuntimeLedgerError("request-identity-conflict")
                return Admission(attempt=previous, created=False)
            now = self._now()
            self._check_authorization(grant, usage, intent, now)
            if validate is not None:
                validate(connection)
                self._check_authorization(grant, usage, intent, self._now())
            updated = RuntimeUsage(
                requests_used=usage.requests_used + 1,
                cost_usd=_add_reservation(usage.cost_usd, intent.reservation_usd),
                model_calls=usage.model_calls + intent.model_calls,
                tool_calls=usage.tool_calls + intent.tool_calls,
            )
            if (
                updated.requests_used > grant.max_requests
                or updated.cost_usd > grant.max_cost_usd
                or updated.model_calls > grant.max_model_calls
                or updated.tool_calls > grant.max_tool_calls
            ):
                raise RuntimeLedgerError("authorization-quota-exhausted")
            attempt = RuntimeAttempt(
                authorization_id=authorization_id,
                intent=intent,
                created_at=now,
                updated_at=now,
            )
            self._check_capacity_integrity(connection)
            connection.execute(
                "INSERT INTO runtime_attempts VALUES (?, ?, ?, ?, ?)",
                (
                    intent.project_id,
                    intent.request_id,
                    authorization_id,
                    *_checked_json(attempt),
                ),
            )
            self._adjust_capacity(connection, None, attempt)
            self._save_usage(connection, authorization_id, updated)
            self._audit(connection, grant, "admitted", intent.request_id)
        self._dispatch_claims[(intent.project_id, intent.request_id)] = os.getpid()
        return Admission(attempt=attempt, created=True)

    def check_ready(
        self,
        project_id: str,
        request_id: str,
        *,
        validate: Revalidate | None = None,
    ) -> RuntimeAttempt:
        """Recheck the admitted request before loading authorized credentials."""
        with self._connect(write=True) as connection:
            return self._ready(connection, project_id, request_id, validate)[0]

    def begin_dispatch(
        self,
        project_id: str,
        request_id: str,
        *,
        actual_input_sha256: str,
        effective_timeout_seconds: float,
        validate: Revalidate | None = None,
    ) -> RuntimeAttempt:
        """Commit potential dispatch and bind the exact input and timeout."""
        with self._connect(write=True) as connection:
            attempt, grant = self._ready(connection, project_id, request_id, validate)
            intent = attempt.intent
            if intent.input_sha256 != actual_input_sha256:
                raise RuntimeLedgerError("dispatch-input-mismatch")
            remaining = (
                min(intent.deadline, grant.expires_at) - self._now()
            ).total_seconds()
            if remaining <= 0:
                raise RuntimeLedgerError("execution-deadline-expired")
            timeout = min(_positive_timeout(effective_timeout_seconds), remaining)
            dispatch_sha256 = input_digest(
                {
                    "intent_sha256": intent.digest,
                    "input_sha256": actual_input_sha256,
                    "timeout_seconds": timeout,
                }
            )
            dispatched = self._update(
                connection,
                attempt,
                "potentially-dispatched",
                state="potentially_dispatched",
                dispatch_sha256=dispatch_sha256,
                effective_timeout_seconds=timeout,
            )
        self._dispatch_claims.pop((project_id, request_id), None)
        return dispatched

    def note_response(self, project_id: str, request_id: str) -> RuntimeAttempt:
        """Record the return of a response before its observation is stored."""
        with self._connect(write=True) as connection:
            attempt = self._require_attempt(connection, project_id, request_id)
            _require_state(attempt, "potentially_dispatched")
            return self._update(
                connection, attempt, "response-observed", state="response_observed"
            )

    def record_observation(
        self, project_id: str, request_id: str, observation: RuntimeObservation
    ) -> RuntimeAttempt:
        """Durably store the allowlisted observation before quota settlement."""
        observation = RuntimeObservation.model_validate(observation)
        with self._connect(write=True) as connection:
            attempt = self._require_attempt(connection, project_id, request_id)
            if attempt.dispatch_sha256 != observation.dispatch_sha256:
                raise RuntimeLedgerError("observation-dispatch-mismatch")
            if attempt.observation is not None:
                if attempt.observation != observation:
                    raise RuntimeLedgerError("observation-identity-conflict")
                return attempt
            _require_state(attempt, "response_observed")
            return self._update(
                connection,
                attempt,
                "observation-stored",
                state="observation_stored",
                observation=observation,
            )

    def settle(self, project_id: str, request_id: str) -> RuntimeAttempt:
        """Settle only durable observations; unknown components retain reservation."""
        with self._connect(write=True) as connection:
            attempt = self._require_attempt(connection, project_id, request_id)
            if attempt.state == "settled":
                return attempt
            _require_state(attempt, "observation_stored")
            observation = attempt.observation
            if observation is None:
                raise RuntimeLedgerError("ledger-integrity-error")
            metrics = observation.metrics
            intent = attempt.intent
            cost = (
                intent.reservation_usd if metrics.cost_usd is None else metrics.cost_usd
            )
            model_calls = (
                intent.model_calls
                if metrics.model_calls is None
                else metrics.model_calls
            )
            tool_calls = (
                intent.tool_calls if metrics.tool_calls is None else metrics.tool_calls
            )
            contradictory_calls = model_calls == 0 and bool(
                metrics.input_tokens or metrics.output_tokens
            )
            if contradictory_calls:
                model_calls = intent.model_calls
            if observation.status == "timeout":
                cost = max(cost, intent.reservation_usd)
                model_calls = max(model_calls, intent.model_calls)
                tool_calls = max(tool_calls, intent.tool_calls)
            self._replace_reservation(
                connection,
                attempt,
                cost,
                model_calls,
                tool_calls,
                telemetry_breach=contradictory_calls,
            )
            return self._update(connection, attempt, "settled", state="settled")

    def mark_uncertain(self, project_id: str, request_id: str) -> RuntimeAttempt:
        """Retain the full reservation where a response could not be established."""
        with self._connect(write=True) as connection:
            attempt = self._require_attempt(connection, project_id, request_id)
            if attempt.state == "uncertain":
                return attempt
            _require_state(attempt, "potentially_dispatched", "response_observed")
            return self._update(connection, attempt, "uncertain", state="uncertain")

    def cancel(self, project_id: str, request_id: str) -> RuntimeAttempt:
        """Release only a proven pre-dispatch reserve; keep the request consumed."""
        with self._connect(write=True) as connection:
            attempt = self._require_attempt(connection, project_id, request_id)
            if attempt.cancel_requested or attempt.state in {"settled", "uncertain"}:
                return attempt
            if attempt.state == "admitted":
                self._replace_reservation(connection, attempt, Decimal(0), 0, 0)
                cancelled = self._update(
                    connection,
                    attempt,
                    "cancelled",
                    state="cancelled",
                    cancel_requested=True,
                )
            else:
                cancelled = self._update(
                    connection, attempt, "cancellation-requested", cancel_requested=True
                )
        self._dispatch_claims.pop((project_id, request_id), None)
        return cancelled

    def record_artifact(
        self, project_id: str, request_id: str, *, sha256: str | None = None
    ) -> RuntimeAttempt:
        """Record publication or failure using only a verified digest, never a path."""
        with self._connect(write=True) as connection:
            attempt = self._require_attempt(connection, project_id, request_id)
            _require_state(attempt, "settled")
            if attempt.artifact_state == "published":
                if attempt.artifact_sha256 != sha256:
                    raise RuntimeLedgerError("artifact-identity-conflict")
                return attempt
            if sha256 is None and attempt.artifact_state == "failed":
                return attempt
            return self._update(
                connection,
                attempt,
                "artifact-failed" if sha256 is None else "artifact-published",
                artifact_state="failed" if sha256 is None else "published",
                artifact_sha256=sha256,
            )

    def get(self, project_id: str, request_id: str) -> RuntimeAttempt | None:
        with self._connect() as connection:
            return self._read_attempt(connection, project_id, request_id)

    def project_attempts(
        self, project_id: str, project_version: int
    ) -> tuple[RuntimeAttempt, ...]:
        """Read receipt metadata for operations summaries."""
        with self._connect() as connection:
            ids = connection.execute(
                """SELECT request_id FROM runtime_attempts WHERE project_id = ?
                AND json_extract(snapshot_json, '$.intent.project_version') = ?
                ORDER BY request_id""",
                (project_id, project_version),
            )
            return tuple(
                self._require_attempt(connection, project_id, row[0]) for row in ids
            )

    def prefix_usage(
        self,
        connection: sqlite3.Connection,
        project_id: str,
        prefix: str,
        *,
        exclude_request_id: str | None = None,
    ) -> RuntimeUsage:
        """Sum accounted usage for one research run's request namespace.

        Unresolved and uncertain attempts keep their full reservation. Settled
        attempts use measured usage. Call this inside an admission transaction
        to make a shared run budget atomic with the ledger.
        """
        if not prefix or any(character in prefix for character in "%_\\"):
            raise RuntimeLedgerError("invalid-request-prefix")
        self._check_capacity_integrity(connection)
        if self._namespace(prefix) == prefix:
            usage = self._capacity_usage(
                connection, "namespace", project_id + ":" + prefix
            )
            if exclude_request_id is None or not exclude_request_id.startswith(prefix):
                return usage
            prior = self._read_attempt(connection, project_id, exclude_request_id)
            requests, cost, calls, tools = self._contribution(prior, namespace=True)
            return RuntimeUsage(
                requests_used=usage.requests_used - requests,
                cost_usd=_add_reservation(usage.cost_usd, cost.copy_negate()),
                model_calls=usage.model_calls - calls,
                tool_calls=usage.tool_calls - tools,
            )
        rows = connection.execute(
            """SELECT request_id FROM runtime_attempts
            WHERE project_id = ? AND substr(request_id, 1, ?) = ?
            ORDER BY request_id""",
            (project_id, len(prefix), prefix),
        ).fetchall()
        requests = calls = tools = 0
        cost = Decimal(0)
        for (request_id,) in rows:
            if request_id == exclude_request_id:
                continue
            attempt = self._require_attempt(connection, project_id, request_id)
            if attempt.state == "cancelled" and attempt.dispatch_sha256 is None:
                continue
            spent, used = _accounted_provider_usage(attempt)
            requests += 1
            calls += used
            tools += attempt.intent.tool_calls
            cost = _add_reservation(cost, spent)
        return RuntimeUsage(
            requests_used=requests, cost_usd=cost, model_calls=calls, tool_calls=tools
        )

    def last_verified_inference(self, ref: RecordRef) -> Timestamp | None:
        """Find a successful protected receipt for the exact connection revision."""
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT project_id, request_id FROM runtime_attempts
                WHERE json_extract(
                    snapshot_json, '$.intent.provider.connection.identity'
                ) = ?
                  AND json_extract(
                      snapshot_json, '$.intent.provider.connection.revision'
                  ) = ?
                  AND json_extract(snapshot_json, '$.state') = 'settled'
                  AND json_extract(snapshot_json, '$.observation.status') = 'success'
                  AND json_extract(snapshot_json, '$.observation.output_valid') = 1
                ORDER BY json_extract(snapshot_json, '$.updated_at') DESC""",
                (ref.identity, ref.revision),
            )
            for row in rows:
                attempt = self._require_attempt(connection, row[0], row[1])
                observation = attempt.observation
                if observation is not None and observation.provider is not None:
                    return attempt.updated_at
        return None

    def provider_capacity_snapshot(
        self,
        project_id: str,
        limits_by_connection: dict[str, ProviderLimits],
        *,
        project_max_requests: int,
        project_max_cost: Decimal,
        project_max_model_calls: int,
    ) -> tuple[ProviderCapacityIssue, ...]:
        """Report shared headroom without testing or allocating a reservation."""
        with self._connect() as connection:
            return self.check_provider_schedule(
                connection,
                project_id,
                (),
                limits_by_connection,
                project_max_requests=project_max_requests,
                project_max_cost=project_max_cost,
                project_max_model_calls=project_max_model_calls,
            )

    def check_provider_limits(
        self,
        connection: sqlite3.Connection,
        intent: RuntimeIntent,
        limits: ProviderLimits,
        *,
        project_max_requests: int,
        project_max_cost: Decimal,
        project_max_model_calls: int,
    ) -> None:
        """Apply the shared capacity check under the admission write lock."""
        if intent.provider is None:
            raise RuntimeLedgerError("provider-binding-required")
        self.check_provider_schedule(
            connection,
            intent.project_id,
            (intent,),
            {intent.provider.connection.identity: limits},
            project_max_requests=project_max_requests,
            project_max_cost=project_max_cost,
            project_max_model_calls=project_max_model_calls,
            exclude_request_id=intent.request_id,
        )

    def check_provider_schedule(
        self,
        connection: sqlite3.Connection,
        project_id: str,
        intents: tuple[RuntimeIntent, ...],
        limits_by_connection: dict[str, ProviderLimits],
        *,
        project_max_requests: int,
        project_max_cost: Decimal,
        project_max_model_calls: int,
        exclude_request_id: str | None = None,
    ) -> tuple[ProviderCapacityIssue, ...]:
        """Check a schedule against one ledger snapshot without making reservations."""
        self._check_capacity_integrity(connection)
        used = self._capacity_usage(connection, "project", project_id)
        project_used = _Capacity(used.requests_used, used.model_calls, used.cost_usd)
        connection_used = {}
        for identity in limits_by_connection:
            used = self._capacity_usage(connection, "connection", identity)
            connection_used[identity] = _Capacity(
                used.requests_used, used.model_calls, used.cost_usd
            )
        if exclude_request_id is not None:
            prior = self._read_attempt(connection, project_id, exclude_request_id)
            if prior is not None:
                cost, calls = _accounted_provider_usage(prior)
                counters = [project_used]
                if prior.intent.provider is not None:
                    provider = connection_used.get(
                        prior.intent.provider.connection.identity
                    )
                    if provider is not None:
                        counters.append(provider)
                for counter in counters:
                    counter.requests -= 1
                    counter.calls -= calls
                    counter.cost = _add_reservation(counter.cost, cost.copy_negate())

        project_required = _Capacity()
        connection_required = {
            identity: _Capacity() for identity in limits_by_connection
        }
        for intent in intents:
            if intent.project_id != project_id or intent.provider is None:
                raise RuntimeLedgerError("provider-binding-required")
            counter = connection_required[intent.provider.connection.identity]
            counter.add(intent.reservation_usd, intent.model_calls)
            project_required.add(intent.reservation_usd, intent.model_calls)

        capacity = []
        for identity, limits in limits_by_connection.items():
            used_connection = connection_used[identity]
            required = connection_required[identity]
            capacity.extend(
                _capacity_rows(
                    "connection",
                    identity,
                    (
                        (
                            "requests",
                            required.requests,
                            limits.max_requests - used_connection.requests,
                        ),
                        (
                            "cost_usd",
                            required.cost,
                            _add_reservation(
                                limits.max_cost_usd, used_connection.cost.copy_negate()
                            ),
                        ),
                    ),
                )
            )
        capacity.extend(
            _capacity_rows(
                "project",
                project_id,
                (
                    (
                        "requests",
                        project_required.requests,
                        project_max_requests - project_used.requests,
                    ),
                    (
                        "model_calls",
                        project_required.calls,
                        project_max_model_calls - project_used.calls,
                    ),
                    (
                        "cost_usd",
                        project_required.cost,
                        _add_reservation(
                            project_max_cost, project_used.cost.copy_negate()
                        ),
                    ),
                ),
            )
        )
        issues = tuple(row for row, exceeded in capacity if exceeded)
        if issues and intents:
            raise ProviderCapacityError(issues)
        return tuple(row for row, _ in capacity)

    def audit(
        self,
        project_id: str,
        request_id: str | None = None,
        *,
        after_sequence: int = 0,
        limit: int = 100,
    ) -> tuple[RuntimeAuditEvent, ...]:
        """Read redacted project history after an optional cursor."""
        if not 1 <= limit <= 1000 or after_sequence < 0:
            raise ValueError("invalid ledger pagination")
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT * FROM runtime_execution_audit
                WHERE project_id = ? AND sequence > ?
                    AND (? IS NULL OR request_id = ?) ORDER BY sequence LIMIT ?""",
                (project_id, after_sequence, request_id, request_id, limit),
            )
            return tuple(RuntimeAuditEvent.model_validate(dict(row)) for row in rows)

    def _ready(
        self,
        connection: sqlite3.Connection,
        project_id: str,
        request_id: str,
        validate: Revalidate | None,
    ) -> tuple[RuntimeAttempt, RuntimeAuthorization]:
        attempt = self._require_attempt(connection, project_id, request_id)
        _require_state(attempt, "admitted")
        if self._dispatch_claims.get((project_id, request_id)) != os.getpid():
            raise RuntimeLedgerError("execution-dispatch-not-claimed")
        grant, usage = self._require_authorization(connection, attempt.authorization_id)
        self._check_authorization(grant, usage, attempt.intent, self._now())
        if validate is not None:
            validate(connection)
            self._check_authorization(grant, usage, attempt.intent, self._now())
        return attempt, grant

    @staticmethod
    def _check_authorization(
        grant: RuntimeAuthorization,
        usage: RuntimeUsage,
        intent: RuntimeIntent,
        now: datetime,
    ) -> None:
        if usage.revoked:
            raise RuntimeLedgerError("authorization-revoked")
        if usage.blocked:
            raise RuntimeLedgerError("authorization-accounting-breach")
        if now >= min(grant.expires_at, intent.deadline):
            raise RuntimeLedgerError("execution-deadline-expired")

    @staticmethod
    def _read_authorization(
        connection: sqlite3.Connection, authorization_id: str
    ) -> tuple[RuntimeAuthorization, RuntimeUsage] | None:
        row = connection.execute(
            """SELECT grant_json, grant_sha256, usage_json, usage_sha256
            FROM runtime_authorizations WHERE authorization_id = ?""",
            (authorization_id,),
        ).fetchone()
        if row is None:
            return None
        try:
            grant = RuntimeAuthorization.model_validate_json(
                _verify_json(row["grant_json"], row["grant_sha256"])
            )
            usage = RuntimeUsage.model_validate_json(
                _verify_json(row["usage_json"], row["usage_sha256"])
            )
        except ValueError as exc:
            raise RuntimeLedgerError("ledger-integrity-error") from exc
        if grant.authorization_id != authorization_id:
            raise RuntimeLedgerError("ledger-integrity-error")
        return grant, usage

    def _require_authorization(
        self, connection: sqlite3.Connection, authorization_id: str
    ) -> tuple[RuntimeAuthorization, RuntimeUsage]:
        authorization = self._read_authorization(connection, authorization_id)
        if authorization is None:
            raise RuntimeLedgerError("authorization-unknown")
        return authorization

    @staticmethod
    def _read_attempt(
        connection: sqlite3.Connection, project_id: str, request_id: str
    ) -> RuntimeAttempt | None:
        row = connection.execute(
            """SELECT authorization_id, snapshot_json, snapshot_sha256
            FROM runtime_attempts WHERE project_id = ? AND request_id = ?""",
            (project_id, request_id),
        ).fetchone()
        if row is None:
            return None
        try:
            attempt = RuntimeAttempt.model_validate_json(
                _verify_json(row["snapshot_json"], row["snapshot_sha256"])
            )
        except ValueError as exc:
            raise RuntimeLedgerError("ledger-integrity-error") from exc
        if (
            attempt.intent.project_id,
            attempt.intent.request_id,
            attempt.authorization_id,
        ) != (
            project_id,
            request_id,
            row["authorization_id"],
        ):
            raise RuntimeLedgerError("ledger-integrity-error")
        return attempt

    def _require_attempt(
        self, connection: sqlite3.Connection, project_id: str, request_id: str
    ) -> RuntimeAttempt:
        attempt = self._read_attempt(connection, project_id, request_id)
        if attempt is None:
            raise RuntimeLedgerError("execution-unknown")
        return attempt

    @staticmethod
    def _save_usage(
        connection: sqlite3.Connection, authorization_id: str, usage: RuntimeUsage
    ) -> None:
        usage = RuntimeUsage.model_validate(usage)
        connection.execute(
            """UPDATE runtime_authorizations
            SET usage_json = ?, usage_sha256 = ? WHERE authorization_id = ?""",
            (*_checked_json(usage), authorization_id),
        )

    def _replace_reservation(
        self,
        connection: sqlite3.Connection,
        attempt: RuntimeAttempt,
        cost: Decimal,
        model_calls: int,
        tool_calls: int,
        *,
        telemetry_breach: bool = False,
    ) -> None:
        intent = attempt.intent
        grant, usage = self._require_authorization(connection, attempt.authorization_id)
        cost_without_reserve = _add_reservation(
            usage.cost_usd, intent.reservation_usd.copy_negate()
        )
        blocked = (
            usage.blocked
            or telemetry_breach
            or cost > intent.reservation_usd
            or model_calls > intent.model_calls
            or tool_calls > intent.tool_calls
        )
        updated = RuntimeUsage(
            requests_used=usage.requests_used,
            cost_usd=_add_reservation(cost_without_reserve, cost),
            model_calls=usage.model_calls - intent.model_calls + model_calls,
            tool_calls=usage.tool_calls - intent.tool_calls + tool_calls,
            blocked=blocked,
            revoked=usage.revoked,
        )
        self._save_usage(connection, attempt.authorization_id, updated)
        if updated.blocked and not usage.blocked:
            self._audit(connection, grant, "accounting-breach", intent.request_id)

    def _update(
        self,
        connection: sqlite3.Connection,
        attempt: RuntimeAttempt,
        event: str,
        **changes: object,
    ) -> RuntimeAttempt:
        updated = RuntimeAttempt.model_validate(
            attempt.model_copy(update={**changes, "updated_at": self._now()})
        )
        self._check_capacity_integrity(connection)
        cursor = connection.execute(
            """UPDATE runtime_attempts SET snapshot_json = ?, snapshot_sha256 = ?
            WHERE project_id = ? AND request_id = ?""",
            (
                *_checked_json(updated),
                attempt.intent.project_id,
                attempt.intent.request_id,
            ),
        )
        if cursor.rowcount != 1:
            raise RuntimeLedgerError("ledger-integrity-error")
        self._adjust_capacity(connection, attempt, updated)
        grant, _usage = self._require_authorization(
            connection, attempt.authorization_id
        )
        self._audit(connection, grant, event, attempt.intent.request_id)
        return updated

    def _audit(
        self,
        connection: sqlite3.Connection,
        grant: RuntimeAuthorization,
        event: str,
        request_id: str | None = None,
    ) -> None:
        connection.execute(
            """INSERT INTO runtime_execution_audit
                (occurred_at, authorization_id, project_id, request_id, event)
            VALUES (?, ?, ?, ?, ?)""",
            (
                self._now().isoformat(),
                grant.authorization_id,
                grant.project_id,
                request_id,
                event,
            ),
        )


def _require_state(attempt: RuntimeAttempt, *states: AttemptState) -> None:
    if attempt.state not in states:
        raise RuntimeLedgerError("execution-transition-refused")


def _checked_json(model: ResearchModel) -> tuple[str, str]:
    payload = model.model_dump_json()
    return payload, hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _verify_json(payload: str, digest: str) -> str:
    if (
        not isinstance(payload, str)
        or hashlib.sha256(payload.encode("utf-8")).hexdigest() != digest
    ):
        raise RuntimeLedgerError("ledger-integrity-error")
    return payload


def _positive_timeout(value: float) -> float:
    if isinstance(value, int | float) and not isinstance(value, bool):
        try:
            if value > 0 and math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise RuntimeLedgerError("dispatch-timeout-invalid")
