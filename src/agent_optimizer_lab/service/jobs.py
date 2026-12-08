"""Durable queue and cooperative worker for host-registered offline jobs."""

import secrets
import signal
import sqlite3
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event, Thread
from types import FrameType
from typing import Literal, Protocol, Self

from pydantic import Field, model_validator

from agent_optimizer_lab.contracts import Count, StrictBool
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel, Timestamp
from agent_optimizer_lab.runtime.registry import DeploymentScope

type JobKind = Literal["experiment", "optimization"]
type JobStatus = Literal[
    "queued", "running", "completed", "failed", "cancelled", "interrupted"
]
_SCHEMA_VERSION = 1
_HEARTBEAT_WINDOW = timedelta(seconds=30)


class JobError(RuntimeError):
    """Stable queue error code suitable for a sanitized service response."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class WorkerStatus(ResearchModel):
    state: Literal["unknown", "recent", "stale"]
    last_seen: Timestamp | None = None


class JobSubmission(ResearchModel):
    """Identity and scope of an offline handler already registered by the host."""

    scope: DeploymentScope
    job_id: PublicId
    kind: JobKind
    handler_id: PublicId


class JobSummary(ResearchModel):
    """Allowlisted job result metadata with no input or observation bodies."""

    outcome: Literal["completed", "pass", "fail", "inconclusive"] = "completed"
    observations: Count = 0
    report_sha256: Digest | None = None
    reason_codes: tuple[PublicId, ...] = Field(default=(), max_length=20)


class JobReceipt(ResearchModel):
    submission: JobSubmission
    status: JobStatus
    cancel_requested: StrictBool
    created_at: Timestamp
    updated_at: Timestamp
    started_at: Timestamp | None = None
    finished_at: Timestamp | None = None
    lease_expires_at: Timestamp | None = None
    summary: JobSummary | None = None
    error_code: PublicId | None = None

    @property
    def job_id(self) -> str:
        return self.submission.job_id

    @property
    def scope(self) -> DeploymentScope:
        return self.submission.scope

    @model_validator(mode="after")
    def _lifecycle(self) -> Self:
        started = self.started_at is not None
        terminal = self.status not in ("queued", "running")
        if (
            started != (self.lease_expires_at is not None)
            or terminal != (self.finished_at is not None)
            or (self.status == "queued" and started)
            or (self.status not in ("queued", "cancelled") and not started)
        ):
            raise ValueError("job timestamps do not match lifecycle state")
        if self.status == "completed" and self.summary is None:
            raise ValueError("a completed job needs a safe summary")
        if self.status in ("failed", "interrupted") and self.error_code is None:
            raise ValueError("an unsuccessful job needs a stable error code")
        return self


class JobHandler(Protocol):
    """A trusted offline handler that checks the cooperative cancellation callback."""

    def __call__(
        self, submission: JobSubmission, cancelled: Callable[[], bool], /
    ) -> JobSummary: ...


class JobStore:
    """Single-host queue with permanent idempotency and expiring worker claims.

    An expired claim ends in 'interrupted'. Jobs potentially executed by a
    worker are never returned to the queue. A new submission always needs a
    fresh job ID, even after a failure or interruption.
    """

    schema_version = _SCHEMA_VERSION

    def __init__(
        self,
        path: Path,
        *,
        now: Callable[[], datetime] | None = None,
        max_active_per_project: int = 100,
    ) -> None:
        if str(path) == ":memory:":
            raise ValueError("job store needs a persistent path")
        if type(max_active_per_project) is not int or max_active_per_project < 1:
            raise ValueError("max_active_per_project must be a positive integer")
        self._path = path.resolve()
        self._now = now or (lambda: datetime.now(UTC))
        self._max_active_per_project = max_active_per_project
        self._migrate()

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        try:
            connection = sqlite3.connect(self._path, timeout=5)
            try:
                connection.row_factory = sqlite3.Row
                if write:
                    connection.execute("PRAGMA synchronous = FULL")
                connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                with connection:
                    yield connection
            finally:
                connection.close()
        except sqlite3.DatabaseError as exc:
            raise JobError("job-store-unavailable") from exc

    def _migrate(self) -> None:
        with self._transaction(write=True) as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS service_job_schema (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                version INTEGER NOT NULL
            )""")
            connection.execute("""CREATE TABLE IF NOT EXISTS service_worker_heartbeat (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                seen_at TEXT NOT NULL
            )""")
            row = connection.execute(
                "SELECT version FROM service_job_schema WHERE singleton = 1"
            ).fetchone()
            if row is not None:
                if row["version"] != _SCHEMA_VERSION:
                    raise JobError("job-schema-unsupported")
                return
            connection.execute("""CREATE TABLE service_jobs (
                sequence INTEGER PRIMARY KEY,
                project_id TEXT NOT NULL,
                job_id TEXT NOT NULL,
                kind TEXT NOT NULL CHECK (kind IN ('experiment', 'optimization')),
                submission_json TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN (
                    'queued', 'running', 'completed', 'failed',
                    'cancelled', 'interrupted'
                )),
                cancel_requested INTEGER NOT NULL DEFAULT 0
                    CHECK (cancel_requested IN (0, 1)),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                lease_expires_at TEXT,
                claim_token TEXT,
                summary_json TEXT,
                error_code TEXT,
                UNIQUE (project_id, job_id),
                CHECK ((status = 'running') = (claim_token IS NOT NULL))
            )""")
            connection.execute("""CREATE INDEX service_jobs_by_status
                ON service_jobs (status, sequence)""")
            connection.execute("""CREATE INDEX service_active_jobs_by_project
                ON service_jobs (project_id) WHERE status IN ('queued', 'running')""")
            connection.execute(
                "INSERT INTO service_job_schema VALUES (1, ?)", (_SCHEMA_VERSION,)
            )

    @property
    def path(self) -> Path:
        return self._path

    def enqueue(
        self, submission: JobSubmission, *, db: sqlite3.Connection | None = None
    ) -> JobReceipt:
        """Save an immutable submission, or replay the same project-job identity."""
        submission = JobSubmission.model_validate(submission)
        project_id = submission.scope.project_id
        job_id = submission.job_id
        with (
            self._transaction(write=True) if db is None else nullcontext(db)
        ) as connection:
            previous = self._get(connection, project_id, job_id)
            if previous is not None:
                if previous.submission != submission:
                    raise JobError("job-identity-conflict")
                return previous
            now = _utc(self._now())
            self._expire(connection, now)
            pending = connection.execute(
                """SELECT COUNT(*) FROM service_jobs
                WHERE project_id = ? AND status IN ('queued', 'running')""",
                (project_id,),
            ).fetchone()[0]
            if pending >= self._max_active_per_project:
                raise JobError("job-quota-exhausted")
            connection.execute(
                """INSERT INTO service_jobs (
                    project_id, job_id, kind, submission_json,
                    status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'queued', ?, ?)""",
                (
                    project_id,
                    job_id,
                    submission.kind,
                    submission.model_dump_json(),
                    _timestamp(now),
                    _timestamp(now),
                ),
            )
        return JobReceipt(
            submission=submission,
            status="queued",
            created_at=now,
            updated_at=now,
            cancel_requested=False,
        )

    def get(
        self, project_id: str, job_id: str, *, db: sqlite3.Connection | None = None
    ) -> JobReceipt | None:
        with self._transaction() if db is None else nullcontext(db) as connection:
            return self._get(connection, project_id, job_id)

    def list(
        self,
        project_id: str,
        *,
        kind: JobKind | None = None,
        project_version: int | None = None,
        after_job_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[JobReceipt, ...]:
        """Read one stable page of project receipts ordered by job ID."""
        if (
            type(limit) is not int
            or not 1 <= limit <= 1000
            or type(offset) is not int
            or not 0 <= offset <= 100_000
        ):
            raise ValueError("invalid job pagination")
        with self._transaction() as connection:
            rows = connection.execute(
                """SELECT * FROM service_jobs
                WHERE project_id = ? AND (? IS NULL OR kind = ?)
                AND (? IS NULL OR
                    json_extract(submission_json, '$.scope.project_version') = ?)
                AND (? IS NULL OR job_id > ?) ORDER BY job_id LIMIT ? OFFSET ?""",
                (
                    project_id,
                    kind,
                    kind,
                    project_version,
                    project_version,
                    after_job_id,
                    after_job_id,
                    limit,
                    offset,
                ),
            )
            return tuple(_decode(row) for row in rows)

    def status_counts(self, project_id: str, project_version: int) -> dict[str, int]:
        """Count persisted job states for an exact project revision."""
        with self._transaction() as connection:
            rows = connection.execute(
                """SELECT status, COUNT(*) FROM service_jobs WHERE project_id = ?
                AND json_extract(submission_json, '$.scope.project_version') = ?
                GROUP BY status""",
                (project_id, project_version),
            )
            return {row[0]: row[1] for row in rows}

    def recent(self, project_id: str, project_version: int) -> tuple[JobReceipt, ...]:
        """Read recent durable activity, including the most recent worker claim."""
        with self._transaction() as connection:
            rows = connection.execute(
                """SELECT * FROM service_jobs WHERE project_id = ?
                AND json_extract(submission_json, '$.scope.project_version') = ?
                ORDER BY updated_at DESC, job_id DESC LIMIT 8""",
                (project_id, project_version),
            )
            return tuple(_decode(row) for row in rows)

    def has_running_jobs(self) -> bool:
        with self._transaction() as connection:
            return (
                connection.execute(
                    "SELECT 1 FROM service_jobs WHERE status = 'running' LIMIT 1"
                ).fetchone()
                is not None
            )

    def record_heartbeat(self) -> None:
        """Publish observation time without claiming a job or granting authority."""
        with self._transaction(write=True) as connection:
            connection.execute(
                """INSERT INTO service_worker_heartbeat VALUES (1, ?)
                ON CONFLICT(singleton) DO UPDATE SET
                    seen_at = MAX(seen_at, excluded.seen_at)""",
                (_timestamp(self._now()),),
            )

    def worker_status(self) -> WorkerStatus:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT seen_at FROM service_worker_heartbeat WHERE singleton = 1"
            ).fetchone()
        if row is None:
            return WorkerStatus(state="unknown")
        last_seen = datetime.fromisoformat(row[0])
        age = _utc(self._now()) - last_seen
        return WorkerStatus(
            state="recent" if timedelta(0) <= age <= _HEARTBEAT_WINDOW else "stale",
            last_seen=last_seen,
        )

    def last_worker_activity(
        self, project_id: str, project_version: int
    ) -> Timestamp | None:
        with self._transaction() as connection:
            row = connection.execute(
                """SELECT MAX(started_at) FROM service_jobs WHERE project_id = ?
                AND json_extract(submission_json, '$.scope.project_version') = ?""",
                (project_id, project_version),
            ).fetchone()
            return datetime.fromisoformat(row[0]) if row[0] else None

    def cancel(self, project_id: str, job_id: str) -> JobReceipt | None:
        """Cancel a queued job or notify the current worker cooperatively."""
        with self._transaction(write=True) as connection:
            saved = self._get(connection, project_id, job_id)
            if (
                saved is None
                or saved.cancel_requested
                or saved.status not in ("queued", "running")
            ):
                return saved
            now = _timestamp(self._now())
            status = "cancelled" if saved.status == "queued" else "running"
            connection.execute(
                """UPDATE service_jobs
                SET cancel_requested=1, status=?, updated_at=?, finished_at=?
                WHERE project_id=? AND job_id=?""",
                (
                    status,
                    now,
                    now if status == "cancelled" else None,
                    project_id,
                    job_id,
                ),
            )
            return self._required(connection, project_id, job_id)

    def expire(self) -> int:
        """Close expired worker claims while retaining their incomplete receipts."""
        with self._transaction(write=True) as connection:
            return self._expire(connection, self._now())

    def resume_interrupted(
        self, submission: JobSubmission, *, db: sqlite3.Connection
    ) -> JobReceipt:
        """Requeue the same authorized job after expiration of its worker claim."""
        now = self._now()
        self._expire(db, now)
        project = submission.scope.project_id
        existing = self._get(db, project, submission.job_id)
        if existing is None:
            raise JobError("job-not-found")
        if existing.submission != submission:
            raise JobError("job-identity-conflict")
        if existing.status != "interrupted" or existing.cancel_requested:
            return existing
        pending = db.execute(
            "SELECT count(*) FROM service_jobs WHERE project_id = ? "
            "AND status IN ('queued', 'running')",
            (project,),
        ).fetchone()[0]
        if pending >= self._max_active_per_project:
            raise JobError("job-quota-exhausted")
        db.execute(
            "UPDATE service_jobs SET status='queued', started_at=NULL, "
            "finished_at=NULL, "
            "lease_expires_at=NULL, claim_token=NULL, error_code=NULL, updated_at=? "
            "WHERE project_id=? AND job_id=?",
            (_timestamp(now), project, submission.job_id),
        )
        return self._required(db, project, submission.job_id)

    def _claim(
        self, lease_seconds: int, *, renewable: dict[str, int] | None = None
    ) -> tuple[JobReceipt, str] | None:
        with self._transaction(write=True) as connection:
            now = _utc(self._now())
            self._expire(connection, now)
            row = connection.execute(
                "SELECT * FROM service_jobs WHERE status='queued'"
                " ORDER BY sequence LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            saved = _decode(row)
            if renewable is not None:
                lease_seconds = renewable.get(
                    saved.submission.handler_id, lease_seconds
                )
            key = secrets.token_urlsafe(32)
            connection.execute(
                """UPDATE service_jobs SET status='running', started_at=?,
                    updated_at=?, lease_expires_at=?, claim_token=? WHERE sequence=?""",
                (
                    _timestamp(now),
                    _timestamp(now),
                    _timestamp(now + timedelta(seconds=lease_seconds)),
                    key,
                    row["sequence"],
                ),
            )
            return self._required(connection, saved.scope.project_id, saved.job_id), key

    def _cancelled(self, receipt: JobReceipt, key: str) -> bool:
        with self._transaction() as connection:
            row = self._row(connection, receipt.scope.project_id, receipt.job_id)
            return (
                row is None
                or row["status"] != "running"
                or row["claim_token"] != key
                or bool(row["cancel_requested"])
                or row["lease_expires_at"] <= _timestamp(self._now())
            )

    def _renew(self, receipt: JobReceipt, key: str, lease_seconds: int) -> bool:
        with self._transaction(write=True) as db:
            now = self._now()
            cursor = db.execute(
                "UPDATE service_jobs SET lease_expires_at=?, updated_at=? "
                "WHERE project_id=? AND job_id=? AND claim_token=? "
                "AND status='running' "
                "AND cancel_requested=0 AND lease_expires_at>?",
                (
                    _timestamp(now + timedelta(seconds=lease_seconds)),
                    _timestamp(now),
                    receipt.scope.project_id,
                    receipt.job_id,
                    key,
                    _timestamp(now),
                ),
            )
            return cursor.rowcount == 1

    def _finish(
        self,
        receipt: JobReceipt,
        key: str,
        *,
        summary: JobSummary | None = None,
        error_code: str | None = None,
    ) -> JobReceipt:
        project_id, job_id = receipt.scope.project_id, receipt.job_id
        with self._transaction(write=True) as connection:
            now = _utc(self._now())
            self._expire(connection, now)
            row = self._row(connection, project_id, job_id)
            if row is None:
                raise JobError("job-store-corrupt")
            current = _decode(row)
            if current.status == "interrupted":
                return current
            if current.status != "running" or row["claim_token"] != key:
                raise JobError("job-claim-mismatch")
            status: JobStatus = "completed" if summary is not None else "failed"
            if current.cancel_requested:
                status = "cancelled"
            connection.execute(
                """UPDATE service_jobs SET status=?, updated_at=?, finished_at=?,
                    summary_json=?, error_code=?, claim_token=NULL
                WHERE project_id=? AND job_id=? AND claim_token=?""",
                (
                    status,
                    _timestamp(now),
                    _timestamp(now),
                    summary.model_dump_json() if summary is not None else None,
                    error_code if status == "failed" else None,
                    project_id,
                    job_id,
                    key,
                ),
            )
            return self._required(connection, project_id, job_id)

    @staticmethod
    def _expire(connection: sqlite3.Connection, now: datetime) -> int:
        timestamp = _timestamp(now)
        cursor = connection.execute(
            """UPDATE service_jobs SET status='interrupted', claim_token=NULL,
                updated_at=?, finished_at=?, error_code='worker-lease-expired'
            WHERE status='running' AND lease_expires_at<=?""",
            (timestamp, timestamp, timestamp),
        )
        return cursor.rowcount

    @staticmethod
    def _row(
        connection: sqlite3.Connection, project_id: str, job_id: str
    ) -> sqlite3.Row | None:
        row: sqlite3.Row | None = connection.execute(
            "SELECT * FROM service_jobs WHERE project_id=? AND job_id=?",
            (project_id, job_id),
        ).fetchone()
        return row

    def _get(
        self, connection: sqlite3.Connection, project_id: str, job_id: str
    ) -> JobReceipt | None:
        row = self._row(connection, project_id, job_id)
        return None if row is None else _decode(row)

    def _required(
        self, connection: sqlite3.Connection, project_id: str, job_id: str
    ) -> JobReceipt:
        job = self._get(connection, project_id, job_id)
        if job is None:
            raise JobError("job-store-corrupt")
        return job


class JobWorker:
    """Execute one configured offline handler per claim with a finite lease."""

    def __init__(
        self,
        store: JobStore,
        handlers: Mapping[str, JobHandler],
        *,
        lease_seconds: int = 900,
        renewable: dict[str, int] | None = None,
    ) -> None:
        if type(lease_seconds) is not int or not 1 <= lease_seconds <= 86_400:
            raise ValueError("lease_seconds must be an integer from 1 to 86400")
        self._store = store
        self._handlers = dict(handlers)
        self._lease_seconds = lease_seconds
        self._renewable = dict(renewable or {})
        if any(not 2 <= seconds <= 86_400 for seconds in self._renewable.values()):
            raise ValueError("renewable leases must be between two seconds and one day")

    def run_one(self) -> JobReceipt | None:
        """Run one claimed job and commit its normalized receipt."""
        claim = self._store._claim(self._lease_seconds, renewable=self._renewable)
        if claim is None:
            return None
        receipt, key = claim
        handler = self._handlers.get(receipt.submission.handler_id)
        if handler is None:
            return self._store._finish(receipt, key, error_code="handler-unavailable")

        def cancelled() -> bool:
            return self._store._cancelled(receipt, key)

        if cancelled():
            return self._store._finish(receipt, key, error_code="worker-stopped")
        renewal = self._renewable.get(receipt.submission.handler_id)
        stop_renewal = Event()

        def renew() -> None:
            assert renewal is not None
            while not stop_renewal.wait(renewal / 3):
                try:
                    if not self._store._renew(receipt, key, renewal):
                        return
                except JobError:
                    # A brief SQLite contention leaves time to try again.
                    continue

        heartbeat = Thread(target=renew, daemon=True) if renewal is not None else None
        if heartbeat is not None:
            heartbeat.start()
        try:
            try:
                summary = JobSummary.model_validate(
                    handler(receipt.submission, cancelled)
                )
            finally:
                stop_renewal.set()
                if heartbeat is not None:
                    heartbeat.join()
        except Exception:
            return self._store._finish(receipt, key, error_code="handler-failed")
        return self._store._finish(receipt, key, summary=summary)


def run_worker(
    jobs: JobStore, worker: JobWorker, *, stop_event: Event | None = None
) -> None:
    stop = stop_event if stop_event is not None else Event()

    def request_stop(_signum: int, _frame: FrameType | None) -> None:
        stop.set()

    def publish_liveness() -> None:
        while not stop.is_set():
            # A failed observation leaves the previous heartbeat to age out.
            with suppress(JobError):
                jobs.record_heartbeat()
            stop.wait(10)

    previous = {
        name: signal.signal(name, request_stop)
        for name in (signal.SIGINT, signal.SIGTERM)
    }
    heartbeat = Thread(target=publish_liveness, name="worker-heartbeat", daemon=True)
    try:
        jobs.expire()
        heartbeat.start()
        while not stop.is_set():
            if worker.run_one() is None:
                stop.wait(1)
    finally:
        stop.set()
        if heartbeat.is_alive():
            heartbeat.join(timeout=6)
        for name, handler in previous.items():
            signal.signal(name, handler)


def _decode(row: sqlite3.Row) -> JobReceipt:
    try:
        submission = JobSubmission.model_validate_json(row["submission_json"])
        if (submission.scope.project_id, submission.job_id, submission.kind) != (
            row["project_id"],
            row["job_id"],
            row["kind"],
        ):
            raise JobError("job-store-corrupt")
        summary = row["summary_json"]
        return JobReceipt(
            submission=submission,
            status=row["status"],
            cancel_requested=bool(row["cancel_requested"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            lease_expires_at=row["lease_expires_at"],
            summary=JobSummary.model_validate_json(summary)
            if summary is not None
            else None,
            error_code=row["error_code"],
        )
    except ValueError as exc:
        raise JobError("job-store-corrupt") from exc


def _utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("job clock must have a timezone")
    return value.astimezone(UTC)


def _timestamp(value: datetime) -> str:
    return _utc(value).isoformat(timespec="microseconds")
