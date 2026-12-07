"""Persistent, sequential reservation and observation log for offline runs."""

import hashlib
import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import TypeAdapter

from agent_optimizer_lab.contracts import (
    CostUsd,
    Count,
    JsonData,
    JsonValue,
    RequiredText,
)
from agent_optimizer_lab.research import Digest, ResearchModel

_SCHEMA_VERSION = 1
_ID = TypeAdapter[str](RequiredText)
_DIGEST = TypeAdapter[str](Digest)
_COST = TypeAdapter[Decimal](CostUsd)
_COUNT = TypeAdapter[int](Count)
_JSON = TypeAdapter[JsonValue](JsonData)


class OptimizationJournalError(RuntimeError):
    """A journal transition or integrity check failed."""


class JournalAttempt(ResearchModel):
    attempt_id: RequiredText
    reservation_usd: CostUsd
    model_calls: Count
    tool_calls: Count
    status: Literal["pending", "settled"]
    observation: JsonData = None


class JournalRun(ResearchModel):
    run_id: RequiredText
    plan_sha256: Digest
    attempts: tuple[JournalAttempt, ...]
    status: Literal["active", "finished"]
    report: JsonData = None


class SQLiteOptimizationJournal:
    """A host-owned journal for cooperative, local optimizer execution.

    The host supplies only redacted measurement projections. A process that
    opens a preexisting active run can inspect the last committed transitions.
    It cannot acquire dispatch authority or retry any of its reservations.
    """

    def __init__(self, path: Path) -> None:
        if str(path) == ":memory:":
            raise ValueError("optimization journal needs a persistent path")
        self._path = path.resolve()
        self._owned_runs: dict[str, int] = {}
        self._migrate()

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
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
            raise OptimizationJournalError(
                "optimization journal database could not be read or written"
            ) from exc

    def _migrate(self) -> None:
        with self._transaction(write=True) as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS optimization_schema (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                version INTEGER NOT NULL
            )""")
            row = connection.execute(
                "SELECT version FROM optimization_schema WHERE singleton = 1"
            ).fetchone()
            if row is not None:
                if row["version"] != _SCHEMA_VERSION:
                    raise OptimizationJournalError("unsupported journal schema version")
                return
            connection.execute("""CREATE TABLE optimization_runs (
                run_id TEXT PRIMARY KEY NOT NULL,
                plan_sha256 TEXT NOT NULL,
                report_json TEXT,
                report_sha256 TEXT,
                CHECK ((report_json IS NULL) = (report_sha256 IS NULL))
            )""")
            connection.execute("""CREATE TABLE optimization_attempts (
                sequence INTEGER PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES optimization_runs(run_id),
                attempt_id TEXT NOT NULL,
                reservation_usd TEXT NOT NULL,
                model_calls TEXT NOT NULL,
                tool_calls TEXT NOT NULL,
                observation_json TEXT,
                observation_sha256 TEXT,
                UNIQUE (run_id, attempt_id),
                CHECK ((observation_json IS NULL) = (observation_sha256 IS NULL))
            )""")
            connection.execute("""CREATE UNIQUE INDEX optimization_pending_attempt
                ON optimization_attempts (run_id) WHERE observation_json IS NULL""")
            connection.execute(
                "INSERT INTO optimization_schema VALUES (1, ?)", (_SCHEMA_VERSION,)
            )

    def begin(self, run_id: str, plan_sha256: str) -> JournalRun | None:
        """Claim a new run, or return the stored history of that plan."""
        run_id = _ID.validate_python(run_id)
        plan_sha256 = _DIGEST.validate_python(plan_sha256)
        with self._transaction(write=True) as connection:
            snapshot = self._read(connection, run_id)
            if snapshot is not None:
                if snapshot.plan_sha256 != plan_sha256:
                    raise ValueError("optimization run already binds a different plan")
                return snapshot
            connection.execute(
                "INSERT INTO optimization_runs (run_id, plan_sha256) VALUES (?, ?)",
                (run_id, plan_sha256),
            )
        self._owned_runs[run_id] = os.getpid()
        return None

    def reserve(
        self,
        run_id: str,
        attempt_id: str,
        reservation_usd: Decimal,
        model_calls: int,
        tool_calls: int,
    ) -> None:
        """Commit an attempt before the host may dispatch it."""
        run_id = self._claimed(run_id)
        attempt_id = _ID.validate_python(attempt_id)
        cost = _COST.validate_python(reservation_usd)
        reserved_model_calls = _COUNT.validate_python(model_calls)
        reserved_tool_calls = _COUNT.validate_python(tool_calls)
        with self._transaction(write=True) as connection:
            existing = connection.execute(
                """SELECT attempt_id FROM optimization_attempts
                WHERE run_id = ? AND (attempt_id = ? OR observation_json IS NULL)""",
                (run_id, attempt_id),
            ).fetchone()
            if existing is not None:
                raise OptimizationJournalError(
                    "duplicate or unresolved journal attempt"
                )
            cursor = connection.execute(
                """INSERT INTO optimization_attempts (
                    run_id, attempt_id, reservation_usd, model_calls, tool_calls
                ) SELECT run_id, ?, ?, ?, ? FROM optimization_runs
                WHERE run_id = ? AND report_json IS NULL""",
                (
                    attempt_id,
                    str(cost),
                    str(reserved_model_calls),
                    str(reserved_tool_calls),
                    run_id,
                ),
            )
            if cursor.rowcount != 1:
                raise OptimizationJournalError("optimization run is no longer active")

    def settle(self, run_id: str, attempt_id: str, observation: JsonValue) -> None:
        """Commit a trusted, safe observation and settle its one pending attempt."""
        run_id = self._claimed(run_id)
        attempt_id = _ID.validate_python(attempt_id)
        payload, digest = _pack(observation)
        with self._transaction(write=True) as connection:
            cursor = connection.execute(
                """UPDATE optimization_attempts
                SET observation_json = ?, observation_sha256 = ?
                WHERE run_id = ? AND attempt_id = ? AND observation_json IS NULL""",
                (payload, digest, run_id, attempt_id),
            )
            if cursor.rowcount != 1:
                raise OptimizationJournalError("journal attempt is missing or settled")

    def finish(self, run_id: str, report: JsonValue) -> None:
        """Durably publish a final report after all attempts have settled."""
        run_id = self._claimed(run_id)
        payload, digest = _pack(report)
        with self._transaction(write=True) as connection:
            cursor = connection.execute(
                """UPDATE optimization_runs SET report_json = ?, report_sha256 = ?
                WHERE run_id = ? AND report_json IS NULL AND NOT EXISTS (
                    SELECT 1 FROM optimization_attempts
                    WHERE run_id = ? AND observation_json IS NULL
                )""",
                (payload, digest, run_id, run_id),
            )
            if cursor.rowcount != 1:
                raise OptimizationJournalError(
                    "run has unresolved attempts or is closed"
                )
        self._owned_runs.pop(run_id, None)

    def get(self, run_id: str) -> JournalRun | None:
        """Read one consistent snapshot without acquiring dispatch authority."""
        run_id = _ID.validate_python(run_id)
        with self._transaction() as connection:
            return self._read(connection, run_id)

    def _claimed(self, run_id: str) -> str:
        run_id = _ID.validate_python(run_id)
        if self._owned_runs.get(run_id) != os.getpid():
            raise OptimizationJournalError("this journal did not claim the active run")
        return run_id

    @staticmethod
    def _read(connection: sqlite3.Connection, run_id: str) -> JournalRun | None:
        row = connection.execute(
            "SELECT * FROM optimization_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            return None
        rows = connection.execute(
            "SELECT * FROM optimization_attempts WHERE run_id = ? ORDER BY sequence",
            (run_id,),
        )
        try:
            attempts = tuple(
                JournalAttempt(
                    attempt_id=item["attempt_id"],
                    reservation_usd=_COST.validate_python(item["reservation_usd"]),
                    model_calls=int(item["model_calls"]),
                    tool_calls=int(item["tool_calls"]),
                    status="pending" if item["observation_json"] is None else "settled",
                    observation=_unpack(
                        item["observation_json"], item["observation_sha256"]
                    ),
                )
                for item in rows
            )
            return JournalRun(
                run_id=run_id,
                plan_sha256=row["plan_sha256"],
                attempts=attempts,
                status="active" if row["report_json"] is None else "finished",
                report=_unpack(row["report_json"], row["report_sha256"]),
            )
        except (ValueError, TypeError) as exc:
            raise OptimizationJournalError("invalid journal snapshot") from exc


def _pack(value: JsonValue) -> tuple[str, str]:
    payload = json.dumps(
        _JSON.validate_python(value), sort_keys=True, separators=(",", ":")
    )
    return payload, hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _unpack(payload: str | None, digest: str | None) -> JsonValue:
    if payload is None and digest is None:
        return None
    if (
        not isinstance(payload, str)
        or hashlib.sha256(payload.encode("utf-8")).hexdigest() != digest
    ):
        raise OptimizationJournalError("journal payload digest mismatch")
    return _JSON.validate_json(payload)
