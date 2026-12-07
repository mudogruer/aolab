"""Structured experiment memory and a local, integrity-checked SQLite store."""

import hashlib
import re
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Protocol, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from agent_optimizer_lab.contracts import (
    CostUsd,
    Count,
    NonNegativeFloat,
    RequiredText,
    UnitScore,
)

_CONFIG = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
_SCHEMA = 2
_DIGEST = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


def _public_identifier(value: str) -> str:
    if re.match(r"^(?:sk-|rk-|gh[pousr]_|AKIA[A-Z0-9]{16}$)", value):
        raise ValueError("credential-shaped values are not public identifiers")
    return value


_ID = Annotated[
    str,
    Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:/+\-]{0,127}$"),
    AfterValidator(_public_identifier),
]
type Outcome = Literal["PASS", "FAIL", "INCONCLUSIVE"]
type Source = Literal["historical-report", "empirical", "synthetic"]
type Limitation = Literal[
    "benchmark-specific",
    "ceiling-effect",
    "missing-evidence",
    "no-held-out-run",
    "unassessed-quality",
    "synthetic-only",
    "limited-sample",
    "configuration-specific",
]


class EvidenceScope(BaseModel):
    """The exact task, benchmark, model, and configuration a record applies to."""

    model_config = _CONFIG

    task_family: _ID
    dataset_id: _ID
    dataset_sha256: _DIGEST | None = None
    dataset_revision: _ID | None = None
    scope: _ID
    provider_id: _ID | None = None
    model_id: _ID | None = None
    configuration_sha256: _DIGEST | None = None

    @model_validator(mode="after")
    def _model_identity(self) -> Self:
        if (self.provider_id is None) != (self.model_id is None):
            raise ValueError("provider and model identities must be recorded together")
        return self


class ObservedMetrics(BaseModel):
    """Aggregate counts and measurements. Missing measurements stay unknown."""

    model_config = _CONFIG

    evaluated: Count | None = None
    passed: Count | None = None
    quality_lower_bound: UnitScore | None = None
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    cost_usd: CostUsd | None = None
    mean_latency_ms: NonNegativeFloat | None = None

    @model_validator(mode="after")
    def _quality_has_coverage(self) -> Self:
        if (self.evaluated is None) != (self.passed is None):
            raise ValueError("passed and evaluated counts must be recorded together")
        if (
            self.evaluated is not None
            and self.passed is not None
            and self.passed > self.evaluated
        ):
            raise ValueError("pass count exceeds evaluated count")
        if self.quality_lower_bound is not None and (
            not self.evaluated
            or self.passed is None
            or self.quality_lower_bound > self.passed / self.evaluated
        ):
            raise ValueError("quality bound lacks compatible observations")
        return self


class ArtifactReference(BaseModel):
    """An identity and digest for an artifact stored outside memory."""

    model_config = _CONFIG

    artifact_id: _ID
    role: Literal["report", "run", "protocol", "dataset"]
    sha256: _DIGEST
    availability: Literal["verified", "unavailable", "unverified"]


class ExperimentRecord(BaseModel):
    """Owner-side structured record with no request bodies, outputs, or credentials."""

    model_config = _CONFIG

    experiment_id: _ID
    version: Count = Field(gt=0)
    observed_on: date | None = None
    hypothesis: RequiredText
    scope: EvidenceScope
    strategy_id: _ID
    strategy_version: _ID
    baseline_strategy_id: _ID
    baseline_configuration_sha256: _DIGEST | None = None
    evaluation_protocol_id: _ID
    evaluation_protocol_sha256: _DIGEST | None = None
    metrics: ObservedMetrics = Field(default_factory=ObservedMetrics)
    baseline_metrics: ObservedMetrics | None = None
    outcome: Outcome
    source: Source
    strength: Literal["report-only", "limited", "strong", "synthetic"]
    limitations: tuple[Limitation, ...] = ()
    failure_modes: tuple[RequiredText, ...] = ()
    artifacts: tuple[ArtifactReference, ...] = ()
    owner_approval: Literal["approved", "rejected", "unreviewed"] = "unreviewed"
    lessons: tuple[RequiredText, ...] = ()

    @property
    def digest(self) -> str:
        """Hash the serialized record used for evidence binding."""
        return _hash(self.model_dump_json())

    @model_validator(mode="after")
    def _evidence_provenance(self) -> Self:
        identifiers = tuple(item.artifact_id for item in self.artifacts)
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("artifact identifiers must be unique")
        if self.source == "historical-report" and self.strength != "report-only":
            raise ValueError("historical reports retain report-only provenance")
        if self.source == "synthetic" and (
            self.strength != "synthetic" or self.owner_approval == "approved"
        ):
            raise ValueError("synthetic observations cannot be owner-approved evidence")
        if (
            self.source == "empirical"
            and self.owner_approval == "approved"
            and (
                self.strength not in {"limited", "strong"}
                or self.observed_on is None
                or self.evaluation_protocol_sha256 is None
                or self.scope.dataset_sha256 is None
                or self.scope.configuration_sha256 is None
                or not any(
                    item.role == "run" and item.availability == "verified"
                    for item in self.artifacts
                )
            )
        ):
            raise ValueError(
                "approved empirical evidence requires verified run provenance"
            )
        return self


class EvidenceSignal(BaseModel):
    """Allowlisted record fields for decision-making code."""

    model_config = _CONFIG

    experiment_id: _ID
    version: Count
    observed_on: date | None
    scope: EvidenceScope
    strategy_id: _ID
    strategy_version: _ID
    evaluation_protocol_sha256: _DIGEST | None
    outcome: Outcome
    source: Source
    strength: Literal["report-only", "limited", "strong", "synthetic"]
    owner_approval: Literal["approved", "rejected", "unreviewed"]
    limitations: tuple[Limitation, ...]
    metrics: ObservedMetrics

    @classmethod
    def from_record(cls, record: ExperimentRecord) -> Self:
        record = ExperimentRecord.model_validate(record)
        return cls.model_validate(
            {name: getattr(record, name) for name in cls.model_fields}
        )


class MemoryIntegrityError(RuntimeError):
    """Stored data or schema could not be verified."""


class ExperimentMemory(Protocol):
    def insert(self, record: ExperimentRecord) -> bool: ...
    def get(self, experiment_id: str, version: int) -> ExperimentRecord | None: ...
    def find(
        self,
        *,
        task_family: str | None = None,
        model_id: str | None = None,
        outcome: Outcome | None = None,
        source: Source | None = None,
    ) -> tuple[ExperimentRecord, ...]: ...


class SQLiteExperimentMemory:
    """Versioned append-only records in one local SQLite file."""

    def __init__(self, path: Path) -> None:
        if str(path) == ":memory:":
            raise ValueError("experiment memory needs a persistent path")
        self._path = path
        self._migrate()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        try:
            connection = sqlite3.connect(self._path, timeout=5)
            try:
                with connection:
                    yield connection
            finally:
                connection.close()
        except sqlite3.DatabaseError as exc:
            raise MemoryIntegrityError(
                "experiment memory database could not be read or written"
            ) from exc

    def _migrate(self) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version > _SCHEMA:
                raise MemoryIntegrityError(
                    "experiment memory schema is newer than this software"
                )
            if version == _SCHEMA:
                return
            if version == 0:
                connection.execute("""CREATE TABLE experiments (
                    experiment_id TEXT NOT NULL, version INTEGER NOT NULL,
                    payload TEXT NOT NULL, sha256 TEXT NOT NULL,
                    PRIMARY KEY (experiment_id, version)
                )""")
            elif version == 1:
                connection.execute("ALTER TABLE experiments ADD COLUMN sha256 TEXT")
                for key, revision, payload in connection.execute(
                    "SELECT experiment_id, version, payload FROM experiments"
                ).fetchall():
                    if not isinstance(payload, str):
                        raise MemoryIntegrityError(
                            "legacy experiment payload is not JSON text"
                        )
                    record = _decode(key, revision, payload, _hash(payload))
                    canonical = record.model_dump_json()
                    connection.execute(
                        "UPDATE experiments SET payload=?, sha256=? WHERE "
                        "experiment_id=? AND version=?",
                        (canonical, _hash(canonical), key, revision),
                    )
            connection.execute(f"PRAGMA user_version = {_SCHEMA}")

    def insert(self, record: ExperimentRecord) -> bool:
        return self.insert_many((record,)) == 1

    def insert_many(self, records: Sequence[ExperimentRecord]) -> int:
        """Atomically insert versions, rejecting any conflicting identity."""
        entries = tuple(ExperimentRecord.model_validate(row) for row in records)
        inserted = 0
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            for record in entries:
                identity = (record.experiment_id, record.version)
                row = connection.execute(
                    "SELECT payload, sha256 FROM experiments WHERE "
                    "experiment_id=? AND version=?",
                    identity,
                ).fetchone()
                if row is not None:
                    if _decode(*identity, *row) != record:
                        raise ValueError(
                            "experiment version already stores a different record"
                        )
                    continue
                payload = record.model_dump_json()
                connection.execute(
                    "INSERT INTO experiments VALUES (?, ?, ?, ?)",
                    (*identity, payload, _hash(payload)),
                )
                inserted += 1
        return inserted

    def get(self, experiment_id: str, version: int) -> ExperimentRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT experiment_id, version, payload, sha256 FROM "
                "experiments WHERE experiment_id=? AND version=?",
                (experiment_id, version),
            ).fetchone()
        return _decode(*row) if row is not None else None

    def find(
        self,
        *,
        task_family: str | None = None,
        model_id: str | None = None,
        outcome: Outcome | None = None,
        source: Source | None = None,
    ) -> tuple[ExperimentRecord, ...]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT experiment_id, version, payload, sha256 FROM "
                "experiments ORDER BY experiment_id, version"
            ).fetchall()
        records = (_decode(*row) for row in rows)
        return tuple(
            record
            for record in records
            if (task_family is None or record.scope.task_family == task_family)
            and (model_id is None or record.scope.model_id == model_id)
            and (outcome is None or record.outcome == outcome)
            and (source is None or record.source == source)
        )


def verify_artifacts(
    record: ExperimentRecord, paths: Mapping[str, Path]
) -> dict[str, Literal["verified", "unavailable", "mismatch"]]:
    """Hash explicitly provided files without reading them into a record."""
    results: dict[str, Literal["verified", "unavailable", "mismatch"]] = {}
    for artifact in ExperimentRecord.model_validate(record).artifacts:
        path = paths.get(artifact.artifact_id)
        if path is None or not path.is_file():
            results[artifact.artifact_id] = "unavailable"
            continue
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        results[artifact.artifact_id] = (
            "verified" if actual == artifact.sha256 else "mismatch"
        )
    return results


def _hash(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _decode(key: str, version: int, payload: str, digest: str) -> ExperimentRecord:
    if not isinstance(payload, str) or _hash(payload) != digest:
        raise MemoryIntegrityError("stored experiment digest does not match its bytes")
    try:
        record = ExperimentRecord.model_validate_json(payload)
    except ValueError as exc:
        raise MemoryIntegrityError(
            "stored experiment payload does not satisfy its schema"
        ) from exc
    if record.experiment_id != key or record.version != version:
        raise MemoryIntegrityError("stored experiment identity differs from its key")
    return record
