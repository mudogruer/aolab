"""Project-scoped bearer keys for the private single-host API."""

import hashlib
import re
import secrets
import sqlite3
from collections.abc import Callable, Collection, Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self

from pydantic import ConfigDict, TypeAdapter, ValidationError, model_validator

from agent_optimizer_lab.research import PublicId, ResearchModel, Timestamp

type ApiRole = Literal["owner", "operator", "execute", "research"]

_KEY_ID = TypeAdapter(PublicId)
_CLOCK = TypeAdapter(Timestamp)
_BEARER = re.compile(r"([A-Za-z0-9][A-Za-z0-9_.-]{0,127})\.[A-Za-z0-9_-]{43}")
_MAX_BEARER_LENGTH = 128 + 1 + 43
_UNRECOGNIZED = bytes(32)


class ApiGrant(ResearchModel):
    """Public permission metadata. The bearer secret is issued separately."""

    model_config = ConfigDict(hide_input_in_errors=True)

    key_id: PublicId
    role: ApiRole
    project_ids: tuple[PublicId, ...] = ()
    expires_at: Timestamp
    runtime_authorization_id: PublicId | None = None

    @model_validator(mode="after")
    def _scope(self) -> Self:
        if len(set(self.project_ids)) != len(self.project_ids):
            raise ValueError("project grants must be distinct")
        if self.role != "owner" and not self.project_ids:
            raise ValueError("a project-scoped role requires an explicit project grant")
        return self

    def allows(self, project: str | None, roles: Collection[ApiRole]) -> bool:
        """Check an endpoint role and exact project ID, or a global owner action."""
        if self.role not in roles:
            return False
        if not self.project_ids:
            return self.role == "owner"
        return project is not None and project in self.project_ids


class ApiKeyMetadata(ResearchModel):
    grant: ApiGrant
    issued_at: Timestamp | None
    revoked_at: Timestamp | None


class ApiKeyError(ValueError):
    """Stable, sanitized key store failure."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class SQLiteApiKeys:
    """Durable bearer key digests and permission metadata in a host-owned file."""

    def __init__(
        self, path: Path, *, now: Callable[[], datetime] | None = None
    ) -> None:
        if str(path) == ":memory:":
            raise ValueError("API keys require a persistent database path")
        self._path = path.resolve()
        self._now = now if now is not None else lambda: datetime.now(UTC)
        with self._connect(write=True) as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS service_api_keys (
                key_id TEXT PRIMARY KEY NOT NULL,
                secret_sha256 BLOB NOT NULL CHECK (length(secret_sha256) = 32),
                grant_json TEXT NOT NULL,
                revoked_at TEXT,
                issued_at TEXT
            )""")
            columns = connection.execute("PRAGMA table_info(service_api_keys)")
            if not any(row["name"] == "issued_at" for row in columns):
                connection.execute(
                    "ALTER TABLE service_api_keys ADD COLUMN issued_at TEXT"
                )

    def issue(self, grant: ApiGrant) -> str:
        """Store an immutable grant and return its bearer once to the caller."""
        grant = ApiGrant.model_validate(grant)
        with self._connect(write=True) as connection:
            return self._issue(connection, grant)

    def _issue(self, connection: sqlite3.Connection, grant: ApiGrant) -> str:
        now = _CLOCK.validate_python(self._now())
        if grant.expires_at <= now:
            raise ApiKeyError("api-key-expired")
        bearer = f"{grant.key_id}.{secrets.token_urlsafe(32)}"
        digest = hashlib.sha256(bearer.encode("ascii")).digest()
        inserted = connection.execute(
            """INSERT INTO service_api_keys
            (key_id, secret_sha256, grant_json, issued_at)
            VALUES (?, ?, ?, ?) ON CONFLICT (key_id) DO NOTHING""",
            (grant.key_id, digest, grant.model_dump_json(), now.isoformat()),
        )
        if inserted.rowcount != 1:
            raise ApiKeyError("api-key-id-exists")
        return bearer

    @staticmethod
    def _metadata(row: sqlite3.Row) -> ApiKeyMetadata:
        try:
            grant = ApiGrant.model_validate_json(row["grant_json"])
            if grant.key_id != row["key_id"]:
                raise ApiKeyError("api-key-store-integrity")
            return ApiKeyMetadata(
                grant=grant, issued_at=row["issued_at"], revoked_at=row["revoked_at"]
            )
        except ValidationError:
            raise ApiKeyError("api-key-store-integrity") from None

    def list_metadata(self) -> tuple[ApiKeyMetadata, ...]:
        """Read key status and grants without loading credential digests."""
        with self._connect() as connection:
            return tuple(
                self._metadata(row)
                for row in connection.execute(
                    """SELECT key_id, grant_json, issued_at, revoked_at
                FROM service_api_keys ORDER BY issued_at DESC, key_id"""
                )
            )

    def renew(
        self,
        key_id: str,
        replacement_id: str,
        expires_at: datetime,
        *,
        revoke_previous: bool = True,
    ) -> tuple[ApiGrant, str]:
        """Issue the same authority and optionally revoke the predecessor atomically."""
        key_id = _KEY_ID.validate_python(key_id)
        with self._connect(write=True) as connection:
            row = connection.execute(
                """SELECT key_id, grant_json, issued_at, revoked_at
                FROM service_api_keys WHERE key_id = ?""",
                (key_id,),
            ).fetchone()
            if row is None:
                raise ApiKeyError("api-key-not-found")
            previous = self._metadata(row)
            if previous.revoked_at is not None:
                raise ApiKeyError("api-key-revoked")
            replacement = ApiGrant.model_validate(
                {
                    **previous.grant.model_dump(),
                    "key_id": replacement_id,
                    "expires_at": expires_at,
                }
            )
            token = self._issue(connection, replacement)
            if revoke_previous:
                connection.execute(
                    "UPDATE service_api_keys SET revoked_at = ? WHERE key_id = ?",
                    (_CLOCK.validate_python(self._now()).isoformat(), key_id),
                )
            return replacement, token

    def revoke_all(self) -> None:
        """Revoke copied bearer authority when restoring to a new workspace."""
        with self._connect(write=True) as connection:
            connection.execute(
                "UPDATE service_api_keys SET revoked_at = ? WHERE revoked_at IS NULL",
                (_CLOCK.validate_python(self._now()).isoformat(),),
            )

    def authenticate(self, bearer: str) -> ApiGrant | None:
        """Return only current metadata for a valid token."""
        return self.check(bearer)[0]

    def check(self, bearer: str) -> tuple[ApiGrant | None, str]:
        """Distinguish expired and revoked keys only after proving key possession."""
        if not isinstance(bearer, str) or len(bearer) > _MAX_BEARER_LENGTH:
            return None, "authentication-required"
        match = _BEARER.fullmatch(bearer)
        if match is None:
            return None, "authentication-required"
        key_id = match.group(1)
        digest = hashlib.sha256(bearer.encode("ascii")).digest()
        with self._connect() as connection:
            row = connection.execute(
                """SELECT secret_sha256, grant_json, revoked_at
                FROM service_api_keys WHERE key_id = ?""",
                (key_id,),
            ).fetchone()
        stored = row["secret_sha256"] if row is not None else _UNRECOGNIZED
        if not isinstance(stored, bytes) or len(stored) != len(_UNRECOGNIZED):
            raise ApiKeyError("api-key-store-integrity")
        matches = secrets.compare_digest(digest, stored)
        if not matches or row is None:
            return None, "authentication-required"
        if row["revoked_at"] is not None:
            return None, "api-key-revoked"
        try:
            grant = ApiGrant.model_validate_json(row["grant_json"])
        except ValidationError:
            raise ApiKeyError("api-key-store-integrity") from None
        if grant.key_id != key_id:
            raise ApiKeyError("api-key-store-integrity")
        if grant.expires_at <= _CLOCK.validate_python(self._now()):
            return None, "api-key-expired"
        return grant, "authenticated"

    def revoke(self, key_id: str) -> bool:
        """Revoke a key permanently. Return whether this call changed its state."""
        key_id = _KEY_ID.validate_python(key_id)
        with self._connect(write=True) as connection:
            changed = connection.execute(
                """UPDATE service_api_keys SET revoked_at = ?
                WHERE key_id = ? AND revoked_at IS NULL""",
                (_CLOCK.validate_python(self._now()).isoformat(), key_id),
            )
            return changed.rowcount == 1

    @contextmanager
    def _connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        try:
            with closing(sqlite3.connect(self._path, timeout=5)) as connection:
                connection.row_factory = sqlite3.Row
                if write:
                    connection.execute("PRAGMA synchronous = FULL")
                    connection.execute("BEGIN IMMEDIATE")
                with connection:
                    yield connection
        except sqlite3.DatabaseError:
            raise ApiKeyError("api-key-store-unavailable") from None
