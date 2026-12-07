"""Persistent version and credential custody for configured provider accounts."""

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from agent_optimizer_lab.providers.catalog import (
    ConnectionDefinition,
    ConnectionDiagnostic,
    ConnectionRecord,
    CredentialStatus,
    PricingProfile,
    ProviderIdentity,
    ProviderKind,
    ProviderModel,
    RecordRef,
)
from agent_optimizer_lab.providers.vault import (
    CredentialIdentity,
    CredentialVault,
    ProviderError,
)
from agent_optimizer_lab.research import ResearchModel

type CatalogKind = str
_SCHEMA = 1


class ProviderRegistry:
    """Immutable revisions with a transactional current-revision lookup."""

    def __init__(
        self,
        path: Path,
        vault: CredentialVault,
        *,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        if str(path) == ":memory:":
            raise ValueError("provider custody requires persistent storage")
        self.path = path.resolve()
        self._vault = vault
        self._now = now or (lambda: datetime.now(UTC))
        with self.transaction(write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS provider_catalog_schema (
                id INTEGER PRIMARY KEY CHECK (id = 1), version INTEGER NOT NULL
            )""")
            db.execute(
                "INSERT OR IGNORE INTO provider_catalog_schema VALUES (1, ?)",
                (_SCHEMA,),
            )
            if (
                db.execute("SELECT version FROM provider_catalog_schema").fetchone()[0]
                != _SCHEMA
            ):
                raise ProviderError("provider-schema-unsupported")
            db.execute("""CREATE TABLE IF NOT EXISTS provider_catalog (
                kind TEXT NOT NULL, identity TEXT NOT NULL, revision INTEGER NOT NULL,
                connection_id TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY (kind, identity, revision)
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS provider_credentials (
                identity TEXT NOT NULL, revision INTEGER NOT NULL,
                connection_id TEXT NOT NULL, provider TEXT NOT NULL,
                registered_at TEXT NOT NULL, ciphertext BLOB NOT NULL,
                revoked INTEGER NOT NULL DEFAULT 0,
                quarantined INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (identity, revision)
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS provider_diagnostics (
                connection_id TEXT NOT NULL, connection_revision INTEGER NOT NULL,
                payload TEXT NOT NULL, PRIMARY KEY (connection_id, connection_revision)
            )""")

    @contextmanager
    def transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        try:
            with closing(sqlite3.connect(self.path, timeout=5)) as db:
                db.row_factory = sqlite3.Row
                if write:
                    db.execute("PRAGMA synchronous = FULL")
                    db.execute("BEGIN IMMEDIATE")
                with db:
                    yield db
        except (sqlite3.Error, ValidationError):
            raise ProviderError("provider-store-unavailable") from None

    @contextmanager
    def _using(self, db: sqlite3.Connection | None) -> Iterator[sqlite3.Connection]:
        if db is not None:
            yield db
        else:
            with self.transaction() as connection:
                yield connection

    @staticmethod
    def _latest_credential(db: sqlite3.Connection, ref: str) -> sqlite3.Row | None:
        row: sqlite3.Row | None = db.execute(
            """SELECT * FROM provider_credentials WHERE identity = ?
                ORDER BY revision DESC LIMIT 1""",
            (ref,),
        ).fetchone()
        return row

    @staticmethod
    def _entry(
        db: sqlite3.Connection,
        kind: CatalogKind,
        identity: str,
        revision: int | None = None,
    ) -> sqlite3.Row | None:
        row: sqlite3.Row | None = db.execute(
            """SELECT * FROM provider_catalog WHERE kind = ? AND identity = ?
                AND (? IS NULL OR revision = ?) ORDER BY revision DESC LIMIT 1""",
            (kind, identity, revision, revision),
        ).fetchone()
        return row

    def _get[T: ResearchModel](
        self,
        db: sqlite3.Connection,
        kind: CatalogKind,
        schema: type[T],
        ref: RecordRef,
        *,
        current: bool,
    ) -> T:
        row = self._entry(db, kind, ref.identity, None if current else ref.revision)
        if row is None or row["revision"] != ref.revision:
            raise ProviderError("provider-revision-unavailable")
        record = schema.model_validate_json(row["payload"])
        return record

    def _store(
        self,
        db: sqlite3.Connection,
        kind: CatalogKind,
        ref: RecordRef,
        connection_id: str,
        record: ResearchModel,
    ) -> None:
        row = self._entry(db, kind, ref.identity)
        if row is not None:
            if row["connection_id"] != connection_id:
                raise ProviderError("provider-identity-conflict")
            if (
                row["revision"] == ref.revision
                and row["payload"] == record.model_dump_json()
            ):
                return
        if ref.revision != (row["revision"] + 1 if row is not None else 1):
            raise ProviderError("provider-revision-conflict")
        db.execute(
            "INSERT INTO provider_catalog VALUES (?, ?, ?, ?, ?)",
            (kind, ref.identity, ref.revision, connection_id, record.model_dump_json()),
        )

    def _list[T: ResearchModel](
        self,
        kind: CatalogKind,
        schema: type[T],
        connection_id: str | None = None,
    ) -> tuple[T, ...]:
        with self.transaction() as db:
            return tuple(
                schema.model_validate_json(row[0])
                for row in db.execute(
                    """SELECT payload FROM provider_catalog WHERE kind = ?
                        AND (? IS NULL OR connection_id = ?)
                        ORDER BY identity, revision""",
                    (kind, connection_id, connection_id),
                )
            )

    def connections(self) -> tuple[ConnectionRecord, ...]:
        return self._list("connection", ConnectionRecord)

    def models(self, connection_id: str) -> tuple[ProviderModel, ...]:
        return self._list("model", ProviderModel, connection_id)

    def prices(self, connection_id: str) -> tuple[PricingProfile, ...]:
        return self._list("price", PricingProfile, connection_id)

    def connection(self, ref: RecordRef, *, current: bool = True) -> ConnectionRecord:
        with self.transaction() as db:
            return self._get(db, "connection", ConnectionRecord, ref, current=current)

    def register_connection(self, definition: ConnectionDefinition) -> ConnectionRecord:
        with self.transaction(write=True) as db:
            claimed = db.execute(
                """SELECT 1 FROM provider_catalog WHERE kind = 'connection'
                    AND identity != ?
                    AND json_extract(payload, '$.credential.identity') = ?
                    LIMIT 1""",
                (definition.ref.identity, definition.credential.identity),
            ).fetchone()
            if claimed is not None:
                raise ProviderError("credential-scope-mismatch")
            now = self._now()
            existing = self._entry(db, "connection", definition.ref.identity)
            created = now
            if existing is not None:
                old = ConnectionRecord.model_validate_json(existing["payload"])
                if (
                    definition.provider != old.provider
                    or definition.credential.identity != old.credential.identity
                ):
                    raise ProviderError("provider-connection-identity-conflict")
                if (
                    old.model_dump(exclude={"created_at", "registered_at"})
                    == definition.model_dump()
                ):
                    return old
                created = old.created_at
            if definition.enabled:
                self._credential_row(
                    db,
                    CredentialIdentity(
                        definition.ref.identity,
                        definition.provider,
                        definition.credential,
                    ),
                )
            record = ConnectionRecord(
                **definition.model_dump(), created_at=created, registered_at=now
            )
            self._store(db, "connection", record.ref, record.ref.identity, record)
            return record

    def _provider_for_connection(
        self, db: sqlite3.Connection, identity: str
    ) -> ProviderKind:
        row = self._entry(db, "connection", identity)
        if row is None:
            raise ProviderError("provider-connection-not-found")
        return ConnectionRecord.model_validate_json(row["payload"]).provider

    def register_price(self, price: PricingProfile) -> PricingProfile:
        with self.transaction(write=True) as db:
            if price.provider != self._provider_for_connection(db, price.connection_id):
                raise ProviderError("provider-price-scope-mismatch")
            if price.verified_at > self._now():
                raise ProviderError("pricing-verification-in-future")
            self._store(db, "price", price.ref, price.connection_id, price)
        return price

    def register_model(self, model: ProviderModel) -> ProviderModel:
        with self.transaction(write=True) as db:
            if model.provider != self._provider_for_connection(db, model.connection_id):
                raise ProviderError("provider-model-scope-mismatch")
            if (
                model.verification is not None
                and model.verification.verified_at > self._now()
            ):
                raise ProviderError("capability-verification-in-future")
            if model.pricing is not None:
                price = self._get(
                    db, "price", PricingProfile, model.pricing, current=model.enabled
                )
                self._match_price(model, price)
            self._store(db, "model", model.ref, model.connection_id, model)
        return model

    @staticmethod
    def _match_price(model: ProviderModel, price: PricingProfile) -> None:
        if (price.provider, price.connection_id, price.requested_model) != (
            model.provider,
            model.connection_id,
            model.requested_model,
        ):
            raise ProviderError("provider-price-scope-mismatch")

    def put_credential(
        self, identity: CredentialIdentity, secret: str
    ) -> CredentialStatus:
        with self.transaction(write=True) as db:
            connection = self._entry(db, "connection", identity.connection_id)
            if connection is None:
                raise ProviderError("provider-connection-not-found")
            record = ConnectionRecord.model_validate_json(connection["payload"])
            if (record.provider, record.credential.identity) != (
                identity.provider,
                identity.reference.identity,
            ):
                raise ProviderError("credential-scope-mismatch")
            previous = self._latest_credential(db, identity.reference.identity)
            if previous is not None and (
                previous["connection_id"],
                previous["provider"],
            ) != (
                identity.connection_id,
                identity.provider,
            ):
                raise ProviderError("credential-scope-mismatch")
            if identity.reference.revision != (
                1 if previous is None else previous["revision"] + 1
            ):
                raise ProviderError("credential-revision-conflict")
            now = self._now()
            ciphertext = self._vault.seal(identity, secret)
            db.execute(
                """INSERT INTO provider_credentials
                (identity, revision, connection_id, provider, registered_at, ciphertext)
                VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    identity.reference.identity,
                    identity.reference.revision,
                    identity.connection_id,
                    identity.provider,
                    now.isoformat(),
                    ciphertext,
                ),
            )
        return CredentialStatus(
            connection_id=identity.connection_id,
            provider=identity.provider,
            ref=identity.reference,
            registered_at=now,
            status="registered",
        )

    def credential_status(self, connection_id: str) -> tuple[CredentialStatus, ...]:
        with self.transaction() as db:
            return tuple(
                CredentialStatus(
                    connection_id=connection_id,
                    provider=row["provider"],
                    ref=RecordRef(identity=row["identity"], revision=row["revision"]),
                    registered_at=row["registered_at"],
                    status="revoked"
                    if row["revoked"]
                    else "quarantined"
                    if row["quarantined"]
                    else "superseded"
                    if row["revision"] != row["latest"]
                    else "registered",
                )
                for row in db.execute(
                    """SELECT *, MAX(revision) OVER (PARTITION BY identity) AS latest
                    FROM provider_credentials WHERE connection_id = ?
                    ORDER BY identity, revision""",
                    (connection_id,),
                )
            )

    def revoke_credential(self, connection_id: str, ref: RecordRef) -> None:
        with self.transaction(write=True) as db:
            result = db.execute(
                """UPDATE provider_credentials SET revoked = 1
                WHERE connection_id = ? AND identity = ? AND revision = ?""",
                (connection_id, ref.identity, ref.revision),
            )
            if result.rowcount != 1:
                raise ProviderError("credential-not-found")

    def _credential_row(
        self,
        db: sqlite3.Connection,
        identity: CredentialIdentity,
        *,
        recover: bool = False,
    ) -> sqlite3.Row:
        row = self._latest_credential(db, identity.reference.identity)
        if row is None or (row["revision"], row["connection_id"], row["provider"]) != (
            identity.reference.revision,
            identity.connection_id,
            identity.provider,
        ):
            raise ProviderError("credential-revision-unavailable")
        if row["revoked"] or (row["quarantined"] and not recover):
            raise ProviderError("credential-revoked-or-quarantined")
        return row

    def resolve_credential(self, identity: CredentialIdentity) -> str:
        """Server-side access for diagnostics and admitted execution."""
        with self.transaction() as db:
            row = self._credential_row(db, identity)
            return self._vault.unseal(identity, row["ciphertext"])

    def recover_credential(self, identity: CredentialIdentity) -> None:
        """Host-only recovery after explicitly reconciling prior revocations."""
        with self.transaction(write=True) as db:
            row = self._credential_row(db, identity, recover=True)
            if not row["quarantined"]:
                raise ProviderError("credential-not-quarantined")
            self._vault.unseal(identity, row["ciphertext"])
            db.execute(
                """UPDATE provider_credentials SET quarantined = 0
                WHERE identity = ? AND revision = ?""",
                (identity.reference.identity, identity.reference.revision),
            )

    def resolve(
        self,
        identity: ProviderIdentity,
        project_id: str,
        *,
        db: sqlite3.Connection | None = None,
    ) -> tuple[ConnectionRecord, ProviderModel, PricingProfile]:
        """Resolve exact live-capable configuration without decrypting any key."""
        with self._using(db) as connection:
            scope = self._get(
                connection,
                "connection",
                ConnectionRecord,
                identity.connection,
                current=True,
            )
            model = self._get(
                connection, "model", ProviderModel, identity.model, current=True
            )
            price = self._get(
                connection, "price", PricingProfile, identity.pricing, current=True
            )
            if (
                not scope.enabled
                or not model.enabled
                or project_id not in scope.projects
                or scope.provider != identity.provider
                or model.provider != identity.provider
                or scope.credential != identity.credential
                or model.pricing != identity.pricing
                or model.connection_id != scope.ref.identity
                or model.requested_model not in scope.allowed_models
            ):
                raise ProviderError("provider-execution-forbidden")
            self._match_price(model, price)
            if not price.verified_at <= self._now() < price.expires_at:
                raise ProviderError("provider-pricing-stale")
            self._credential_row(
                connection,
                CredentialIdentity(
                    scope.ref.identity, scope.provider, scope.credential
                ),
            )
            if not self._vault.available:
                raise ProviderError("vault-unavailable")
            return scope, model, price

    def save_diagnostic(self, diagnostic: ConnectionDiagnostic) -> None:
        with self.transaction(write=True) as db:
            self._get(
                db, "connection", ConnectionRecord, diagnostic.connection, current=True
            )
            db.execute(
                """INSERT INTO provider_diagnostics VALUES (?, ?, ?)
                ON CONFLICT(connection_id, connection_revision)
                DO UPDATE SET payload = excluded.payload""",
                (
                    diagnostic.connection.identity,
                    diagnostic.connection.revision,
                    diagnostic.model_dump_json(),
                ),
            )

    def diagnostic_history(
        self, connection_id: str
    ) -> tuple[ConnectionDiagnostic, ...]:
        """Recorded discoveries of every revision of one connection, newest first.

        Read-only provenance for display. Each entry keeps the exact connection
        and credential revision it checked; nothing here verifies or admits a
        different revision.
        """
        with self.transaction() as db:
            if self._entry(db, "connection", connection_id) is None:
                raise ProviderError("provider-revision-unavailable")
            rows = db.execute(
                """SELECT payload FROM provider_diagnostics WHERE connection_id = ?
                ORDER BY connection_revision DESC LIMIT 50""",
                (connection_id,),
            ).fetchall()
        return tuple(ConnectionDiagnostic.model_validate_json(row[0]) for row in rows)

    def diagnostic(self, ref: RecordRef) -> ConnectionDiagnostic | None:
        with self.transaction() as db:
            connection = self._get(
                db, "connection", ConnectionRecord, ref, current=True
            )
            row = db.execute(
                """SELECT payload FROM provider_diagnostics
                WHERE connection_id = ? AND connection_revision = ?""",
                (ref.identity, ref.revision),
            ).fetchone()
            if row is None:
                return None
            diagnostic = ConnectionDiagnostic.model_validate_json(row[0])
            if diagnostic.credential_decryptable:
                identity = CredentialIdentity(
                    ref.identity, connection.provider, diagnostic.credential
                )
                try:
                    self._credential_row(db, identity)
                except ProviderError:
                    return None
            return diagnostic
