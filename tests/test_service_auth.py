import hashlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent_optimizer_lab.service.auth import ApiGrant, ApiKeyError, SQLiteApiKeys

_NOW = datetime(2026, 11, 28, 10, tzinfo=UTC)
_LATER = _NOW + timedelta(hours=1)


def _grant(*, key_id: str = "integration.fixture") -> ApiGrant:
    return ApiGrant(
        key_id=key_id,
        role="execute",
        project_ids=("project-one",),
        expires_at=_LATER,
        runtime_authorization_id="local-test-policy",
    )


def test_key_is_issued_once_and_stored_only_as_digest(tmp_path: Path) -> None:
    path = tmp_path / "runtime.sqlite"
    keys = SQLiteApiKeys(path, now=lambda: _NOW)
    grant = _grant()
    bearer = keys.issue(grant)
    reopened = SQLiteApiKeys(path, now=lambda: _NOW)

    assert reopened.authenticate(bearer) == grant
    assert reopened.authenticate("other." + bearer.rpartition(".")[2]) is None
    assert reopened.authenticate(bearer + ".") is None
    substituted = "X" if bearer[-1] != "X" else "Y"
    assert reopened.authenticate(bearer[:-1] + substituted) is None
    assert reopened.authenticate("z" * 173) is None

    with closing(sqlite3.connect(path)) as connection:
        row = connection.execute(
            "SELECT secret_sha256, grant_json FROM service_api_keys WHERE key_id = ?",
            (grant.key_id,),
        ).fetchone()
    assert row == (
        hashlib.sha256(bearer.encode("ascii")).digest(),
        grant.model_dump_json(),
    )
    assert bearer.encode("ascii") not in path.read_bytes()
    assert bearer.rpartition(".")[2].encode("ascii") not in path.read_bytes()
    assert bearer not in repr(grant)
    with pytest.raises(ApiKeyError, match="api-key-id-exists"):
        reopened.issue(grant)


def test_exact_expiry_and_revocation_survive_reopening(tmp_path: Path) -> None:
    path = tmp_path / "api.sqlite"
    current = _NOW

    def clock() -> datetime:
        return current

    keys = SQLiteApiKeys(path, now=clock)
    expired = keys.issue(_grant(key_id="expiring"))
    revoked = keys.issue(_grant(key_id="revoking"))
    assert keys.authenticate(expired) is not None
    assert keys.revoke("revoking") is True
    reopened = SQLiteApiKeys(path, now=clock)
    assert reopened.authenticate(revoked) is None
    assert not reopened.revoke("revoking")
    assert not reopened.revoke("missing")
    with pytest.raises(ApiKeyError, match="api-key-id-exists"):
        reopened.issue(_grant(key_id="revoking"))
    current = _LATER
    assert reopened.authenticate(expired) is None
    with pytest.raises(ApiKeyError, match="api-key-expired"):
        reopened.issue(_grant(key_id="already-expired"))


def test_scoped_roles_and_owner_access() -> None:
    execute = _grant()
    owner = ApiGrant(key_id="owner-key", role="owner", expires_at=_LATER)
    scoped_owner = ApiGrant(
        key_id="owner-project-key",
        role="owner",
        project_ids=("project-one",),
        expires_at=_LATER,
    )
    assert execute.allows("project-one", ("owner", "execute"))
    assert not execute.allows("project-two", ("owner", "execute"))
    assert not execute.allows(None, ("owner", "execute"))
    assert not execute.allows("project-one", ("owner", "operator"))
    assert owner.allows(None, ("owner",))
    assert owner.allows("project-two", ("owner", "operator"))
    assert not scoped_owner.allows(None, ("owner",))
    assert scoped_owner.allows("project-one", ("owner",))
    assert not scoped_owner.allows("project-two", ("owner",))


@pytest.mark.parametrize("role", ["operator", "research", "execute"])
def test_non_owner_roles_require_scopes(role: str) -> None:
    with pytest.raises(ValidationError, match="explicit project grant"):
        ApiGrant.model_validate(
            {"key_id": "scope-test", "role": role, "expires_at": _LATER}
        )


def test_issue_revalidates_untrusted_model_copies(tmp_path: Path) -> None:
    keys = SQLiteApiKeys(tmp_path / "api.sqlite", now=lambda: _NOW)
    grant = _grant()
    with pytest.raises(ValidationError, match="distinct"):
        keys.issue(grant.model_copy(update={"project_ids": ("duplicate", "duplicate")}))
    with pytest.raises(ValidationError, match="timezone info"):
        keys.issue(grant.model_copy(update={"expires_at": _LATER.replace(tzinfo=None)}))
    assert keys.authenticate(keys.issue(grant)) == grant


def test_concurrent_issuance_preserves_one_identity(tmp_path: Path) -> None:
    path = tmp_path / "api.sqlite"
    first = SQLiteApiKeys(path, now=lambda: _NOW)
    second = SQLiteApiKeys(path, now=lambda: _NOW)

    def issue(keys: SQLiteApiKeys) -> str | None:
        try:
            return keys.issue(_grant())
        except ApiKeyError as exc:
            assert exc.code == "api-key-id-exists"
            return None

    with ThreadPoolExecutor(max_workers=2) as workers:
        returned = list(workers.map(issue, (first, second)))
    [bearer] = [item for item in returned if item is not None]
    assert first.authenticate(bearer) == second.authenticate(bearer) == _grant()


def test_a_bearer_refuses_mismatched_persisted_metadata(tmp_path: Path) -> None:
    path = tmp_path / "api.sqlite"
    keys = SQLiteApiKeys(path, now=lambda: _NOW)
    bearer = keys.issue(_grant())
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "UPDATE service_api_keys SET grant_json = ? WHERE key_id = ?",
            (_grant(key_id="wrong-identity").model_dump_json(), _grant().key_id),
        )
    with pytest.raises(ApiKeyError, match="api-key-store-integrity") as raised:
        keys.authenticate(bearer)
    assert bearer not in str(raised.value)
