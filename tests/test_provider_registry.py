from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from agent_optimizer_lab.providers.catalog import (
    ConnectionDefinition,
    ProviderKind,
    ProviderLimits,
    RecordRef,
)
from agent_optimizer_lab.providers.discovery import diagnose_connection
from agent_optimizer_lab.providers.http_transport import HttpMethod
from agent_optimizer_lab.providers.registry import ProviderRegistry
from agent_optimizer_lab.providers.vault import (
    CredentialIdentity,
    CredentialVault,
    ProviderError,
)
from agent_optimizer_lab.service.api import create_app
from agent_optimizer_lab.service.backup import create_backup, restore_backup
from agent_optimizer_lab.service.example import make_example

NOW = datetime(2026, 11, 29, tzinfo=UTC)
KEY = bytes(range(32))
_SECRET = "fictional-vault-sentinel"


def connection(
    identity: str,
    provider: ProviderKind = "openai",
) -> ConnectionDefinition:
    return ConnectionDefinition(
        ref=RecordRef(identity=identity, revision=1),
        display_name="Fictional connection",
        provider=provider,
        credential=RecordRef(identity=identity + "-credential", revision=1),
        projects=("fictional-cv",),
        limits=ProviderLimits(
            max_requests=5,
            max_cost_usd="1",
            max_input_tokens=100,
            max_output_tokens=50,
        ),
    )


def test_encryption_rotation_scope_and_fail_closed_restore(tmp_path: Path) -> None:
    path = tmp_path / "registry.sqlite3"
    store = ProviderRegistry(path, CredentialVault(KEY))
    first = store.register_connection(connection("first"))
    second = store.register_connection(connection("second"))
    old = CredentialIdentity(first.ref.identity, first.provider, first.credential)
    other = CredentialIdentity(second.ref.identity, second.provider, second.credential)
    store.put_credential(old, _SECRET)
    store.put_credential(other, _SECRET + "-other")
    assert _SECRET.encode() not in path.read_bytes()
    assert store.resolve_credential(old) == _SECRET

    with store.transaction(write=True) as db:
        copied = db.execute(
            "SELECT ciphertext FROM provider_credentials WHERE connection_id = 'first'"
        ).fetchone()[0]
        original = db.execute(
            "SELECT ciphertext FROM provider_credentials WHERE connection_id = 'second'"
        ).fetchone()[0]
        db.execute(
            "UPDATE provider_credentials SET ciphertext = ? "
            "WHERE connection_id = 'second'",
            (copied,),
        )
    with pytest.raises(ProviderError, match="credential-unreadable"):
        store.resolve_credential(other)
    with store.transaction(write=True) as db:
        db.execute(
            "UPDATE provider_credentials SET ciphertext = ? "
            "WHERE connection_id = 'second'",
            (original[:-1] + bytes([original[-1] ^ 1]),),
        )
    with pytest.raises(ProviderError, match="credential-unreadable"):
        store.resolve_credential(other)
    store.revoke_credential(second.ref.identity, other.reference)

    rotated = CredentialIdentity(
        first.ref.identity,
        first.provider,
        RecordRef(identity=old.reference.identity, revision=2),
    )
    store.put_credential(rotated, _SECRET + "-rotated")
    with pytest.raises(ProviderError, match="credential-revision-unavailable"):
        store.resolve_credential(old)
    backup = tmp_path / "backup.zip"
    create_backup(path, backup)
    output = tmp_path / "restored"
    restore_backup(backup, output)
    restored_path = output / "aolab.sqlite3"
    assert _SECRET.encode() not in backup.read_bytes()
    restored = ProviderRegistry(restored_path, CredentialVault(KEY))
    with pytest.raises(ProviderError, match="credential-revoked-or-quarantined"):
        restored.resolve_credential(rotated)
    for key, expected in (
        (None, "vault-unavailable"),
        (b"x" * 32, "credential-unreadable"),
    ):
        with pytest.raises(ProviderError, match=expected):
            ProviderRegistry(restored_path, CredentialVault(key)).recover_credential(
                rotated
            )
    restored.recover_credential(rotated)
    assert restored.resolve_credential(rotated) == _SECRET + "-rotated"
    with pytest.raises(ProviderError, match="credential-revoked-or-quarantined"):
        restored.recover_credential(other)


def test_owner_api_never_returns_credentials_and_lists_models(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    example = make_example(tmp_path / "service.sqlite3")
    store = ProviderRegistry(example.ledger.path, CredentialVault(KEY))
    calls = []

    def transport(
        provider: ProviderKind,
        method: HttpMethod,
        path: str,
        body: bytes | None,
        secret: str,
        timeout: float,
    ) -> dict[str, Any]:
        assert provider == "gemini" and method == "GET" and body is None
        assert secret == _SECRET and timeout > 0
        calls.append(path)
        if len(calls) == 1:
            return {"models": [{"name": "models/model-first"}], "nextPageToken": "p/2"}
        assert path == "/v1beta/models?pageToken=p%2F2"
        return {"models": [{"name": "models/model-second", "displayName": _SECRET}]}

    app = create_app(
        registry=example.registry,
        ledger=example.ledger,
        memory=example.memory,
        gateway=example.gateway,
        keys=example.keys,
        jobs=example.jobs,
        allowed_jobs={},
        providers=store,
        discovery_transport=transport,
    )
    owner = {"Authorization": "Bearer " + example.issue_key("provider-owner")}
    reader = {
        "Authorization": "Bearer "
        + example.issue_key("provider-reader", role="research"),
    }
    with TestClient(app, base_url="https://testserver", headers=owner) as client:
        base = "/v1/provider-connections"
        payload = connection("gemini-test", "gemini").model_dump(mode="json")
        assert client.post(base, headers=reader, json=payload).status_code == 403
        assert client.post(base, json=payload).status_code == 200
        endpoint = base + "/gemini-test/revisions/1"
        denied = client.put(
            endpoint + "/credential", headers=reader, json={"api_key": _SECRET}
        )
        assert denied.status_code == 403
        reply = client.put(endpoint + "/credential", json={"api_key": _SECRET})
        assert reply.json()["status"] == "registered"
        assert _SECRET not in reply.text
        assert _SECRET not in client.get(base + "/gemini-test/credentials").text
        assert not calls
        report = client.post(endpoint + "/diagnostic")
        assert report.json()["catalogue_retrieved"] is True
        assert report.json()["inference_verified"] is False
        assert _SECRET not in report.text
        assert [row["model_id"] for row in report.json()["models"]] == [
            "model-first",
            "model-second",
        ]
        # A later revision with the same credential has no discovery of its own;
        # the history shows where discovery ran without verifying the new one.
        later = connection("gemini-test", "gemini").model_copy(
            update={"ref": RecordRef(identity="gemini-test", revision=2)}
        )
        assert client.post(base, json=later.model_dump(mode="json")).status_code == 200
        assert client.get(base + "/gemini-test/revisions/2/diagnostic").json() is None
        history = client.get(base + "/gemini-test/diagnostic-history")
        assert [
            (row["connection"]["revision"], row["credential"]) for row in history.json()
        ] == [(1, {"identity": "gemini-test-credential", "revision": 1})]
        assert _SECRET not in history.text
        assert (
            client.get(
                base + "/gemini-test/diagnostic-history", headers=reader
            ).status_code
            == 403
        )
        assert client.get(base + "/missing/diagnostic-history").status_code >= 400
        assert len(calls) == 2
    with TestClient(app, headers=owner) as client:
        assert client.get("/v1/provider-connections").status_code == 403


def test_diagnostic_does_not_construct_transport_without_current_credential(
    tmp_path: Path,
) -> None:
    store = ProviderRegistry(tmp_path / "db.sqlite3", CredentialVault(KEY))
    record = store.register_connection(connection("diagnostic"))

    def refused(*args: object) -> dict[str, Any]:
        pytest.fail("transport called before credential validation")

    diagnostic = diagnose_connection(store, record.ref, refused)
    assert diagnostic.error_code == "credential-revision-unavailable"
    assert not diagnostic.credential_decryptable
