"""CLI profiles and credentials use disposable state and mock process I/O."""

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest

from agent_optimizer_lab.cli import main
from agent_optimizer_lab.runtime.ledger import SQLiteExecutionLedger
from agent_optimizer_lab.service.auth import ApiGrant, ApiKeyError, SQLiteApiKeys
from agent_optimizer_lab.service.workstation import (
    Workspace,
    WorkstationError,
    managed_root,
)
from agent_optimizer_lab.service.workstation_process import Processes


def _call(root: Path, *args: str) -> int:
    return main(["--workspace", str(root), *args])


def _fixture(root: Path) -> Workspace:
    private = managed_root(root, create=True)
    return Workspace.init(
        private,
        "fixture",
        port=8899,
        worker=True,
        ttl_hours=None,
        adopt=None,
        legacy_vault=False,
    )


@pytest.mark.skipif(sys.platform != "win32", reason="Windows workspace ACL")
def test_windows_workspace_rejects_an_existing_inherited_acl(tmp_path: Path) -> None:
    root = tmp_path / ".aolab" / "workstation"
    root.mkdir(parents=True)

    for create in (False, True):
        with pytest.raises(WorkstationError, match="owner-only workspace ACL"):
            managed_root(tmp_path, create=create)


def test_local_dashboard_rotation_preserves_runtime_authority(
    tmp_path: Path,
    capsys,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = _fixture(tmp_path)
    keys = SQLiteApiKeys(workspace.state)
    runtime = SQLiteExecutionLedger(workspace.state)
    original_grant = runtime.list_authorizations("fictional-cv")[0]
    usage = runtime.authorization_usage(original_grant.authorization_id)
    copied = []
    monkeypatch.setattr(Processes, "ready", lambda _: True)

    def verify(_process: Processes, value: str) -> None:
        assert keys.authenticate(value) is not None

    monkeypatch.setattr(Processes, "verify_key", verify)
    monkeypatch.setattr(
        "agent_optimizer_lab.service.workstation_cli.copy_key", copied.append
    )
    assert (
        _call(
            tmp_path,
            "key",
            "create",
            "--profile",
            "fixture",
            "--role",
            "execute",
            "--project",
            "fictional-cv",
            "--runtime-authorization",
            original_grant.authorization_id,
            "--ttl",
            "24h",
            "--copy",
        )
        == 0
    )
    assert len(copied) == 1
    old = keys.authenticate(copied[0])
    assert old is not None
    assert _call(tmp_path, "key", "renew", old.key_id, "--ttl", "8h", "--copy") == 0
    assert keys.check(copied[0])[1] == "api-key-revoked"
    fresh = keys.authenticate(copied[1])
    assert fresh is not None
    assert fresh.role == "execute"
    assert fresh.project_ids == old.project_ids
    assert fresh.runtime_authorization_id == original_grant.authorization_id
    assert fresh.expires_at <= datetime.now(UTC) + timedelta(hours=8)
    assert runtime.get_authorization(original_grant.authorization_id) == original_grant
    assert runtime.authorization_usage(original_grant.authorization_id) == usage
    rendered = capsys.readouterr().out
    assert all(value not in rendered for value in copied)
    assert _call(tmp_path, "key", "list", "--profile", "fixture") == 0
    assert {row["status"] for row in json.loads(capsys.readouterr().out)} == {
        "active",
        "revoked",
    }
    assert _call(tmp_path, "key", "revoke", fresh.key_id) == 0
    assert keys.check(copied[1])[1] == "api-key-revoked"


def test_invalid_ttl_and_failed_clipboard_keep_prior_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = _fixture(tmp_path)
    keys = SQLiteApiKeys(workspace.state)
    old = keys.issue(
        ApiGrant(
            key_id="local-previous",
            role="owner",
            expires_at=datetime.now(UTC) + timedelta(days=1),
        )
    )
    monkeypatch.setattr(Processes, "ready", lambda _: True)
    monkeypatch.setattr(Processes, "verify_key", lambda *_: None)
    copier = Mock(side_effect=WorkstationError("Clipboard unavailable."))
    monkeypatch.setattr("agent_optimizer_lab.service.workstation_cli.copy_key", copier)
    assert _call(tmp_path, "key", "renew", "local-previous", "--ttl", "500h") == 2
    assert _call(tmp_path, "key", "copy", "local-previous", "--ttl", "1m") == 2
    assert not copier.called
    assert _call(tmp_path, "key", "copy", "local-previous") == 2
    assert keys.authenticate(old) is not None
    records = keys.list_metadata()
    assert len(records) == 2 and records[0].revoked_at is not None


def test_expired_key_renewal_atomic_and_non_escalating(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    keys = SQLiteApiKeys(tmp_path / "keys.sqlite3", now=lambda: now)
    bearer = keys.issue(
        ApiGrant(
            key_id="old",
            role="research",
            project_ids=("primary",),
            expires_at=now + timedelta(minutes=1),
        )
    )
    now += timedelta(minutes=2)
    assert keys.check(bearer)[1] == "api-key-expired"
    with pytest.raises(ApiKeyError, match="api-key-id-exists"):
        keys.renew("old", "old", now + timedelta(hours=1))
    assert keys.list_metadata()[0].revoked_at is None
    grant, token = keys.renew("old", "new", now + timedelta(hours=1))
    assert keys.check(bearer)[1] == "api-key-revoked"
    assert keys.authenticate(token) == grant
    assert grant.role == "research" and grant.project_ids == ("primary",)


def test_port_conflict_and_stale_metadata_never_signal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = _fixture(tmp_path)
    process = Processes(workspace)
    process.marker.write_text('{"pid": 8765}', encoding="utf-8")
    monkeypatch.setattr(process, "occupied", lambda: True)
    launcher = Mock()
    monkeypatch.setattr(process, "_invoke", launcher)
    assert process.status()["api"] == "port-conflict"
    process.stop()
    with pytest.raises(WorkstationError, match="port is unavailable"):
        process.start()
    assert not launcher.called
    assert process.marker.read_text(encoding="utf-8") == '{"pid": 8765}'


def test_partial_startup_requests_only_current_generation_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = _fixture(tmp_path)
    process = Processes(workspace)
    monkeypatch.setattr(process, "occupied", lambda: False)
    monkeypatch.setattr(process, "active", lambda _: False)
    monkeypatch.setattr(process, "_startup_ready", lambda _: True)
    api = Mock()

    def launch(role, _generation):
        if role == "worker":
            raise OSError("worker startup failure")
        return api

    monkeypatch.setattr(process, "_invoke", launch)
    with pytest.raises(WorkstationError, match="Startup failed"):
        process.start()
    generation = process.generation()
    assert generation is not None
    assert (generation / "api.stop").exists()
    assert (generation / "worker.stop").exists()
    api.wait.assert_called_once_with(timeout=3)


def test_invalid_profile_and_restore_do_not_overwrite(tmp_path: Path, capsys) -> None:
    state = _fixture(tmp_path / "source")
    archive = tmp_path / "backup.zip"
    assert _call(tmp_path / "source", "backup", "--output", str(archive)) == 0
    assert _call(tmp_path / "source", "backup", "--verify", str(archive)) == 0
    assert _call(tmp_path / "source", "restore", str(archive), "--yes") == 2
    assert _call(tmp_path / "target", "restore", str(archive)) == 2
    assert _call(tmp_path / "target", "restore", str(archive), "--yes") == 0
    restored = Workspace.load(managed_root(tmp_path / "target"), "fixture")
    assert restored.state != state.state
    assert restored.state.read_bytes()
    (restored.directory / "profile.json").write_text('{"name":"fixture","port":12}')
    assert _call(tmp_path / "target", "status") == 2
    assert "Profile configuration is invalid" in capsys.readouterr().err


def test_stop_refuses_while_research_is_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = _fixture(tmp_path)
    process = Processes(workspace)
    generation = workspace.directory / ("run-" + "0" * 32)
    generation.mkdir()
    process.marker.write_text(json.dumps({"generation": "0" * 32}))
    (generation / "api.identity").touch()
    (generation / "worker.identity").touch()
    monkeypatch.setattr(process, "active", lambda _: True)
    monkeypatch.setattr(
        "agent_optimizer_lab.service.workstation_process.JobStore.has_running_jobs",
        lambda _: True,
    )
    with pytest.raises(WorkstationError, match="Research jobs are running"):
        process.stop()
    assert not list(generation.glob("*.stop"))


def test_login_requires_an_id_when_local_authority_is_ambiguous(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    workspace = _fixture(tmp_path)
    keys = SQLiteApiKeys(workspace.state)
    expiry = datetime.now(UTC) + timedelta(hours=1)
    keys.issue(ApiGrant(key_id="local-owner", role="owner", expires_at=expiry))
    keys.issue(
        ApiGrant(
            key_id="local-research",
            role="research",
            project_ids=("fictional-cv",),
            expires_at=expiry,
        )
    )
    monkeypatch.setattr(Processes, "ready", lambda _: True)
    copier = Mock()
    monkeypatch.setattr("agent_optimizer_lab.service.workstation_cli.copy_key", copier)
    assert _call(tmp_path, "login", "--no-open") == 2
    assert "Multiple local roles or scopes" in capsys.readouterr().err
    assert not copier.called
    assert len(keys.list_metadata()) == 2


def test_research_profile_starts_empty_with_its_own_vault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    import agent_optimizer_lab.providers.http_transport as transport
    from agent_optimizer_lab.providers.registry import ProviderRegistry
    from agent_optimizer_lab.runtime.registry import SQLiteRuntimeRegistry

    def offline(*_: object) -> dict[str, object]:
        raise AssertionError("a provider request was attempted")

    # The host compares the transport by identity, so patch the socket layer.
    monkeypatch.setattr(transport, "_connect", offline)
    assert _call(tmp_path, "init", "--profile", "research", "--port", "8898") == 0
    capsys.readouterr()
    root = managed_root(tmp_path)
    workspace = Workspace.load(root, "research")
    assert workspace.state.name == "research.sqlite3"
    key = workspace.vault_file.read_bytes()
    assert len(key) == 32 and key != bytes(range(32))
    assert SQLiteRuntimeRegistry(workspace.state).list_projects() == ()
    providers = ProviderRegistry(workspace.state, workspace._vault())
    assert providers.connections() == ()
    host = workspace.research_host()
    assert host.workstation.mode == "live"
    assert (
        host.workstation.discovery_configured and host.workstation.inference_configured
    )
    with pytest.raises(WorkstationError, match="Only the research profile"):
        _fixture(tmp_path / "other").research_host()
    for flags in (("--adopt-state", str(workspace.state)), ("--legacy-fixture-vault",)):
        assert _call(tmp_path / "fresh", "init", "--profile", "research", *flags) == 2
    assert not (managed_root(tmp_path / "fresh") / "research" / "vault.key").exists()

    monkeypatch.setattr(
        Processes, "status", lambda _: {"api": "ready", "worker": "recent"}
    )
    monkeypatch.setattr(Processes, "assets", lambda _: True)
    capsys.readouterr()
    assert _call(tmp_path, "doctor", "--profile", "research") == 0
    report = json.loads(capsys.readouterr().out)
    assert report["execution_mode"] == "live-research"
    assert report["provider_transport"] == "https"
    assert report["vault"] == "ready"
    assert report["provider_activation"] == "explicit-owner-action"
    assert report["active_provider_models"] == 0
    assert "activation_blocker" not in report

    assert (
        _call(tmp_path, "key", "create", "--profile", "research", "--role", "owner")
        == 0
    )
    output = capsys.readouterr().out
    assert "provider calls happen only after you add a credential" in output
    (grant,) = [item.grant for item in SQLiteApiKeys(workspace.state).list_metadata()]
    assert grant.role == "owner" and grant.key_id.startswith("local-")
    assert (
        _call(
            tmp_path,
            *("key", "create", "--profile", "research", "--role", "operator"),
            *("--project", "fictional-cv"),
        )
        == 2
    )


def test_research_profile_start_uses_the_managed_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private = managed_root(tmp_path, create=True)
    workspace = Workspace.init(
        private,
        "research",
        port=8897,
        worker=True,
        ttl_hours=None,
        adopt=None,
        legacy_vault=False,
    )
    assert workspace.profile.key_ttl == timedelta(hours=8)
    process = Processes(workspace)
    monkeypatch.setattr(process, "occupied", lambda: True)
    launcher = Mock()
    monkeypatch.setattr(process, "_invoke", launcher)
    with pytest.raises(WorkstationError, match="port is unavailable"):
        process.start()
    assert not launcher.called
