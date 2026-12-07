import json
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZipFile

import pytest

from agent_optimizer_lab.service.backup import (
    BackupError,
    create_backup,
    main,
    restore_backup,
    verify_backup,
)
from agent_optimizer_lab.service.example import (
    CV_EXPERIMENT,
    make_example,
)
from agent_optimizer_lab.service.jobs import JobSubmission


def test_runtime_snapshot_preserves_receipt_and_quota(tmp_path: Path) -> None:
    now = datetime(2026, 11, 29, tzinfo=UTC)
    state = tmp_path / "current.sqlite3"
    example = make_example(state, now=lambda: now)
    grant = example.authorization.authorization_id
    request = example.make_request("before-backup")
    execution = example.gateway.execute(request, authorization_id=grant)
    assert execution.status == "executed" and execution.attempt is not None
    example.jobs.enqueue(
        JobSubmission(
            scope=example.scope,
            job_id="cv-fixture",
            kind="experiment",
            handler_id=CV_EXPERIMENT,
        )
    )
    completed = example.worker.run_one()
    assert completed is not None and completed.status == "completed"
    evidence = example.memory.find(source="synthetic")
    assert evidence

    artifacts = tmp_path / "custody"
    verification_file = artifacts / "fixture" / "receipt.json"
    verification_file.parent.mkdir(parents=True)
    verification_file.write_bytes(b'{"source":"synthetic"}\n')
    backup = tmp_path / "snapshot.zip"
    manifest = create_backup(state, backup, artifacts=artifacts)
    assert manifest.database.path == "aolab.sqlite3"
    assert manifest.artifacts[0].path == "artifacts/fixture/receipt.json"
    assert verify_backup(backup) == manifest

    restored = tmp_path / "restored"
    assert restore_backup(backup, restored) == manifest
    assert (
        restored.joinpath("artifacts", "fixture", "receipt.json").read_bytes()
        == verification_file.read_bytes()
    )
    reopened = make_example(restored / "aolab.sqlite3", now=lambda: now)
    replay = reopened.gateway.execute(request, authorization_id=grant)
    assert replay.status == "replayed" and replay.output is None
    assert replay.attempt == execution.attempt
    original_usage = reopened.ledger.authorization_usage(grant)
    assert original_usage is not None and original_usage.requests_used == 1
    assert reopened.jobs.get(example.scope.project_id, "cv-fixture") == completed
    assert reopened.memory.find(source="synthetic") == evidence
    after = reopened.gateway.execute(
        reopened.make_request("after-backup"), authorization_id=grant
    )
    assert after.status == "executed"
    new_usage = reopened.ledger.authorization_usage(grant)
    assert new_usage is not None and new_usage.requests_used == 2


def _write_state(path: Path) -> None:
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("CREATE TABLE fixture (value TEXT)")
        connection.execute("INSERT INTO fixture VALUES ('synthetic')")


def test_wal_is_snapshotted_without_overwriting_targets(tmp_path: Path) -> None:
    state = tmp_path / "current.sqlite3"
    backup = tmp_path / "bundle.zip"
    _write_state(state)
    with closing(sqlite3.connect(state)) as connection:
        assert connection.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        with connection:
            connection.execute("INSERT INTO fixture VALUES ('committed to WAL')")
        assert state.with_name("current.sqlite3-wal").stat().st_size > 0
        create_backup(state, backup)
        with pytest.raises(BackupError, match="destination already exists"):
            create_backup(state, backup)

    restored = tmp_path / "restored"
    restore_backup(backup, restored)
    with closing(sqlite3.connect(restored / "aolab.sqlite3")) as connection:
        assert connection.execute("SELECT value FROM fixture").fetchall() == [
            ("synthetic",),
            ("committed to WAL",),
        ]
    with pytest.raises(BackupError, match="destination already exists"):
        restore_backup(backup, restored)


def test_manifest_checksum_refuses_changed_bytes_before_restore(tmp_path: Path) -> None:
    state = tmp_path / "current.sqlite3"
    _write_state(state)
    backup = tmp_path / "bundle.zip"
    create_backup(state, backup)
    changed = tmp_path / "changed.zip"
    with ZipFile(backup) as original, ZipFile(changed, "w") as archive:
        database = original.read("aolab.sqlite3")
        archive.writestr("aolab.sqlite3", database[:-1] + bytes([database[-1] ^ 1]))
        archive.writestr("manifest.json", original.read("manifest.json"))
    with pytest.raises(BackupError, match="checksum"):
        verify_backup(changed)
    with pytest.raises(BackupError, match="checksum"):
        restore_backup(changed, tmp_path / "refused")
    assert not (tmp_path / "refused").exists()


def test_archive_member_paths_are_verified_before_restore(tmp_path: Path) -> None:
    bad = tmp_path / "unsafe.zip"
    with ZipFile(bad, "w") as archive:
        archive.writestr("../outside", b"synthetic")
    with pytest.raises(BackupError, match="unsafe archive path"):
        restore_backup(bad, tmp_path / "restored")
    assert not (tmp_path / "restored").exists()


def test_symlink_input_refuses_archive_publication(tmp_path: Path) -> None:
    state = tmp_path / "current.sqlite3"
    _write_state(state)
    artifacts = tmp_path / "custody"
    artifacts.mkdir()
    protected = tmp_path / "other"
    protected.write_bytes(b"fictional protected content")
    try:
        (artifacts / "linked").symlink_to(protected)
    except (NotImplementedError, OSError):
        pytest.skip("creating symbolic links requires platform support")
    backup = tmp_path / "bundle.zip"
    with pytest.raises(BackupError, match="symbolic links"):
        create_backup(state, backup, artifacts=artifacts)
    assert not backup.exists()


def test_sqlite_foreign_keys_are_checked(tmp_path: Path) -> None:
    state = tmp_path / "invalid.sqlite3"
    with closing(sqlite3.connect(state)) as connection, connection:
        connection.execute("CREATE TABLE parent (id INTEGER PRIMARY KEY)")
        connection.execute("CREATE TABLE child (parent_id REFERENCES parent(id))")
        connection.execute("INSERT INTO child VALUES (1)")
    backup = tmp_path / "invalid.zip"
    with pytest.raises(BackupError, match="foreign-key"):
        create_backup(state, backup)
    assert not backup.exists()


def test_restore_link_failure_leaves_no_published_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "current.sqlite3"
    _write_state(state)
    artifacts = tmp_path / "custody"
    artifacts.mkdir()
    (artifacts / "receipt.txt").write_text("synthetic", encoding="utf-8")
    backup = tmp_path / "bundle.zip"
    manifest = create_backup(state, backup, artifacts=artifacts)

    def blocked_link(*args: object, **kwargs: object) -> None:
        raise OSError("simulated publication failure")

    restored = tmp_path / "restored"
    with monkeypatch.context() as patch:
        patch.setattr(os, "link", blocked_link)
        with pytest.raises(OSError, match="simulated publication failure"):
            restore_backup(backup, restored)
    assert not restored.exists()
    assert verify_backup(backup) == manifest
    assert restore_backup(backup, restored) == manifest


def test_cli_create_verify_restore(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    state = tmp_path / "current.sqlite3"
    _write_state(state)
    backup = tmp_path / "bundle.zip"
    target = tmp_path / "restored"
    assert main(["create", "--state", str(state), "--output", str(backup)]) == 0
    assert main(["verify", "--backup", str(backup)]) == 0
    assert main(["restore", "--backup", str(backup), "--output", str(target)]) == 0
    messages = capsys.readouterr()
    assert not messages.err
    records = [json.loads(line) for line in messages.out.splitlines()]
    assert [record["operation"] for record in records] == [
        "create",
        "verify",
        "restore",
    ]
    assert all(record["database_bytes"] > 0 for record in records)
    assert all(record["artifact_count"] == 0 for record in records)
