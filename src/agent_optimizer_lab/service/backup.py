"""Create and verify private SQLite snapshots with optional custody artifacts."""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import stat
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import IO, BinaryIO, Literal, Self
from zipfile import ZIP_STORED, BadZipFile, ZipFile, ZipInfo

from pydantic import ValidationError, model_validator

from agent_optimizer_lab.contracts import Count
from agent_optimizer_lab.research import Digest, ResearchModel, Timestamp

_DATABASE = "aolab.sqlite3"
_MANIFEST = "manifest.json"
_SQLITE_HEADER = b"SQLite format 3\x00"
_MANIFEST_LIMIT = 4 * 1024 * 1024
_CHUNK_SIZE = 1024 * 1024
_INVALID_COMPONENT = re.compile(r'[<>:"\\|?*\x00-\x1f\x7f]')
_RESERVED_COMPONENT = re.compile(r"(?i)(con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])")


class BackupError(RuntimeError):
    """The backup operation could not be completed safely."""


def _components(name: str) -> tuple[str, ...]:
    parts = tuple(name.split("/"))
    if (
        len(name) > 4096
        or len(parts) > 128
        or any(
            not part
            or len(part) > 255
            or part.endswith((".", " "))
            or _INVALID_COMPONENT.search(part)
            or _RESERVED_COMPONENT.fullmatch(part.partition(".")[0])
            for part in parts
        )
    ):
        raise BackupError("unsafe archive path")
    return parts


class BackupEntry(ResearchModel):
    path: str
    size_bytes: Count
    sha256: Digest


class BackupManifest(ResearchModel):
    schema_version: Literal[1] = 1
    created_at: Timestamp
    database: BackupEntry
    artifacts: tuple[BackupEntry, ...] = ()

    @model_validator(mode="after")
    def _check_entries(self) -> Self:
        if self.database.path != _DATABASE:
            raise ValueError("backup database identity is invalid")
        files = set()
        directories: dict[str, str] = {}
        for item in self.artifacts:
            try:
                parts = _components(item.path)
            except BackupError as exc:
                raise ValueError("backup contains an unsafe artifact path") from exc
            if len(parts) < 2 or parts[0] != "artifacts":
                raise ValueError("backup artifacts require the artifacts directory")
            key = item.path.casefold()
            if key in files:
                raise ValueError("backup artifact paths must be unique")
            files.add(key)
            for depth in range(1, len(parts)):
                directory = "/".join(parts[:depth])
                directory_key = directory.casefold()
                if directories.setdefault(directory_key, directory) != directory:
                    raise ValueError("backup artifact directory names conflict")
        if files.intersection(directories):
            raise ValueError("an artifact path cannot be both a directory and a file")
        return self


def _absolute(path: Path) -> Path:
    return Path(os.path.abspath(path))


def _lstat(path: Path) -> os.stat_result:
    info = path.lstat()
    attributes = getattr(info, "st_file_attributes", 0)
    if stat.S_ISLNK(info.st_mode) or attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise BackupError("symbolic links and reparse points are unsupported")
    return info


def _directory(path: Path) -> None:
    for ancestor in (*reversed(path.parents), path):
        if not stat.S_ISDIR(_lstat(ancestor).st_mode):
            raise BackupError("expected a directory")


def _regular(path: Path) -> os.stat_result:
    _directory(path.parent)
    info = _lstat(path)
    if not stat.S_ISREG(info.st_mode):
        raise BackupError("expected a regular file")
    return info


@contextmanager
def _open_regular(path: Path) -> Iterator[BinaryIO]:
    info = _regular(path)
    flags = os.O_RDONLY
    for name in ("O_NOFOLLOW", "O_NONBLOCK", "O_BINARY"):
        flags |= getattr(os, name, 0)
    with os.fdopen(os.open(path, flags), "rb") as opened:
        actual = os.fstat(opened.fileno())
        if not stat.S_ISREG(actual.st_mode) or not os.path.samestat(info, actual):
            raise BackupError("file changed while it was opening")
        yield opened
        finished = os.fstat(opened.fileno())
        if (actual.st_size, actual.st_mtime_ns, actual.st_ctime_ns) != (
            finished.st_size,
            finished.st_mtime_ns,
            finished.st_ctime_ns,
        ):
            raise BackupError("file changed while it was being read")


def _destination(path: Path) -> Path:
    path = _absolute(path)
    _directory(path.parent)
    if os.path.lexists(path):
        raise BackupError("destination already exists")
    return path


def _sync_directory(path: Path) -> None:
    if hasattr(os, "O_DIRECTORY"):
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _snapshot(source: Path, destination: Path) -> None:
    with _open_regular(source) as probe:
        if probe.read(len(_SQLITE_HEADER)) != _SQLITE_HEADER:
            raise BackupError("state is not a SQLite database")
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = source.with_name(source.name + suffix)
        if os.path.lexists(sidecar):
            _regular(sidecar)
    uri = source.as_uri() + "?mode=ro"
    busy_since: float | None = None

    def check_progress(status: int, remaining: int, total: int) -> None:
        nonlocal busy_since
        if status in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
            now = time.monotonic()
            if busy_since is None:
                busy_since = now
            elif now - busy_since > 5:
                raise BackupError("SQLite backup could not obtain a snapshot")
        else:
            busy_since = None

    with (
        closing(sqlite3.connect(uri, uri=True, timeout=5)) as connection,
        closing(sqlite3.connect(destination, timeout=5)) as target,
    ):
        connection.backup(target, pages=256, sleep=0.05, progress=check_progress)
    _check_sqlite(destination)


def _check_sqlite(path: Path) -> None:
    with _open_regular(path) as opened:
        if opened.read(len(_SQLITE_HEADER)) != _SQLITE_HEADER:
            raise BackupError("snapshot is not a SQLite database")
    uri = path.as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True, timeout=5)) as connection:
        if connection.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise BackupError("SQLite integrity check failed")
        if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise BackupError("SQLite foreign-key check failed")


def _artifact_files(root: Path) -> Iterator[Path]:
    for path in sorted(root.iterdir(), key=lambda item: item.name):
        mode = _lstat(path).st_mode
        if stat.S_ISDIR(mode):
            yield from _artifact_files(path)
        elif stat.S_ISREG(mode):
            yield path
        else:
            raise BackupError("unsupported file in the artifacts directory")


def _copy(source: IO[bytes], destination: IO[bytes], name: str) -> BackupEntry:
    digest = hashlib.sha256()
    size = 0
    while data := source.read(_CHUNK_SIZE):
        destination.write(data)
        digest.update(data)
        size += len(data)
    return BackupEntry(path=name, size_bytes=size, sha256=digest.hexdigest())


def _add(archive: ZipFile, path: Path, name: str) -> BackupEntry:
    with (
        _open_regular(path) as source,
        archive.open(name, "w", force_zip64=True) as dest,
    ):
        return _copy(source, dest, name)


def snapshot_database(source: Path, output: Path) -> None:
    """Copy SQLite online and publish only a verified, previously absent file."""
    source = _absolute(source)
    output = _destination(output)
    with TemporaryDirectory(prefix=".aolab-snapshot-", dir=output.parent) as temp:
        staged = Path(temp) / _DATABASE
        _snapshot(source, staged)
        _check_sqlite(staged)
        os.link(staged, output)
        _sync_directory(output.parent)


def create_backup(
    state: Path, output: Path, *, artifacts: Path | None = None
) -> BackupManifest:
    """Publish one exclusive archive from an online SQLite backup."""
    state = _absolute(state)
    output = _destination(output)
    if artifacts is not None:
        artifacts = _absolute(artifacts)
        _directory(artifacts)
        if state.is_relative_to(artifacts) or output.is_relative_to(artifacts):
            raise BackupError(
                "state and destination must be outside the artifacts tree"
            )
    with TemporaryDirectory(prefix=".aolab-backup-", dir=output.parent) as temporary:
        directory = Path(temporary)
        snapshot = directory / _DATABASE
        staged = directory / "backup.zip"
        _snapshot(state, snapshot)
        with staged.open("xb") as file:
            staged.chmod(0o600)
            with ZipFile(file, "w", compression=ZIP_STORED) as archive:
                artifact_entries = []
                if artifacts is not None:
                    for path in _artifact_files(artifacts):
                        name = f"artifacts/{path.relative_to(artifacts).as_posix()}"
                        _components(name)
                        artifact_entries.append(_add(archive, path, name))
                manifest = BackupManifest(
                    created_at=datetime.now(UTC),
                    database=_add(archive, snapshot, _DATABASE),
                    artifacts=tuple(artifact_entries),
                )
                payload = manifest.model_dump_json().encode("utf-8")
                if len(payload) > _MANIFEST_LIMIT:
                    raise BackupError("backup manifest is too large")
                archive.writestr(_MANIFEST, payload)
            file.flush()
            os.fsync(file.fileno())
        os.link(staged, output)
        _sync_directory(output.parent)
        return manifest


def _members(archive: ZipFile) -> dict[str, ZipInfo]:
    members = {}
    for member in archive.infolist():
        name = member.filename
        _components(name)
        if (
            member.orig_filename != name
            or name in members
            or member.is_dir()
            or stat.S_IFMT(member.external_attr >> 16) not in {0, stat.S_IFREG}
            or member.compress_type != ZIP_STORED
            or member.flag_bits & 1
        ):
            raise BackupError("unsupported or duplicate archive member")
        members[name] = member
    return members


def _materialize(backup: Path, directory: Path) -> BackupManifest:
    with _open_regular(_absolute(backup)) as file, ZipFile(file) as archive:
        members = _members(archive)
        specification = members.get(_MANIFEST)
        if specification is None or specification.file_size > _MANIFEST_LIMIT:
            raise BackupError("archive manifest is unavailable or too large")
        try:
            manifest = BackupManifest.model_validate_json(archive.read(specification))
        except ValidationError as exc:
            raise BackupError("invalid backup manifest") from exc
        entries = (manifest.database, *manifest.artifacts)
        if members.keys() != {_MANIFEST, *(item.path for item in entries)}:
            raise BackupError("archive members do not match the manifest")
        for entry in entries:
            member = members[entry.path]
            if member.file_size != entry.size_bytes:
                raise BackupError("archive file length does not match the manifest")
            destination = directory.joinpath(*PurePosixPath(entry.path).parts)
            destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with archive.open(member) as source, destination.open("xb") as dest:
                destination.chmod(0o600)
                actual = _copy(source, dest, entry.path)
                if actual != entry:
                    raise BackupError(
                        "archive file checksum does not match the manifest"
                    )
                dest.flush()
                os.fsync(dest.fileno())
    _check_sqlite(directory / _DATABASE)
    return manifest


def verify_backup(backup: Path) -> BackupManifest:
    """Verify the archive contents and SQLite integrity using temporary storage."""
    with TemporaryDirectory(prefix="aolab-verify-") as temporary:
        return _materialize(backup, Path(temporary))


def restore_backup(backup: Path, output: Path) -> BackupManifest:
    """Restore verified data to a fresh directory and publish SQLite last."""
    output = _destination(output)
    with TemporaryDirectory(prefix=".aolab-restore-", dir=output.parent) as temporary:
        directory = Path(temporary)
        manifest = _materialize(backup, directory)
        _quarantine_provider_credentials(directory / _DATABASE)
        output.mkdir(mode=0o700)
        staged_artifacts = directory / "artifacts"
        restored_artifacts = output / "artifacts"
        moved_artifacts = False
        try:
            if manifest.artifacts:
                staged_artifacts.rename(restored_artifacts)
                moved_artifacts = True
            os.link(directory / _DATABASE, output / _DATABASE)
        except OSError:
            if moved_artifacts:
                with suppress(OSError):
                    restored_artifacts.rename(staged_artifacts)
            with suppress(OSError):
                output.rmdir()
            raise
        _sync_directory(output)
        _sync_directory(output.parent)
        return manifest


def _quarantine_provider_credentials(path: Path) -> None:
    """Close historical credentials before the restored database is published."""
    with closing(sqlite3.connect(path)) as connection:
        if (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                ("provider_credentials",),
            ).fetchone()
            is None
        ):
            return
        connection.execute("PRAGMA synchronous = FULL")
        with connection:
            connection.execute("UPDATE provider_credentials SET quarantined = 1")
            if (
                connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                    ("provider_studies",),
                ).fetchone()
                is not None
            ):
                connection.execute("UPDATE provider_studies SET quarantined = 1")
            if (
                connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                    ("comparative_runs",),
                ).fetchone()
                is not None
            ):
                connection.execute("UPDATE comparative_runs SET quarantined = 1")
    with path.open("rb+") as handle:
        os.fsync(handle.fileno())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="create a verified backup archive")
    create.add_argument("--state", type=Path, required=True)
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--artifacts", type=Path)
    verify = commands.add_parser("verify", help="check an existing archive")
    verify.add_argument("--backup", type=Path, required=True)
    restore = commands.add_parser("restore", help="restore into a new directory")
    restore.add_argument("--backup", type=Path, required=True)
    restore.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "create":
            manifest = create_backup(args.state, args.output, artifacts=args.artifacts)
        elif args.command == "restore":
            manifest = restore_backup(args.backup, args.output)
        else:
            manifest = verify_backup(args.backup)
    except BackupError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (OSError, ValueError, sqlite3.Error, BadZipFile):
        print("backup operation failed", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "operation": args.command,
                "database_bytes": manifest.database.size_bytes,
                "artifact_count": len(manifest.artifacts),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
