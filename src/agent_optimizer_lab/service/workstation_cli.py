"""Lifecycle management and local API key operations for the existing AOLAB CLI."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
import secrets
import shutil
import sqlite3
import subprocess
import sys
import webbrowser
from collections import deque
from contextlib import closing, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from agent_optimizer_lab import __version__
from agent_optimizer_lab.providers.registry import ProviderRegistry
from agent_optimizer_lab.providers.vault import ProviderError
from agent_optimizer_lab.runtime.ledger import SQLiteExecutionLedger
from agent_optimizer_lab.runtime.registry import SQLiteRuntimeRegistry
from agent_optimizer_lab.service.auth import (
    ApiGrant,
    ApiKeyError,
    ApiKeyMetadata,
    SQLiteApiKeys,
)
from agent_optimizer_lab.service.backup import (
    create_backup,
    restore_backup,
    verify_backup,
)
from agent_optimizer_lab.service.workstation import (
    MAX_TTL,
    PROFILES,
    ProfileName,
    Workspace,
    WorkstationError,
    file_lock,
    managed_root,
)
from agent_optimizer_lab.service.workstation_clipboard import copy_key
from agent_optimizer_lab.service.workstation_process import Processes

MANAGED = frozenset(
    {
        "init",
        "start",
        "stop",
        "restart",
        "status",
        "open",
        "login",
        "logs",
        "backup",
        "restore",
        "test",
        "version",
        "help",
        "key",
    }
)


def location(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--workspace",
        type=Path,
        default=argparse.SUPPRESS,
        help="workspace directory (default: current directory)",
    )
    parser.add_argument(
        "--profile",
        choices=PROFILES,
        default=argparse.SUPPRESS,
        help="named profile (default: fixture)",
    )


def commands(
    parser: argparse.ArgumentParser,
    children: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    location(parser)

    def add(name: str, help_text: str) -> argparse.ArgumentParser:
        command = children.add_parser(name, help=help_text)
        location(command)
        return command

    initialize = add("init", "initialize an owner-private local profile")
    initialize.add_argument("--port", type=int)
    initialize.add_argument("--ttl-hours", type=int)
    initialize.add_argument("--no-worker", action="store_true")
    initialize.add_argument("--adopt-state", type=Path)
    initialize.add_argument("--legacy-fixture-vault", action="store_true")
    add("start", "start the selected profile's API and worker")
    add("stop", "gracefully stop only the selected managed profile")
    add("restart", "gracefully restart the selected profile")
    add("open", "open the verified loopback dashboard")
    add("status", "show API readiness and independent worker status").add_argument(
        "--all", action="store_true"
    )
    logs = add("logs", "read the latest sanitized process logs")
    logs.add_argument("--role", choices=("api", "worker"), default="api")
    logs.add_argument("--lines", type=int, default=40)
    backup = add("backup", "create or verify a SQLite workspace archive")
    output = backup.add_mutually_exclusive_group(required=True)
    output.add_argument("--output", type=Path)
    output.add_argument("--verify", type=Path)
    restore = add("restore", "restore an archive into a new profile")
    restore.add_argument("archive", type=Path)
    restore.add_argument("--port", type=int)
    restore.add_argument(
        "--yes", action="store_true", help="explicitly approve into a new profile"
    )
    add("test", "run the checkout's offline pytest suite")
    add("version", "print the installed version")
    add("help", "show command help").add_argument("topic", nargs="*")

    def options(target: argparse.ArgumentParser, *, role: bool) -> None:
        target.add_argument("--ttl", help="lifetime such as 30m, 8h or 1d")
        if role:
            target.add_argument(
                "--role", choices=("owner", "operator", "research", "execute")
            )
            target.add_argument("--project", action="append", default=[], metavar="ID")
            target.add_argument("--runtime-authorization", metavar="ID")

    login = add("login", "copy a verified key and open the dashboard")
    options(login, role=True)
    login.add_argument("--key-id")
    login.add_argument("--no-open", action="store_true")
    keys = add("key", "manage local dashboard API keys").add_subparsers(
        dest="action", required=True
    )
    for action, help_text in {
        "create": "create a scoped credential",
        "copy": "rotate a credential and copy the replacement",
        "list": "show key status without secrets",
        "revoke": "revoke a credential by ID",
        "renew": "issue a replacement with identical role and scope",
    }.items():
        target = keys.add_parser(action, help=help_text)
        location(target)
        if action in {"create", "copy", "renew"}:
            options(target, role=action == "create")
        if action in {"copy", "revoke", "renew"}:
            target.add_argument("key_id", nargs="?" if action != "revoke" else None)
        if action in {"create", "renew"}:
            target.add_argument("--copy", action="store_true")
        if action == "renew":
            target.add_argument("--keep-previous", action="store_true")


def _duration(workspace: Workspace, value: str | None) -> timedelta:
    if value is None:
        return workspace.profile.key_ttl
    match = re.fullmatch(r"([1-9][0-9]{0,4})([mhd])", value)
    if match is None:
        raise WorkstationError("Use a key lifetime such as 30m, 8h or 1d.")
    minutes = int(match[1]) * {"m": 1, "h": 60, "d": 1440}[match[2]]
    ceiling = MAX_TTL[workspace.profile.name]
    if not 5 <= minutes <= ceiling * 60:
        raise WorkstationError(
            f"Key lifetime must be between 5 minutes and {ceiling} hours."
        )
    return timedelta(minutes=minutes)


def _grant(
    workspace: Workspace, args: argparse.Namespace, expiry: datetime
) -> ApiGrant:
    if args.role is None:
        raise WorkstationError("Choose an explicit --role for a new dashboard key.")
    project_ids = tuple(args.project)
    if args.role != "owner" and not project_ids:
        raise WorkstationError("Specify --project for a non-owner key.")
    registry = SQLiteRuntimeRegistry(workspace.state)
    allowed = {row.project_id for row in registry.list_projects()}
    if not set(project_ids).issubset(allowed):
        raise WorkstationError("The chosen project does not exist in this profile.")
    runtime = args.runtime_authorization
    if runtime is not None:
        grant = SQLiteExecutionLedger(workspace.state).get_authorization(runtime)
        if (
            grant is None
            or grant.mode != "runtime"
            or project_ids != (grant.project_id,)
        ):
            raise WorkstationError(
                "The runtime grant must belong to the key's exact project."
            )
    if args.role == "execute" and runtime is None:
        raise WorkstationError("An execution key requires --runtime-authorization.")
    return ApiGrant(
        key_id="local-" + secrets.token_hex(12),
        role=args.role,
        project_ids=project_ids,
        expires_at=expiry,
        runtime_authorization_id=runtime,
    )


def _key_info(item: ApiKeyMetadata) -> dict[str, object]:
    expiry = item.grant.expires_at
    return {
        **item.grant.model_dump(mode="json"),
        "issued_at": item.issued_at.isoformat() if item.issued_at else None,
        "revoked_at": item.revoked_at.isoformat() if item.revoked_at else None,
        "status": "revoked"
        if item.revoked_at
        else "expired"
        if expiry <= datetime.now(UTC)
        else "active",
    }


def _latest(keys: SQLiteApiKeys) -> str:
    grants = [
        item.grant
        for item in keys.list_metadata()
        if item.grant.key_id.startswith("local-") and item.revoked_at is None
    ]
    if not grants:
        raise WorkstationError(
            "Create a key with aolab key create --role owner --copy, "
            "or select a prior key explicitly with --key-id for login."
        )
    scopes = {
        (grant.role, frozenset(grant.project_ids), grant.runtime_authorization_id)
        for grant in grants
    }
    if len(scopes) > 1:
        raise WorkstationError(
            "Multiple local roles or scopes exist. Select an ID from aolab key list."
        )
    return grants[0].key_id


def _keys(workspace: Workspace, process: Processes, args: argparse.Namespace) -> int:
    if not workspace.state.is_file():
        raise WorkstationError(
            "Dashboard keys are managed here only for initialized profiles."
        )
    keys = SQLiteApiKeys(workspace.state)
    login = args.command == "login"
    action = "login" if login else args.action
    if action == "list":
        print(json.dumps([_key_info(item) for item in keys.list_metadata()], indent=2))
        return 0
    if action == "revoke":
        if not keys.revoke(args.key_id):
            raise WorkstationError(
                "The selected dashboard key is missing or already revoked."
            )
        print("Dashboard key revoked. Runtime grants and their budgets are unchanged.")
        return 0
    clipboard = action in {"copy", "login"} or args.copy
    if clipboard and not process.ready():
        raise WorkstationError(
            "Start this profile before copying a key to its dashboard."
        )
    expiry = datetime.now(UTC) + _duration(workspace, args.ttl)
    previous = None
    if action == "create" or (login and args.role is not None):
        if login and args.key_id:
            raise WorkstationError(
                "Choose either --role for creation or --key-id for renewal."
            )
        grant = _grant(workspace, args, expiry)
        token = keys.issue(grant)
    else:
        if login and (args.project or args.runtime_authorization):
            raise WorkstationError(
                "Renewal preserves the prior project's scope and runtime grant."
            )
        previous = args.key_id or _latest(keys)
        grant, token = keys.renew(
            previous,
            "local-" + secrets.token_hex(12),
            expiry,
            revoke_previous=not clipboard and not getattr(args, "keep_previous", False),
        )
    if clipboard:
        try:
            process.verify_key(token)
            copy_key(token)
        except (OSError, WorkstationError):
            with suppress(ApiKeyError):
                keys.revoke(grant.key_id)
            raise
        if previous is not None and not getattr(args, "keep_previous", False):
            keys.revoke(previous)
    print(f"Dashboard key {grant.key_id} ({grant.role}) expires {expiry.isoformat()}.")
    if workspace.profile.name == "research":
        print(
            "Live research: provider calls happen only after you add a credential, "
            "verify pricing, activate a model and approve a budgeted run."
        )
    if workspace.profile.name == "fixture" and grant.runtime_authorization_id is None:
        print(
            "Runtime execution still requires a valid runtime authorization. "
            "Use Playground to review one if needed."
        )
    if clipboard:
        print(
            "Verified key copied. Paste into the API key field and clear the clipboard."
        )
    else:
        print("No bearer was stored. Run aolab key copy to generate a replacement.")
    if login and not args.no_open:
        _open(process)
    return 0


def _open(process: Processes) -> None:
    if not process.ready():
        raise WorkstationError(
            "Start the selected profile before opening its dashboard."
        )
    url = process.workspace.profile.origin + "/dashboard"
    if not webbrowser.open(url, new=2):
        print(f"Open {url} in your local browser.")
    else:
        print(f"Opened {url}")


def _active_models(workspace: Workspace) -> int | str:
    """Count enabled current models on enabled connections; no secret is read."""
    try:
        providers = ProviderRegistry(workspace.state, workspace._vault())
        # Catalog listings hold every revision in order; the last one is current.
        connections = {item.ref.identity: item for item in providers.connections()}
        count = 0
        for identity, connection in connections.items():
            if connection.enabled:
                models = {
                    item.ref.identity: item for item in providers.models(identity)
                }
                count += sum(model.enabled for model in models.values())
    except (ProviderError, WorkstationError, sqlite3.Error, OSError):
        return "unavailable"
    return count


def _diagnose(workspace: Workspace, process: Processes) -> int:
    status = process.status()
    research = workspace.profile.name == "research"
    dependency_names = (
        "agent-optimizer-lab",
        "pydantic",
        "fastapi",
        "uvicorn",
        "cryptography",
    )
    dependencies: dict[str, str] = {}
    for package in dependency_names:
        try:
            dependencies[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            dependencies[package] = "unavailable"
    database = "unavailable"
    if workspace.state.is_file():
        try:
            with closing(
                sqlite3.connect(workspace.state.as_uri() + "?mode=ro", uri=True)
            ) as db:
                if db.execute("PRAGMA quick_check").fetchall() == [("ok",)]:
                    database = "healthy"
        except sqlite3.Error:
            database = "degraded"
    result = {
        **status,
        "python": sys.version.split()[0],
        "dependencies": dependencies,
        "configuration": "valid",
        "database": database,
        "vault": (
            "ready"
            if workspace.vault_file.is_file()
            and workspace.vault_file.stat().st_size == 32
            else "unavailable"
        )
        if research or workspace.profile.name == "provider-fixture"
        else "not-required",
        "execution_mode": "live-research" if research else "fixture",
        "provider_transport": "https"
        if research
        else "synthetic"
        if workspace.profile.name == "provider-fixture"
        else "disabled",
        "dashboard_assets": "healthy" if process.assets() else "unavailable",
        "provider_activation": "explicit-owner-action" if research else None,
        "active_provider_models": _active_models(workspace) if research else None,
    }
    print(json.dumps(result, indent=2))
    return (
        0
        if (
            result["api"] == "ready"
            and database == "healthy"
            and result["worker"] in {"recent", "disabled"}
            and "unavailable" not in dependencies.values()
        )
        else 1
    )


def _restore(root: Path, name: ProfileName, args: argparse.Namespace) -> None:
    if not args.yes:
        raise WorkstationError("Review the archive, then repeat with --yes to restore.")
    if (root / name).exists():
        raise WorkstationError(
            "Restore requires a new profile. Existing state was preserved."
        )
    with TemporaryDirectory(prefix="restore-", dir=root) as staging:
        recovered = Path(staging) / "restored"
        restore_backup(args.archive, recovered)
        database = recovered / "aolab.sqlite3"
        workspace = Workspace.init(
            root,
            name,
            port=args.port,
            worker=True,
            ttl_hours=None,
            adopt=database,
            legacy_vault=False,
        )
        if (recovered / "artifacts").is_dir():
            shutil.copytree(
                recovered / "artifacts", workspace.artifacts, dirs_exist_ok=True
            )
    print(
        "Verified state restored. Dashboard keys revoked. Provider custody quarantined."
    )


def dispatch(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    command = args.command
    if command == "version":
        print(__version__)
        return 0
    if command == "help":
        parser.print_help() if not args.topic else parser.parse_args(
            [*args.topic, "--help"]
        )
        return 0
    if command == "test":
        checkout = Path(__file__).resolve().parents[3]
        if not (checkout / "tests").is_dir():
            raise WorkstationError(
                "Install the checkout's development dependencies to run tests."
            )
        return subprocess.call([sys.executable, "-m", "pytest"], cwd=checkout)
    if command == "backup" and args.verify:
        print(verify_backup(args.verify).model_dump_json(indent=2))
        return 0
    name = cast(ProfileName, getattr(args, "profile", "fixture"))
    root = managed_root(
        getattr(args, "workspace", Path.cwd()), create=command in {"init", "restore"}
    )
    if command == "init":
        workspace = Workspace.init(
            root,
            name,
            port=args.port,
            worker=not args.no_worker,
            ttl_hours=args.ttl_hours,
            adopt=args.adopt_state,
            legacy_vault=args.legacy_fixture_vault,
        )
        print(workspace.serialize())
        return 0
    if command == "restore":
        _restore(root, name, args)
        return 0
    if command == "status" and args.all:
        print(
            json.dumps(
                [
                    Processes(Workspace.load(root, selected)).status()
                    for selected in PROFILES
                    if (root / selected / "profile.json").is_file()
                ],
                indent=2,
            )
        )
        return 0
    workspace = Workspace.load(root, name)
    process = Processes(workspace)
    if command == "status":
        print(json.dumps(process.status(), indent=2))
        return 0
    if command == "doctor":
        return _diagnose(workspace, process)
    if command == "logs":
        if not 1 <= args.lines <= 1000:
            raise WorkstationError("Choose a log line count from 1 to 1000.")
        path = workspace.directory / (args.role + ".log")
        if not path.is_file():
            raise WorkstationError("No process log is available for this role yet.")
        with path.open(encoding="utf-8", errors="replace") as stream:
            print("".join(deque(stream, maxlen=args.lines)), end="")
        return 0
    with file_lock(workspace.directory / "operation.lock") as owned:
        if not owned:
            raise WorkstationError("Another operation is in progress for this profile.")
        if command in {"start", "restart", "stop"}:
            if command in {"restart", "stop"}:
                process.stop()
            if command in {"restart", "start"}:
                process.start()
            print(json.dumps(process.status(), indent=2))
        elif command == "open":
            _open(process)
        elif command == "backup":
            result = create_backup(
                workspace.state, args.output, artifacts=workspace.artifacts
            )
            print(result.model_dump_json(indent=2))
        else:
            return _keys(workspace, process, args)
    return 0
