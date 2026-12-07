"""Managed `aolab` lifecycle on Linux for all three profiles.

Runs in a disposable workspace on a CI runner. Clipboard sign-in needs a
desktop, so keys are issued in the profile database and verified against the
running API instead. The research profile is started with no credential, so
it cannot reach a provider.
"""

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

from agent_optimizer_lab.sdk import AOLAB
from agent_optimizer_lab.service.auth import ApiGrant, SQLiteApiKeys
from agent_optimizer_lab.service.example import (
    EXAMPLE_AUTHORIZATION_ID,
    example_request,
)
from agent_optimizer_lab.service.workstation import Workspace, managed_root
from agent_optimizer_lab.service.workstation_process import Processes

AOLAB_CLI = shutil.which("aolab")
assert AOLAB_CLI is not None, "the aolab console script is not installed"


def aolab(workspace: Path, *args: str, check: int | None = 0) -> str:
    result = subprocess.run(
        [AOLAB_CLI, *args, "--workspace", str(workspace)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if check is not None and result.returncode != check:
        print(result.stdout, result.stderr, sep="\n", file=sys.stderr)
        raise SystemExit(f"aolab {' '.join(args)} exited {result.returncode}")
    return result.stdout


def key(workspace: Workspace, role: str, **fields: object) -> str:
    grant = ApiGrant(
        key_id=f"local-ci-{role}-{os.urandom(4).hex()}",
        role=role,  # type: ignore[arg-type]
        expires_at=datetime.now(UTC) + timedelta(minutes=30),
        **fields,  # type: ignore[arg-type]
    )
    return SQLiteApiKeys(workspace.state).issue(grant)


def lifecycle(base: Path, profile: str, port: int) -> Workspace:
    print(f"\n== {profile}")
    aolab(base, "init", "--profile", profile, "--port", str(port))
    root = managed_root(base)
    if os.name == "posix":
        info = root.stat()
        assert info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700
    workspace = Workspace.load(root, profile)
    aolab(base, "start", "--profile", profile)
    status = json.loads(aolab(base, "status", "--profile", profile))
    assert status["api"] == "ready" and status["worker"] == "recent", status
    doctor = json.loads(aolab(base, "doctor", "--profile", profile))
    assert doctor["database"] == "healthy" and doctor["dashboard_assets"] == "healthy"
    owner = key(workspace, "owner")
    Processes(workspace).verify_key(owner)
    print(f"{profile}: init, start, status, doctor and verified key")
    if profile == "research":
        assert doctor["execution_mode"] == "live-research", doctor
        assert doctor["vault"] == "ready" and doctor["active_provider_models"] == 0
    elif profile == "provider-fixture":
        assert doctor["provider_transport"] == "synthetic", doctor
    return workspace


def main() -> None:
    base = Path(tempfile.mkdtemp(prefix="aolab-cli-"))
    try:
        fixture = lifecycle(base, "fixture", 18780)
        execute = key(
            fixture,
            "execute",
            project_ids=("fictional-cv",),
            runtime_authorization_id=EXAMPLE_AUTHORIZATION_ID,
        )
        client = AOLAB(fixture.profile.origin, api_key=execute, timeout=15)
        request = example_request(f"cli-check-{os.urandom(6).hex()}")
        result = client.execute(request, authorization_id=EXAMPLE_AUTHORIZATION_ID)
        assert result.status == "executed", result
        aolab(base, "restart", "--profile", "fixture")
        receipt = client.execution_status(
            request.scope, request.request_id, authorization_id=EXAMPLE_AUTHORIZATION_ID
        )
        assert receipt.state == "settled", receipt
        print("fixture: protected request survives restart")
        lifecycle(base, "provider-fixture", 18781)
        lifecycle(base, "research", 18782)
        all_status = json.loads(aolab(base, "status", "--all"))
        assert {row["profile"] for row in all_status} == {
            "fixture",
            "provider-fixture",
            "research",
        }

        print("\n== backup and restore")
        archive = base / "archive.zip"
        aolab(base, "backup", "--profile", "fixture", "--output", str(archive))
        aolab(base, "backup", "--verify", str(archive))
        target = base / "restored"
        aolab(target, "restore", str(archive), "--port", "18790", check=2)
        aolab(target, "restore", str(archive), "--port", "18790", "--yes")
        aolab(target, "restore", str(archive), "--port", "18790", "--yes", check=2)
        restored = Workspace.load(managed_root(target), "fixture")
        aolab(target, "start", "--profile", "fixture")
        replacement = key(
            restored,
            "execute",
            project_ids=("fictional-cv",),
            runtime_authorization_id=EXAMPLE_AUTHORIZATION_ID,
        )
        restored_client = AOLAB(
            restored.profile.origin, api_key=replacement, timeout=15
        )
        receipt = restored_client.execution_status(
            request.scope, request.request_id, authorization_id=EXAMPLE_AUTHORIZATION_ID
        )
        assert receipt.state == "settled", receipt
        assert SQLiteApiKeys(restored.state).authenticate(execute) is None
        print("restore: receipt recovered, copied dashboard keys revoked")
        aolab(target, "stop", "--profile", "fixture")

        print("\n== stop")
        for profile in ("fixture", "provider-fixture", "research"):
            aolab(base, "stop", "--profile", profile)
            status = json.loads(aolab(base, "status", "--profile", profile))
            assert status["api"] == "stopped" and status["worker"] == "stopped", status
        print("\nPASS: Linux managed CLI lifecycle")
    finally:
        for workspace in (base, base / "restored"):
            for profile in ("fixture", "provider-fixture", "research"):
                if (workspace / ".aolab/workstation" / profile).is_dir():
                    aolab(workspace, "stop", "--profile", profile, check=None)
        shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    main()
