"""OS-owned local profiles and private filesystem coordination.

The fixture profiles use synthetic data and local transports. The research
profile starts empty with its own vault key and fixed HTTPS provider
destinations. Starting it sends no provider request: credentials, discovery,
pricing, model activation and every budgeted execution remain explicit owner
actions in the Workstation.
"""

import json
import os
import secrets
import stat
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import timedelta
from pathlib import Path
from typing import Literal

from pydantic import Field

from agent_optimizer_lab.providers.http_transport import https_request
from agent_optimizer_lab.providers.vault import CredentialVault
from agent_optimizer_lab.research import ResearchModel
from agent_optimizer_lab.service.auth import SQLiteApiKeys
from agent_optimizer_lab.service.backup import snapshot_database
from agent_optimizer_lab.service.example import make_example
from agent_optimizer_lab.service.host import RuntimeHost, make_host
from agent_optimizer_lab.service.provider_fixture import (
    make_provider_fixture,
    seed_provider_fixture,
)

type ProfileName = Literal["fixture", "provider-fixture", "research"]
PROFILES: tuple[ProfileName, ...] = ("fixture", "provider-fixture", "research")
_PORTS = dict(zip(PROFILES, (8780, 8781, 8782), strict=True))
DEFAULT_TTL = {"fixture": 24, "provider-fixture": 24, "research": 8}
MAX_TTL = {"fixture": 168, "provider-fixture": 168, "research": 24}


class WorkstationError(RuntimeError):
    """Sanitized operator-facing workstation failure."""


class WorkspaceProfile(ResearchModel):
    name: ProfileName
    port: int = Field(ge=1024, le=65535)
    worker: bool = True
    ttl_hours: int = Field(ge=1, le=168)

    @property
    def origin(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def key_ttl(self) -> timedelta:
        if self.ttl_hours > MAX_TTL[self.name]:
            raise WorkstationError("Profile key lifetime exceeds its policy ceiling.")
        return timedelta(hours=self.ttl_hours)


def _windows_private(path: Path, *, initialize: bool) -> None:
    script = r"""
$ErrorActionPreference = 'Stop'
$path = $env:AOLAB_PRIVATE_PATH
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$sid = $identity.User
$acl = [IO.Directory]::GetAccessControl($path, 'Access,Owner')
$owner = $acl.GetOwner([Security.Principal.SecurityIdentifier])
if ($env:AOLAB_PRIVATE_INIT -eq 'yes') {
    # Elevated tokens can give a new directory a group SID as the default owner.
    if ($owner.Value -ne $sid.Value -and $owner.Value -ne $identity.Owner.Value) {
        exit 3
    }
    $sddl = "O:$($sid.Value)D:P(A;OICI;FA;;;$($sid.Value))"
    $acl.SetSecurityDescriptorSddlForm($sddl, 'Access,Owner')
    [IO.Directory]::SetAccessControl($path, $acl)
    $acl = [IO.Directory]::GetAccessControl($path, 'Access,Owner')
    $owner = $acl.GetOwner([Security.Principal.SecurityIdentifier])
}
if ($owner.Value -ne $sid.Value) { exit 3 }
$rules = @($acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier]))
$full = [Security.AccessControl.FileSystemRights]::FullControl
if (!$acl.AreAccessRulesProtected -or $rules.Count -ne 1 -or
    $rules[0].IdentityReference.Value -ne $sid.Value -or
    $rules[0].AccessControlType -ne 'Allow' -or
    ($rules[0].FileSystemRights -band $full) -ne $full -or
    $rules[0].InheritanceFlags -ne 'ContainerInherit, ObjectInherit' -or
    $rules[0].PropagationFlags -ne 'None') { exit 4 }
"""
    system_root = Path(os.environ.get("SYSTEMROOT", r"C:\Windows"))
    shell = system_root / "System32/WindowsPowerShell/v1.0/powershell.exe"
    creationflags = 0
    if sys.platform == "win32":
        creationflags = subprocess.CREATE_NO_WINDOW
    result = subprocess.run(
        [str(shell), "-NoProfile", "-NonInteractive", "-Command", script],
        env={
            **os.environ,
            "AOLAB_PRIVATE_PATH": str(path),
            "AOLAB_PRIVATE_INIT": "yes" if initialize else "no",
        },
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
        timeout=15,
        check=False,
    )
    if result.returncode:
        raise WorkstationError(
            f"Cannot verify an owner-only workspace ACL (status {result.returncode})."
        )


def regular_path(path: Path) -> None:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise WorkstationError("Workspace paths cannot be links or reparse points.")


def managed_root(workspace: Path, *, create: bool = False) -> Path:
    workspace = workspace.absolute()
    parent = workspace / ".aolab"
    root = parent / "workstation"
    if create:
        workspace.mkdir(parents=True, exist_ok=True)
        parent.mkdir(exist_ok=True)
    for path in (workspace, parent):
        if not path.is_dir():
            raise WorkstationError("Run aolab init to create this workspace first.")
        regular_path(path)
    created = False
    if create:
        try:
            root.mkdir(mode=0o700)
            created = True
        except FileExistsError:
            pass
    if not root.is_dir():
        raise WorkstationError("Run aolab init to create this workspace first.")
    regular_path(root)
    if sys.platform == "win32":
        _windows_private(root, initialize=created)
    else:
        info = root.stat()
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise WorkstationError("Workspace must belong to this user with mode 0700.")
    return root


@contextmanager
def file_lock(path: Path) -> Iterator[bool]:
    """Take a nonblocking, kernel-owned lease independent of process identifiers."""
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if sys.platform == "win32":
            import msvcrt

            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            except OSError:
                yield False
                return
            try:
                yield True
            finally:
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            yield True
    finally:
        os.close(fd)


def atomic_write(path: Path, content: str) -> None:
    pending = path.with_name(path.name + "." + secrets.token_hex(8))
    try:
        with pending.open("x", encoding="utf-8") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        pending.replace(path)
    finally:
        with suppress(FileNotFoundError):
            pending.unlink()


class Workspace:
    def __init__(self, root: Path, profile: WorkspaceProfile) -> None:
        self.root = root
        self.profile = profile
        self.directory = root / profile.name
        research = profile.name == "research"
        self.state = self.directory / (
            "research.sqlite3" if research else "fixture.sqlite3"
        )
        self.artifacts = self.directory / "artifacts"
        self.vault_file = self.directory / (
            "vault.key" if research else "fixture-vault.key"
        )

    @classmethod
    def load(cls, root: Path, name: ProfileName) -> "Workspace":
        path = root / name
        if not path.is_dir():
            raise WorkstationError(f"Run aolab init --profile {name} first.")
        regular_path(path)
        location = path / "profile.json"
        if not location.is_file():
            raise WorkstationError("Profile initialization is incomplete.")
        regular_path(location)
        try:
            profile = WorkspaceProfile.model_validate_json(location.read_bytes())
        except ValueError as exc:
            raise WorkstationError(
                "Profile configuration is invalid. Review profile.json."
            ) from exc
        if profile.name != name:
            raise WorkstationError("The profile name and directory do not match.")
        _ = profile.key_ttl
        workspace = cls(root, profile)
        if workspace.state.exists():
            regular_path(workspace.state)
        return workspace

    @classmethod
    def init(
        cls,
        root: Path,
        name: ProfileName,
        *,
        port: int | None,
        worker: bool,
        ttl_hours: int | None,
        adopt: Path | None,
        legacy_vault: bool,
    ) -> "Workspace":
        with file_lock(root / "profiles.lock") as owned:
            if not owned:
                raise WorkstationError("Another profile operation is in progress.")
            if (root / name / "profile.json").is_file():
                if adopt is not None or legacy_vault:
                    raise WorkstationError("Adoption requires a new profile.")
                saved = cls.load(root, name)
                if port is not None and port != saved.profile.port:
                    raise WorkstationError(
                        "The existing profile uses a different port."
                    )
                if ttl_hours is not None and ttl_hours != saved.profile.ttl_hours:
                    raise WorkstationError(
                        "Update ttl_hours in the private profile configuration."
                    )
                return saved
            profile = WorkspaceProfile(
                name=name,
                port=_PORTS[name] if port is None else port,
                worker=worker,
                ttl_hours=ttl_hours if ttl_hours is not None else DEFAULT_TTL[name],
            )
            _ = profile.key_ttl
            if profile.port in (8765, 8766):
                raise WorkstationError("Ports 8765 and 8766 are reserved.")
            if legacy_vault and (name != "provider-fixture" or adopt is None):
                raise WorkstationError(
                    "Legacy vault adoption is provider-fixture only."
                )
            if name == "research" and adopt is not None:
                raise WorkstationError(
                    "Research profiles start empty and cannot adopt existing state."
                )
            for other in PROFILES:
                if (root / other / "profile.json").is_file() and cls.load(
                    root, other
                ).profile.port == profile.port:
                    raise WorkstationError(
                        "Another workspace profile already uses this port."
                    )
            workspace = cls(root, profile)
            workspace.directory.mkdir(mode=0o700, exist_ok=True)
            regular_path(workspace.directory)
            if workspace.state.exists() or workspace.vault_file.exists():
                raise WorkstationError(
                    "An incomplete profile has state. Use a fresh workspace."
                )
            workspace.artifacts.mkdir(mode=0o700, exist_ok=True)
            if adopt is not None:
                snapshot_database(adopt, workspace.state)
                SQLiteApiKeys(workspace.state).revoke_all()
            if name in ("provider-fixture", "research"):
                key = bytes(range(32)) if legacy_vault else secrets.token_bytes(32)
                fd = os.open(
                    workspace.vault_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
                )
                with os.fdopen(fd, "wb") as file:
                    file.write(key)
            if name == "provider-fixture":
                seed_provider_fixture(workspace.provider_host())
            elif name == "research":
                # Create the empty schema without any provider transport.
                make_host(workspace.state, vault=workspace._vault())
            elif name == "fixture":
                make_example(workspace.state)
            atomic_write(
                workspace.directory / "profile.json", profile.model_dump_json(indent=2)
            )
            return workspace

    def _vault(self) -> CredentialVault:
        regular_path(self.vault_file)
        key = self.vault_file.read_bytes()
        if len(key) != 32:
            raise WorkstationError("The profile vault key is unavailable or invalid.")
        return CredentialVault(key)

    def provider_host(self) -> RuntimeHost:
        return make_provider_fixture(self.state, self._vault())

    def research_host(self) -> RuntimeHost:
        """Live research host: fixed HTTPS destinations, owner-controlled use."""
        if self.profile.name != "research":
            raise WorkstationError("Only the research profile uses live providers.")
        return make_host(
            self.state,
            vault=self._vault(),
            discovery_transport=https_request,
            inference_transport=https_request,
            allow_research=True,
        )

    def serialize(self) -> str:
        return json.dumps(
            {
                **self.profile.model_dump(),
                "state": str(self.state),
                "origin": self.profile.origin,
                "python": sys.version.split()[0],
            }
        )
