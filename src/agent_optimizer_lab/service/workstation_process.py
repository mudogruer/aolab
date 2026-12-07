"""Managed profile processes with per-generation OS leases and graceful control."""

import hashlib
import hmac
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, suppress
from http.client import HTTPConnection, HTTPException, HTTPResponse
from pathlib import Path
from threading import Event, Thread

from agent_optimizer_lab.service.example import make_example
from agent_optimizer_lab.service.jobs import JobStore, run_worker
from agent_optimizer_lab.service.workstation import (
    PROFILES,
    Workspace,
    WorkstationError,
    atomic_write,
    file_lock,
)

_API = "api"
_WORKER = "worker"
_ROLES = (_API, _WORKER)
_BOOT_TIMEOUT = 30.0
_STOP_TIMEOUT = 20.0


def _leased(path: Path) -> bool:
    with file_lock(path) as available:
        return not available


def _wait_for(check: Callable[[], bool], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        if time.monotonic() >= deadline:
            raise WorkstationError("Timed out waiting for the managed process.")
        time.sleep(0.15)


class Processes:
    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace
        self.directory = workspace.directory
        self.marker = self.directory / "run.json"

    def generation(self) -> Path | None:
        try:
            identifier = json.loads(self.marker.read_text(encoding="utf-8"))[
                "generation"
            ]
        except FileNotFoundError:
            return None
        except (ValueError, KeyError, TypeError) as exc:
            raise WorkstationError("Invalid process generation metadata.") from exc
        if not isinstance(identifier, str) or not re.fullmatch(
            r"[a-f0-9]{32}", identifier
        ):
            raise WorkstationError(
                "Invalid process metadata. The CLI will not signal any PID."
            )
        path = self.directory / ("run-" + identifier)
        if not path.is_dir():
            raise WorkstationError("The recorded process generation is missing.")
        return path

    def occupied(self) -> bool:
        with socket.socket() as sock:
            try:
                if sys.platform == "win32":
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                else:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", self.workspace.profile.port))
            except OSError:
                return True
        return False

    def active(self, role: str) -> bool:
        return _leased(self.directory / (role + ".lock"))

    def _invoke(self, role: str, generation: Path) -> subprocess.Popen[bytes]:
        log = self.directory / (role + ".log")
        env = {
            key: value
            for key, value in os.environ.items()
            if key.upper()
            in {
                "SYSTEMROOT",
                "WINDIR",
                "COMSPEC",
                "PATH",
                "PATHEXT",
                "TEMP",
                "TMP",
                "USERPROFILE",
                "HOME",
                "LANG",
                "LC_ALL",
                "SSL_CERT_FILE",
                "SSL_CERT_DIR",
            }
        }
        env["PYTHONUTF8"] = "1"
        creationflags = 0
        if sys.platform == "win32":
            creationflags = (
                subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
            )
        with log.open("ab") as output:
            return subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "agent_optimizer_lab.service.workstation_process",
                    str(self.workspace.root),
                    self.workspace.profile.name,
                    generation.name,
                    role,
                ],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                close_fds=True,
                start_new_session=sys.platform != "win32",
                creationflags=creationflags,
            )

    def start(self) -> None:
        profile = self.workspace.profile
        if profile.port in (8765, 8766):
            raise WorkstationError("Ports 8765 and 8766 are reserved.")
        if self.active(_API) or self.active(_WORKER):
            current = self.status()
            if current["api"] == "ready" and current["worker"] in {
                "recent",
                "disabled",
            }:
                return
            raise WorkstationError(
                "The managed profile is degraded. Check logs, then stop it."
            )
        if self.occupied():
            raise WorkstationError(
                "The profile port is unavailable. No process was signaled."
            )
        identifier = secrets.token_hex(16)
        generation = self.directory / ("run-" + identifier)
        generation.mkdir(mode=0o700)
        (generation / "proof").write_bytes(secrets.token_bytes(32))
        atomic_write(self.marker, json.dumps({"generation": identifier}))
        launched = []
        try:
            launcher = self._invoke(_API, generation)
            launched.append(launcher)
            _wait_for(lambda: self._startup_ready(launcher), _BOOT_TIMEOUT)
            if profile.worker:
                launcher = self._invoke(_WORKER, generation)
                launched.append(launcher)
                _wait_for(
                    lambda: self._worker_started(generation, launcher), _BOOT_TIMEOUT
                )
        except (OSError, WorkstationError):
            for role in _ROLES:
                (generation / (role + ".stop")).touch()
            for launcher in launched:
                with suppress(subprocess.TimeoutExpired):
                    launcher.wait(timeout=3)
            raise WorkstationError(
                "Startup failed. Check aolab logs for this profile."
            ) from None

    def _startup_ready(self, launcher: subprocess.Popen[bytes]) -> bool:
        if launcher.poll() is not None:
            raise WorkstationError("The managed API exited during startup.")
        return self.ready()

    def _worker_started(
        self, generation: Path, launcher: subprocess.Popen[bytes]
    ) -> bool:
        if launcher.poll() is not None:
            raise WorkstationError("The managed worker exited during startup.")
        return (
            self.active(_WORKER)
            and (generation / "worker.ready").is_file()
            and JobStore(self.workspace.state).worker_status().state == "recent"
        )

    @contextmanager
    def verified_api(self) -> Iterator[HTTPConnection]:
        generation = self.generation()
        if generation is None or not self.active(_API):
            raise WorkstationError("Start this profile before using its dashboard.")
        challenge = secrets.token_hex(16)
        proof = hmac.new(
            (generation / "proof").read_bytes(), challenge.encode(), hashlib.sha256
        )
        connection = HTTPConnection("127.0.0.1", self.workspace.profile.port, timeout=3)
        try:
            connection.request(
                "GET", "/health", headers={"X-AOLAB-Challenge": challenge}
            )
            response = connection.getresponse()
            value = response.getheader("X-AOLAB-Proof", "")
            response.read(65536)
            if (
                response.status != 200
                or not hmac.compare_digest(value, proof.hexdigest())
                or connection.sock is None
            ):
                raise WorkstationError(
                    "The listener did not prove this workspace identity."
                )
            yield connection
        finally:
            connection.close()

    def ready(self) -> bool:
        try:
            with self.verified_api() as connection:
                connection.request("GET", "/ready")
                response = connection.getresponse()
                body = response.read(65536)
                return (
                    response.status == 200 and json.loads(body).get("status") == "ready"
                )
        except (OSError, HTTPException, WorkstationError, ValueError):
            return False

    def verify_key(self, token: str) -> None:
        try:
            with self.verified_api() as connection:
                response = self._session(connection, token)
                response.read(65536)
                if response.status != 200:
                    raise WorkstationError(
                        "The workspace API refused the dashboard key."
                    )
        except (OSError, HTTPException):
            raise WorkstationError(
                "Could not verify the dashboard key with this workspace."
            ) from None

    @staticmethod
    def _session(connection: HTTPConnection, token: str) -> HTTPResponse:
        if connection.sock is None:
            raise WorkstationError("The verified connection closed.")
        connection.request(
            "GET", "/v1/session", headers={"Authorization": "Bearer " + token}
        )
        return connection.getresponse()

    def assets(self) -> bool:
        try:
            with self.verified_api() as connection:
                for path in (
                    "/dashboard",
                    "/dashboard/assets/app.js",
                    "/dashboard/assets/styles.css",
                ):
                    if connection.sock is None:
                        return False
                    connection.request("GET", path)
                    response = connection.getresponse()
                    if response.status != 200 or not response.read():
                        return False
            return True
        except (OSError, HTTPException, WorkstationError):
            return False

    def status(self) -> dict[str, object]:
        api_owned = self.active(_API)
        worker_owned = self.active(_WORKER)
        generation = self.generation() if api_owned or worker_owned else None
        heartbeat = (
            JobStore(self.workspace.state).worker_status()
            if self.workspace.state.is_file()
            else None
        )
        worker = "disabled" if not self.workspace.profile.worker else "unknown"
        if (
            worker_owned
            and generation is not None
            and (generation / "worker.ready").is_file()
        ):
            worker = heartbeat.state if heartbeat else "unknown"
        elif self.workspace.profile.worker and heartbeat and heartbeat.last_seen:
            worker = "stopped"
        return {
            "profile": self.workspace.profile.name,
            "state": str(self.workspace.state),
            "url": self.workspace.profile.origin + "/dashboard",
            "api": "ready"
            if api_owned and self.ready()
            else "degraded"
            if api_owned
            else "port-conflict"
            if self.occupied()
            else "stopped",
            "worker": worker,
            "heartbeat": heartbeat.last_seen.isoformat()
            if heartbeat and heartbeat.last_seen
            else None,
        }

    def _released(self, role: str) -> Callable[[], bool]:
        return lambda: not self.active(role)

    def stop(self) -> None:
        running = [role for role in _ROLES if self.active(role)]
        if not running:
            return
        generation = self.generation()
        if generation is None:
            raise WorkstationError(
                "Managed leases exist without process metadata. No stop sent."
            )
        for role in running:
            if not (generation / (role + ".identity")).is_file():
                raise WorkstationError(
                    "Cannot verify managed process identity. No stop sent."
                )
        if _WORKER in running and JobStore(self.workspace.state).has_running_jobs():
            raise WorkstationError(
                "Research jobs are running. Wait for them to finish, then stop."
            )
        for role in (_WORKER, _API):
            if role in running:
                (generation / (role + ".stop")).touch()
                try:
                    _wait_for(self._released(role), _STOP_TIMEOUT)
                except WorkstationError:
                    raise WorkstationError(
                        f"{role} is still draining. Check status and retry."
                    ) from None


def _watch_stop(path: Path, stop: Event) -> None:
    while not stop.wait(0.15):
        if path.is_file():
            stop.set()


def _run(workspace: Workspace, generation: Path, role: str) -> None:
    from fastapi import Request, Response
    from uvicorn import Config, Server

    name = workspace.profile.name
    service = (
        workspace.research_host()
        if name == "research"
        else workspace.provider_host()
        if name == "provider-fixture"
        else make_example(workspace.state)
    )
    with file_lock(workspace.directory / (role + ".lock")) as acquired:
        if not acquired or (generation / (role + ".stop")).exists():
            raise WorkstationError("The managed process lease is unavailable.")
        atomic_write(
            generation / (role + ".identity"), json.dumps({"pid": os.getpid()})
        )
        stop = Event()
        Thread(
            target=_watch_stop, args=(generation / (role + ".stop"), stop), daemon=True
        ).start()
        if role == _WORKER:
            service.jobs.record_heartbeat()
            (generation / "worker.ready").touch()
            run_worker(service.jobs, service.worker, stop_event=stop)
            return
        proof = (generation / "proof").read_bytes()
        app = service.app()

        @app.middleware("http")
        async def attest(
            request: Request, call_next: Callable[[Request], Awaitable[Response]]
        ) -> Response:
            response = await call_next(request)
            challenge = request.headers.get("X-AOLAB-Challenge", "")
            if request.url.path == "/health" and re.fullmatch(
                r"[a-f0-9]{32}", challenge
            ):
                response.headers["X-AOLAB-Proof"] = hmac.new(
                    proof,
                    challenge.encode(),
                    hashlib.sha256,
                ).hexdigest()
            return response

        server = Server(
            Config(app, host="127.0.0.1", port=workspace.profile.port, access_log=False)
        )

        def shutdown() -> None:
            stop.wait()
            server.should_exit = True

        Thread(target=shutdown, daemon=True).start()
        server.run()


def main() -> int:
    try:
        root, name, generation, role = sys.argv[1:]
        if (
            name not in PROFILES
            or role not in _ROLES
            or not re.fullmatch(r"run-[a-f0-9]{32}", generation)
        ):
            raise WorkstationError("Invalid managed process arguments.")
        workspace = Workspace.load(Path(root), name)
        expected = Processes(workspace).generation()
        if expected is None or expected.name != generation:
            raise WorkstationError(
                "The managed process generation is no longer current."
            )
        _run(workspace, expected, role)
    except WorkstationError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:
        # Keep payloads, configured values and headers out of service logs.
        print("Managed process failed (" + type(exc).__name__ + ").", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
