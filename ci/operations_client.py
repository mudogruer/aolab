"""Fictional client checks for the operational verification workflow.

Every request targets the offline fictional CV integration or the empty
provider-configured host. No provider credential exists and no provider
request is made.

    python ci/operations_client.py execute URL KEY_FILE STATE_FILE
    python ci/operations_client.py job URL KEY_FILE STATE_FILE
    python ci/operations_client.py verify URL KEY_FILE STATE_FILE
    python ci/operations_client.py workstation URL KEY_FILE
"""

import json
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

from agent_optimizer_lab.sdk import AOLAB
from agent_optimizer_lab.service.example import (
    CV_EXPERIMENT,
    EXAMPLE_AUTHORIZATION_ID,
    example_request,
)
from agent_optimizer_lab.service.jobs import JobSubmission

_SCOPE = example_request("scope-only").scope


def _client(url: str, key_file: str) -> AOLAB:
    key = Path(key_file).read_text(encoding="utf-8").strip()
    return AOLAB(url, api_key=key, timeout=15)


def _get(url: str, key_file: str, path: str) -> object:
    key = Path(key_file).read_text(encoding="utf-8").strip()
    request = Request(url + path, headers={"Authorization": "Bearer " + key})
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def execute(url: str, key_file: str, state: Path) -> None:
    client = _client(url, key_file)
    request = example_request(f"ops-check-{uuid4().hex}")
    result = client.execute(request, authorization_id=EXAMPLE_AUTHORIZATION_ID)
    assert result.status == "executed" and result.output is not None, result
    receipt = client.execution_status(
        request.scope, request.request_id, authorization_id=EXAMPLE_AUTHORIZATION_ID
    )
    assert receipt.state == "settled", receipt
    state.write_text(json.dumps({"request_id": request.request_id}), "utf-8")
    print("executed and settled", request.request_id)


def job(url: str, key_file: str, state: Path) -> None:
    client = _client(url, key_file)
    job_id = f"ops-job-{uuid4().hex[:16]}"
    client.submit_job(
        JobSubmission(
            scope=_SCOPE, job_id=job_id, kind="experiment", handler_id=CV_EXPERIMENT
        )
    )
    deadline = time.monotonic() + 90
    while True:
        receipt = client.job_status("experiment", _SCOPE.project_id, job_id)
        if receipt.status in {"completed", "failed", "cancelled"}:
            break
        assert time.monotonic() < deadline, receipt
        time.sleep(1)
    assert receipt.status == "completed", receipt
    heartbeat = _get(url, key_file, "/v1/worker-status")
    assert isinstance(heartbeat, dict) and heartbeat["state"] == "recent", heartbeat
    saved = json.loads(state.read_text("utf-8"))
    state.write_text(json.dumps({**saved, "job_id": job_id}), "utf-8")
    print("worker completed", job_id, "heartbeat", heartbeat["state"])


def verify(url: str, key_file: str, state: Path) -> None:
    """The receipt and job recorded earlier are still present and unchanged."""
    client = _client(url, key_file)
    saved = json.loads(state.read_text("utf-8"))
    receipt = client.execution_status(
        _SCOPE, saved["request_id"], authorization_id=EXAMPLE_AUTHORIZATION_ID
    )
    assert receipt.state == "settled", receipt
    if "job_id" in saved:
        job_receipt = client.job_status(
            "experiment", _SCOPE.project_id, saved["job_id"]
        )
        assert job_receipt.status == "completed", job_receipt
    print("persisted receipt", saved["request_id"], "job", saved.get("job_id"))


def workstation(url: str, key_file: str) -> None:
    status = _get(url, key_file, "/v1/workstation")
    assert isinstance(status, dict), status
    assert status["mode"] == "offline", status
    assert not status["discovery_configured"] and not status["inference_configured"]
    try:
        connections = _get(url, key_file, "/v1/provider-connections")
    except HTTPError as error:
        # Through a container port mapping the client is not loopback, so
        # plain-HTTP provider management must be refused.
        body = error.read().decode("utf-8", "replace")
        assert error.code == 403, error
        assert "provider-management-requires-https" in body, body
        print("provider management over non-loopback HTTP refused")
    else:
        assert connections == [], connections
    heartbeat = _get(url, key_file, "/v1/worker-status")
    assert isinstance(heartbeat, dict) and heartbeat["state"] == "recent", heartbeat
    print("provider host offline, no connections, heartbeat recent")


def main() -> None:
    command, url, key_file, *rest = sys.argv[1:]
    if command == "workstation":
        workstation(url, key_file)
        return
    state = Path(rest[0])
    {"execute": execute, "job": job, "verify": verify}[command](url, key_file, state)


if __name__ == "__main__":
    main()
