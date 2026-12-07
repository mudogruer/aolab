import io
import json
from datetime import UTC, datetime
from email.message import Message
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import BaseHandler, Request
from urllib.response import addinfourl

import pytest

from agent_optimizer_lab import cli, sdk
from agent_optimizer_lab.runtime.gateway import (
    RuntimeDecision,
    RuntimeRequest,
    RuntimeResult,
)
from agent_optimizer_lab.runtime.registry import DeploymentScope
from agent_optimizer_lab.service.jobs import JobReceipt, JobSubmission

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SCOPE = DeploymentScope(
    project_id="fictional", project_version=1, task_id="extract", task_version=2
)
API_KEY = "opaque-fixture-key"


class _Response(io.BytesIO):
    status = 200


class _Transport:
    def __init__(self, *responses: dict[str, object] | Exception) -> None:
        self.responses = list(responses)
        self.requests: list[Request] = []
        self.timeouts: list[float] = []

    def open(self, request: Request, *, timeout: float) -> _Response:
        self.requests.append(request)
        self.timeouts.append(timeout)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return _Response(json.dumps(response).encode())


def _install(
    monkeypatch: pytest.MonkeyPatch, *responses: dict[str, object] | Exception
) -> _Transport:
    transport = _Transport(*responses)
    monkeypatch.setattr(sdk, "build_opener", lambda *handlers: transport)
    return transport


def _request() -> RuntimeRequest:
    return RuntimeRequest(
        scope=SCOPE,
        request_id="fixture-execution-id",
        input={"text": "Fictional example"},
        deadline=NOW,
    )


def _decision() -> RuntimeDecision:
    return RuntimeDecision(action="abstain", reasons=("missing-evidence",))


def test_sdk_uses_explicit_execution_identity_and_validated_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request()
    decision = _decision()
    result = RuntimeResult(status="abstained", decision=decision)
    transport = _install(
        monkeypatch, decision.model_dump(mode="json"), result.model_dump(mode="json")
    )
    client = sdk.AOLAB("https://example.invalid/aolab/", API_KEY, timeout=2.5)

    assert client.preview(request, authorization_id="owner-grant") == decision
    assert client.execute(request) == result
    assert transport.timeouts == [2.5, 2.5]
    preview, execution = transport.requests
    assert preview.full_url == "https://example.invalid/aolab/v1/decisions"
    assert execution.full_url == "https://example.invalid/aolab/v1/executions"
    assert preview.get_header("Authorization") == f"Bearer {API_KEY}"
    assert execution.get_method() == "POST"
    assert preview.data is not None and execution.data is not None
    assert json.loads(preview.data) == {
        "request": request.model_dump(mode="json"),
        "authorization_id": "owner-grant",
    }
    body = json.loads(execution.data)
    assert body["request"]["request_id"] == request.request_id
    assert body["authorization_id"] is None


def test_discovery_metrics_and_audit_match_wire_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = _install(
        monkeypatch,
        {"status": "ok"},
        {"items": [], "next_offset": 10},
        {"requests_used": 2, "cost_usd": "0.04"},
        {"items": [], "next_offset": None},
    )
    client = sdk.AOLAB("https://example.invalid", API_KEY)
    assert client.health().status == "ok"
    page = client.list_evidence(
        project_id="fictional", project_version=2, limit=5, offset=5
    )
    assert page.next_offset == 10
    assert client.metrics("fictional", "owner-grant").requests_used == 2
    assert not client.audit(
        "fictional", request_id="request-1", limit=3, after_sequence=10
    ).items
    assert transport.requests[0].get_header("Authorization") is None
    assert [row.selector for row in transport.requests[1:]] == [
        "/v1/evidence?project_id=fictional&project_version=2&limit=5&offset=5",
        "/v1/metrics?project_id=fictional&authorization_id=owner-grant",
        "/v1/audit?project_id=fictional&request_id=request-1&limit=3&after_sequence=10",
    ]


def test_sdk_reads_workstation_status_without_changing_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = _install(
        monkeypatch,
        {
            "mode": "fixture",
            "discovery_configured": True,
            "inference_configured": True,
        },
    )
    client = sdk.AOLAB("https://example.invalid", API_KEY)
    status = client.workstation()
    assert status.mode == "fixture"
    assert status.discovery_configured and status.inference_configured
    assert transport.requests[0].selector == "/v1/workstation"
    assert transport.requests[0].get_header("Authorization") == f"Bearer {API_KEY}"


def test_jobs_preserve_submission_and_query_identities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job = JobSubmission(
        scope=SCOPE, job_id="fixture-job", kind="optimization", handler_id="search"
    )
    receipt = JobReceipt(
        submission=job,
        status="queued",
        cancel_requested=False,
        created_at=NOW,
        updated_at=NOW,
    )
    payload = receipt.model_dump(mode="json")
    transport = _install(monkeypatch, payload, payload, payload)
    client = sdk.AOLAB("https://example.invalid", API_KEY)

    assert client.submit_job(job) == receipt
    assert client.job_status("optimization", "fictional", "fixture-job") == receipt
    assert client.cancel_job("optimization", "fictional", "fixture-job") == receipt
    submitted, status, cancelled = transport.requests
    assert submitted.data is not None
    assert json.loads(submitted.data) == job.model_dump(mode="json")
    assert submitted.selector == "/v1/optimization-jobs"
    assert status.selector == "/v1/optimization-jobs/fixture-job?project_id=fictional"
    assert cancelled.selector == (
        "/v1/optimization-jobs/fixture-job/cancel?project_id=fictional"
    )
    assert cancelled.get_method() == "POST"


@pytest.mark.parametrize(
    "url",
    [
        "//example.invalid",
        "ftp://example.invalid",
        "https://name:secret@example.invalid",
        "https://example.invalid?key=secret",
        "https://example.invalid/#secret",
        "https://example.invalid/a/../private",
        "https://example.invalid/%2e%2e",
        "https://example.invalid/a\\private",
        "https://example.invalid:invalid",
    ],
)
def test_client_rejects_unsafe_base_urls(url: str) -> None:
    with pytest.raises(ValueError, match="absolute HTTP"):
        sdk.AOLAB(url, API_KEY)


def test_http_errors_are_structured_and_timeouts_do_not_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = HTTPError(
        "https://example.invalid/v1/executions",
        409,
        "untrusted server details",
        Message(),
        io.BytesIO(b'{"code":"identity-conflict","request_id":"trace-1"}'),
    )
    transport = _install(monkeypatch, error, TimeoutError(API_KEY))
    client = sdk.AOLAB("https://example.invalid", API_KEY)
    with pytest.raises(sdk.AOLABError) as failed:
        client.execute(_request())
    assert failed.value.code == "identity-conflict"
    assert failed.value.status_code == 409
    assert failed.value.request_id == "trace-1"
    assert str(failed.value) == "identity-conflict"
    with pytest.raises(sdk.AOLABError, match="transport-error"):
        client.execute(_request())
    assert len(transport.requests) == 2


def test_sdk_rejects_invalid_typed_response_and_requires_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = _install(monkeypatch, {"items": [{}], "next_offset": None})
    with pytest.raises(sdk.AOLABError, match="missing-api-key"):
        sdk.AOLAB("https://example.invalid").list_projects()
    with pytest.raises(sdk.AOLABError, match="invalid-response"):
        sdk.AOLAB("https://example.invalid", API_KEY).list_projects()
    assert len(transport.requests) == 1


class _Redirect(BaseHandler):
    handler_order = 10

    def __init__(self) -> None:
        self.requests: list[Request] = []

    def http_open(self, request: Request) -> addinfourl:
        self.requests.append(request)
        headers = Message()
        headers["Location"] = "http://another.invalid/"
        response = addinfourl(io.BytesIO(b""), headers, request.full_url, 302)
        response.msg = "Found"
        return response


def test_sdk_does_not_follow_redirects_with_a_bearer_token() -> None:
    client = sdk.AOLAB("http://example.invalid", API_KEY)
    handler = _Redirect()
    client._opener.add_handler(handler)

    with pytest.raises(sdk.AOLABError) as redirected:
        client.list_projects()

    assert redirected.value.status_code == 302
    assert [request.full_url for request in handler.requests] == [
        "http://example.invalid/v1/projects?limit=100&offset=0"
    ]


def test_cli_validates_locally_and_renders_decision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AOLAB_API_KEY", API_KEY)
    transport = _install(monkeypatch, _decision().model_dump(mode="json"))
    path = tmp_path / "request.json"
    path.write_text(_request().model_dump_json(), encoding="utf-8")

    assert cli.main(["config", "validate", "request", str(path)]) == 0
    assert json.loads(capsys.readouterr().out) == {"status": "valid"}
    assert transport.requests == []
    assert cli.main(["decision", "preview", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["action"] == "abstain"
    assert len(transport.requests) == 1


def test_cli_starts_example_service_with_explicit_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from agent_optimizer_lab.service import example

    arguments: list[str] = []

    def launch(argv: list[str]) -> int:
        arguments.extend(argv)
        return 0

    monkeypatch.setattr(example, "main", launch)
    database = tmp_path / "aolab.sqlite3"
    assert cli.main(["server", "--state", str(database), "--port", "8090"]) == 0
    assert arguments == [
        "--state",
        str(database),
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        "8090",
    ]
