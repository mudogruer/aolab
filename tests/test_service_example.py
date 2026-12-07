from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from urllib.request import Request

import pytest

from agent_optimizer_lab import sdk
from agent_optimizer_lab.control import input_digest
from agent_optimizer_lab.service.example import (
    CV_EXPERIMENT,
    EXAMPLE_AUTHORIZATION_ID,
    NORMALIZATION_OPTIMIZATION,
    example_request,
    main,
    make_example,
)
from agent_optimizer_lab.service.jobs import JobSubmission

_NOW = datetime(2026, 3, 1, tzinfo=UTC)


def _now() -> datetime:
    return _NOW


def test_example_through_rest_and_typed_sdk(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("httpx")
    testclient = pytest.importorskip("fastapi.testclient")
    path = tmp_path / "host.sqlite3"
    example = make_example(path, now=_now)
    issued = example.issue_key("demo-operator", role="operator")

    class Response(BytesIO):
        def __init__(self, result) -> None:
            super().__init__(result.content)
            self.status = result.status_code

    with testclient.TestClient(example.app()) as transport:

        class Opener:
            def open(self, request: Request, *, timeout: float) -> Response:
                assert timeout > 0
                result = transport.request(
                    request.get_method(),
                    request.full_url,
                    headers=dict(request.header_items()),
                    content=request.data,
                )
                assert result.is_success, result.text
                return Response(result)

        monkeypatch.setattr(sdk, "build_opener", lambda *_handlers: Opener())
        client = sdk.AOLAB("http://testserver", issued)
        assert client.ready().status == "ready"
        assert transport.get("/v1/projects").status_code == 401
        projects = client.list_projects(project_id=example.scope.project_id).items
        assert len(projects) == 1
        assert (
            client.list_tasks(project_id=example.scope.project_id).items[0].scope
            == example.scope
        )
        request = example_request("example-one", deadline=_NOW + timedelta(seconds=15))
        decision = client.preview(request)
        assert decision.action == "execute-baseline"
        assert decision.strategy == projects[0].baseline
        result = client.execute(request)
        assert result.status == "executed"
        assert result.output == {
            "name": "Rowan Vale",
            "current_role": "Operations Analyst",
            "skills": ["Python", "SQL", "Process Mapping"],
        }
        assert client.execute(request).status == "replayed"
        assert (
            client.execution_status(example.scope, request.request_id) == result.attempt
        )
        usage = client.metrics(example.scope.project_id)
        assert (usage.requests_used, usage.model_calls, usage.cost_usd) == (1, 0, 0)
        assert client.audit(
            example.scope.project_id, request_id=request.request_id
        ).items
        refused = transport.get(
            "/v1/projects",
            params={"project_id": "not-this-project"},
            headers={"Authorization": f"Bearer {issued}"},
        )
        assert refused.status_code == 403

    reopened = make_example(path, now=_now)
    assert reopened.keys.authenticate(issued) is not None
    assert reopened.authorization == example.authorization
    assert (
        reopened.gateway.execute(
            request, authorization_id=reopened.authorization.authorization_id
        ).status
        == "replayed"
    )


def test_example_workers_keep_fictional_evidence_in_the_synthetic_lane(
    tmp_path: Path,
) -> None:
    path = tmp_path / "work.sqlite3"
    example = make_example(path, now=_now)
    experiment = JobSubmission(
        scope=example.scope,
        job_id="cv-fixture",
        kind="experiment",
        handler_id=CV_EXPERIMENT,
    )
    optimization = JobSubmission(
        scope=example.optimization_scope,
        job_id="normalization-fixture",
        kind="optimization",
        handler_id=NORMALIZATION_OPTIMIZATION,
    )
    for submission in (experiment, optimization):
        assert example.jobs.enqueue(submission).status == "queued"

    reopened = make_example(path, now=_now)
    results = {}
    for _ in range(2):
        receipt = reopened.worker.run_one()
        assert receipt is not None and receipt.status == "completed"
        assert receipt.summary is not None
        assert receipt.summary.report_sha256 is not None
        assert "synthetic-development" in receipt.summary.reason_codes
        results[receipt.job_id] = receipt.summary

    assert results[experiment.job_id].outcome == "pass"
    assert results[experiment.job_id].observations == 1
    assert results[optimization.job_id].observations > 1
    run_id = f"job-{input_digest(optimization.model_dump(mode='json'))}"
    run = reopened.optimization_journal.get(run_id)
    assert run is not None and run.report is not None
    assert input_digest(run.report) == results[optimization.job_id].report_sha256
    assert reopened.worker.run_one() is None
    assert reopened.memory.find(source="empirical") == ()
    assert len(reopened.memory.find(source="synthetic")) > 1
    (cv_record,) = reopened.memory.find(task_family="fictional-cv-extraction")
    assert cv_record.baseline_strategy_id == cv_record.strategy_id == "cv-standard"
    assert reopened.registry.active_strategy(reopened.scope) is None
    preview = reopened.gateway.preview(
        reopened.make_request("after-research"),
        authorization_id=reopened.authorization.authorization_id,
    )
    assert preview.action == "execute-baseline"
    assert list(tmp_path.iterdir()) == [path]


def test_cli_only_emits_new_key_once(tmp_path: Path, capsys) -> None:
    state = tmp_path / "init.sqlite3"
    argv = [
        "--state",
        str(state),
        "init",
        "--key-id",
        "demo-reader",
        "--role",
        "research",
    ]
    assert main(argv) == 0
    first = capsys.readouterr()
    bearer = first.out.strip()
    assert bearer.startswith("demo-reader.")
    assert first.err == ""
    assert bearer.encode() not in state.read_bytes()
    grant = make_example(state).keys.authenticate(bearer)
    assert grant is not None and grant.role == "research"
    assert grant.runtime_authorization_id == EXAMPLE_AUTHORIZATION_ID
    assert main(argv) == 2
    replayed = capsys.readouterr()
    assert replayed.out == ""
    assert bearer not in replayed.err
    assert main(["--state", str(state), "revoke-key", "--key-id", "demo-reader"]) == 0
    assert capsys.readouterr().out == ""
    assert make_example(state).keys.authenticate(bearer) is None
