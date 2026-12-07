import re
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agent_optimizer_lab.service.auth import ApiGrant
from agent_optimizer_lab.service.example import (
    CV_EXPERIMENT,
    NORMALIZATION_OPTIMIZATION,
    make_example,
)
from agent_optimizer_lab.service.jobs import JobSubmission

TestClient = pytest.importorskip("fastapi.testclient").TestClient


def test_dashboard_shell_uses_local_assets_and_protected_data(tmp_path: Path) -> None:
    example = make_example(tmp_path / "host.sqlite3")
    with TestClient(example.app()) as web:
        shell = web.get("/dashboard")
        assert shell.status_code == 200
        csp = shell.headers["content-security-policy"]
        assert "frame-ancestors 'none'" in csp
        assert "unsafe-inline" not in csp
        for name in ("app.js", "styles.css"):
            assert web.get(f"/dashboard/assets/{name}").status_code == 200
        assert web.get("/dashboard/assets/unknown").status_code == 404
        for path in ("overview", "evidence", "strategy-states", "workstation"):
            assert (
                web.get(
                    f"/v1/{path}", params={"project_id": example.scope.project_id}
                ).status_code
                == 401
            )


def test_dashboard_top_level_functions_are_unique() -> None:
    # Hoisted declarations with one name silently replace each other.
    import agent_optimizer_lab.service as service

    source = (Path(service.__file__).parent / "dashboard_assets" / "app.js").read_text(
        encoding="utf-8"
    )
    names = re.findall(r"^  (?:async )?function (\w+)", source, re.MULTILINE)
    assert names
    assert [name for name, count in Counter(names).items() if count > 1] == []


def test_dashboard_uses_scoped_receipts_and_preserves_unavailable_results(
    tmp_path: Path,
) -> None:
    example = make_example(tmp_path / "host.sqlite3")
    api_key = example.issue_key("dashboard-owner")
    read_key = example.issue_key("dashboard-research", role="research")
    project = {"project_id": example.scope.project_id}
    experiment = JobSubmission(
        scope=example.scope,
        job_id="dashboard-cv",
        kind="experiment",
        handler_id=CV_EXPERIMENT,
    )
    optimization = JobSubmission(
        scope=example.optimization_scope,
        job_id="dashboard-optimizer",
        kind="optimization",
        handler_id=NORMALIZATION_OPTIMIZATION,
    )
    execution = example.make_request("dashboard-execution")
    with TestClient(
        example.app(), headers={"Authorization": f"Bearer {api_key}"}
    ) as web:
        empty = web.get("/v1/overview", params=project).json()
        assert empty["outcomes"] == {"PASS": 0, "FAIL": 0, "INCONCLUSIVE": 0}
        assert empty["can_revoke"] is True
        example.jobs.enqueue(experiment)
        example.jobs.enqueue(optimization)
        report_path = "/v1/optimization-jobs/dashboard-optimizer/report"
        assert web.get(report_path, params=project).status_code == 404
        assert web.get("/v1/overview", params=project).json()["active_jobs"] == 2
        example.worker.run_one()
        example.worker.run_one()
        result = web.post(
            "/v1/executions", json={"request": execution.model_dump(mode="json")}
        )
        assert result.json()["status"] == "executed"
        query = execution.scope.model_dump(mode="json")
        detail = web.get("/v1/executions/dashboard-execution", params=query)
        assert detail.json()["intent"]["decision_reasons"] == ["standard-baseline"]
        assert "Rowan" not in detail.text
        receipts = web.get("/v1/decision-receipts", params=project).json()
        assert len(receipts) == 1
        assert receipts[0]["request_id"] == execution.request_id
        assert receipts[0]["scope"] == query
        assert set(receipts[0]) == {
            "request_id",
            "scope",
            "authorization_id",
            "state",
            "updated_at",
        }
        receipt_scope = {**project, "project_version": 2}
        assert web.get("/v1/decision-receipts", params=receipt_scope).status_code == 404
        assert (
            web.get(
                "/v1/decision-receipts",
                params=project,
                headers={"Authorization": f"Bearer {read_key}"},
            ).status_code
            == 403
        )
        states = web.get("/v1/strategy-states", params=project)
        assert {row["state"] for row in states.json()["items"]} == {"draft"}
        records = web.get("/v1/evidence", params=project).json()["items"]
        assert records
        record = records[0]
        detail = web.get(
            f"/v1/evidence/{record['experiment_id']}",
            params={**project, "experiment_version": record["version"]},
        )
        assert detail.json()["source"] == "synthetic"
        report = web.get(report_path, params=project)
        assert report.json()["generations"] == 2
        assert report.json()["source"] == "synthetic"
        reader = {"Authorization": f"Bearer {read_key}"}
        overview = web.get("/v1/overview", params=project, headers=reader).json()
        assert overview["requests"] == 1
        assert overview["outcomes"]["FAIL"] >= 1
        assert overview["provider_requests"] == 0
        assert overview["measured_cost_usd"] == "0"
        assert overview["can_revoke"] is False
        assert (
            web.get(
                report_path, params={"project_id": "another"}, headers=reader
            ).status_code
            == 403
        )
        revoke = f"/v1/authorizations/{example.authorization.authorization_id}/revoke"
        assert web.post(revoke, params=project, headers=reader).status_code == 403
        assert web.post(revoke, params=project).json() == {"revoked": True}
        assert web.get("/v1/audit", params=project).json()["items"]


def test_workspace_discovery_obeys_key_and_installed_revision(tmp_path: Path) -> None:
    example = make_example(tmp_path / "host.sqlite3")
    owner = {"Authorization": f"Bearer {example.issue_key('owner')}"}
    reader = {"Authorization": f"Bearer {example.issue_key('reader', role='research')}"}
    project = {"project_id": example.scope.project_id, "project_version": 1}
    with TestClient(example.app(), headers=owner) as client:
        session = client.get("/v1/session").json()
        assert session["role"] == "owner"
        assert session["queue_schema_version"] == example.jobs.schema_version
        assert "runtime_authorization_id" not in session
        assert "mode" not in session
        assert client.get("/v1/workstation", headers=reader).json() == {
            "mode": "fixture",
            "discovery_configured": False,
            "inference_configured": False,
        }
        work = client.get("/v1/workspace", params=project).json()
        assert work["last_worker_activity"] is None
        assert work["recent_jobs"] == work["application"] == []
        assert NORMALIZATION_OPTIMIZATION not in work["adapter_ids"]
        assert {item["handler_id"] for item in work["jobs"]} == {
            CV_EXPERIMENT,
            NORMALIZATION_OPTIMIZATION,
        }
        optimization = next(
            item for item in work["jobs"] if item["kind"] == "optimization"
        )
        assert optimization["configuration"]["limits"]["max_attempts"] == 10
        assert len(work["execution_authorizations"]) == 1
        assert client.get("/v1/workspace").json()["execution_authorizations"] == []
        read_work = client.get("/v1/workspace", params=project, headers=reader).json()
        assert read_work["execution_authorizations"] == []
        forbidden = client.get(
            "/v1/workspace", params={"project_id": "other"}, headers=reader
        )
        assert forbidden.status_code == 403
        manifest_rows = client.get("/v1/benchmarks", headers=reader).json()
        longbench = next(
            row
            for row in manifest_rows
            if row["manifest"]["dataset_id"] == "longbench-v2"
        )
        assert longbench["verification"]["status"] == "unavailable"
        assert longbench["manifest"]["transmission"] == "blocked"

        strategy = client.get("/v1/strategies", params=project).json()["items"][0]
        registration = strategy["registration"]
        option = registration["option"]
        digest_request = {
            "config": registration["config"],
            "profile": option["profile"],
        }
        digest_path = "/v1/strategy-configurations/digest"
        assert client.post(digest_path, params=project, json=digest_request).json() == {
            "configuration_sha256": option["configuration_sha256"]
        }
        assert (
            client.post(
                digest_path, params=project, json=digest_request, headers=reader
            ).status_code
            == 403
        )

        definition = client.get("/v1/projects").json()["items"][0]
        definition["adapter_ids"] = work["adapter_ids"]
        assert client.post("/v1/projects", json={**definition, "version": 2}).is_success
        task = client.get("/v1/tasks", params=project).json()["items"][0]
        task["scope"]["project_version"] = 2
        assert client.post("/v1/tasks", json=task).is_success
        other = {"project_id": project["project_id"], "project_version": 2}
        assert client.get("/v1/workspace", params=other).json()["jobs"] == []
        payload = {
            "scope": task["scope"],
            "kind": "experiment",
            "job_id": "wrong-revision",
            "handler_id": CV_EXPERIMENT,
        }
        assert client.post("/v1/experiments", json=payload).status_code == 403


def test_scoped_job_receipt_evidence_and_accounting(tmp_path: Path) -> None:
    example = make_example(tmp_path / "host.sqlite3")
    headers = {"Authorization": f"Bearer {example.issue_key('owner')}"}
    params = {"project_id": example.scope.project_id, "project_version": 1}
    job = JobSubmission(
        scope=example.scope,
        job_id="scoped-benchmark",
        kind="experiment",
        handler_id=CV_EXPERIMENT,
    )
    endpoint = f"/v1/experiments/{job.job_id}/evidence"
    with TestClient(example.app(), headers=headers) as client:
        body = job.model_dump(mode="json")
        unsupported = {**body, "handler_id": "unregistered"}
        assert client.post("/v1/experiments", json=unsupported).status_code == 403
        first = client.post("/v1/experiments", json=body)
        second = client.post("/v1/experiments", json=body)
        assert first.status_code == second.status_code == 202
        assert first.json() == second.json()
        assert client.get(endpoint, params=params).status_code == 404
        assert client.get("/v1/workspace", params=params).json()["queue"] == {
            "queued": 1
        }
        assert (
            client.get(
                "/v1/experiments", params={**params, "project_version": 2}
            ).json()["items"]
            == []
        )
        complete = example.worker.run_one()
        assert complete is not None and complete.status == "completed"
        evidence = client.get(endpoint, params=params)
        assert evidence.is_success
        assert evidence.json()["source"] == "synthetic"
        assert evidence.json()["owner_approval"] == "unreviewed"
        assert "Rowan Vale" not in evidence.text
        request = {
            "request": example.make_request("scope-metrics").model_dump(mode="json")
        }
        assert (
            client.post("/v1/executions", json=request).json()["status"] == "executed"
        )
        work = client.get("/v1/workspace", params=params).json()
        assert work["last_worker_activity"]
        assert work["recent_jobs"][0]["submission"]["job_id"] == job.job_id
        activity = work["application"][0]
        assert (
            activity["provider_id"],
            activity["requests"],
            activity["model_calls"],
        ) == ("offline-fixture", 1, 0)
        assert "Rowan Vale" not in str(work)


def test_session_expiry_and_revocation_require_matching_secret(tmp_path: Path) -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    example = make_example(tmp_path / "host.sqlite3", now=lambda: now)
    expired = example.keys.issue(
        ApiGrant(key_id="expiring", role="owner", expires_at=now + timedelta(seconds=1))
    )
    revoked = example.issue_key("revoked")
    assert example.keys.revoke("revoked")
    now += timedelta(seconds=1)
    with TestClient(example.app()) as client:
        for token, expected in [
            (expired, "api-key-expired"),
            (revoked, "api-key-revoked"),
            ("revoked." + expired.partition(".")[2], "authentication-required"),
        ]:
            reply = client.get(
                "/v1/session", headers={"Authorization": f"Bearer {token}"}
            )
            assert reply.status_code == 401
            assert reply.json()["code"] == expected
            assert token not in reply.text
