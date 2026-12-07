from collections.abc import Iterator
from pathlib import Path

import pytest

from agent_optimizer_lab.decision import configuration_digest
from agent_optimizer_lab.runtime.registry import StrategyDefinition
from agent_optimizer_lab.service.example import make_example

TestClient = pytest.importorskip("fastapi.testclient").TestClient


def test_scoped_reads_and_execution_roles(tmp_path: Path) -> None:
    example = make_example(tmp_path / "aolab.sqlite3")
    app = example.app()
    reader = example.issue_key("test-reader", role="research")
    editor = example.issue_key("test-operator", role="operator")
    project = example.scope.project_id
    params = {"project_id": project}
    request = {
        "request": example.make_request("api-role").model_dump(mode="json"),
        "authorization_id": None,
    }
    with TestClient(app) as client:
        unauthenticated = client.get("/v1/projects")
        assert unauthenticated.status_code == 401
        assert unauthenticated.headers["www-authenticate"] == "Bearer"
        assert (
            unauthenticated.json()["request_id"]
            == unauthenticated.headers["x-request-id"]
        )
        headers = {"Authorization": f"Bearer {reader}"}
        assert client.get("/v1/projects", headers=headers).json()["items"]
        assert client.post("/v1/decisions", json=request, headers=headers).is_success
        assert (
            client.post("/v1/executions", json=request, headers=headers).status_code
            == 403
        )
        assert (
            client.get("/v1/authorizations", params=params, headers=headers).status_code
            == 403
        )
        operator_headers = {"Authorization": f"Bearer {editor}"}
        grants = client.get(
            "/v1/authorizations", params=params, headers=operator_headers
        )
        assert (
            grants.json()["items"][0]["authorization_id"]
            == example.authorization.authorization_id
        )
        forbidden = client.get(
            "/v1/tasks", params={"project_id": "other"}, headers=operator_headers
        )
        assert forbidden.status_code == 403
        assert forbidden.json()["code"] == "project-forbidden"


@pytest.mark.parametrize("body", [b'{"a":1,"a":2}', b'{"n":1e999}', b'{"n":NaN}'])
def test_invalid_wire_json_is_sanitized(tmp_path: Path, body: bytes) -> None:
    example = make_example(tmp_path / "aolab.sqlite3")
    with TestClient(example.app()) as client:
        response = client.post(
            "/v1/projects", content=body, headers={"Content-Type": "application/json"}
        )
    assert response.status_code == 400
    assert response.json() == {
        "code": "invalid-json",
        "request_id": response.headers["x-request-id"],
    }


def test_chunked_size_and_validation_errors_omit_payload(tmp_path: Path) -> None:
    example = make_example(tmp_path / "aolab.sqlite3")
    key = example.issue_key("test-owner", role="owner")
    with TestClient(example.app()) as client:
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

        def chunks() -> Iterator[bytes]:
            yield b'{"application":"'
            yield b"x" * 1_048_576
            yield b'"}'

        too_large = client.post("/v1/projects", content=chunks(), headers=headers)
        assert too_large.status_code == 413
        value = "fictional private body"
        invalid = client.post("/v1/decisions", json={"request": value}, headers=headers)
        assert invalid.status_code == 422
        assert value not in invalid.text
        assert invalid.headers["cache-control"] == "no-store"


def test_reviewed_execution_is_opt_in_on_the_existing_endpoint(tmp_path: Path) -> None:
    example = make_example(tmp_path / "service.sqlite3")
    headers = {"Authorization": f"Bearer {example.issue_key('owner')}"}
    request = example.make_request("reviewed").model_dump(mode="json")
    with TestClient(example.app(), headers=headers) as client:
        preview = client.post("/v1/decisions", json={"request": request}).json()
        review = client.post("/v1/decisions/review", json={"request": request}).json()
        assert "reviewed_decision_sha256" not in preview
        assert review["decision"] == preview
        assert review["reservation_usd"] == "0"
        payload = {
            "request": request,
            "reviewed_decision_sha256": review["reviewed_decision_sha256"],
        }
        changed = {**payload, "request": {**request, "request_id": "different"}}
        refusal = client.post("/v1/executions", json=changed).json()
        assert refusal["error_code"] == "reviewed-decision-changed"
        assert example.ledger.get(example.scope.project_id, "different") is None
        result = client.post("/v1/executions", json=payload).json()
        assert result["status"] == "executed"
        replay = client.post("/v1/executions", json=payload).json()
        assert replay["status"] == "replayed"
        assert replay["attempt"] == result["attempt"]


def test_registration_api_requires_installed_capabilities_and_exact_bindings(
    tmp_path: Path,
) -> None:
    example = make_example(tmp_path / "service.sqlite3")
    headers = {"Authorization": f"Bearer {example.issue_key('owner')}"}
    project = example.registry.list_projects()[0]
    task = example.registry.get_task(example.scope)
    assert task is not None
    strategy = example.registry.get_strategy(project.project_id, 1, project.baseline)
    assert strategy is not None
    adapters, _ = example.gateway.installed_capabilities()
    new_project = {
        **project.model_dump(mode="json"),
        "version": 2,
        "adapter_ids": list(adapters),
    }
    scope = {**task.scope.model_dump(mode="json"), "project_version": 2}
    new_task = {**task.model_dump(mode="json"), "scope": scope}
    new_strategy = {**strategy.model_dump(mode="json"), "project_version": 2}
    grant = {
        **example.authorization.model_dump(mode="json"),
        "project_version": 2,
        "authorization_id": "staged-runtime",
        "bindings": [example.authorization.bindings[0].model_dump(mode="json")],
    }
    with TestClient(example.app(), headers=headers) as client:
        invalid = client.post(
            "/v1/projects", json={**new_project, "adapter_ids": ["uninstalled"]}
        )
        assert invalid.status_code == 422
        assert invalid.json()["code"] == "unsupported-adapter"
        assert example.registry.get_project(project.project_id, 2) is None
        assert client.post("/v1/projects", json=new_project).is_success
        early = client.post("/v1/authorizations", json=grant)
        assert early.json()["code"] == "invalid-authorization-binding"

        for contract in ("input_contract_id", "output_contract_id"):
            invalid = client.post(
                "/v1/tasks", json={**new_task, contract: "uninstalled"}
            )
            assert invalid.status_code == 422
            assert invalid.json()["code"] == "unsupported-contract"
        assert client.post("/v1/tasks", json=new_task).is_success

        invalid = client.post(
            "/v1/strategies",
            json={
                **new_strategy,
                "adapter_id": "uninstalled",
            },
        )
        assert invalid.status_code == 422
        assert invalid.json()["code"] == "unsupported-adapter"
        registration = StrategyDefinition.model_validate(new_strategy).registration
        profile = registration.option.profile.model_copy(
            update={"model_id": "unlisted"}
        )
        option = registration.option.model_copy(
            update={
                "profile": profile,
                "configuration_sha256": configuration_digest(
                    registration.config, profile
                ),
            }
        )
        invalid = client.post(
            "/v1/strategies",
            json={
                **new_strategy,
                "registration": {
                    **registration.model_dump(mode="json"),
                    "option": option.model_dump(mode="json"),
                },
            },
        )
        assert invalid.status_code == 409
        assert client.post("/v1/strategies", json=new_strategy).is_success

        baseline = grant["bindings"][0]
        for changes, code in (
            (
                {"max_requests": project.limits.max_requests + 1},
                "authorization-exceeds-project-limits",
            ),
            ({"operations": ["other"]}, "invalid-runtime-authorization"),
            ({"expires_at": "2000-01-01T00:00:00Z"}, "invalid-runtime-authorization"),
            (
                {"bindings": [{**baseline, "configuration_sha256": "0" * 64}]},
                "invalid-authorization-binding",
            ),
            (
                {
                    "bindings": [
                        {
                            **baseline,
                            "model": {**baseline["model"], "model_id": "unlisted"},
                        }
                    ]
                },
                "invalid-authorization-binding",
            ),
        ):
            response = client.post("/v1/authorizations", json={**grant, **changes})
            assert response.status_code == 422
            assert response.json()["code"] == code
            assert example.ledger.get_authorization("staged-runtime") is None
        assert client.post("/v1/authorizations", json=grant).is_success
