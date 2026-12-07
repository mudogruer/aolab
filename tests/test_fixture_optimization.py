from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agent_optimizer_lab.control import input_digest
from agent_optimizer_lab.optimization.demo import _demo
from agent_optimizer_lab.service.example import NORMALIZATION_OPTIMIZATION, make_example
from agent_optimizer_lab.service.fixture_optimization import optimization_run_id

TestClient = pytest.importorskip("fastapi.testclient").TestClient
_OPTIMIZE = "/v1/fixture-optimizations"
_REPORTS = "/v1/optimization-jobs"


def _headers(value: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {value}"}


def _request(scope: dict, job_id: str = "configured-fixture", **changes) -> dict:
    return {
        "scope": scope,
        "job_id": job_id,
        "baseline_strategy_id": "standard",
        "objective": "cost-constrained",
        "min_quality": 1,
        "min_reliability": 1,
        "max_candidate_cost_usd": "0.00015",
        "max_generations": 2,
        "max_candidates": 5,
        "max_attempts": 9,
        "max_cost_usd": "0.009",
        **changes,
    }


def _publish(client, owner: dict, params: dict, path: str, definition: dict) -> dict:
    draft = client.put(
        path + "/draft",
        json={"definition": definition, "expected_edit": 0},
        headers=owner,
        params=params,
    )
    assert draft.status_code == 200
    published = client.post(
        path + "/publish",
        json={"expected_edit": 1},
        headers=owner,
        params=params,
    )
    assert published.status_code == 200
    return published.json()["ref"]


def test_bounded_fixture_workflow_replays_and_protects_held_out_pins(
    tmp_path: Path,
) -> None:
    example = make_example(tmp_path / "fixture.sqlite3")
    scope = example.optimization_scope.model_dump(mode="json")
    params = {"project_id": example.optimization_scope.project_id}
    owner = _headers(example.issue_key("owner"))
    operator = _headers(example.issue_key("operator", role="operator"))
    researcher = _headers(example.issue_key("researcher", role="research"))
    payload = _request(scope)
    job = payload["job_id"]
    review_path = f"{_OPTIMIZE}/{job}/held-out-review"
    report_path = f"{_REPORTS}/{job}/report"
    assets = "/v1/research-assets/evidence"
    with TestClient(example.app()) as client:
        for changes in (
            {"objective": "balanced"},
            {"baseline_strategy_id": "compact"},
            {"min_quality": 0.99},
            {"max_generations": 3},
            {"max_candidates": 7},
            {"max_attempts": 11},
            {"max_cost_usd": "0.011"},
        ):
            assert (
                client.post(
                    _OPTIMIZE, headers=operator, json={**payload, **changes}
                ).status_code
                == 422
            )
        assert example.jobs.get(params["project_id"], job) is None
        assert (
            client.post(_OPTIMIZE, headers=researcher, json=payload).status_code == 403
        )
        assert (
            client.post(
                _OPTIMIZE,
                headers=operator,
                json={**payload, "scope": {**scope, "project_id": "other"}},
            ).status_code
            == 403
        )
        accepted = client.post(_OPTIMIZE, headers=operator, json=payload)
        assert accepted.status_code == 202
        assert (
            client.post(_OPTIMIZE, headers=operator, json=payload).json()
            == accepted.json()
        )
        assert (
            client.post(
                _OPTIMIZE, headers=operator, json={**payload, "max_attempts": 8}
            ).status_code
            == 409
        )
        legacy = {
            "scope": scope,
            "kind": "optimization",
            "handler_id": NORMALIZATION_OPTIMIZATION,
            "job_id": job,
        }
        assert client.post(_REPORTS, headers=operator, json=legacy).status_code == 409
        plan = client.get(
            f"{_OPTIMIZE}/{job}", headers=researcher, params=params
        ).json()
        assert plan["limits"]["max_attempts"] == 9
        assert plan["limits"]["max_candidates"] == 5
        assert (
            client.get(report_path, headers=operator, params=params).status_code == 404
        )

        stored = example.worker.run_one()
        assert stored is not None and stored.status == "completed" and stored.summary
        report = client.get(report_path, headers=researcher, params=params).json()
        assert report["selection"]["action"] == "recommend"
        assert report["generations"] <= 2
        assert report["resources"]["attempts"] <= 9
        assert plan["run_id"] == report["run_id"]
        assert stored.summary.report_sha256 == input_digest(report)
        assert (
            client.post(_OPTIMIZE, headers=operator, json=payload).json()["status"]
            == "completed"
        )
        assert example.worker.run_one() is None

        def dataset(token: str) -> dict:
            return {
                "title": "Synthetic evaluation cases",
                "cases": [
                    {
                        "case_id": "evaluation-only",
                        "split": "evaluation",
                        "input": {"token": token},
                        "expected": {"normalized": "fictional-held-out-output"},
                    }
                ],
            }

        overlap = _publish(
            client, owner, params, assets + "/datasets/overlap", dataset("PINE")
        )
        separate = _publish(
            client, owner, params, assets + "/datasets/independent", dataset(" OAK ")
        )
        evaluator = _publish(
            client,
            owner,
            params,
            assets + "/evaluators/exact",
            {
                "title": "Independent fixture evaluator",
                "method": "exact-match",
            },
        )
        review_request = {"dataset": separate, "evaluator": evaluator}
        options_path = f"{_OPTIMIZE}/held-out-options"
        assert (
            client.get(options_path, headers=operator, params=params).status_code == 403
        )
        options = client.get(options_path, headers=owner, params=params)
        assert options.json() == {
            "datasets": [separate, overlap],
            "evaluators": [evaluator],
        }
        assert "fictional-held-out-output" not in options.text
        assert (
            client.post(
                review_path, json=review_request, headers=operator, params=params
            ).status_code
            == 403
        )
        assert (
            client.post(
                review_path,
                json={**review_request, "dataset": overlap},
                headers=owner,
                params=params,
            ).status_code
            == 422
        )
        reply = client.post(
            review_path, json=review_request, headers=owner, params=params
        )
        assert (
            reply.status_code == 200 and "fictional-held-out-output" not in reply.text
        )
        review = reply.json()
        assert review["candidate_id"] == report["selection"]["candidate_id"]
        assert review["status"] == "awaiting-authorization"
        assert review["held_out_cases"] == 1
        assert example.worker.run_one() is None
        assert client.get(report_path, headers=owner, params=params).json() == report

    reopened = make_example(tmp_path / "fixture.sqlite3")
    with TestClient(reopened.app()) as client:
        assert client.get(review_path, headers=owner, params=params).json() == review
        assert (
            client.get(report_path, headers=researcher, params=params).json() == report
        )
        assert reopened.worker.run_one() is None


@pytest.mark.parametrize("finalized", [False, True])
def test_interrupted_optimization_never_redispatches(
    tmp_path: Path, finalized: bool
) -> None:
    clock = [datetime(2026, 8, 1, tzinfo=UTC)]
    example = make_example(tmp_path / "interruption.sqlite3", now=lambda: clock[0])
    path = example.jobs.path
    project = example.optimization_scope.project_id
    owner = _headers(example.issue_key("interruption-owner"))
    payload = _request(example.optimization_scope.model_dump(mode="json"))
    job = payload["job_id"]
    with TestClient(example.app()) as client:
        assert client.post(_OPTIMIZE, headers=owner, json=payload).status_code == 202
        claim = example.jobs._claim(1)
        assert claim is not None
        run_id = optimization_run_id(claim[0].submission)
        if finalized:
            demo = _demo(
                path.parent,
                run_id,
                journal=example.optimization_journal,
                memory=example.memory,
            )
            plan = example.fixture_optimizer.plan(project, job)
            assert plan is not None
            expected = replace(demo, plan=plan).run().model_dump(mode="json")
        clock[0] += timedelta(seconds=2)
        assert example.worker.run_one() is None
        assert (
            client.post(_OPTIMIZE, headers=owner, json=payload).json()["status"]
            == "interrupted"
        )
        retrieved = client.get(
            f"{_REPORTS}/{job}/report", headers=owner, params={"project_id": project}
        )
        if finalized:
            assert retrieved.json() == expected
        else:
            assert retrieved.status_code == 404
        assert example.worker.run_one() is None
