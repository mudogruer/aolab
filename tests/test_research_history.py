"""The derived research history: verified reads only, never stored or zero-filled."""

import sqlite3
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agent_optimizer_lab.service.provider_fixture import OPTIMIZATION_PROJECT
from agent_optimizer_lab.service.research_history import held_out_status
from api_auth import _headers, _token
from test_provider_holdout import execute, held_out_cases, holdout, optimized, publish

URL = "/v1/research-history"


def _digests(path: Path) -> list[tuple[str, str, str | None]]:
    with sqlite3.connect(path) as db:
        return [
            *db.execute(
                "SELECT 'optimization', optimization_id, report_sha256 "
                "FROM provider_optimizations ORDER BY optimization_id"
            ),
            *db.execute(
                "SELECT 'held-out', evaluation_id, report_sha256 "
                "FROM provider_holdouts ORDER BY evaluation_id"
            ),
        ]


def _history(client: TestClient, headers: dict[str, str], project: str) -> Any:
    return client.get(
        URL, params={"project_id": project, "project_version": 1}, headers=headers
    )


def test_history_lists_optimization_and_held_out_from_verified_reports(
    tmp_path: Path,
) -> None:
    fixture, value, _, optimization = optimized(tmp_path)
    dataset = publish(fixture, "independent", held_out_cases())
    _, held = execute(fixture, holdout(fixture, optimization, dataset))
    # A second held-out plan, frozen but never approved: no job, no report.
    pending = holdout(fixture, optimization, dataset, evaluation_id="pending-held-out")
    prepared = fixture.host.holdouts.preflight(pending)
    fixture.host.holdouts.freeze(pending, prepared.plan_sha256)
    before = _digests(fixture.path)

    with TestClient(fixture.host.app(), base_url="https://testserver") as client:
        reader = _headers(
            _token(fixture.host, "reader", OPTIMIZATION_PROJECT, role="research")
        )
        response = _history(client, reader, OPTIMIZATION_PROJECT)
        assert response.status_code == 200, response.text
        items = response.json()["items"]
        diagnosis = client.get(
            f"/v1/provider-optimizations/{value.optimization_id}/diagnosis",
            params={"project_id": OPTIMIZATION_PROJECT},
            headers=reader,
        ).json()

    # Derived on request only: no stored report or digest changed.
    assert _digests(fixture.path) == before
    by_id = {item["record_id"]: item for item in items}
    assert [item["record_id"] for item in items] == [
        "pending-held-out",
        "held-out-evaluation",
        value.optimization_id,
    ]

    entry = by_id[value.optimization_id]
    assert entry["kind"] == "optimization"
    assert entry["status"] == "completed"
    assert entry["report_available"] is True and entry["integrity"] == "verified"
    assert entry["evidence"] == optimization.evidence
    assert entry["outcome"] == "recommend"
    # Held-out aware, exactly as the diagnosis endpoint computes it.
    assert entry["diagnosis_outcome"] == diagnosis["outcome"]
    assert entry["diagnosis_outcome"] == "recommended-held-out-reported"
    assert entry["held_out_status"] == "reported"
    assert entry["split"] == "development"
    assert entry["suite"] == value.suite.model_dump(mode="json")
    assert entry["candidate_id"] == optimization.recommended_candidate_id
    assert entry["candidate_basis"] == "recommended"
    assert entry["requests"] == optimization.usage.requests
    assert entry["model_calls"] == optimization.usage.model_calls
    assert Decimal(entry["accounted_cost_usd"]) == (
        optimization.usage.accounted_cost_usd
    )
    assert entry["uncertain_usd"] is None
    generations = [row.generation.observation for row in optimization.candidates]
    assert entry["generation"]["requests"] == len(generations) == 1
    assert Decimal(entry["generation"]["cost_usd"]) == generations[0].cost_usd
    assert entry["generation"]["total_tokens"] == generations[0].total_tokens
    assert entry["baseline"]["quality"] == optimization.baseline.quality
    assert entry["baseline"]["cases_planned"] == optimization.baseline.planned
    assert entry["candidate"]["quality"] == 1
    roles = {row["role"]: row for row in entry["strategies"]}
    assert set(roles) == {"baseline", "generator"}
    assert roles["baseline"]["strategy_id"] == value.baseline.strategy_id
    assert (roles["baseline"]["provider_id"], roles["baseline"]["model_id"]) == (
        "openai",
        "sample-001",
    )

    entry = by_id["held-out-evaluation"]
    assert entry["kind"] == "held-out" and entry["status"] == "completed"
    assert entry["integrity"] == "verified"
    assert entry["outcome"] == held.outcome == "supported"
    assert entry["evidence"] == held.evidence
    assert entry["split"] == "evaluation" and entry["suite"] is None
    assert entry["dataset"] == dataset.model_dump(mode="json")
    assert entry["related_optimization_id"] == value.optimization_id
    assert entry["candidate_id"] == optimization.recommended_candidate_id
    assert entry["diagnosis_outcome"] is None
    # Only its own six paired requests; never added to the optimization's.
    assert entry["requests"] == len(held.observations) == 6
    assert entry["model_calls"] is None
    assert entry["baseline"]["quality"] == 0 and entry["candidate"]["quality"] == 1
    assert entry["candidate"]["cases_planned"] == held.candidate.planned
    candidate = next(row for row in entry["strategies"] if row["role"] == "candidate")
    assert candidate["strategy_id"] == optimization.recommended_candidate_id
    assert candidate["model_id"] == "sample-001"

    entry = by_id["pending-held-out"]
    assert entry["status"] == "awaiting-approval"
    assert entry["created_at"] is None
    assert entry["report_available"] is False and entry["integrity"] == "unavailable"
    # Missing usage is null, never zero.
    for name in ("outcome", "requests", "measured_cost_usd", "baseline", "candidate"):
        assert entry[name] is None


def test_history_reports_integrity_failure_without_raising(tmp_path: Path) -> None:
    fixture, value, _, optimization = optimized(tmp_path)
    dataset = publish(fixture, "independent", held_out_cases())
    execute(fixture, holdout(fixture, optimization, dataset))
    with sqlite3.connect(fixture.path) as db:
        db.execute(
            "UPDATE provider_holdouts SET report = replace(report, "
            "'\"supported\"', '\"rejected\"')"
        )
    with TestClient(fixture.host.app(), base_url="https://testserver") as client:
        owner = _headers(_token(fixture.host, "owner", OPTIMIZATION_PROJECT))
        response = _history(client, owner, OPTIMIZATION_PROJECT)
    assert response.status_code == 200, response.text
    by_id = {item["record_id"]: item for item in response.json()["items"]}
    held = by_id["held-out-evaluation"]
    assert held["integrity"] == "failed" and held["report_available"] is False
    assert held["outcome"] is None and held["requests"] is None
    # The optimization's own report still verifies; its held-out-aware
    # diagnosis cannot be computed from a failed held-out record.
    entry = by_id[value.optimization_id]
    assert entry["integrity"] == "verified" and entry["outcome"] == "recommend"
    assert entry["diagnosis_outcome"] is None


def test_history_scope_empty_project_unknown_project_and_forbidden(
    tmp_path: Path,
) -> None:
    fixture, _, _, _ = optimized(tmp_path)
    project = fixture.host.registry.get_project(OPTIMIZATION_PROJECT, 1)
    assert project is not None
    fixture.host.registry.register_project(
        project.model_copy(update={"project_id": "empty-project"})
    )
    with TestClient(fixture.host.app(), base_url="https://testserver") as client:
        owner = _headers(
            _token(fixture.host, "owner", OPTIMIZATION_PROJECT, "empty-project")
        )
        empty = _history(client, owner, "empty-project")
        assert empty.status_code == 200 and empty.json() == {"items": []}
        unknown = _history(client, owner, "missing-project")
        assert unknown.status_code == 403
        missing = _headers(_token(fixture.host, "owner-2", "missing-project"))
        unknown = _history(client, missing, "missing-project")
        assert unknown.status_code == 404
        assert unknown.json()["code"] == "project-not-found"
        other = _headers(
            _token(fixture.host, "other", "empty-project", role="research")
        )
        refused = _history(client, other, OPTIMIZATION_PROJECT)
        assert refused.status_code == 403
        assert refused.json()["code"] == "project-forbidden"
        assert client.get(URL, params={"project_id": "empty-project"}).status_code == (
            401
        )


def test_history_lists_a_study_with_its_report_outcome(tmp_path: Path) -> None:
    from test_provider_runtime import _echo_provider, _study_approval, _study_fixture

    host, _, draft = _study_fixture(tmp_path, _echo_provider)
    project = draft.scope.project_id
    host.studies.enqueue(project, draft.study_id, _study_approval(host, draft))
    assert host.worker.run_one() is not None
    report = host.studies.report(project, draft.study_id)
    with TestClient(host.app(), base_url="https://testserver") as client:
        reader = _headers(_token(host, "reader", project, role="research"))
        response = _history(client, reader, project)
    assert response.status_code == 200, response.text
    (entry,) = response.json()["items"]
    assert entry["kind"] == "study" and entry["record_id"] == draft.study_id
    assert entry["status"] == "completed" and entry["integrity"] == "verified"
    assert entry["outcome"] == report.view().effective_outcome
    assert entry["split"] == "development"
    assert entry["suite"] == draft.suite.model_dump(mode="json")
    # Studies record no evidence label, so none is invented.
    assert entry["evidence"] is None
    assert entry["requests"] == len(report.observations)
    assert entry["model_calls"] is None and entry["generation"] is None
    assert [row["role"] for row in entry["strategies"]] == ["baseline", "candidate"]
    assert entry["baseline"]["quality"] == report.arms[0].quality
    assert entry["candidate"]["cases_evaluated"] == report.arms[1].evaluated
    assert entry["baseline"]["reliability"] is None


@pytest.mark.parametrize(
    ("recommendation", "reported", "expected"),
    [
        ("recommend", False, "awaiting"),
        ("recommend", True, "reported"),
        # No eligible candidate: never shown as a pending held-out step.
        ("abstain", False, "not-applicable"),
        ("preserve-baseline", False, "not-applicable"),
        ("abstain", True, "not-applicable"),
    ],
)
def test_held_out_status_is_pending_only_for_a_recommended_candidate(
    recommendation: str, reported: bool, expected: str
) -> None:
    assert held_out_status(recommendation, reported) == expected
