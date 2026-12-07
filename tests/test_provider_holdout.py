"""Separately authorized held-out evaluation and the protected Research Playground."""

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agent_optimizer_lab.optimization.selection import SelectionPolicy
from agent_optimizer_lab.providers.catalog import RecordRef
from agent_optimizer_lab.providers.vault import ProviderError
from agent_optimizer_lab.service.provider_fixture import OPTIMIZATION_PROJECT
from agent_optimizer_lab.service.provider_holdout import HoldoutApproval, HoldoutDraft
from agent_optimizer_lab.service.research_assets import (
    DatasetDefinition,
    EvaluatorDefinition,
    ResearchAssets,
)
from agent_optimizer_lab.service.research_playground import (
    PlaygroundDraft,
    PlaygroundExecution,
)
from test_provider_optimization import BLANK, Fixture, draft, run

HELD_OUT_SECRET = "held-out-private-marker"


def publish(fixture: Fixture, asset: str, cases: list[dict[str, Any]]) -> RecordRef:
    assets = ResearchAssets(fixture.path)
    dataset = DatasetDefinition.model_validate({"title": "Held-out", "cases": cases})
    edit = assets.save(OPTIMIZATION_PROJECT, "datasets", asset, 0, dataset).edit
    return assets.publish(OPTIMIZATION_PROJECT, "datasets", asset, edit).ref


def evaluator(fixture: Fixture) -> RecordRef:
    assets = ResearchAssets(fixture.path)
    published = assets.revisions(OPTIMIZATION_PROJECT, "evaluators", "exact")
    if published:
        return published[0].ref
    definition = EvaluatorDefinition(title="Exact answer", method="exact-match")
    edit = assets.save(OPTIMIZATION_PROJECT, "evaluators", "exact", 0, definition).edit
    return assets.publish(OPTIMIZATION_PROJECT, "evaluators", "exact", edit).ref


def held_out_cases(expected: str = "fixture", count: int = 3) -> list[dict[str, Any]]:
    return [
        {
            "case_id": f"held-{number}",
            "split": "evaluation",
            "input": f"{HELD_OUT_SECRET} question {number}",
            "expected": {"answer": expected},
        }
        for number in range(1, count + 1)
    ] + [
        {
            "case_id": "unused-development",
            "split": "development",
            "input": "Unrelated development input",
            "expected": {"answer": "fixture"},
        }
    ]


def optimized(tmp_path: Path, **changes: Any):
    fixture = Fixture(tmp_path, **changes)
    value = draft(
        limits={"max_iterations": 1, "candidates_per_iteration": 1, "max_candidates": 1}
    )
    approval, report = run(fixture.host, value)
    assert report.recommendation == "recommend"
    return fixture, value, approval, report


def holdout(
    fixture: Fixture,
    report,
    dataset: RecordRef,
    **changes: Any,
) -> HoldoutDraft:
    return HoldoutDraft(
        **{
            "evaluation_id": "held-out-evaluation",
            "project_id": OPTIMIZATION_PROJECT,
            "optimization_id": "fictional-optimization",
            "candidate_id": report.recommended_candidate_id,
            "dataset": dataset,
            "evaluator": evaluator(fixture),
            "max_requests": 20,
            "max_cost_usd": Decimal("1"),
            "deadline": datetime.now(UTC) + timedelta(minutes=20),
            **changes,
        }
    )


def execute(fixture: Fixture, value: HoldoutDraft, **changes: Any):
    service = fixture.host.holdouts
    prepared = service.preflight(value)
    service.freeze(value, prepared.plan_sha256)
    approval = HoldoutApproval(
        **{
            "approval_id": "separate-held-out-approval",
            "plan_sha256": prepared.plan_sha256,
            "max_requests": value.max_requests,
            "max_cost_usd": value.max_cost_usd,
            "expires_at": value.deadline,
            **changes,
        }
    )
    service.enqueue(OPTIMIZATION_PROJECT, value.evaluation_id, approval)
    job = fixture.host.worker.run_one()
    assert job is not None and job.status == "completed", job
    return prepared.plan, service.report(OPTIMIZATION_PROJECT, value.evaluation_id)


def test_independent_paired_evaluation_supports_recommendation(tmp_path: Path) -> None:
    fixture, value, _, optimization = optimized(tmp_path)
    generator_bodies = json.dumps(fixture.generations)
    calls = len(fixture.calls)
    dataset = publish(fixture, "independent", held_out_cases())
    plan, report = execute(fixture, holdout(fixture, optimization, dataset))
    assert report.outcome == "supported"
    assert report.source == "independent-held-out"
    assert report.independence == "first-use"
    assert report.baseline.quality == 0 and report.candidate.quality == 1
    assert report.candidate.coverage == 1 and report.baseline.coverage == 1
    assert (report.improvements, report.regressions, report.ties) == (3, 0, 0)
    assert report.quality_delta == 1
    assert report.promotion == "not-performed"
    assert "fixture-evidence-not-real-performance" in report.limitations
    assert plan.optimization_report_sha256 == optimization.digest
    assert plan.candidate.candidate_id == optimization.recommended_candidate_id
    # Paired, rotated arms; expected answers and case text never enter the plan.
    assert len(fixture.calls) == calls + 6
    assert HELD_OUT_SECRET not in plan.model_dump_json()
    assert '"expected"' not in plan.model_dump_json()
    # The generator never saw held-out cases, and held-out data cannot feed it.
    assert HELD_OUT_SECRET not in generator_bodies
    assert HELD_OUT_SECRET not in json.dumps(fixture.generations)
    restarted = fixture.make()
    assert (
        restarted.holdouts.recover(OPTIMIZATION_PROJECT, "held-out-evaluation")
        == report
    )
    # Held-out results never change the closed development optimization.
    assert (
        restarted.optimizations.recover(OPTIMIZATION_PROJECT, value.optimization_id)
        == optimization
    )


def test_held_out_rejection_and_reuse_are_reported(tmp_path: Path) -> None:
    fixture, _, _, optimization = optimized(tmp_path)
    dataset = publish(fixture, "unhelpful", held_out_cases(expected="other"))
    _, report = execute(fixture, holdout(fixture, optimization, dataset))
    assert report.outcome == "rejected"
    assert report.ties == 3
    assert report.reasons == ("selection-policy-not-met",)
    assert report.quality_delta == 0
    again = holdout(fixture, optimization, dataset, evaluation_id="second-held-out")
    prepared = fixture.host.holdouts.preflight(again)
    assert prepared.plan.independence == "dataset-previously-used"
    assert prepared.plan.prior_dataset_uses == 1


def test_uncertain_held_out_dispatch_is_inconclusive(tmp_path: Path) -> None:
    fixture, _, _, optimization = optimized(tmp_path)
    dataset = publish(fixture, "interrupted", held_out_cases())
    fixture.fail = lambda fields: HELD_OUT_SECRET in str(fields.get("input"))
    _, report = execute(fixture, holdout(fixture, optimization, dataset))
    assert report.outcome == "inconclusive"
    assert report.reasons == ("held-out-evidence-incomplete",)
    assert report.observations[0].status == "uncertain"
    assert len(report.observations) == 1


def test_held_out_requires_independent_cases_and_recommendation(tmp_path: Path) -> None:
    fixture, _, approval, optimization = optimized(tmp_path)
    leaked = held_out_cases()
    leaked[0]["input"] = "Fictional development question 1"
    dataset = publish(fixture, "leaked", leaked)
    with pytest.raises(ProviderError, match="not-independent"):
        fixture.host.holdouts.preflight(holdout(fixture, optimization, dataset))
    clean = publish(fixture, "clean", held_out_cases())
    with pytest.raises(ProviderError, match="recommended-candidate"):
        fixture.host.holdouts.preflight(
            holdout(fixture, optimization, clean, candidate_id="cand-1-1-000000000000")
        )
    no_evaluation = publish(
        fixture,
        "development-only",
        [{"case_id": "x", "split": "development", "input": "y", "expected": "z"}],
    )
    with pytest.raises(ProviderError, match="case-limit"):
        fixture.host.holdouts.preflight(holdout(fixture, optimization, no_evaluation))
    value = holdout(fixture, optimization, clean)
    prepared = fixture.host.holdouts.preflight(value)
    fixture.host.holdouts.freeze(value, prepared.plan_sha256)
    base = {
        "plan_sha256": prepared.plan_sha256,
        "max_requests": 20,
        "max_cost_usd": Decimal("1"),
        "expires_at": value.deadline,
    }
    with pytest.raises(ProviderError, match="separate-authorization"):
        fixture.host.holdouts.enqueue(
            OPTIMIZATION_PROJECT,
            value.evaluation_id,
            HoldoutApproval(approval_id=approval.approval_id, **base),
        )
    for change in (
        {"max_cost_usd": prepared.plan.reservation_usd - Decimal("0.000001")},
        {"max_requests": 5},
        {"expires_at": datetime.now(UTC) + timedelta(hours=2)},
    ):
        with pytest.raises(ProviderError, match="approval-mismatch"):
            fixture.host.holdouts.enqueue(
                OPTIMIZATION_PROJECT,
                value.evaluation_id,
                HoldoutApproval(approval_id="held-out", **{**base, **change}),
            )


def test_preserved_baseline_cannot_be_held_out_evaluated(tmp_path: Path) -> None:
    fixture = Fixture(
        tmp_path,
        lambda document: {
            **BLANK,
            "operation": "revise-instructions",
            "system_prompt": "Answer every fictional question as one JSON object.",
            "rationale": "Neutral.",
        },
    )
    value = draft(
        limits={
            "max_iterations": 1,
            "candidates_per_iteration": 1,
            "max_candidates": 1,
        },
        selection=SelectionPolicy(
            profile="quality-first", min_quality=0, min_reliability=1
        ),
    )
    _, report = run(fixture.host, value)
    assert report.recommendation == "preserve-baseline"
    dataset = publish(fixture, "independent", held_out_cases())
    candidate = report.candidates[0].candidate.candidate_id
    with pytest.raises(ProviderError, match="recommended-candidate"):
        fixture.host.holdouts.preflight(
            holdout(fixture, report, dataset, candidate_id=candidate)
        )


def playground_draft(report, **changes: Any) -> PlaygroundDraft:
    return PlaygroundDraft(
        **{
            "project_id": OPTIMIZATION_PROJECT,
            "optimization_id": "fictional-optimization",
            "target": "candidate",
            "candidate_id": report.recommended_candidate_id,
            "request_id": "playground-1",
            "text": "Fictional playground input",
            "deadline": datetime.now(UTC) + timedelta(minutes=10),
            **changes,
        }
    )


def test_playground_requires_reviewed_confirmation_and_keeps_metadata_only(
    tmp_path: Path,
) -> None:
    fixture, _, _, optimization = optimized(tmp_path)
    playground = fixture.host.playground
    value = playground_draft(optimization)
    preview = playground.preview(value)
    assert preview.strategy.version == "research-candidate"
    assert preview.runtime_promotion == "not-available"
    assert "fixture" in preview.system_prompt
    calls = len(fixture.calls)
    with pytest.raises(ProviderError, match="preview-changed"):
        playground.execute(
            PlaygroundExecution(
                draft=value.model_copy(update={"text": "Other input"}),
                preview_sha256=preview.preview_sha256,
                confirm_execution=True,
                max_cost_usd=Decimal("1"),
            )
        )
    with pytest.raises(ProviderError, match="over-limit"):
        playground.execute(
            PlaygroundExecution(
                draft=value,
                preview_sha256=preview.preview_sha256,
                confirm_execution=True,
                max_cost_usd=preview.reservation_usd - Decimal("0.000001"),
            )
        )
    assert len(fixture.calls) == calls
    result = playground.execute(
        PlaygroundExecution(
            draft=value,
            preview_sha256=preview.preview_sha256,
            confirm_execution=True,
            max_cost_usd=preview.reservation_usd,
        )
    )
    assert result.output == {"answer": "fixture"}
    assert result.receipt.observation.status == "executed"
    assert result.receipt.observation.cost_usd is not None
    assert '"answer"' not in result.receipt.model_dump_json()
    with fixture.host.providers.transaction() as db:
        stored = db.execute("SELECT payload FROM research_playground").fetchall()
    assert stored and all('"answer"' not in row[0] for row in stored)
    replay = playground.execute(
        PlaygroundExecution(
            draft=value,
            preview_sha256=preview.preview_sha256,
            confirm_execution=True,
            max_cost_usd=preview.reservation_usd,
        )
    )
    assert replay.replayed and replay.output is None
    assert replay.receipt_sha256 == result.receipt_sha256
    assert len(fixture.calls) == calls + 1
    baseline = playground.preview(
        playground_draft(
            optimization, target="baseline", candidate_id=None, request_id="b"
        )
    )
    assert baseline.strategy.strategy_id == "standard"
    with pytest.raises(ValueError):
        playground_draft(optimization, target="candidate", candidate_id=None)
    with pytest.raises(ProviderError, match="candidate-unavailable"):
        playground.preview(playground_draft(optimization, candidate_id="cand-unknown"))
    assert (
        fixture.host.registry.get_strategy(OPTIMIZATION_PROJECT, 1, preview.strategy)
        is None
    )
    assert len(playground.receipts(OPTIMIZATION_PROJECT)) == 1


def test_held_out_and_playground_api_roles(tmp_path: Path) -> None:
    from api_auth import _headers, _token

    fixture, _, _, optimization = optimized(tmp_path)
    dataset = publish(fixture, "independent", held_out_cases())
    value = holdout(fixture, optimization, dataset)
    with TestClient(fixture.host.app(), base_url="https://testserver") as client:
        owner = _headers(_token(fixture.host, "owner", OPTIMIZATION_PROJECT))
        operator = _headers(
            _token(fixture.host, "operator", OPTIMIZATION_PROJECT, role="operator")
        )
        body = value.model_dump(mode="json")
        prepared = client.post(
            "/v1/provider-holdouts/preflight", json=body, headers=operator
        )
        assert prepared.status_code == 200, prepared.text
        digest = prepared.json()["plan_sha256"]
        freeze = {"draft": body, "plan_sha256": digest}
        assert (
            client.post(
                "/v1/provider-holdouts/freeze", json=freeze, headers=operator
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/v1/provider-holdouts/freeze", json=freeze, headers=owner
            ).status_code
            == 200
        )
        approval = {
            "approval_id": "api-held-out",
            "plan_sha256": digest,
            "max_requests": 20,
            "max_cost_usd": "1",
            "expires_at": value.deadline.isoformat(),
        }
        url = "/v1/provider-holdouts/held-out-evaluation"
        params = {"project_id": OPTIMIZATION_PROJECT}
        assert (
            client.post(
                url + "/approve", params=params, json=approval, headers=operator
            ).status_code
            == 403
        )
        assert (
            client.post(
                url + "/approve", params=params, json=approval, headers=owner
            ).status_code
            == 202
        )
        assert fixture.host.worker.run_one() is not None
        report = client.get(url + "/report", params=params, headers=operator).json()
        assert report["outcome"] == "supported"
        play = playground_draft(optimization).model_dump(mode="json")
        preview = client.post(
            "/v1/research-playground/preview", json=play, headers=operator
        )
        assert preview.status_code == 200
        execution = {
            "draft": play,
            "preview_sha256": preview.json()["preview_sha256"],
            "confirm_execution": True,
            "max_cost_usd": preview.json()["reservation_usd"],
        }
        assert (
            client.post(
                "/v1/research-playground/execute", json=execution, headers=operator
            ).status_code
            == 403
        )
        unconfirmed = {**execution, "confirm_execution": False}
        assert (
            client.post(
                "/v1/research-playground/execute", json=unconfirmed, headers=owner
            ).status_code
            == 422
        )
        executed = client.post(
            "/v1/research-playground/execute", json=execution, headers=owner
        )
        assert executed.status_code == 200 and executed.json()["output"] == {
            "answer": "fixture"
        }


def test_diagnosis_reports_held_out_instead_of_requesting_it(tmp_path: Path) -> None:
    from api_auth import _headers, _token

    fixture, value, _, optimization = optimized(tmp_path)
    url = f"/v1/provider-optimizations/{value.optimization_id}/diagnosis"
    params = {"project_id": OPTIMIZATION_PROJECT}
    with TestClient(fixture.host.app(), base_url="https://testserver") as client:
        reader = _headers(_token(fixture.host, "owner", OPTIMIZATION_PROJECT))
        before = client.get(url, params=params, headers=reader).json()
        assert before["outcome"] == "recommended-awaiting-held-out"
        assert "held_out" not in before
        assert (
            "Approve a separate held-out evaluation of the candidate."
            in (before["next_steps"])
        )
        dataset = publish(fixture, "independent", held_out_cases())
        _, reported = execute(fixture, holdout(fixture, optimization, dataset))
        after = client.get(url, params=params, headers=reader).json()
        assert after["outcome"] == "recommended-held-out-reported"
        # Measured arm metrics come from the same verified held-out report, so a
        # summary can state what changed rather than only the policy outcome.
        assert after["held_out"] == [
            {
                "evaluation_id": "held-out-evaluation",
                "candidate_id": optimization.recommended_candidate_id,
                "outcome": "supported",
                "independence": "first-use",
                "baseline_quality": reported.baseline.quality,
                "candidate_quality": reported.candidate.quality,
                "baseline_total_tokens": reported.baseline.total_tokens,
                "candidate_total_tokens": reported.candidate.total_tokens,
            }
        ]
        assert not any("Approve a separate" in step for step in after["next_steps"])
        assert any(
            "held-out-evaluation reported supported on first use" in step
            and "would not be independent" in step
            for step in after["next_steps"]
        )
        # The development report and its digest are unchanged by held-out results.
        assert after["report_sha256"] == before["report_sha256"] == optimization.digest
        # A second run on the same dataset is disclosed as not independent.
        execute(
            fixture,
            holdout(fixture, optimization, dataset, evaluation_id="held-out-again"),
            approval_id="second-held-out-approval",
        )
        again = client.get(url, params=params, headers=reader).json()
        assert [item["independence"] for item in again["held_out"]] == [
            "dataset-previously-used",
            "first-use",
        ]
        assert any("so it is not independent" in step for step in again["next_steps"])
