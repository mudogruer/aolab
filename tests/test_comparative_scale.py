"""Synthetic Stage A pilot and opt-in acceptance of the Stage B holdout schedule."""

import json
import os
from collections import Counter
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from agent_optimizer_lab.control import input_digest
from agent_optimizer_lab.providers.vault import CredentialVault, ProviderError
from agent_optimizer_lab.runtime.registry import StrategyRef
from agent_optimizer_lab.service import comparative
from agent_optimizer_lab.service.comparative import (
    ComparisonApproval,
    ComparisonSubmission,
    FreezeComparison,
)
from agent_optimizer_lab.service.host import make_host
from agent_optimizer_lab.service.provider_fixture import (
    OPTIMIZATION_PROJECT,
    OPTIMIZATION_SCOPE,
    configure_optimization,
    optimization_reply,
    optimization_suite,
)
from agent_optimizer_lab.service.provider_studies import (
    DevelopmentSuite,
    StudyApproval,
    StudyDraft,
)
from test_provider_optimization import draft, run


@pytest.mark.parametrize(
    "stage_a",
    [
        pytest.param(True, id="stage-a"),
        pytest.param(
            False,
            id="stage-b",
            marks=pytest.mark.skipif(
                os.environ.get("AOLAB_SCALE_TEST") != "1", reason="opt-in 4,620 calls"
            ),
        ),
    ],
)
def test_frozen_comparative_schedule(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage_a: bool,
) -> None:
    pytest.importorskip("gepa")
    labels = [f"label-{number:02}" for number in range(6 if stage_a else 77)]
    suite = optimization_suite()
    if stage_a:
        suite = DevelopmentSuite.model_validate(
            {
                "ref": suite.ref,
                "scope": suite.scope,
                "cases": [
                    {
                        "case_id": f"dev-{index + 1}",
                        "text": f"Synthetic development {label} item {index}",
                        "expected_answer": label,
                    }
                    for index, label in enumerate(labels * 2)
                ],
            }
        )
    evaluations = len(suite.cases) * (4 if stage_a else 2)
    slots = 3 if stage_a else 1
    heldout_per_label = 2 if stage_a else 10
    holdout_requests = 6 * len(labels) * heldout_per_label
    deadline = datetime.now(UTC) + timedelta(minutes=59)
    seen: list[tuple[str, str]] = []
    dispatched = 0
    native_dispatches = 0

    def transport(kind, method, path, body, key, timeout):
        nonlocal dispatched
        dispatched += 1
        fields = json.loads(body)
        reply = optimization_reply(body)
        text = fields["input"]
        if text.startswith("Synthetic scale "):
            label = text.split()[2]
            reply["output"][0]["content"][0]["text"] = json.dumps({"answer": label})
            seen.append((text, fields["instructions"]))
        elif (
            text.startswith("Synthetic development ")
            and "fixture" in fields["instructions"]
        ):
            reply["output"][0]["content"][0]["text"] = json.dumps(
                {"answer": text.split()[2]}
            )
        return reply

    def host():
        return make_host(
            tmp_path / "scale.sqlite3",
            vault=CredentialVault(b"x" * 32),
            inference_transport=transport,
            suites=(suite,),
            allow_research=True,
            fixture=True,
        )

    initial = host()
    configure_optimization(
        initial,
        suite,
        request_limit=297 if stage_a else 5000,
        project_cost=Decimal("1000"),
        connection_cost=Decimal("1000"),
    )
    if stage_a:
        reference = StudyDraft(
            study_id="stage-a-references",
            suite=suite.ref,
            scope=OPTIMIZATION_SCOPE,
            hypothesis="Verify fixture reference admission under the Stage A deadline.",
            baseline=StrategyRef(strategy_id="standard", version="v1"),
            candidates=(StrategyRef(strategy_id="concise", version="v1"),),
            max_requests=24,
            max_cost_usd="1",
            deadline=deadline,
            minimum_improvement=0,
            selection=draft().selection,
        )
        prepared = initial.studies.preflight(reference)
        assert len(prepared.plan.attempts) == 24
        initial.studies.freeze(reference, prepared.plan_sha256)
        initial.studies.enqueue(
            OPTIMIZATION_PROJECT,
            reference.study_id,
            StudyApproval(
                approval_id="stage-a-reference-approval",
                plan_sha256=prepared.plan_sha256,
                max_requests=24,
                max_cost_usd=prepared.plan.reservation_usd,
                expires_at=deadline,
            ),
        )
        reference_job = initial.worker.run_one()
        assert reference_job is not None and reference_job.status == "completed", (
            reference_job
        )
        assert dispatched == 24

    limits = {
        "max_iterations": 1,
        "candidates_per_iteration": slots,
        "max_candidates": slots,
    }
    methods = ["baseline", "manual", "single-round", "random", "gepa", "aolab"]
    arms = []
    baseline = None
    for method in methods:
        arm = {
            "arm_id": method,
            "method": method,
            "method_version": "scale-v1",
            "run_id": method,
            "system_prompt": "Answer briefly as JSON." if method == "manual" else None,
            "selection_sha256": input_digest(method),
            "search_budget": {},
            "search_used": {},
        }
        if method not in {"baseline", "manual"}:
            phase = {
                "generation_calls": slots if method in {"single-round", "aolab"} else 0,
                "reflection_calls": slots if method == "gepa" else 0,
                "evaluation_calls": evaluations,
            }
            requests = sum(phase.values())
            settings = {}
            if method == "random":
                settings["prompt_space"] = {
                    "seed": 2,
                    "prompts": ["Answer fixture as JSON."],
                }
                if stage_a:
                    settings["prompt_space"]["prompts"] += [
                        "Reply fixture.",
                        "Write fixture.",
                    ]
            if method == "gepa":
                split = 8 if stage_a else 2
                settings["gepa"] = {
                    "seed": 7,
                    "training_case_ids": [case.case_id for case in suite.cases[:split]],
                    "validation_case_ids": [
                        case.case_id for case in suite.cases[split:]
                    ],
                    "max_metric_calls": 64 if stage_a else 10,
                }
            optimization = draft(
                optimization_id="scale-" + method,
                generation_mode="iterative" if method == "aolab" else method,
                phase_limits=phase,
                limits={
                    **limits,
                    "max_requests": requests,
                    "max_model_calls": requests,
                    "max_wall_seconds": 3600,
                },
                suite=suite.ref,
                deadline=deadline,
                allowed_operations=("revise-instructions",),
                **settings,
            )
            baseline = optimization.baseline
            _, optimized = run(initial, optimization)
            consumed = optimized.search_consumption
            assert consumed is not None
            assert (
                consumed.approved_requests == consumed.approved_model_calls == requests
            )
            assert consumed.unsettled_cost_requests == 0
            native_dispatches += consumed.dispatched_requests
            arm.update(
                run_id=optimization.optimization_id,
                selection_sha256=optimized.digest,
                native_run=True,
                search_budget=phase,
            )
            if optimization.prompt_space is not None:
                arm.update(
                    random_seed=optimization.prompt_space.seed,
                    search_space_sha256=input_digest(
                        optimization.prompt_space.model_dump(mode="json")
                    ),
                )
            if optimization.gepa is not None:
                assert optimized.gepa_selection is not None
                arm["method_version"] = optimization.gepa.version
        arms.append(arm)
    submission = ComparisonSubmission.model_validate(
        {
            "draft": {
                "comparison_id": "scale",
                "experiment": {"identity": "scale", "revision": 1},
                "scope": OPTIMIZATION_SCOPE,
                "baseline": baseline,
                "development_suite": suite.ref,
                "search_budget_basis": "evaluation-count",
                "finalists": arms,
                "labels": labels,
                "seed": 42,
                "max_requests": holdout_requests,
                "batch_cases": 5 if stage_a else 20,
                "max_cost_usd": "1000",
                "deadline": deadline,
            },
            "held_out": {
                "title": "Synthetic scale",
                "cases": [
                    {
                        "case_id": f"{label}-{number}",
                        "split": "evaluation",
                        "input": f"Synthetic scale {label} item {number}",
                        "expected": label,
                    }
                    for label in labels
                    for number in range(heldout_per_label)
                ],
            },
        }
    )
    plan = initial.comparisons.preflight(submission)
    assert plan == initial.comparisons.preflight(submission)
    batches = 3 if stage_a else 39
    first_batch = 30 if stage_a else 120
    assert plan.planned == holdout_requests and plan.planned_batches == batches
    initial.comparisons.freeze(
        FreezeComparison(
            draft=submission.draft,
            held_out=submission.held_out,
            plan_sha256=plan.plan_sha256,
        )
    )
    approval = ComparisonApproval(
        approval_id="scale-holdout",
        plan_sha256=plan.plan_sha256,
        max_requests=holdout_requests,
        max_cost_usd=plan.reservation_usd,
        expires_at=deadline,
    )
    with pytest.raises(ProviderError, match="comparison-approval-mismatch"):
        initial.comparisons.enqueue(
            OPTIMIZATION_PROJECT,
            "scale",
            approval.model_copy(update={"max_requests": holdout_requests - 1}),
        )
    initial.comparisons.enqueue(OPTIMIZATION_PROJECT, "scale", approval)
    original = comparative.dispatch_research

    class WorkerLost(BaseException):
        pass

    def interrupt(*args, **kwargs):
        if len(seen) == first_batch:
            raise WorkerLost("interrupted between batches")
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(comparative, "dispatch_research", interrupt)
        with pytest.raises(WorkerLost, match="between batches"):
            initial.worker.run_one()
    first = initial.comparisons.progress(OPTIMIZATION_PROJECT, "scale")
    assert (first.observed, first.settled_batches) == (first_batch, 1)
    claimed = initial.jobs.get(OPTIMIZATION_PROJECT, "scale")
    assert claimed is not None and claimed.status == "running"
    assert claimed.lease_expires_at is not None
    with monkeypatch.context() as patch:
        patch.setattr(
            initial.jobs,
            "_now",
            lambda: claimed.lease_expires_at + timedelta(seconds=1),
        )
        assert initial.jobs.expire() == 1
    reopened = host()
    assert reopened.jobs.get(OPTIMIZATION_PROJECT, "scale").status == "interrupted"
    assert (
        reopened.comparisons.enqueue(OPTIMIZATION_PROJECT, "scale", approval).status
        == "queued"
    )
    completed = reopened.worker.run_one()
    assert completed is not None and completed.status == "completed", completed
    report = reopened.comparisons.report(OPTIMIZATION_PROJECT, "scale")
    assert datetime.now(UTC) < deadline
    assert report.complete and len(report.observations) == len(seen) == holdout_requests
    assert dispatched == (24 if stage_a else 0) + native_dispatches + holdout_requests
    if stage_a:
        assert dispatched <= 297
    assert set(Counter(text for text, _ in seen).values()) == {6}
    assert (
        len({row.observation.receipt.request_id for row in report.observations})
        == holdout_requests
    )
    assert sum(arm.origin == "managed-optimizer" for arm in report.arms) == 4
    assert (
        report.ledger_usage.requests_used
        == report.ledger_usage.model_calls
        == holdout_requests
    )
    per_arm = len(labels) * heldout_per_label
    assert all(arm.settled == per_arm and arm.macro_f1 == 1 for arm in report.arms)
    assert all(
        arm.optimization_overhead_usd is not None
        for arm in report.arms
        if arm.origin == "managed-optimizer"
    )
    order = [row.arm_id for row in report.observations[:12]]
    assert order[1:6] + order[:1] == order[6:]
    assert len({row.case_id for row in report.observations}) == per_arm
    assert all(pair.pairs == per_arm for pair in report.paired)
    assert (
        reopened.comparisons.progress(OPTIMIZATION_PROJECT, "scale").settled_batches
        == batches
    )
    assert (
        report.digest
        == reopened.comparisons.report(OPTIMIZATION_PROJECT, "scale").digest
    )
