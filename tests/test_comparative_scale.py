"""Opt-in acceptance of the full 77-label, 4,620-attempt frozen schedule."""

import json
import os
from collections import Counter
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from agent_optimizer_lab.control import input_digest
from agent_optimizer_lab.providers.vault import CredentialVault, ProviderError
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
from test_provider_optimization import draft, run


@pytest.mark.skipif(
    os.environ.get("AOLAB_SCALE_TEST") != "1", reason="opt-in 4,620 calls"
)
def test_full_comparative_scale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[str, str]] = []

    def transport(kind, method, path, body, key, timeout):
        fields = json.loads(body)
        reply = optimization_reply(body)
        text = fields["input"]
        if text.startswith("Synthetic scale "):
            label = text.split()[2]
            reply["output"][0]["content"][0]["text"] = json.dumps({"answer": label})
            seen.append((text, fields["instructions"]))
        return reply

    def host():
        return make_host(
            tmp_path / "scale.sqlite3",
            vault=CredentialVault(b"x" * 32),
            inference_transport=transport,
            suites=(optimization_suite(),),
            allow_research=True,
            fixture=True,
        )

    initial = host()
    configure_optimization(
        initial,
        request_limit=5000,
        project_cost=Decimal("1000"),
        connection_cost=Decimal("1000"),
    )
    pytest.importorskip("gepa")
    limits = {"max_iterations": 1, "candidates_per_iteration": 1, "max_candidates": 1}
    methods = ["baseline", "manual", "single-round", "random", "gepa", "aolab"]
    arms = []
    baseline = None
    suite = optimization_suite().ref
    for method in methods:
        arm = {
            "arm_id": method,
            "method": method,
            "method_version": "scale-v1",
            "run_id": method,
            "system_prompt": "Scale manual" if method == "manual" else None,
            "selection_sha256": input_digest(method),
            "search_budget": {},
            "search_used": {},
        }
        if method not in {"baseline", "manual"}:
            phase = {
                "generation_calls": int(method in {"single-round", "aolab"}),
                "reflection_calls": int(method == "gepa"),
                "evaluation_calls": 6,
            }
            settings = {}
            if method == "random":
                settings["prompt_space"] = {
                    "seed": 2,
                    "prompts": ["Answer fixture as JSON."],
                }
            if method == "gepa":
                settings["gepa"] = {
                    "seed": 7,
                    "training_case_ids": ["dev-1", "dev-2"],
                    "validation_case_ids": ["dev-3"],
                    "max_metric_calls": 10,
                }
            optimization = draft(
                optimization_id="scale-" + method,
                generation_mode="iterative" if method == "aolab" else method,
                phase_limits=phase,
                limits=limits,
                allowed_operations=("revise-instructions",),
                **settings,
            )
            baseline = optimization.baseline
            _, optimized = run(initial, optimization)
            consumed = optimized.search_consumption
            assert consumed is not None
            arm.update(
                run_id=optimization.optimization_id,
                selection_sha256=optimized.digest,
                native_run=True,
                search_budget=phase,
                search_used={
                    "requests": optimized.usage.requests,
                    "model_calls": optimized.usage.model_calls,
                    "generation_calls": consumed.generation_calls,
                    "reflection_calls": consumed.reflection_calls,
                    "evaluation_calls": consumed.evaluation_calls,
                },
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
    labels = [f"label-{number:02}" for number in range(77)]
    deadline = datetime.now(UTC) + timedelta(minutes=45)
    submission = ComparisonSubmission.model_validate(
        {
            "draft": {
                "comparison_id": "scale",
                "experiment": {"identity": "scale", "revision": 1},
                "scope": OPTIMIZATION_SCOPE,
                "baseline": baseline,
                "development_suite": suite,
                "search_budget_basis": "evaluation-count",
                "finalists": arms,
                "labels": labels,
                "seed": 42,
                "max_requests": 4620,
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
                    for number in range(10)
                ],
            },
        }
    )
    plan = initial.comparisons.preflight(submission)
    assert plan == initial.comparisons.preflight(submission)
    assert plan.planned == 4620 and plan.planned_batches == 39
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
        max_requests=4620,
        max_cost_usd=plan.reservation_usd,
        expires_at=deadline,
    )
    with pytest.raises(ProviderError, match="comparison-approval-mismatch"):
        initial.comparisons.enqueue(
            OPTIMIZATION_PROJECT,
            "scale",
            approval.model_copy(update={"max_requests": 4619}),
        )
    initial.comparisons.enqueue(OPTIMIZATION_PROJECT, "scale", approval)
    original = comparative.dispatch_research

    class WorkerLost(BaseException):
        pass

    def interrupt(*args, **kwargs):
        if len(seen) == 120:
            raise WorkerLost("interrupted between batches")
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(comparative, "dispatch_research", interrupt)
        with pytest.raises(WorkerLost, match="between batches"):
            initial.worker.run_one()
    first = initial.comparisons.progress(OPTIMIZATION_PROJECT, "scale")
    assert (first.observed, first.settled_batches) == (120, 1)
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
    assert report.complete and len(report.observations) == len(seen) == 4620
    assert set(Counter(text for text, _ in seen).values()) == {6}
    assert (
        len({row.observation.receipt.request_id for row in report.observations}) == 4620
    )
    assert sum(arm.origin == "managed-optimizer" for arm in report.arms) == 4
    assert report.ledger_usage.requests_used == report.ledger_usage.model_calls == 4620
    assert all(arm.settled == 770 and arm.macro_f1 == 1 for arm in report.arms)
    order = [row.arm_id for row in report.observations[:12]]
    assert order[1:6] + order[:1] == order[6:]
    assert len({row.case_id for row in report.observations}) == 770
    assert all(pair.pairs == 770 for pair in report.paired)
    assert (
        reopened.comparisons.progress(OPTIMIZATION_PROJECT, "scale").settled_batches
        == 39
    )
    assert (
        report.digest
        == reopened.comparisons.report(OPTIMIZATION_PROJECT, "scale").digest
    )
