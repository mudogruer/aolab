import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agent_optimizer_lab.control import input_digest
from agent_optimizer_lab.providers.vault import CredentialVault, ProviderError
from agent_optimizer_lab.service.auth import ApiGrant
from agent_optimizer_lab.service.comparative import (
    ComparisonApproval,
    ComparisonSubmission,
    FreezeComparison,
    fingerprint,
    sample_prompts,
)
from agent_optimizer_lab.service.comparative_metrics import ComparisonReport
from agent_optimizer_lab.service.host import RuntimeHost, make_host
from agent_optimizer_lab.service.provider_fixture import (
    OPTIMIZATION_PROJECT,
    OPTIMIZATION_SCOPE,
    optimization_suite,
)
from test_provider_optimization import Fixture, draft, run


class ComparativeFixture(Fixture):
    winner: str

    def make(self) -> RuntimeHost:
        return make_host(
            self.path,
            vault=CredentialVault(b"x" * 32),
            inference_transport=self.transport,
            suites=(optimization_suite(),),
            allow_research=True,
            fixture=True,
        )

    def transport(self, kind, method, path, body, key, timeout) -> dict[str, Any]:
        reply = super().transport(kind, method, path, body, key, timeout)
        fields = json.loads(body)
        text = fields["input"]
        if not text.startswith("Private"):
            return reply
        prompt = fields["instructions"]
        chosen = (
            self.winner == "aolab" and "fixture" in prompt and "external" not in prompt
        ) or (self.winner == "manual" and prompt == "external manual")
        label = "second" if text.endswith("second") else "first"
        reply["output"][0]["content"][0]["text"] = json.dumps(
            {"answer": label if chosen else "untrusted-invalid-label"}
        )
        return reply


def _submission(
    fixture: ComparativeFixture, **optimization_changes: Any
) -> ComparisonSubmission:
    value = draft(
        allowed_operations=("revise-instructions", "compress-prompt"),
        **optimization_changes,
    )
    _, optimized = run(fixture.host, value)
    arms: list[dict[str, Any]] = [
        {
            "arm_id": method,
            "method": method,
            "method_version": "test-v1",
            "run_id": method + "-1",
            "system_prompt": "external " + method,
            "selection_sha256": input_digest(method),
            "search_budget": {},
            "search_used": {},
        }
        for method in ("manual", "single-round", "random")
    ]
    arms[2].update(
        system_prompt=sample_prompts(("external random", "alternate"), seed=3, count=1)[
            0
        ],
        random_seed=3,
        search_space_sha256=input_digest(["external random", "alternate"]),
    )
    for method in ("baseline", "aolab"):
        arms.append(
            {
                "arm_id": method,
                "method": method,
                "method_version": "test-v1",
                "run_id": value.optimization_id if method == "aolab" else "baseline-1",
                "selection_sha256": optimized.digest
                if method == "aolab"
                else input_digest(method),
                "search_budget": {},
                "search_used": {},
            }
        )
    return ComparisonSubmission.model_validate(
        {
            "draft": {
                "comparison_id": "paired-fixture",
                "experiment": {"identity": "experiment", "revision": 1},
                "scope": OPTIMIZATION_SCOPE,
                "baseline": value.baseline,
                "development_suite": value.suite,
                "finalists": arms,
                "labels": ["first", "second"],
                "seed": 42,
                "max_requests": 10,
                "max_cost_usd": "1",
                "deadline": datetime.now(UTC) + timedelta(minutes=5),
            },
            "held_out": {
                "title": "Synthetic private cases",
                "cases": [
                    {
                        "case_id": name,
                        "split": "evaluation",
                        "input": "Private " + name,
                        "expected": name,
                    }
                    for name in ("first", "second")
                ],
            },
        }
    )


def _accounting_submission(
    path: Path, *, timeout: bool = False
) -> tuple[ComparativeFixture, ComparisonSubmission]:
    def fail(fields):
        if (
            not timeout
            or "operation" not in fields["text"]["format"]["schema"]["properties"]
        ):
            return False
        return len(json.loads(fields["input"])["development_evidence"]) > 1

    fixture = ComparativeFixture(
        path,
        fail=fail,
        proposals=lambda _: {
            "operation": "revise-instructions",
            "system_prompt": "fixture",
            "max_output_tokens": 0,
            "reasoning_effort": "unchanged",
            "strategy": "",
            "rationale": "Fictional shorter prompt",
        },
    )
    fixture.winner = "aolab"
    return fixture, _submission(
        fixture,
        phase_limits={
            "generation_calls": 2,
            "reflection_calls": 0,
            "evaluation_calls": 9,
        },
        limits={
            "max_iterations": 2,
            "candidates_per_iteration": 1,
            "max_candidates": 2,
        },
    )


def _with_usage(
    submission: ComparisonSubmission, method: str, **usage: Any
) -> ComparisonSubmission:
    payload = submission.model_dump(mode="json")
    arm = next(arm for arm in payload["draft"]["finalists"] if arm["method"] == method)
    arm["search_used"].update(usage)
    return ComparisonSubmission.model_validate(payload)


@pytest.mark.parametrize("direction", [-1, 1], ids=["understated", "overstated"])
def test_native_search_rejects_conflicting_measurements(
    tmp_path: Path, direction: int
) -> None:
    fixture, submission = _accounting_submission(tmp_path, timeout=True)
    comparisons = fixture.host.comparisons
    prepared = comparisons.preflight(submission)
    used = next(
        arm.provenance.search_used
        for arm in prepared.finalists
        if arm.origin == "managed-optimizer"
    )
    for field in (
        "requests",
        "model_calls",
        "generation_calls",
        "evaluation_calls",
        "settled_usd",
        "reserved_usd",
        "uncertain_usd",
        "unsettled_cost_requests",
    ):
        value = getattr(used, field)
        assert value > 0
        offset = value / 2 if isinstance(value, Decimal) else 1
        with pytest.raises(
            ProviderError, match="comparison-native-search-usage-mismatch"
        ):
            comparisons.preflight(
                _with_usage(submission, "aolab", **{field: value + direction * offset})
            )
    complete_fixture, complete = _accounting_submission(tmp_path / "complete")
    comparisons = complete_fixture.host.comparisons
    used = next(
        arm.provenance.search_used
        for arm in comparisons.preflight(complete).finalists
        if arm.origin == "managed-optimizer"
    )
    for field in ("input_tokens", "output_tokens"):
        value = getattr(used, field)
        assert value > 0
        with pytest.raises(
            ProviderError, match="comparison-native-search-usage-mismatch"
        ):
            comparisons.preflight(
                _with_usage(complete, "aolab", **{field: value + direction})
            )


@pytest.mark.parametrize("timeout", [False, True], ids=["settled", "retained"])
def test_native_search_uses_verified_resources_for_economics(
    tmp_path: Path, timeout: bool
) -> None:
    fixture, submission = _accounting_submission(tmp_path, timeout=timeout)
    host = fixture.host
    submission = _with_usage(
        submission, "manual", settled_usd="0.0007", uncertain_usd="0"
    )
    prepared = host.comparisons.preflight(submission)
    native = next(
        arm for arm in prepared.finalists if arm.origin == "managed-optimizer"
    )
    source = host.optimizations.report(OPTIMIZATION_PROJECT, native.provenance.run_id)
    consumed = source.search_consumption
    assert consumed is not None
    used = native.provenance.search_used
    assert (used.requests, used.model_calls) == (
        source.usage.requests,
        source.usage.model_calls,
    )
    assert (used.generation_calls, used.reflection_calls, used.evaluation_calls) == (
        consumed.generation_calls,
        consumed.reflection_calls,
        consumed.evaluation_calls,
    )
    assert (used.input_tokens, used.output_tokens) == (
        consumed.input_tokens,
        consumed.output_tokens,
    )
    assert used.reserved_usd == consumed.reserved_usd
    assert used.settled_usd == consumed.settled_cost_usd
    assert used.uncertain_usd == consumed.retained_reservation_usd
    assert used.unsettled_cost_requests == int(timeout)
    assert used.wall_seconds is None
    if timeout:
        assert used.uncertain_usd > 0
        assert used.input_tokens is used.output_tokens is None
        with pytest.raises(
            ProviderError, match="comparison-native-search-usage-mismatch"
        ):
            host.comparisons.preflight(_with_usage(submission, "aolab", input_tokens=0))
    else:
        assert used.uncertain_usd == 0
        assert used.input_tokens > 0 and used.output_tokens > 0
    exact = _with_usage(submission, "aolab", **used.model_dump())
    assert host.comparisons.preflight(exact).finalists == prepared.finalists
    host.comparisons.freeze(
        FreezeComparison(
            draft=submission.draft,
            held_out=submission.held_out,
            plan_sha256=prepared.plan_sha256,
        )
    )
    identity = submission.draft.comparison_id
    host.comparisons.enqueue(
        OPTIMIZATION_PROJECT,
        identity,
        ComparisonApproval(
            approval_id="accounting-held-out",
            plan_sha256=prepared.plan_sha256,
            max_requests=prepared.planned,
            max_cost_usd=prepared.reservation_usd,
            expires_at=submission.draft.deadline,
        ),
    )
    job = host.worker.run_one()
    assert job is not None and job.status == "completed", job
    report = host.comparisons.report(OPTIMIZATION_PROJECT, identity)
    assert report.format_version == 2 and report.complete
    arms = {arm.method: arm for arm in report.arms}
    assert arms["aolab"].cost_per_request_usd < arms["baseline"].cost_per_request_usd
    assert arms["manual"].origin == "owner-attested"
    assert arms["manual"].optimization_overhead_usd == Decimal("0.0007")
    assert arms["aolab"].origin == "managed-optimizer"
    pair = next(pair for pair in report.paired if pair.arm_id == "aolab")
    if timeout:
        assert (
            arms["aolab"].optimization_overhead_usd is pair.break_even_requests is None
        )
    else:
        assert arms["aolab"].optimization_overhead_usd == used.settled_usd
        assert pair.break_even_requests == 142
    assert (
        host.optimizations.report(OPTIMIZATION_PROJECT, native.provenance.run_id).digest
        == source.digest
    )

    # Format 1 reports already published must still verify under their original digest.
    historical = report.model_dump(mode="json")
    historical["format_version"] = 1
    digest = input_digest(historical)
    with host.providers.transaction(write=True) as db:
        db.execute(
            "UPDATE comparative_runs SET report_digest = ?, report = ?",
            (digest, json.dumps(historical)),
        )
    assert (
        fingerprint(host.comparisons.report(OPTIMIZATION_PROJECT, identity)) == digest
    )


@pytest.mark.parametrize("winner", ["aolab", "manual", "none"])
def test_comparison_through_managed_interfaces(tmp_path: Path, winner: str) -> None:
    fixture = ComparativeFixture(tmp_path)
    fixture.winner = winner
    submission = _submission(fixture)
    host = fixture.host
    owner = host.keys.issue(
        ApiGrant(
            key_id="compare-owner",
            role="owner",
            project_ids=(OPTIMIZATION_PROJECT,),
            expires_at=submission.draft.deadline,
        )
    )
    outside = host.keys.issue(
        ApiGrant(
            key_id="outside-owner",
            role="owner",
            project_ids=("elsewhere",),
            expires_at=submission.draft.deadline,
        )
    )
    headers = {"Authorization": f"Bearer {owner}"}
    project = {"project_id": OPTIMIZATION_PROJECT}
    url = "/v1/comparisons"
    run_url = url + "/paired-fixture"
    payload = submission.model_dump(mode="json")
    before = len(fixture.calls)
    with TestClient(host.app()) as client:
        assert client.post(url + "/preflight", json=payload).status_code == 401
        assert (
            client.post(
                url + "/preflight",
                json=payload,
                headers={"Authorization": f"Bearer {outside}"},
            ).status_code
            == 403
        )
        overlap = submission.model_dump(mode="json")
        overlap["held_out"]["cases"][0]["input"] = (
            optimization_suite().cases[0].text.upper()
        )
        assert (
            client.post(url + "/preflight", json=overlap, headers=headers).status_code
            != 200
        )
        prepared = client.post(url + "/preflight", json=payload, headers=headers)
        assert prepared.status_code == 200, prepared.text
        assert "Private first" not in prepared.text
        plan = prepared.json()
        assert plan["planned"] == 10 and plan["evidence"] == "synthetic-fixture"
        bad = client.post(
            url + "/freeze", json={**payload, "plan_sha256": "0" * 64}, headers=headers
        )
        assert bad.status_code != 200
        frozen = client.post(
            url + "/freeze",
            json={**payload, "plan_sha256": plan["plan_sha256"]},
            headers=headers,
        )
        assert frozen.status_code == 200, frozen.text
        assert (
            client.get(run_url + "/report", params=project, headers=headers).status_code
            == 409
        )
        assert len(fixture.calls) == before
        approval = ComparisonApproval(
            approval_id="separate-fixture-holdout",
            plan_sha256=plan["plan_sha256"],
            max_requests=10,
            max_cost_usd=plan["reservation_usd"],
            expires_at=submission.draft.deadline,
        )
        rejected = client.post(
            run_url + "/approve",
            params=project,
            headers=headers,
            json=approval.model_copy(update={"max_requests": 9}).model_dump(
                mode="json"
            ),
        )
        assert rejected.status_code != 202
        queued = client.post(
            run_url + "/approve",
            params=project,
            headers=headers,
            json=approval.model_dump(mode="json"),
        )
        assert queued.status_code == 202, queued.text

    reopened = fixture.make()
    job = reopened.worker.run_one()
    assert job is not None and job.status == "completed", job
    assert len(fixture.calls) == before + 10
    with TestClient(reopened.app()) as client:
        result = client.get(run_url + "/report", params=project, headers=headers)
        assert result.status_code == 200, result.text
        assert "Private first" not in result.text
        assert "untrusted-invalid-label" not in result.text
        report = ComparisonReport.model_validate(result.json())
        assert report.complete and report.evidence == "synthetic-fixture"
        perfect = [arm.method for arm in report.arms if arm.macro_f1 == 1]
        assert perfect == ([winner] if winner != "none" else [])
        assert all(arm.settled == 2 for arm in report.arms)
        assert all(
            arm.confusion == ((0, 0, 1), (0, 0, 1))
            for arm in report.arms
            if arm.method != winner
        )
        assert all(pair.pairs == 2 for pair in report.paired)
        assert all(arm.optimization_overhead_usd is None for arm in report.arms)
        assert all(pair.break_even_requests is None for pair in report.paired)
    reopened.comparisons.run(job.submission, lambda: False)
    assert len(fixture.calls) == before + 10
    with reopened.providers.transaction(write=True) as db:
        db.execute("UPDATE comparative_runs SET report_digest = ?", ("0" * 64,))
    with TestClient(reopened.app()) as client:
        assert (
            client.get(run_url + "/report", params=project, headers=headers).status_code
            != 200
        )


def test_native_single_round_evaluates_only_after_generation(tmp_path: Path) -> None:
    fixture = ComparativeFixture(tmp_path)
    value = draft(
        generation_mode="single-round",
        allowed_operations=("revise-instructions", "compress-prompt"),
        limits={
            "max_iterations": 1,
            "candidates_per_iteration": 2,
            "max_candidates": 2,
        },
    )
    _, report = run(fixture.host, value)
    assert len(report.candidates) == 2
    inputs = [json.loads(call["input"]) for call in fixture.generations]
    assert len(inputs) == 2
    assert all(len(entry["development_evidence"]) == 1 for entry in inputs)
    assert all(entry["incumbent"]["label"] == "baseline" for entry in inputs)
    call_types = [call in fixture.generations for call in fixture.calls]
    assert call_types[:3] == [False] * 3 and call_types[3:5] == [True, True]


def test_external_adapter_development_boundary() -> None:
    from agent_optimizer_lab.optimization.external import (
        DevelopmentFeedback,
        ExternalDevelopmentContract,
    )

    class Host:
        called = 0

        def evaluate(self, system_prompt, case_ids):
            self.called += 1
            return tuple(
                DevelopmentFeedback(
                    case_id=case_id,
                    score=1,
                    diagnostic="correct",
                    receipt_sha256="a" * 64,
                )
                for case_id in case_ids
            )

        def reflect(self, prompt):
            pytest.fail("the contract test must not execute a reflection call")

    host = Host()
    contract = ExternalDevelopmentContract(
        case_ids=("development",),
        diagnostics=("correct",),
        max_batch_cases=1,
    )
    with pytest.raises(ValueError, match="approved development"):
        contract.evaluate(host, "proposal", ("held-out",))
    with pytest.raises(ValueError, match="invalid candidate"):
        contract.evaluate(host, " ", ("development",))
    assert host.called == 0
    assert contract.evaluate(host, "proposal", ("development",))[0].score == 1
    assert host.called == 1


def test_uncheckpointed_dispatch_remains_incomplete_without_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent_optimizer_lab.service import comparative
    from agent_optimizer_lab.service.comparative import FreezeComparison

    fixture = ComparativeFixture(tmp_path)
    fixture.winner = "none"
    submission = _submission(fixture)
    host = fixture.host
    options = host.comparisons.preflight(submission)
    host.comparisons.freeze(
        FreezeComparison(
            draft=submission.draft,
            held_out=submission.held_out,
            plan_sha256=options.plan_sha256,
        )
    )
    receipt = host.comparisons.enqueue(
        OPTIMIZATION_PROJECT,
        submission.draft.comparison_id,
        ComparisonApproval(
            approval_id="separate-interrupted-holdout",
            plan_sha256=options.plan_sha256,
            max_requests=options.planned,
            max_cost_usd=options.reservation_usd,
            expires_at=submission.draft.deadline,
        ),
    )
    dispatch = comparative.dispatch_research

    def interrupt(*args, **kwargs):
        dispatch(*args, **kwargs)
        raise RuntimeError("interrupted before checkpoint")

    before = len(fixture.calls)
    with monkeypatch.context() as patch:
        patch.setattr(comparative, "dispatch_research", interrupt)
        with pytest.raises(RuntimeError, match="before checkpoint"):
            host.comparisons.run(receipt.submission, lambda: False)
    assert len(fixture.calls) == before + 1
    reopened = fixture.make()
    completed = reopened.worker.run_one()
    assert completed is not None and completed.status == "completed"
    report = reopened.comparisons.report(
        OPTIMIZATION_PROJECT, submission.draft.comparison_id
    )
    assert report.statistical_status == "incomplete"
    assert report.ledger_usage.requests_used == 1
    assert len(report.observations) == 1
    assert report.observations[0].observation.receipt.status == "replayed"
    assert all(arm.accuracy is None and arm.total_tokens is None for arm in report.arms)
    assert len(fixture.calls) == before + 1


def test_uncertain_comparative_transport_retains_reservation(tmp_path: Path) -> None:
    from agent_optimizer_lab.service.comparative import FreezeComparison

    fixture = ComparativeFixture(tmp_path)
    fixture.winner = "none"
    submission = _submission(fixture)
    host = fixture.host
    options = host.comparisons.preflight(submission)
    host.comparisons.freeze(
        FreezeComparison(
            draft=submission.draft,
            held_out=submission.held_out,
            plan_sha256=options.plan_sha256,
        )
    )
    receipt = host.comparisons.enqueue(
        OPTIMIZATION_PROJECT,
        submission.draft.comparison_id,
        ComparisonApproval(
            approval_id="separate-uncertain-holdout",
            plan_sha256=options.plan_sha256,
            max_requests=options.planned,
            max_cost_usd=options.reservation_usd,
            expires_at=submission.draft.deadline,
        ),
    )
    fixture.fail = lambda fields: fields["input"].startswith("Private")
    before = len(fixture.calls)
    job = host.worker.run_one()
    assert job is not None and job.status == "completed"
    report = host.comparisons.report(
        OPTIMIZATION_PROJECT, submission.draft.comparison_id
    )
    assert not report.complete
    assert len(report.observations) == 1
    observed = report.observations[0].observation.receipt
    assert observed.status == "uncertain" and observed.cost_usd is None
    attempt = host.ledger.get(OPTIMIZATION_PROJECT, observed.request_id)
    assert attempt is not None and attempt.state == "uncertain"
    assert report.ledger_usage.cost_usd == attempt.intent.reservation_usd
    assert len(fixture.calls) == before + 1
    restarted = fixture.make()
    assert (
        restarted.comparisons.run(receipt.submission, lambda: False).report_sha256
        == report.digest
    )
    assert len(fixture.calls) == before + 1
