"""Bounded provider-assisted optimization over the protected research path."""

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from agent_optimizer_lab.optimization.selection import SelectionPolicy
from agent_optimizer_lab.providers.vault import CredentialVault, ProviderError
from agent_optimizer_lab.runtime.gateway import ResearchCandidate, RuntimeGatewayError
from agent_optimizer_lab.runtime.registry import StrategyRef
from agent_optimizer_lab.service.host import RuntimeHost, make_host
from agent_optimizer_lab.service.jobs import JobSubmission
from agent_optimizer_lab.service.provider_fixture import (
    GENERATION_SCOPE,
    OPTIMIZATION_PROJECT,
    OPTIMIZATION_SCOPE,
    configure_optimization,
    default_proposals,
    optimization_reply,
    optimization_suite,
)
from agent_optimizer_lab.service.provider_optimization import (
    OPTIMIZATION_HANDLER,
    PROPOSAL_SCHEMA,
    ProviderOptimizationApproval,
    ProviderOptimizationDraft,
    ProviderOptimizationLimits,
    ProviderOptimizations,
)

BLANK: dict[str, Any] = {
    "system_prompt": "",
    "max_output_tokens": 0,
    "reasoning_effort": "unchanged",
    "strategy": "",
}


class Fixture:
    def __init__(
        self,
        tmp_path: Path,
        proposals: Callable[[dict[str, Any]], dict[str, Any]] = default_proposals,
        *,
        fail: Callable[[dict[str, Any]], bool] | None = None,
        reasoning: bool = False,
        input_tokens: int | None = None,
    ) -> None:
        self.input_tokens = input_tokens
        self.path = tmp_path / "optimization.sqlite3"
        self.calls: list[dict[str, Any]] = []
        self.proposals = proposals
        self.fail = fail
        self.host = self.make()
        configure_optimization(self.host, reasoning=reasoning)

    def transport(self, kind, method, path, body, key, timeout):
        fields = json.loads(body)
        self.calls.append(fields)
        if self.fail is not None and self.fail(fields):
            raise TimeoutError("fictional transport interruption")
        reply = optimization_reply(body, self.proposals)
        if self.input_tokens is not None:
            reply["usage"]["input_tokens"] = self.input_tokens
            reply["usage"]["total_tokens"] = self.input_tokens + 5
        return reply

    def make(self) -> RuntimeHost:
        return make_host(
            self.path,
            vault=CredentialVault(b"x" * 32),
            inference_transport=self.transport,
            suites=(optimization_suite(),),
            allow_research=True,
        )

    @property
    def generations(self) -> list[dict[str, Any]]:
        return [
            call
            for call in self.calls
            if "operation" in call["text"]["format"]["schema"]["properties"]
        ]


def draft(**changes: Any) -> ProviderOptimizationDraft:
    limits = {
        "max_iterations": 2,
        "candidates_per_iteration": 2,
        "max_candidates": 4,
        "max_requests": 40,
        "max_model_calls": 40,
        "max_cost_usd": Decimal("1"),
        "max_wall_seconds": 600,
        **changes.pop("limits", {}),
    }
    value: dict[str, Any] = {
        "optimization_id": "fictional-optimization",
        "scope": OPTIMIZATION_SCOPE,
        "suite": optimization_suite().ref,
        "objective": "Maximize development quality, then reduce tokens.",
        "baseline": StrategyRef(strategy_id="standard", version="v1"),
        "generation_scope": GENERATION_SCOPE,
        "generator": StrategyRef(strategy_id="generator", version="v1"),
        "allowed_operations": (
            "revise-instructions",
            "compress-prompt",
            "adjust-output-limit",
        ),
        "selection": SelectionPolicy(
            profile="quality-first", min_quality=0.5, min_reliability=1
        ),
        "limits": ProviderOptimizationLimits(**limits),
        "deadline": datetime.now(UTC) + timedelta(minutes=20),
        **changes,
    }
    return ProviderOptimizationDraft(**value)


def approve(
    host: RuntimeHost, value: ProviderOptimizationDraft, **changes: Any
) -> ProviderOptimizationApproval:
    prepared = host.optimizations.preflight(value)
    host.optimizations.freeze(value, prepared.plan_sha256)
    approval = ProviderOptimizationApproval(
        **{
            "approval_id": "owner-approval-" + value.optimization_id,
            "plan_sha256": prepared.plan_sha256,
            "max_requests": value.limits.max_requests,
            "max_model_calls": value.limits.max_model_calls,
            "max_cost_usd": value.limits.max_cost_usd,
            "expires_at": value.deadline,
            **changes,
        }
    )
    host.optimizations.enqueue(OPTIMIZATION_PROJECT, value.optimization_id, approval)
    return approval


def run(host: RuntimeHost, value: ProviderOptimizationDraft, **changes: Any):
    approval = approve(host, value, **changes)
    job = host.worker.run_one()
    assert job is not None and job.status == "completed", job
    return approval, host.optimizations.report(
        OPTIMIZATION_PROJECT, value.optimization_id
    )


def test_iterative_generation_selects_measured_improvement(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    value = draft()
    approval, report = run(fixture.host, value)

    assert report.format_version == 3
    assert report.stopping_reason == "iteration-limit"
    assert report.iterations_completed == 2
    assert report.baseline.quality == 0
    assert report.evidence == "unverified"
    assert report.promotion == "not-performed"
    assert "requires-independent-held-out-evaluation" in report.limitations
    candidates = {row.candidate.candidate_id: row for row in report.candidates}
    assert len(candidates) == 4
    rejected = [row for row in report.candidates if not row.candidate.accepted]
    assert [row.candidate.validation_reasons for row in rejected] == [
        ("unexpected-field-change",)
    ]
    assert rejected[0].evaluation is None
    accepted = [row for row in report.candidates if row.candidate.accepted]
    assert all(row.evaluation and row.evaluation.quality == 1 for row in accepted)
    assert report.recommendation == "recommend"
    chosen = candidates[report.recommended_candidate_id]
    assert chosen.candidate.provider is not None
    assert "fixture" in chosen.candidate.provider.system_prompt
    # Each later generation receives the earlier development evidence.
    documents = [json.loads(call["input"]) for call in fixture.generations]
    assert [len(doc["development_evidence"]) for doc in documents] == [1, 2, 3, 4]
    for document in documents:
        for entry in document["development_evidence"]:
            assert not {"expected", "expected_answer", "output"} & set(entry)
        assert "Fictional development question" not in json.dumps(document)
    # Provenance: exact generator, protocol, input digest and usage.
    for row in report.candidates:
        generation = row.generation
        assert generation.generator == value.generator
        assert generation.protocol == "aolab-candidate-generation-v2"
        assert generation.observation.receipt_sha256 is not None
        assert generation.observation.cost_usd is not None
    # One authoritative budget covers baseline, generation and evaluation.
    dispatched = 3 + 4 + 3 * 3
    assert len(fixture.calls) == dispatched
    assert report.usage.requests == dispatched
    assert report.usage.accounted_cost_usd <= approval.max_cost_usd
    assert (
        report.usage.remaining_cost_usd
        == approval.max_cost_usd - report.usage.accounted_cost_usd
    )
    # Candidates are never registered and never become runtime strategies.
    names = {
        row.strategy_id
        for row in fixture.host.registry.get_project(
            OPTIMIZATION_PROJECT, 1
        ).allowed_strategies
    }
    assert not any(name.startswith("cand-") for name in names)
    restarted = fixture.make()
    assert (
        restarted.optimizations.recover(OPTIMIZATION_PROJECT, value.optimization_id)
        == report
    )
    assert len(fixture.calls) == dispatched


def test_unsuccessful_search_preserves_baseline(tmp_path: Path) -> None:
    def worse(document: dict[str, Any]) -> dict[str, Any]:
        count = len(document["development_evidence"])
        return {
            **BLANK,
            "operation": "revise-instructions",
            "system_prompt": f"Answer in JSON, variant {count}.",
            "rationale": "Try a neutral wording.",
        }

    fixture = Fixture(tmp_path, worse)
    value = draft(
        selection=SelectionPolicy(
            profile="quality-first", min_quality=0, min_reliability=1
        )
    )
    _, report = run(fixture.host, value)
    assert report.recommendation == "preserve-baseline"
    assert report.recommended_candidate_id is None
    assert all(
        "no-policy-improvement" in row.eligibility_reasons
        or "dominated" in row.eligibility_reasons
        for row in report.candidates
    )


def test_strict_threshold_abstains_when_nothing_is_eligible(tmp_path: Path) -> None:
    def invalid(document: dict[str, Any]) -> dict[str, Any]:
        return {**BLANK, "operation": "revise-instructions", "rationale": "Empty."}

    fixture = Fixture(tmp_path, invalid)
    value = draft(
        limits={"no_improvement_patience": 1},
        selection=SelectionPolicy(
            profile="quality-first", min_quality=1, min_reliability=1
        ),
    )
    _, report = run(fixture.host, value)
    assert report.stopping_reason == "no-improvement"
    assert report.iterations_completed == 1
    assert report.recommendation == "abstain"
    assert {row.candidate.validation_reasons for row in report.candidates} == {
        ("unexpected-field-change",)
    }


@pytest.mark.parametrize(
    "proposal,reason,offending",
    [
        # The run's narrowed schema excludes unapproved operations and fields
        # that no approved operation changes, so these replies are invalid.
        (
            {"operation": "adjust-reasoning", "reasoning_effort": "low"},
            "generator-output-invalid",
            (),
        ),
        (
            {"operation": "revise-instructions", "system_prompt": "Answer as JSON."},
            "prompt-unchanged",
            ("system_prompt",),
        ),
        (
            {
                "operation": "compress-prompt",
                "system_prompt": "A much longer instruction than before.",
            },
            "prompt-not-shorter",
            ("system_prompt",),
        ),
        (
            {"operation": "adjust-output-limit", "max_output_tokens": 4096},
            "output-limit-invalid",
            ("max_output_tokens",),
        ),
        (
            {
                "operation": "revise-instructions",
                "system_prompt": "x",
                "strategy": "concise@v1",
            },
            "generator-output-invalid",
            (),
        ),
        (
            {
                "operation": "adjust-output-limit",
                "max_output_tokens": 128,
                "system_prompt": "A different instruction.",
            },
            "unexpected-field-change",
            ("system_prompt",),
        ),
        (
            {"operation": "revise-instructions", "system_prompt": "   "},
            "prompt-invalid",
            ("system_prompt",),
        ),
    ],
)
def test_invalid_or_unsupported_proposals_are_rejected(
    tmp_path: Path,
    proposal: dict[str, Any],
    reason: str,
    offending: tuple[str, ...],
) -> None:
    fixture = Fixture(
        tmp_path,
        lambda document: {**BLANK, "rationale": "Fictional.", **proposal},
    )
    value = draft(
        limits={"max_iterations": 1, "candidates_per_iteration": 1, "max_candidates": 1}
    )
    _, report = run(fixture.host, value)
    (row,) = report.candidates
    assert row.candidate.accepted is False
    assert row.candidate.validation_reasons == (reason,)
    assert row.candidate.offending_fields == offending
    assert row.evaluation is None
    assert report.recommendation == "abstain"


def test_malformed_generator_output_fails_closed_and_continues(tmp_path: Path) -> None:
    def malformed(document: dict[str, Any]) -> dict[str, Any]:
        if len(document["development_evidence"]) == 1:
            return {"operation": "revise-instructions", "code": "import os"}
        return default_proposals({"development_evidence": [None]})

    fixture = Fixture(tmp_path, malformed)
    value = draft(
        limits={"max_iterations": 1, "candidates_per_iteration": 2, "max_candidates": 2}
    )
    _, report = run(fixture.host, value)
    first, second = report.candidates
    assert first.generation.observation.status == "failed"
    assert first.generation.proposal is None
    assert first.candidate.validation_reasons == ("generator-output-invalid",)
    assert second.candidate.accepted
    assert report.recommendation == "recommend"


def test_registered_alternative_selection(tmp_path: Path) -> None:
    def select(document: dict[str, Any]) -> dict[str, Any]:
        return {
            **BLANK,
            "operation": "select-registered-strategy",
            "strategy": "concise@v1",
            "rationale": "Try the registered concise configuration.",
        }

    fixture = Fixture(tmp_path, select)
    value = draft(
        allowed_operations=("select-registered-strategy",),
        alternatives=(StrategyRef(strategy_id="concise", version="v1"),),
        limits={
            "max_iterations": 1,
            "candidates_per_iteration": 2,
            "max_candidates": 2,
        },
        selection=SelectionPolicy(
            profile="quality-first", min_quality=0, min_reliability=1
        ),
    )
    _, report = run(fixture.host, value)
    first, second = report.candidates
    assert first.candidate.registered == StrategyRef(
        strategy_id="concise", version="v1"
    )
    assert first.evaluation is not None and first.evaluation.observed == 3
    assert second.candidate.validation_reasons == ("duplicate-candidate",)


def test_shared_budget_stops_before_overspending(tmp_path: Path) -> None:
    # Measured usage close to each reservation depletes the shared budget.
    fixture = Fixture(tmp_path, input_tokens=8000)
    value = draft()
    plan = fixture.host.optimizations.preflight(value).plan
    approval, report = run(fixture.host, value, max_cost_usd=plan.minimum_iteration_usd)
    assert report.stopping_reason == "budget-exhausted"
    assert len(report.candidates) == 1
    assert report.usage.accounted_cost_usd <= approval.max_cost_usd
    assert len(fixture.calls) == 3 + 1 + 3


def test_request_limit_is_an_explicit_stopping_condition(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    value = draft()
    _, report = run(fixture.host, value, max_requests=7, max_model_calls=40)
    assert report.stopping_reason == "request-limit"
    assert report.usage.requests == 7
    assert report.usage.remaining_requests == 0


def test_dispatch_guard_is_atomic_with_the_ledger(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    value = draft()
    approval = approve(fixture.host, value)
    service = fixture.host.optimizations
    plan = service.plan(OPTIMIZATION_PROJECT, value.optimization_id)
    exhausted = approval.model_copy(update={"max_cost_usd": Decimal("0.000001")})
    guard = service._guard(plan, exhausted)
    step = plan.baseline_attempts[0]
    with (
        fixture.host.providers.transaction() as db,
        pytest.raises(RuntimeGatewayError, match="optimization-budget-exhausted"),
    ):
        guard(db, step.intent)
    foreign = step.intent.model_copy(update={"request_id": "other-request"})
    with (
        fixture.host.providers.transaction() as db,
        pytest.raises(RuntimeGatewayError, match="optimization-request-out-of-scope"),
    ):
        service._guard(plan, approval)(db, foreign)


def test_uncertain_dispatch_stops_without_retry(tmp_path: Path) -> None:
    fixture = Fixture(
        tmp_path,
        fail=lambda fields: (
            "fixture" in str(fields.get("instructions", ""))
            and "operation" not in fields["text"]["format"]["schema"]["properties"]
        ),
    )
    value = draft()
    _, report = run(fixture.host, value)
    assert report.stopping_reason == "uncertain-execution"
    (row,) = report.candidates
    assert row.evaluation is not None and row.evaluation.quality is None
    assert report.recommendation != "recommend"
    assert len(fixture.calls) == 3 + 1 + 1


class _Crash(Exception):
    pass


def test_interrupted_run_resumes_without_duplicate_dispatch(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    value = draft()
    approve(fixture.host, value)
    service = fixture.host.optimizations
    original = ProviderOptimizations._store
    crashed = []

    def crash(self, plan, records, key, payload):
        stored = original(self, plan, records, key, payload)
        if key == "candidate-1-2" and not crashed:
            crashed.append(key)
            raise _Crash
        return stored

    submission = JobSubmission(
        scope=OPTIMIZATION_SCOPE,
        job_id=value.optimization_id,
        kind="optimization",
        handler_id=OPTIMIZATION_HANDLER,
    )
    ProviderOptimizations._store = crash  # type: ignore[method-assign]
    try:
        with pytest.raises(_Crash):
            service.run(submission, lambda: False)
    finally:
        ProviderOptimizations._store = original  # type: ignore[method-assign]
    before = len(fixture.calls)
    restarted = fixture.make()
    summary = restarted.optimizations.run(submission, lambda: False)
    assert summary.reason_codes[-1] == "iteration-limit"
    requests = [
        call.get("input") + "|" + str(call.get("instructions"))
        for call in fixture.calls
    ]
    assert len(fixture.calls) == 3 + 4 + 3 * 3
    assert before < len(fixture.calls)
    assert len(requests) == len(fixture.calls)


def test_dispatched_but_unrecorded_attempt_is_uncertain(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    value = draft()
    approve(fixture.host, value)
    original = ProviderOptimizations._store

    def lose(self, plan, records, key, payload):
        if key == "generation-1-1":
            raise _Crash
        return original(self, plan, records, key, payload)

    submission = JobSubmission(
        scope=OPTIMIZATION_SCOPE,
        job_id=value.optimization_id,
        kind="optimization",
        handler_id=OPTIMIZATION_HANDLER,
    )
    ProviderOptimizations._store = lose  # type: ignore[method-assign]
    try:
        with pytest.raises(_Crash):
            fixture.host.optimizations.run(submission, lambda: False)
    finally:
        ProviderOptimizations._store = original  # type: ignore[method-assign]
    calls = len(fixture.calls)
    summary = fixture.make().optimizations.run(submission, lambda: False)
    assert summary.reason_codes[-1] == "uncertain-execution"
    assert len(fixture.calls) == calls


def test_cancellation_and_deadline_are_stopping_conditions(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    value = draft()
    approve(fixture.host, value)
    submission = JobSubmission(
        scope=OPTIMIZATION_SCOPE,
        job_id=value.optimization_id,
        kind="optimization",
        handler_id=OPTIMIZATION_HANDLER,
    )
    summary = fixture.host.optimizations.run(submission, lambda: True)
    assert summary.reason_codes[-1] == "cancelled"
    assert fixture.calls == []


def test_approval_cannot_exceed_or_reuse_authority(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    service = fixture.host.optimizations
    value = draft()
    prepared = service.preflight(value)
    service.freeze(value, prepared.plan_sha256)
    base = {
        "approval_id": "owner-approval",
        "plan_sha256": prepared.plan_sha256,
        "max_requests": 40,
        "max_model_calls": 40,
        "max_cost_usd": Decimal("1"),
        "expires_at": value.deadline,
    }
    for change in (
        {"max_cost_usd": Decimal("2")},
        {"max_requests": 41},
        {"plan_sha256": "0" * 64},
        {"expires_at": datetime.now(UTC) + timedelta(hours=2)},
        {"max_cost_usd": prepared.plan.minimum_iteration_usd - Decimal("0.000001")},
        {"max_requests": 6},
    ):
        with pytest.raises(ProviderError, match="optimization-approval-mismatch"):
            service.enqueue(
                OPTIMIZATION_PROJECT,
                value.optimization_id,
                ProviderOptimizationApproval(**{**base, **change}),
            )
    approval = ProviderOptimizationApproval(**base)
    first = service.enqueue(OPTIMIZATION_PROJECT, value.optimization_id, approval)
    assert (
        service.enqueue(OPTIMIZATION_PROJECT, value.optimization_id, approval) == first
    )
    with pytest.raises(ProviderError, match="already-claimed"):
        service.enqueue(
            OPTIMIZATION_PROJECT,
            value.optimization_id,
            approval.model_copy(update={"max_requests": 39}),
        )
    other = draft(optimization_id="second-optimization", deadline=value.deadline)
    other_digest = service.preflight(other).plan_sha256
    service.freeze(other, other_digest)
    with pytest.raises(ProviderError, match="already-claimed"):
        service.enqueue(
            OPTIMIZATION_PROJECT,
            other.optimization_id,
            approval.model_copy(update={"plan_sha256": other_digest}),
        )
    assert fixture.host.worker.run_one() is not None
    assert fixture.host.worker.run_one() is None


def test_plan_requires_a_protected_generator_contract(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    with pytest.raises(ProviderError, match="generator-contract-invalid"):
        fixture.host.optimizations.preflight(
            draft(
                generation_scope=OPTIMIZATION_SCOPE.model_copy(
                    update={"task_id": "answer-copy"}
                )
            )
        )
    with pytest.raises(ValidationError):
        draft(generation_scope=OPTIMIZATION_SCOPE)
    with pytest.raises(ValidationError):
        draft(
            generation_scope=GENERATION_SCOPE.model_copy(
                update={"project_id": "fixture-openai"}
            )
        )
    with pytest.raises(ValidationError):
        draft(generator=StrategyRef(strategy_id="standard", version="v1"))
    with pytest.raises(ValidationError):
        draft(limits={"max_candidates": 5})
    with pytest.raises((ProviderError, RuntimeGatewayError), match="budget"):
        fixture.host.optimizations.preflight(
            draft(limits={"max_cost_usd": Decimal("0.01")})
        )
    assert PROPOSAL_SCHEMA.accepts(
        {**BLANK, "operation": "compress-prompt", "rationale": "x"}
    )


def test_reasoning_operation_requires_a_reasoning_capable_baseline(
    tmp_path: Path,
) -> None:
    fixture = Fixture(tmp_path)
    unsupported = draft(allowed_operations=("revise-instructions", "adjust-reasoning"))
    with pytest.raises(ProviderError, match="optimization-operation-unsupported"):
        fixture.host.optimizations.preflight(unsupported)
    with pytest.raises(ProviderError, match="optimization-operation-unsupported"):
        fixture.host.optimizations.freeze(unsupported, "0" * 64)
    assert fixture.calls == []


def test_progress_reports_the_queued_and_completed_job_state(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    value = draft(
        limits={"max_iterations": 1, "candidates_per_iteration": 1, "max_candidates": 1}
    )
    approve(fixture.host, value)
    queued = fixture.host.optimizations.progress(
        OPTIMIZATION_PROJECT, value.optimization_id
    )
    assert (queued.job_status, queued.started, queued.report_available) == (
        "queued",
        False,
        False,
    )
    job = fixture.host.worker.run_one()
    assert job is not None and job.status == "completed"
    done = fixture.host.optimizations.progress(
        OPTIMIZATION_PROJECT, value.optimization_id
    )
    assert (done.job_status, done.report_available) == ("completed", True)
    assert done.stopping_reason == "iteration-limit"


def test_execution_disabled_without_research_authority(tmp_path: Path) -> None:
    host = make_host(
        tmp_path / "disabled.sqlite3",
        vault=CredentialVault(b"x" * 32),
        inference_transport=lambda *args: {},
        suites=(optimization_suite(),),
        allow_research=False,
    )
    configure_optimization(host)
    value = draft()
    prepared = host.optimizations.preflight(value)
    host.optimizations.freeze(value, prepared.plan_sha256)
    with pytest.raises(ProviderError, match="execution-disabled"):
        host.optimizations.enqueue(
            OPTIMIZATION_PROJECT,
            value.optimization_id,
            ProviderOptimizationApproval(
                approval_id="owner",
                plan_sha256=prepared.plan_sha256,
                max_requests=40,
                max_model_calls=40,
                max_cost_usd=Decimal("1"),
                expires_at=value.deadline,
            ),
        )


def test_research_candidate_cannot_change_binding_or_contract(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    host = fixture.host
    parent = host.registry.get_strategy(
        OPTIMIZATION_PROJECT, 1, StrategyRef(strategy_id="standard", version="v1")
    )
    assert parent is not None and parent.provider is not None
    from agent_optimizer_lab.runtime.gateway import RuntimeRequest

    request = RuntimeRequest(
        scope=OPTIMIZATION_SCOPE,
        request_id="probe",
        input={"text": "Fictional"},
        deadline=datetime.now(UTC) + timedelta(minutes=5),
    )
    for update in (
        {"output_schema": PROPOSAL_SCHEMA},
        {
            "identity": parent.provider.identity.model_copy(
                update={"provider": "gemini"}
            )
        },
    ):
        candidate = ResearchCandidate(
            parent=parent.ref,
            candidate_id="cand-probe",
            provider=parent.provider.model_copy(update=update),
        )
        with pytest.raises((RuntimeGatewayError, ProviderError)):
            host.gateway.study_intent(
                request, candidate.ref, max_cost=Decimal("1"), candidate=candidate
            )
    allowed = ResearchCandidate(
        parent=parent.ref,
        candidate_id="cand-probe",
        provider=parent.provider.model_copy(update={"system_prompt": "Changed."}),
    )
    intent = host.gateway.study_intent(
        request, allowed.ref, max_cost=Decimal("1"), candidate=allowed
    )
    assert intent.strategy_id == "cand-probe"
    assert intent.strategy_version == "research-candidate"
    assert (
        intent.configuration_sha256 == parent.registration.option.configuration_sha256
    )
    # A runtime grant for the parent never authorizes the research candidate.
    assert host.registry.get_strategy(OPTIMIZATION_PROJECT, 1, allowed.ref) is None


def test_api_roles_and_project_isolation(tmp_path: Path) -> None:
    from api_auth import _headers, _token

    fixture = Fixture(tmp_path)
    host = fixture.host
    value = draft()
    body = value.model_dump(mode="json")
    with TestClient(host.app(), base_url="https://testserver") as client:
        owner = _headers(_token(host, "owner-optimizer", OPTIMIZATION_PROJECT))
        stranger = _headers(_token(host, "stranger", "fixture-openai"))
        refused = client.post(
            "/v1/provider-optimizations/preflight", json=body, headers=stranger
        )
        assert refused.status_code == 403
        prepared = client.post(
            "/v1/provider-optimizations/preflight", json=body, headers=owner
        )
        assert prepared.status_code == 200, prepared.text
        digest = prepared.json()["plan_sha256"]
        frozen = client.post(
            "/v1/provider-optimizations/freeze",
            json={"draft": body, "plan_sha256": digest},
            headers=owner,
        )
        assert frozen.status_code == 200
        approval = {
            "approval_id": "api-owner-approval",
            "plan_sha256": digest,
            "max_requests": 40,
            "max_model_calls": 40,
            "max_cost_usd": "1",
            "expires_at": value.deadline.isoformat(),
        }
        url = f"/v1/provider-optimizations/{value.optimization_id}"
        params = {"project_id": OPTIMIZATION_PROJECT}
        assert (
            client.post(
                url + "/approve", params=params, json=approval, headers=stranger
            ).status_code
            == 403
        )
        accepted = client.post(
            url + "/approve", params=params, json=approval, headers=owner
        )
        assert accepted.status_code == 202, accepted.text
        assert host.worker.run_one() is not None
        progress = client.get(url + "/progress", params=params, headers=owner).json()
        assert (
            progress["report_available"]
            and progress["stopping_reason"] == "iteration-limit"
        )
        report = client.get(url + "/report", params=params, headers=owner)
        assert report.status_code == 200
        assert report.json()["recommendation"] == "recommend"
        diagnosis = client.get(url + "/diagnosis", params=params, headers=owner)
        assert diagnosis.status_code == 200, diagnosis.text
        assert diagnosis.json()["outcome"] == "recommended-awaiting-held-out"
        assert (
            client.get(url + "/diagnosis", params=params, headers=stranger).status_code
            == 403
        )
        assert (
            client.get(url + "/report", params=params, headers=stranger).status_code
            == 403
        )


def test_reasoning_adjustment_and_token_objective(tmp_path: Path) -> None:
    def propose(document: dict[str, Any]) -> dict[str, Any]:
        if len(document["development_evidence"]) == 1:
            return {
                **BLANK,
                "operation": "revise-instructions",
                "system_prompt": "Answer fixture as JSON.",
                "rationale": "Name the answer.",
            }
        assert "low, medium" in document["field_rules"]["adjust-reasoning"]
        return {
            **BLANK,
            "operation": "adjust-reasoning",
            "reasoning_effort": "low",
            "rationale": "Bound the reasoning setting.",
        }

    fixture = Fixture(tmp_path, propose, reasoning=True)
    value = draft(
        allowed_operations=("revise-instructions", "adjust-reasoning"),
        selection=SelectionPolicy(
            profile="token-constrained", min_quality=0.5, min_reliability=1
        ),
        limits={
            "max_iterations": 1,
            "candidates_per_iteration": 2,
            "max_candidates": 2,
        },
    )
    assert fixture.host.optimizations.preflight(value).plan.reasoning_choices == (
        "low",
        "medium",
    )
    _, report = run(fixture.host, value)
    first, second = report.candidates
    assert second.candidate.accepted
    assert second.candidate.provider is not None
    assert second.candidate.provider.reasoning_effort == "low"
    assert second.candidate.parent == StrategyRef(strategy_id="standard", version="v1")
    assert second.candidate.provider.system_prompt == "Answer fixture as JSON."
    assert report.recommendation == "recommend"
    assert fixture.calls[-1]["reasoning"] == {"effort": "low"}


def test_provider_fixture_profile_runs_optimization_without_python(
    tmp_path: Path,
) -> None:
    from agent_optimizer_lab.service.provider_fixture import (
        make_provider_fixture,
        seed_provider_fixture,
    )
    from agent_optimizer_lab.service.research_assets import ResearchAssets

    host = make_provider_fixture(
        tmp_path / "profile.sqlite3", CredentialVault(b"k" * 32)
    )
    seed_provider_fixture(host)
    projects = {row.project_id for row in host.registry.list_projects()}
    assert OPTIMIZATION_PROJECT in projects and len(projects) > 1
    assets = ResearchAssets(host.registry.path)
    assert len(assets.revisions(OPTIMIZATION_PROJECT, "datasets", "held-out")) == 1
    # Reseeding an initialized profile changes nothing.
    seed_provider_fixture(host)
    assert {row.project_id for row in host.registry.list_projects()} == projects
    value = draft(limits={"candidates_per_iteration": 1, "max_candidates": 2})
    _, report = run(host, value)
    assert report.evidence == "synthetic-fixture"
    assert report.recommendation == "recommend"
    assert [row.candidate.accepted for row in report.candidates] == [True, False]
