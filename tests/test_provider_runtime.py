import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from threading import Barrier, Event
from typing import Any

import pytest

from agent_optimizer_lab.control import ModelAccess
from agent_optimizer_lab.optimization.selection import SelectionPolicy
from agent_optimizer_lab.providers.catalog import (
    ProviderKind,
)
from agent_optimizer_lab.providers.http_transport import HttpMethod, ProviderTransport
from agent_optimizer_lab.providers.inference import prepare
from agent_optimizer_lab.providers.vault import (
    CredentialIdentity,
    CredentialVault,
    ProviderError,
)
from agent_optimizer_lab.runtime.gateway import RuntimeRequest
from agent_optimizer_lab.runtime.ledger import (
    ProviderCapacityError,
    RuntimeAuthorization,
    RuntimeBinding,
)
from agent_optimizer_lab.runtime.registry import (
    DeploymentScope,
    StrategyRef,
)
from agent_optimizer_lab.service.backup import create_backup, restore_backup
from agent_optimizer_lab.service.host import RuntimeHost, make_host
from agent_optimizer_lab.service.jobs import JobError, JobReceipt, JobSubmission
from agent_optimizer_lab.service.provider_fixture import (
    configure_provider,
    configure_study,
    fixture_reply,
    study_suite,
)
from agent_optimizer_lab.service.provider_studies import (
    RecordedStudyObservation,
    StudyApproval,
    StudyDraft,
    StudyPlan,
    _report,
)


def test_registered_candidate_grant_abstains_in_runtime(tmp_path: Path) -> None:
    suite = study_suite()
    host = make_host(
        tmp_path / "eligibility.sqlite3",
        vault=CredentialVault(b"z" * 32),
        inference_transport=lambda provider, *_: fixture_reply(provider),
    )
    grant = configure_study(host, suite)
    candidate = host.registry.get_strategy(
        "fixture-openai", 1, StrategyRef(strategy_id="gemini-candidate", version="v1")
    )
    assert candidate is not None and candidate.provider is not None
    option = candidate.registration.option
    candidate_binding = RuntimeBinding(
        task_id="answer",
        task_version=1,
        strategy_id=option.strategy_id,
        strategy_version=option.version,
        configuration_sha256=option.configuration_sha256,
        model=ModelAccess(provider_id="gemini", model_id="sample-001"),
        provider=candidate.provider.identity,
    )
    candidate_grant = grant.model_copy(
        update={"authorization_id": "candidate-only", "bindings": (candidate_binding,)}
    )
    host.gateway.validate_authorization_registration(candidate_grant)
    host.ledger.register_authorization(candidate_grant)
    request = RuntimeRequest(
        scope=suite.scope,
        request_id="candidate-runtime",
        input={"text": "Fictional question"},
        deadline=datetime.now(UTC) + timedelta(minutes=2),
    )
    review = host.gateway.review(request, authorization_id="candidate-only")
    assert review.decision.action == "abstain"
    assert review.decision.reasons == ("no-permitted-strategy",)
    assert review.reviewed_decision_sha256 is None

    from fastapi.testclient import TestClient

    from agent_optimizer_lab.service.auth import ApiGrant

    expiry = datetime.now(UTC) + timedelta(minutes=5)
    owner = host.keys.issue(
        ApiGrant(key_id="eligibility-owner", role="owner", expires_at=expiry)
    )
    other_project = host.keys.issue(
        ApiGrant(
            key_id="eligibility-research",
            role="research",
            project_ids=("fixture-gemini",),
            expires_at=expiry,
        )
    )
    url = "/v1/runtime-strategies"
    query = {"project_id": "fixture-openai", "project_version": 1}
    with TestClient(host.app()) as client:
        assert client.get(url, params=query).status_code == 401
        assert (
            client.get(
                url, params=query, headers={"Authorization": f"Bearer {other_project}"}
            ).status_code
            == 403
        )
        response = client.get(
            url, params=query, headers={"Authorization": f"Bearer {owner}"}
        )
    assert response.status_code == 200
    rows = {row["binding"]["strategy_id"]: row for row in response.json()["items"]}
    assert rows["standard"]["role"] == "baseline"
    assert rows["standard"]["state"] == "draft"
    assert rows["standard"]["eligible"]
    assert rows["standard"]["binding"] == grant.bindings[0].model_dump(mode="json")
    assert rows["gemini-candidate"]["role"] == "candidate"
    assert rows["gemini-candidate"]["state"] == "draft"
    assert not rows["gemini-candidate"]["eligible"]
    assert rows["gemini-candidate"]["reasons"] == [
        "candidate-requires-approved-deployment"
    ]
    assert rows["gemini-candidate"]["binding"] == candidate_binding.model_dump(
        mode="json"
    )

    multi = grant.model_copy(
        update={
            "authorization_id": "mixed-bindings",
            "bindings": (candidate_binding, grant.bindings[0]),
        }
    )
    host.ledger.register_authorization(multi)
    review = host.gateway.review(request, authorization_id=multi.authorization_id)
    assert review.decision.action == "execute-baseline"
    assert review.decision.strategy == StrategyRef(strategy_id="standard", version="v1")
    assert review.reviewed_decision_sha256 is not None
    outcome = host.gateway.execute(
        request,
        authorization_id=multi.authorization_id,
        reviewed_decision_sha256=review.reviewed_decision_sha256,
    )
    assert outcome.status == "executed"
    assert outcome.output == {"answer": "fixture"}

    capacity_url = "/v1/runtime-capacity"
    owner_headers = {"Authorization": f"Bearer {owner}"}
    connection_query = {**query, "connection_id": "fixture-openai"}
    with TestClient(host.app(), base_url="https://testserver") as client:
        capacity = client.get(
            capacity_url, params=connection_query, headers=owner_headers
        )
        assert capacity.status_code == 200
        headroom = {
            (row["scope"], row["resource"]): row["remaining"] for row in capacity.json()
        }
        assert headroom["connection", "requests"] == 4
        assert headroom["project", "requests"] == 4
        inferred = client.get(
            "/v1/provider-connections/fixture-openai/revisions/2/inference-status",
            headers=owner_headers,
        )
        assert inferred.status_code == 200 and inferred.json() is not None
        untouched = client.get(
            "/v1/provider-connections/fixture-gemini/revisions/2/inference-status",
            headers=owner_headers,
        )
        assert untouched.status_code == 200 and untouched.json() is None
        scoped = host.keys.issue(
            ApiGrant(
                key_id="eligibility-openai-research",
                role="research",
                project_ids=("fixture-openai",),
                expires_at=expiry,
            )
        )
        headers = {"Authorization": f"Bearer {scoped}"}
        assert (
            client.get(
                capacity_url, params=connection_query, headers=headers
            ).status_code
            == 403
        )
        scoped_capacity = client.get(capacity_url, params=query, headers=headers)
        assert scoped_capacity.status_code == 200
        assert {row["scope"] for row in scoped_capacity.json()} == {"project"}


def test_frozen_multi_provider_study_recovers_without_dispatch(tmp_path: Path) -> None:
    calls = []
    suite = study_suite()

    def transport(
        provider: ProviderKind,
        method: HttpMethod,
        path: str,
        body: bytes | None,
        secret: str,
        timeout: float,
    ) -> dict[str, Any]:
        assert method == "POST" and body is not None
        assert b"Synthetic prompt" in body
        assert b'"fixture"' not in body
        calls.append(provider)
        reply = fixture_reply(provider)
        if provider == "openai":
            reply["output"][0]["content"][0]["text"] = '{"answer":"different"}'
        return reply

    path = tmp_path / "study.sqlite3"
    host = make_host(
        path,
        vault=CredentialVault(b"z" * 32),
        inference_transport=transport,
        suites=(suite,),
        allow_research=True,
    )
    configure_study(host, suite)
    draft = StudyDraft.model_validate(
        {
            "study_id": "paired-1",
            "suite": suite.ref.model_dump(),
            "scope": suite.scope.model_dump(),
            "hypothesis": "Candidate does better on the synthetic case",
            "baseline": {"strategy_id": "standard", "version": "v1"},
            "candidates": [{"strategy_id": "gemini-candidate", "version": "v1"}],
            "max_requests": 2,
            "max_cost_usd": "0.01",
            "minimum_improvement": 1,
            "deadline": datetime.now(UTC) + timedelta(minutes=5),
            "selection": {"min_quality": 1, "min_reliability": 1},
        }
    )
    preview = host.studies.preflight(draft)
    assert preview == host.studies.preflight(draft)
    assert preview.plan.reservation_usd == Decimal("0.001280")
    assert "expected_answer" not in preview.model_dump_json()
    assert not calls
    host.studies.freeze(draft, preview.plan_sha256)
    approval = StudyApproval(
        approval_id="exact-approval",
        plan_sha256=preview.plan_sha256,
        max_requests=2,
        max_cost_usd=preview.plan.reservation_usd,
        expires_at=draft.deadline,
    )
    queued = host.studies.enqueue(suite.scope.project_id, draft.study_id, approval)
    assert host.studies.progress(suite.scope.project_id, draft.study_id).observed == 0
    assert (
        host.studies.enqueue(suite.scope.project_id, draft.study_id, approval) == queued
    )
    job = host.worker.run_one()
    assert job is not None and job.status == "completed"
    assert calls == ["openai", "gemini"]
    progress = host.studies.progress(suite.scope.project_id, draft.study_id)
    assert progress.observed == progress.planned == 2 and progress.report_available
    report = host.studies.report(suite.scope.project_id, draft.study_id)
    assert [row.outcome for row in report.arms] == ["fail", "pass"]
    assert report.selection.action == "recommend"
    assert report.arms[1].improvements == 1
    assert "different" not in report.model_dump_json()
    restarted = make_host(path, vault=CredentialVault(b"z" * 32), suites=(suite,))
    assert restarted.worker.run_one() is None
    assert restarted.studies.recover(suite.scope.project_id, draft.study_id) == report
    assert calls == ["openai", "gemini"]

    # A third required arm can be missing even when the candidate beats baseline.
    third = StrategyRef(strategy_id="third-arm", version="v1")
    missing = preview.plan.attempts[-1]
    expanded = preview.plan.model_copy(
        update={
            "draft": draft.model_copy(
                update={"candidates": (*draft.candidates, third)}
            ),
            "attempts": (
                *preview.plan.attempts,
                missing.model_copy(
                    update={
                        "strategy": third,
                        "intent": missing.intent.model_copy(
                            update={"request_id": "missing-arm"}
                        ),
                    }
                ),
            ),
        }
    )
    journal = {row.request_id: row for row in report.observations}
    incomplete = _report(expanded, journal)
    assert [arm.outcome for arm in incomplete.arms] == ["fail", "pass", "inconclusive"]
    assert (
        incomplete.outcome == "inconclusive"
        and incomplete.selection.action == "abstain"
    )

    # Previously published reports keep their original digest on journal recovery.
    legacy = _report(preview.plan, journal, legacy=True)
    with host.providers.transaction(write=True) as db:
        db.execute(
            "UPDATE provider_studies SET report = ?, report_sha256 = ?",
            (legacy.model_dump_json(), legacy.digest),
        )
    assert restarted.studies.recover(suite.scope.project_id, draft.study_id) == legacy
    assert (
        restarted.studies.report(suite.scope.project_id, draft.study_id).outcome is None
    )
    assert calls == ["openai", "gemini"]


@pytest.mark.parametrize(
    "kind,route",
    [
        ("openai", "/v1/responses"),
        ("anthropic", "/v1/messages"),
        ("gemini", "/v1beta/models/sample-001:generateContent"),
        ("mistral", "/v1/chat/completions"),
    ],
)
def test_exact_wires_review_admission_and_replay(
    tmp_path: Path,
    kind: ProviderKind,
    route: str,
) -> None:
    calls = []

    def transport(
        provider: ProviderKind,
        method: HttpMethod,
        path: str,
        body: bytes | None,
        secret: str,
        timeout: float,
    ) -> dict[str, Any]:
        assert provider == kind and method == "POST" and path == route
        assert secret == "fake-key-provider-fixture"
        assert 0 < timeout <= 10
        assert body is not None
        calls.append(json.loads(body))
        receipt = host.ledger.get(request.scope.project_id, request.request_id)
        assert receipt is not None and receipt.state == "potentially_dispatched"
        return fixture_reply(kind)

    host = make_host(
        tmp_path / "host.sqlite3",
        vault=CredentialVault(b"k" * 32),
        inference_transport=transport,
    )
    request, grant = configure_provider(host, kind)
    key = grant.authorization_id
    review = host.gateway.review(request, authorization_id=key)
    assert review.reviewed_decision_sha256 and review.provider_request_sha256
    assert review.reservation_usd == Decimal("0.000640")
    assert (
        host.gateway.execute(request, authorization_id=key).error_code
        == "provider-review-required"
    )
    assert not calls
    result = host.gateway.execute(
        request,
        authorization_id=key,
        reviewed_decision_sha256=review.reviewed_decision_sha256,
    )
    assert result.status == "executed"
    assert result.output == {"answer": "fixture"}
    assert result.attempt and result.attempt.observation
    assert result.attempt.observation.metrics.cost_usd == Decimal("0.000058")
    assert result.attempt.observation.provider
    assert result.attempt.observation.provider.cached_input_tokens == 2
    assert (
        result.attempt.intent.provider_request_sha256 == review.provider_request_sha256
    )
    (sent,) = calls
    assert sent == _expected_wire(kind)
    assert "fake-key-provider-fixture" not in json.dumps(sent)
    assert "answer" in json.dumps(sent)
    assert (
        host.gateway.execute(
            request,
            authorization_id=key,
            reviewed_decision_sha256=review.reviewed_decision_sha256,
        ).status
        == "replayed"
    )
    second = request.model_copy(update={"request_id": "second"})
    new = host.gateway.review(second, authorization_id=key)
    assert (
        host.gateway.execute(
            second,
            authorization_id=key,
            reviewed_decision_sha256=new.reviewed_decision_sha256,
        ).error_code
        == "provider-connection-quota-exhausted"
    )
    assert len(calls) == 1


def _expected_wire(kind: ProviderKind) -> dict[str, Any]:
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    user = {"role": "user", "content": "Fictional content"}
    if kind == "openai":
        return {
            "model": "sample-001",
            "input": "Fictional content",
            "instructions": "Answer as JSON.",
            "max_output_tokens": 32,
            "store": False,
            "stream": False,
            "tools": [],
            "service_tier": "default",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "aolab_answer",
                    "strict": True,
                    "schema": schema,
                }
            },
        }
    if kind == "anthropic":
        return {
            "model": "sample-001",
            "messages": [user],
            "max_tokens": 32,
            "system": "Answer as JSON.",
            "thinking": {"type": "disabled"},
            "stream": False,
            "service_tier": "standard_only",
            "inference_geo": "global",
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
        }
    if kind == "gemini":
        return {
            "systemInstruction": {"parts": [{"text": "Answer as JSON."}]},
            "contents": [{"role": "user", "parts": [{"text": "Fictional content"}]}],
            "generationConfig": {
                "candidateCount": 1,
                "maxOutputTokens": 32,
                "responseMimeType": "application/json",
                "responseJsonSchema": schema,
            },
        }
    return {
        "model": "sample-001",
        "max_tokens": 32,
        "stream": False,
        "n": 1,
        "messages": [{"role": "system", "content": "Answer as JSON."}, user],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "aolab_answer", "strict": True, "schema": schema},
        },
    }


@pytest.mark.parametrize("kind", ["openai", "anthropic", "gemini", "mistral"])
@pytest.mark.parametrize(
    "failure",
    [
        "auth",
        "rate",
        "timeout",
        "identity",
        "missing",
        "contradictory",
        "invalid",
        "incomplete",
    ],
)
def test_provider_contract_failures_keep_conservative_accounting(
    tmp_path: Path,
    kind: ProviderKind,
    failure: str,
) -> None:
    calls = 0

    def transport(*args: object) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        error = {
            "auth": "provider-authentication-failed",
            "rate": "provider-rate-limited",
            "timeout": "provider-timeout",
        }.get(failure)
        if error:
            raise ProviderError(error)
        reply = fixture_reply(kind)
        usage = "usageMetadata" if kind == "gemini" else "usage"
        if failure == "identity":
            reply["modelVersion" if kind == "gemini" else "model"] = "other-model"
        elif failure == "missing":
            del reply[usage]
        elif failure == "contradictory":
            field = {
                "openai": "input_tokens",
                "anthropic": "input_tokens",
                "gemini": "promptTokenCount",
                "mistral": "prompt_tokens",
            }[kind]
            reply[usage][field] = 10_000
        elif failure == "invalid":
            if kind == "openai":
                reply["output"][0]["content"][0]["text"] = '{"other":1}'
            elif kind == "anthropic":
                reply["content"][0]["text"] = '{"other":1}'
            elif kind == "gemini":
                reply["candidates"][0]["content"]["parts"][0]["text"] = '{"other":1}'
            else:
                reply["choices"][0]["message"]["content"] = '{"other":1}'
        elif kind == "openai":
            reply["status"] = "incomplete"
        elif kind == "anthropic":
            reply["stop_reason"] = "max_tokens"
        elif kind == "gemini":
            reply["candidates"][0]["finishReason"] = "MAX_TOKENS"
        else:
            reply["choices"][0]["finish_reason"] = "length"
        return reply

    host = make_host(
        tmp_path / "failure.sqlite3",
        vault=CredentialVault(b"x" * 32),
        inference_transport=transport,
    )
    request, grant = configure_provider(host, kind)
    review = host.gateway.review(request, authorization_id=grant.authorization_id)
    result = host.gateway.execute(
        request,
        authorization_id=grant.authorization_id,
        reviewed_decision_sha256=review.reviewed_decision_sha256,
    )
    assert (
        result.attempt
        and result.attempt.observation
        and result.attempt.observation.provider
    )
    assert result.status == (
        "executed"
        if failure == "missing"
        else "uncertain"
        if failure == "timeout"
        else "failed"
    )
    telemetry = result.attempt.observation.provider
    if failure not in {"invalid", "incomplete"}:
        assert telemetry.accounting_status == "reservation-retained"
        usage = host.ledger.authorization_usage(grant.authorization_id)
        assert usage and usage.cost_usd == review.reservation_usd
    if failure == "contradictory":
        assert telemetry.usage_status == "invalid"
    assert (
        host.gateway.execute(
            request,
            authorization_id=grant.authorization_id,
            reviewed_decision_sha256=review.reviewed_decision_sha256,
        ).status
        == "replayed"
    )
    assert calls == 1


def test_revocation_between_review_and_execution_avoids_transport(
    tmp_path: Path,
) -> None:
    def refused(*args: object) -> dict[str, Any]:
        pytest.fail("revoked request reached transport")

    host = make_host(
        tmp_path / "host.sqlite3",
        vault=CredentialVault(b"k" * 32),
        inference_transport=refused,
    )
    request, grant = configure_provider(host, "openai")
    review = host.gateway.review(request, authorization_id=grant.authorization_id)
    assert review.provider is not None
    host.providers.revoke_credential(
        review.provider.connection.identity, review.provider.credential
    )
    result = host.gateway.execute(
        request,
        authorization_id=grant.authorization_id,
        reviewed_decision_sha256=review.reviewed_decision_sha256,
    )
    assert result.error_code == "credential-revoked-or-quarantined"
    assert host.ledger.get(request.scope.project_id, request.request_id) is None
    with pytest.raises(ProviderError, match="quarantined"):
        host.providers.resolve_credential(
            CredentialIdentity(
                review.provider.connection.identity,
                review.provider.provider,
                review.provider.credential,
            )
        )


def test_concurrent_grants_share_one_provider_reservation(tmp_path: Path) -> None:
    calls = []

    def transport(*args: object) -> dict[str, Any]:
        calls.append("protected-dispatch")
        return fixture_reply("openai")

    host = make_host(
        tmp_path / "concurrent.sqlite3",
        vault=CredentialVault(b"r" * 32),
        inference_transport=transport,
    )
    first, grant = configure_provider(host, "openai")
    second = first.model_copy(update={"request_id": "different-request"})
    other = grant.model_copy(update={"authorization_id": "different-grant"})
    host.ledger.register_authorization(other)
    barrier = Barrier(2)

    def race(request: RuntimeRequest, grant: RuntimeAuthorization) -> str:
        review = host.gateway.review(request, authorization_id=grant.authorization_id)
        barrier.wait(timeout=5)
        result = host.gateway.execute(
            request,
            authorization_id=grant.authorization_id,
            reviewed_decision_sha256=review.reviewed_decision_sha256,
        )
        return result.error_code or result.status

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = (pool.submit(race, first, grant), pool.submit(race, second, other))
        assert sorted(result.result(timeout=10) for result in results) == [
            "executed",
            "provider-connection-quota-exhausted",
        ]
    assert calls == ["protected-dispatch"]


def _study_fixture(
    tmp_path: Path, transport: ProviderTransport, *, repetitions: int = 2
) -> tuple[RuntimeHost, RuntimeAuthorization, StudyDraft]:
    suite = study_suite()
    host = make_host(
        tmp_path / "study.sqlite3",
        vault=CredentialVault(b"b" * 32),
        inference_transport=transport,
        suites=(suite,),
        allow_research=True,
    )
    grant = configure_study(host, suite)
    draft = StudyDraft(
        study_id="capacity-study",
        suite=suite.ref,
        scope=suite.scope,
        hypothesis="Synthetic comparison",
        baseline=StrategyRef(strategy_id="standard", version="v1"),
        candidates=(StrategyRef(strategy_id="gemini-candidate", version="v1"),),
        repetitions=repetitions,
        max_requests=2 * repetitions,
        max_cost_usd=Decimal("0.01"),
        deadline=datetime.now(UTC) + timedelta(minutes=5),
        minimum_improvement=0,
        selection=SelectionPolicy(min_quality=1, min_reliability=1),
    )
    return host, grant, draft


def _study_approval(host: RuntimeHost, draft: StudyDraft) -> StudyApproval:
    preflight = host.studies.preflight(draft)
    host.studies.freeze(draft, preflight.plan_sha256)
    return StudyApproval(
        approval_id="capacity-approval",
        plan_sha256=preflight.plan_sha256,
        max_requests=len(preflight.plan.attempts),
        max_cost_usd=preflight.plan.reservation_usd,
        expires_at=draft.deadline,
    )


def _use_application_grant(
    host: RuntimeHost, grant: RuntimeAuthorization, request_id: str
) -> None:
    request = RuntimeRequest(
        scope=DeploymentScope(
            project_id=grant.project_id,
            project_version=grant.project_version,
            task_id="answer",
            task_version=1,
        ),
        request_id=request_id,
        deadline=datetime.now(UTC) + timedelta(minutes=2),
        input={"text": "Fictional application request"},
    )
    reviewed = host.gateway.review(request, authorization_id=grant.authorization_id)
    executed = host.gateway.execute(
        request,
        authorization_id=grant.authorization_id,
        reviewed_decision_sha256=reviewed.reviewed_decision_sha256,
    )
    assert executed.status == "executed"


def _echo_provider(kind: ProviderKind, *args: object) -> dict[str, Any]:
    return fixture_reply(kind)


def test_study_rejects_consumed_project_capacity_at_preflight_and_approval(
    tmp_path: Path,
) -> None:
    host, grant, draft = _study_fixture(tmp_path, _echo_provider)
    approval = _study_approval(host, draft)
    for request_id in ("previous-1", "previous-2"):
        _use_application_grant(host, grant, request_id)

    with pytest.raises(ProviderCapacityError) as caught:
        host.studies.preflight(draft)
    assert {
        (issue.scope, issue.resource, issue.required, issue.remaining)
        for issue in caught.value.issues
    } == {("project", "requests", 4, 3), ("project", "model_calls", 4, 3)}

    with pytest.raises(ProviderCapacityError) as refused:
        host.studies.enqueue(draft.scope.project_id, draft.study_id, approval)
    assert refused.value.issues == caught.value.issues
    assert not host.studies.progress(draft.scope.project_id, draft.study_id).approved
    assert host.jobs.get(draft.scope.project_id, draft.study_id) is None


def test_study_checks_each_connection_across_projects(tmp_path: Path) -> None:
    host, _, draft = _study_fixture(tmp_path, _echo_provider)
    other = host.ledger.get_authorization("authorize-gemini")
    assert other is not None
    for index in range(4):
        _use_application_grant(host, other, f"previous-{index}")
    with pytest.raises(ProviderCapacityError) as caught:
        host.studies.preflight(draft)
    assert [
        (row.scope, row.identity, row.resource, row.required, row.remaining)
        for row in caught.value.issues
    ] == [("connection", "fixture-gemini", "requests", 2, 1)]


def test_study_final_refusal_after_concurrent_application_admission(
    tmp_path: Path,
) -> None:
    study_dispatched = Event()
    application_finished = Event()
    calls = []

    def transport(
        kind: ProviderKind,
        method: HttpMethod,
        path: str,
        body: bytes | None,
        key: str,
        timeout: float,
    ) -> dict[str, Any]:
        assert body is not None
        if b"Synthetic prompt" in body:
            calls.append(kind)
            if len(calls) == 1:
                study_dispatched.set()
                assert application_finished.wait(timeout=10)
        return fixture_reply(kind)

    host, grant, draft = _study_fixture(tmp_path, transport)
    approval = _study_approval(host, draft)
    project = draft.scope.project_id
    host.studies.enqueue(project, draft.study_id, approval)
    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(host.worker.run_one)
        try:
            assert study_dispatched.wait(timeout=10)
            for request_id in ("concurrent-1", "concurrent-2"):
                _use_application_grant(host, grant, request_id)
        finally:
            application_finished.set()
        job = running.result(timeout=10)
    assert job is not None and job.status == "completed"
    assert job.summary is not None and job.summary.outcome == "inconclusive"
    report = host.studies.report(project, draft.study_id)
    assert report.outcome == "inconclusive"
    assert report.selection.action == "abstain"
    assert report.selection.reason == "comparison-evidence-incomplete"
    assert report.observations[-1].status == "refused"
    assert report.observations[-1].error_code == "provider-project-quota-exhausted"
    assert report.counts is not None
    assert (report.counts.attempted, report.counts.refused, report.counts.scored) == (
        4,
        1,
        3,
    )
    assert len(calls) == 3
    assert host.studies.recover(project, draft.study_id) == report
    assert host.studies.enqueue(project, draft.study_id, approval) == job


def test_study_uncertain_attempt_keeps_reservation_and_stops(tmp_path: Path) -> None:
    count = 0

    def timeout(*args: object) -> dict[str, Any]:
        nonlocal count
        count += 1
        raise ProviderError("provider-timeout")

    host, _, draft = _study_fixture(tmp_path, timeout)
    approval = _study_approval(host, draft)
    project = draft.scope.project_id
    host.studies.enqueue(project, draft.study_id, approval)
    assert host.worker.run_one() is not None
    report = host.studies.report(project, draft.study_id)
    assert report.counts is not None
    assert report.counts.uncertain == 1 and report.counts.scored == 0
    assert report.outcome == "inconclusive" and report.selection.action == "abstain"
    row = host.ledger.get(project, report.observations[0].request_id)
    assert row is not None and row.dispatch_sha256 is not None
    usage = host.ledger.authorization_usage(row.authorization_id)
    assert usage is not None and usage.cost_usd == row.intent.reservation_usd
    assert host.studies.recover(project, draft.study_id) == report
    assert host.worker.run_one() is None and count == 1


def test_study_interrupted_journal_recovers_only_durable_verdicts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host, _, draft = _study_fixture(tmp_path, _echo_provider)
    approval = _study_approval(host, draft)
    project = draft.scope.project_id
    queued = host.studies.enqueue(project, draft.study_id, approval)
    claim = host.jobs._claim(120)
    assert claim is not None
    original = host.studies._store_observation

    def interrupted(plan: StudyPlan, row: RecordedStudyObservation) -> None:
        if row.request_id != plan.attempts[0].intent.request_id:
            raise RuntimeError("simulated interruption before verdict journal write")
        original(plan, row)

    monkeypatch.setattr(host.studies, "_store_observation", interrupted)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        host.studies.run(queued.submission, lambda: False)
    assert len(host.ledger.project_attempts(project, 1)) == 2
    monkeypatch.setattr(
        host.jobs, "_now", lambda: datetime.now(UTC) + timedelta(minutes=3)
    )
    assert host.jobs.expire() == 1
    report = host.studies.recover(project, draft.study_id)
    assert report.outcome == "inconclusive"
    assert report.selection.action == "abstain"
    assert len(report.observations) == 1 and report.observations[0].passed is True
    assert host.studies.recover(project, draft.study_id) == report
    assert len(host.ledger.project_attempts(project, 1)) == 2


def test_study_approval_and_queue_insertion_roll_back_together(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host, _, draft = _study_fixture(tmp_path, _echo_provider)
    approval = _study_approval(host, draft)
    project = draft.scope.project_id
    original = host.jobs.enqueue

    def fail_after_insert(
        submission: JobSubmission, *, db: sqlite3.Connection | None = None
    ) -> JobReceipt:
        assert db is not None and db.in_transaction
        original(submission, db=db)
        raise JobError("simulated-queue-write-failure")

    with monkeypatch.context() as patch:
        patch.setattr(host.jobs, "enqueue", fail_after_insert)
        with pytest.raises(JobError, match="simulated-queue-write-failure"):
            host.studies.enqueue(project, draft.study_id, approval)
    assert not host.studies.progress(project, draft.study_id).approved
    assert host.jobs.get(project, draft.study_id) is None
    queued = host.studies.enqueue(project, draft.study_id, approval)
    assert host.studies.enqueue(project, draft.study_id, approval) == queued


def test_restored_study_approval_and_queued_job_are_quarantined(tmp_path: Path) -> None:
    host, _, draft = _study_fixture(tmp_path, _echo_provider)
    approval = _study_approval(host, draft)
    project = draft.scope.project_id
    host.studies.enqueue(project, draft.study_id, approval)
    archive = tmp_path / "backup.zip"
    output = tmp_path / "restored"
    create_backup(host.providers.path, archive)
    restore_backup(archive, output)
    restored = make_host(
        output / "aolab.sqlite3",
        vault=CredentialVault(b"b" * 32),
        inference_transport=_echo_provider,
        suites=(study_suite(),),
        allow_research=True,
    )
    assert not restored.studies.progress(project, draft.study_id).approved
    with pytest.raises(ProviderError, match="study-restored-approval-quarantined"):
        restored.studies.enqueue(project, draft.study_id, approval)
    job = restored.worker.run_one()
    assert job is not None and job.status == "failed"
    assert not restored.ledger.project_attempts(project, 1)


@pytest.mark.parametrize(
    "failure,tokens,error",
    [
        (None, (399_936, 64), None),
        ("input-limit", (400_001, 0), "provider-usage-invalid"),
        ("output-limit", (1, 65), "provider-usage-invalid"),
        ("combined-limit", (400_000, 1), "provider-usage-invalid"),
        ("partial-input", (400_001, None), "provider-usage-invalid"),
        ("partial-output", (None, 65), "provider-usage-invalid"),
        ("partial-total", (None, None), "provider-usage-invalid"),
        ("provider-overflow", None, "provider-invalid-request"),
        ("timeout", None, "provider-timeout"),
        ("wrong-snapshot", (20, 5), "provider-model-identity-mismatch"),
    ],
)
def test_context_derived_openai_reservation_and_replay(
    tmp_path: Path,
    failure: str | None,
    tokens: tuple[int | None, int | None] | None,
    error: str | None,
) -> None:
    calls = []

    def transport(
        provider: ProviderKind,
        method: HttpMethod,
        path: str,
        body: bytes | None,
        secret: str,
        timeout: float,
    ) -> dict[str, Any]:
        assert (provider, method, path) == ("openai", "POST", "/v1/responses")
        assert body is not None
        calls.append(json.loads(body))
        if tokens is None:
            assert error is not None
            raise ProviderError(error)
        reply = fixture_reply(provider)
        if failure == "wrong-snapshot":
            reply["model"] = "other-snapshot"
        input_tokens, output_tokens = tokens
        total_tokens = None
        if input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens
        elif failure == "partial-total":
            total_tokens = 400_001
        reply["usage"].update(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )
        reply["usage"]["output_tokens_details"] = {"reasoning_tokens": 0}
        return reply

    host = make_host(
        tmp_path / "context.sqlite3",
        vault=CredentialVault(b"c" * 32),
        inference_transport=transport,
    )
    request, grant = configure_provider(host, "openai", context_derived=True)
    short_grant = grant.model_copy(
        update={
            "authorization_id": "below-context-reservation",
            "max_cost_usd": Decimal("0.300287"),
        }
    )
    host.gateway.validate_authorization_registration(short_grant)
    host.ledger.register_authorization(short_grant)
    refused = host.gateway.review(
        request, authorization_id=short_grant.authorization_id
    )
    assert refused.reservation_usd is None
    assert "provider-reservation-over-budget" in refused.decision.reasons
    assert not calls

    key = grant.authorization_id
    review = host.gateway.review(request, authorization_id=key)
    assert review.reservation_usd == Decimal("0.300288")
    assert review.reviewed_decision_sha256
    result = host.gateway.execute(
        request,
        authorization_id=key,
        reviewed_decision_sha256=review.reviewed_decision_sha256,
    )
    assert result.error_code == error
    assert result.status == (
        "executed"
        if error is None
        else "uncertain"
        if failure == "timeout"
        else "failed"
    )
    assert result.attempt and result.attempt.observation
    telemetry = result.attempt.observation.provider
    assert telemetry
    usage = host.ledger.authorization_usage(key)
    assert usage
    if error:
        assert telemetry.accounting_status == "reservation-retained"
        assert usage.cost_usd == Decimal("0.300288")
    else:
        assert telemetry.accounting_status == "estimated"
        assert result.output == {"answer": "fixture"}
        assert usage.cost_usd == Decimal("0.30023865")
    if error == "provider-usage-invalid":
        assert telemetry.usage_status == "invalid"
    assert (
        host.gateway.execute(
            request,
            authorization_id=key,
            reviewed_decision_sha256=review.reviewed_decision_sha256,
        ).status
        == "replayed"
    )
    assert calls == [
        _expected_wire("openai")
        | {
            "max_output_tokens": 64,
            "reasoning": {"effort": "none"},
            "truncation": "disabled",
        }
    ]


def test_context_derived_openai_requires_verified_protected_contract(
    tmp_path: Path,
) -> None:
    host = make_host(tmp_path / "refuse.sqlite3", vault=CredentialVault(b"c" * 32))
    request, grant = configure_provider(host, "openai", context_derived=True)
    strategy = host.registry.get_strategy(
        request.scope.project_id, 1, StrategyRef(strategy_id="standard", version="v1")
    )
    assert strategy and strategy.provider
    provider = strategy.provider
    connection, model, price = host.providers.resolve(
        provider.identity, grant.project_id
    )

    for unverified in (
        model.model_copy(update={"identity_type": "alias"}),
        model.model_copy(update={"provider": "anthropic"}),
        model.model_copy(update={"verification": None}),
        model.model_copy(update={"context_bound": None}),
        model.model_copy(
            update={
                "context_bound": model.context_bound.model_copy(
                    update={"model": "other-snapshot"}
                )
            }
        ),
        model.model_copy(
            update={
                "context_bound": model.context_bound.model_copy(
                    update={"max_context_tokens": 399_999}
                )
            }
        ),
        model.model_copy(update={"returned_models": ("sample-001", "another-model")}),
    ):
        with pytest.raises(ProviderError, match="^provider-capability-unverified$"):
            prepare((connection, unverified, price), provider, request.input)
    with pytest.raises(ProviderError, match="^provider-capability-unverified$"):
        prepare(
            (connection, model, price),
            provider.model_copy(update={"reasoning_effort": None}),
            request.input,
        )
    with pytest.raises(ProviderError, match="^provider-invalid-input$"):
        prepare(
            (connection, model, price), provider, {"text": "fixture", "history": []}
        )
    with pytest.raises(ProviderError, match="^provider-capability-unverified$"):
        prepare(
            (connection, model, price),
            provider.model_copy(update={"max_output_tokens": 15}),
            request.input,
        )
    smaller = connection.model_copy(
        update={
            "limits": connection.limits.model_copy(
                update={"max_input_tokens": 399_999},
            )
        }
    )
    with pytest.raises(ProviderError, match="^provider-context-bound-unavailable$"):
        prepare((smaller, model, price), provider, request.input)
