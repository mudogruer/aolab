"""Structured execution and deterministic evaluator boundary regression."""

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent_optimizer_lab.control import input_digest
from agent_optimizer_lab.optimization.selection import SelectionPolicy
from agent_optimizer_lab.providers.catalog import ProviderKind, RecordRef
from agent_optimizer_lab.providers.inference import prepare
from agent_optimizer_lab.providers.vault import CredentialVault, ProviderError
from agent_optimizer_lab.runtime.registry import StrategyRef
from agent_optimizer_lab.service.host import make_host
from agent_optimizer_lab.service.provider_fixture import (
    configure_provider,
    configure_study,
    fixture_reply,
    study_suite,
)
from agent_optimizer_lab.service.provider_studies import (
    DevelopmentCase,
    StudyApproval,
    StudyDraft,
)
from agent_optimizer_lab.service.research_assets import (
    EvaluatorDefinition,
    RegisterManagedSuite,
    ResearchAssets,
)
from agent_optimizer_lab.structured import ObjectSchema
from agent_optimizer_lab.workflow import exact_match_policy_digest

SCHEMA = ObjectSchema.model_validate(
    {
        "fields": [
            {"name": "label", "kind": "string", "choices": ["yes", "no"]},
            {"name": "count", "kind": "integer"},
        ]
    }
)


def response(kind, output):
    reply = fixture_reply(kind)
    raw = json.dumps(output)
    if kind == "openai":
        reply["output"][0]["content"][0]["text"] = raw
    elif kind == "anthropic":
        reply["content"][0]["text"] = raw
    elif kind == "gemini":
        reply["candidates"][0]["content"]["parts"][0]["text"] = raw
    else:
        reply["choices"][0]["message"]["content"] = raw
    return reply


@pytest.mark.parametrize("kind", ["openai", "anthropic", "gemini", "mistral"])
@pytest.mark.parametrize(
    "output,valid",
    [
        ({"label": "yes", "count": 2}, True),
        ({"label": "maybe", "count": 2}, False),
        ({"label": "yes", "count": True}, False),
        ({"label": "yes", "count": 2, "code": "ignored"}, False),
    ],
)
def test_exact_schema_is_sent_validated_and_replayed(
    tmp_path: Path,
    kind: ProviderKind,
    output,
    valid: bool,
) -> None:
    calls = []

    def transport(kind, method, path, body, secret, timeout):
        fields = json.loads(body)
        wire = {
            "openai": lambda: fields["text"]["format"]["schema"],
            "anthropic": lambda: fields["output_config"]["format"]["schema"],
            "gemini": lambda: fields["generationConfig"]["responseJsonSchema"],
            "mistral": lambda: fields["response_format"]["json_schema"]["schema"],
        }[kind]()
        assert wire == SCHEMA.json_schema()
        calls.append(fields)
        return response(kind, output)

    host = make_host(
        tmp_path / "host.sqlite3",
        vault=CredentialVault(b"x" * 32),
        inference_transport=transport,
    )
    request, grant = configure_provider(host, kind, output_schema=SCHEMA)
    review = host.gateway.review(request, authorization_id=grant.authorization_id)
    assert review.reservation_usd is not None
    result = host.gateway.execute(
        request,
        authorization_id=grant.authorization_id,
        reviewed_decision_sha256=review.reviewed_decision_sha256,
    )
    assert result.status == ("executed" if valid else "failed")
    assert result.output == (output if valid else None)
    if not valid:
        assert result.error_code == "provider-output-contract-failed"
    assert result.attempt and result.attempt.observation
    assert result.attempt.observation.output_valid is valid
    assert (
        host.gateway.execute(request, authorization_id=grant.authorization_id).status
        == "replayed"
    )
    assert len(calls) == 1


def test_context_attestation_cannot_silently_change_output_contract(
    tmp_path: Path,
) -> None:
    host = make_host(tmp_path / "context.sqlite3", vault=CredentialVault(b"x" * 32))
    request, _ = configure_provider(host, "openai", context_derived=True)
    strategy = host.registry.get_strategy(
        "fixture-openai", 1, StrategyRef(strategy_id="standard", version="v1")
    )
    assert strategy and strategy.provider
    configured = host.providers.resolve(strategy.provider.identity, "fixture-openai")
    with pytest.raises(ProviderError, match="capability-unverified"):
        prepare(
            configured,
            strategy.provider.model_copy(update={"output_schema": SCHEMA}),
            request.input,
        )


@pytest.mark.parametrize(
    "value",
    [
        {"fields": []},
        {"fields": [{"name": "x", "kind": "array"}]},
        {"fields": [{"name": "x", "kind": "integer", "choices": ["1"]}]},
        {"fields": [{"name": "x", "kind": "string"}] * 2},
        {
            "fields": [
                {"name": "x", "kind": "string", "$ref": "https://example.invalid"}
            ]
        },
    ],
)
def test_schema_subset_rejects_unsupported_or_ambiguous_definitions(value) -> None:
    with pytest.raises(ValidationError):
        ObjectSchema.model_validate(value)


def test_combined_criteria_are_bounded_and_do_not_coerce() -> None:
    evaluator = EvaluatorDefinition.model_validate(
        {
            "title": "Schema and selected truth",
            "method": "all",
            "criteria": [
                {"method": "schema", "output_schema": SCHEMA.model_dump()},
                {"method": "json-fields", "fields": ["label"]},
            ],
        }
    )
    assert evaluator.compare({"label": "yes", "count": 2}, {"label": "yes", "count": 9})
    assert not evaluator.compare(
        {"label": "no", "count": 2}, {"label": "yes", "count": 2}
    )
    assert not evaluator.compare(
        {"label": "yes", "count": True}, {"label": "yes", "count": 2}
    )
    for criteria in (
        [],
        [{"method": "exact-match"}],
        [{"method": "exact-match"}] * 9,
        [{"method": "all", "criteria": []}, {"method": "exact-match"}],
    ):
        with pytest.raises(ValidationError):
            EvaluatorDefinition.model_validate(
                {"title": "Invalid", "method": "all", "criteria": criteria}
            )
    numbers = ObjectSchema.model_validate({"fields": [{"name": "n", "kind": "number"}]})
    for bad in (True, float("inf"), float("nan"), 10**400):
        assert not numbers.accepts({"n": bad})


def test_legacy_serialization_and_exact_match_are_unchanged() -> None:
    legacy = {"title": "Original", "method": "exact-match", "fields": []}
    assert EvaluatorDefinition.model_validate(legacy).model_dump(mode="json") == legacy
    suite = study_suite()
    assert suite.evaluator_digest == exact_match_policy_digest()
    assert "evaluator" not in suite.model_dump()
    case = suite.cases[0]
    assert case.model_dump() == {
        "case_id": "fictional-case",
        "text": "Synthetic prompt",
        "expected_answer": "fixture",
    }
    assert suite.score({"answer": "fixture"}, case)
    assert not suite.score({"answer": "FIXTURE"}, case)
    assert not suite.score({"answer": "fixture", "extra": 1}, case)


@pytest.mark.parametrize(
    "method,expected_pass",
    [("exact-match", False), ("json-fields", True), ("schema", True), ("all", True)],
)
def test_published_structured_study_keeps_gold_out_of_transport(
    tmp_path: Path,
    method: str,
    expected_pass: bool,
) -> None:
    calls = []

    def transport(kind, verb, path, body, key, timeout):
        assert b"private-gold" not in body and b"held-out" not in body
        assert b"expected" not in body
        calls.append(body)
        return response(kind, {"label": "yes", "count": 2})

    base = study_suite()
    suite = base.model_copy(
        update={
            "cases": (
                DevelopmentCase(
                    case_id="public",
                    text="Fictional input",
                    expected_object={"label": "yes", "count": 9},
                ),
            )
        }
    )
    state = tmp_path / "study.sqlite3"
    host = make_host(
        state,
        vault=CredentialVault(b"x" * 32),
        inference_transport=transport,
        suites=(suite,),
        allow_research=True,
    )
    configure_study(host, suite, output_schema=SCHEMA)
    assets = ResearchAssets(state)
    project = suite.scope.project_id
    dataset = {
        "title": "Separated data",
        "cases": [
            {
                "case_id": "dev",
                "split": "development",
                "input": "Fictional input",
                "expected": {
                    "label": "yes",
                    "count": 9,
                    "private-gold": "not transmitted",
                },
            },
            {
                "case_id": "held-out",
                "split": "evaluation",
                "input": "held-out input",
                "expected": {"label": "private-gold", "count": 1},
            },
        ],
    }
    evaluator = {"title": "Published evaluator", "method": method}
    if method == "json-fields":
        evaluator["fields"] = ["label"]
    if method == "schema":
        evaluator["output_schema"] = SCHEMA.model_dump()
    if method == "all":
        evaluator["criteria"] = [
            {"method": "schema", "output_schema": SCHEMA.model_dump()},
            {"method": "json-fields", "fields": ["label"]},
        ]
    # Use the same public asset API as the Workstation.
    from fastapi.testclient import TestClient

    from api_auth import _headers, _token

    with TestClient(host.app(), base_url="https://testserver") as client:
        for kind, definition in (("datasets", dataset), ("evaluators", evaluator)):
            url = f"/v1/research-assets/evidence/{kind}/sample"
            headers = _headers(_token(host, "owner-" + kind))
            saved = client.put(
                url + "/draft",
                params={"project_id": project},
                headers=headers,
                json={"definition": definition},
            )
            assert saved.status_code == 200, saved.text
            published = client.post(
                url + "/publish",
                params={"project_id": project},
                headers=headers,
                json={"expected_edit": 1},
            )
            assert published.status_code == 200
    linked = host.studies.link_assets(
        RegisterManagedSuite(
            synthetic_development=True,
            source_task=suite.scope,
            task_version=2,
            dataset=RecordRef(identity="sample", revision=1),
            evaluator=RecordRef(identity="sample", revision=1),
        )
    )
    draft = StudyDraft(
        study_id="structured",
        suite=linked.ref,
        scope=linked.scope,
        hypothesis="A structured candidate preserves label quality.",
        baseline=StrategyRef(strategy_id="standard", version="v1"),
        candidates=(StrategyRef(strategy_id="gemini-candidate", version="v1"),),
        max_requests=2,
        max_cost_usd=Decimal("0.01"),
        deadline=datetime.now(UTC) + timedelta(minutes=5),
        minimum_improvement=0,
        selection=SelectionPolicy(
            profile="quality-first", min_quality=0, min_reliability=0
        ),
    )
    prepared = host.studies.preflight(draft)
    assert "private-gold" not in prepared.model_dump_json()
    assert "held-out" not in prepared.model_dump_json()
    host.studies.freeze(draft, prepared.plan_sha256)
    host.studies.enqueue(
        project,
        draft.study_id,
        StudyApproval(
            approval_id="structured-owner-approval",
            plan_sha256=prepared.plan_sha256,
            max_requests=2,
            max_cost_usd=Decimal("0.01"),
            expires_at=draft.deadline,
        ),
    )
    job = host.worker.run_one()
    assert job and job.status == "completed"
    report = host.studies.recover(project, draft.study_id)
    assert len(calls) == 2
    assert all(row.passed is expected_pass for row in report.observations)
    # Restart recovers exactly the same immutable score evidence without transport.
    restarted = make_host(state, vault=CredentialVault(b"x" * 32))
    assert restarted.studies.recover(project, draft.study_id).digest == report.digest
    assert len(calls) == 2
    revision = assets.revision(
        project, "evaluators", RecordRef(identity="sample", revision=1)
    )
    task = host.registry.get_task(linked.scope)
    assert task is not None
    if method != "exact-match":
        assert task.decision.evaluator_sha256 == input_digest(revision.definition)


@pytest.mark.parametrize(
    "definition,structured,compatible",
    [
        ({"method": "exact-match"}, False, True),
        ({"method": "exact-match"}, True, True),
        ({"method": "normalized-string"}, False, True),
        ({"method": "normalized-string"}, True, False),
        ({"method": "json-fields", "fields": ["answer"]}, False, True),
        ({"method": "json-fields", "fields": ["label"]}, False, False),
        ({"method": "json-fields", "fields": ["label"]}, True, True),
        ({"method": "schema", "output_schema": SCHEMA.model_dump()}, False, False),
        ({"method": "schema", "output_schema": SCHEMA.model_dump()}, True, True),
        (
            {
                "method": "schema",
                "output_schema": {"fields": [{"name": "answer", "kind": "string"}]},
            },
            False,
            True,
        ),
        (
            {
                "method": "all",
                "criteria": [
                    {"method": "exact-match"},
                    {"method": "normalized-string"},
                ],
            },
            False,
            False,
        ),
        (
            {
                "method": "all",
                "criteria": [
                    {"method": "schema", "output_schema": SCHEMA.model_dump()},
                    {"method": "json-fields", "fields": ["label"]},
                ],
            },
            False,
            False,
        ),
    ],
)
def test_study_rejects_evaluators_that_can_never_pass(
    definition, structured: bool, compatible: bool
) -> None:
    from agent_optimizer_lab.service.provider_studies import evaluator_compatible

    evaluator = EvaluatorDefinition.model_validate({"title": "Fixture", **definition})
    assert evaluator_compatible(evaluator, structured=structured) is compatible
