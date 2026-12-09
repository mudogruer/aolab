"""Candidate proposal protocol v2: narrowed schemas, sentinels and diagnostics.

The two live rejection classes observed on 2026-12-06 are reproduced here with
a fictional transport. No test reaches a network.
"""

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agent_optimizer_lab.providers.vault import ProviderError
from agent_optimizer_lab.runtime.gateway import (
    ResearchCandidate,
    RuntimeGatewayError,
    RuntimeRequest,
)
from agent_optimizer_lab.runtime.registry import StrategyRef
from agent_optimizer_lab.service.optimization_diagnostics import diagnose
from agent_optimizer_lab.service.provider_fixture import (
    GENERATION_SCOPE,
    OPTIMIZATION_PROJECT,
)
from agent_optimizer_lab.service.provider_optimization import (
    GENERATION_PROTOCOL,
    GENERATION_PROTOCOL_V2,
    PROPOSAL_SCHEMA,
    GenerationRecord,
    ProviderOptimizationPlan,
    constrained_proposal_schema,
)
from agent_optimizer_lab.service.provider_studies import RecordedStudyObservation
from agent_optimizer_lab.structured import ObjectSchema
from test_provider_optimization import BLANK, Fixture, draft, run

ONE = {"max_iterations": 1, "candidates_per_iteration": 1, "max_candidates": 1}


def _choices(schema: ObjectSchema) -> dict[str, tuple[str, ...]]:
    return {field.name: field.choices for field in schema.fields}


def test_constrained_schema_narrows_the_canonical_proposal() -> None:
    prompt_only = constrained_proposal_schema(
        ("compress-prompt", "revise-instructions")
    )
    assert prompt_only.narrows(PROPOSAL_SCHEMA)
    assert _choices(prompt_only) == {
        # Canonical order, approved operations only.
        "operation": ("revise-instructions", "compress-prompt"),
        "system_prompt": (),
        "max_output_tokens": (),
        "reasoning_effort": ("unchanged",),
        "strategy": ("",),
        "rationale": (),
    }
    output_only = constrained_proposal_schema(("adjust-output-limit",))
    assert _choices(output_only)["system_prompt"] == ("",)
    everything = constrained_proposal_schema(
        ("adjust-reasoning", "select-registered-strategy"),
        ("concise@v1",),
        ("low", "medium", "unlisted"),
    )
    assert everything.narrows(PROPOSAL_SCHEMA)
    assert _choices(everything)["reasoning_effort"] == ("unchanged", "low", "medium")
    assert _choices(everything)["strategy"] == ("", "concise@v1")


def test_narrowing_rejects_widened_or_reshaped_schemas() -> None:
    canonical = PROPOSAL_SCHEMA.model_dump(mode="json")
    widened = json.loads(json.dumps(canonical))
    widened["fields"][0]["choices"].append("run-shell")
    assert not ObjectSchema.model_validate(widened).narrows(PROPOSAL_SCHEMA)
    unconstrained = json.loads(json.dumps(canonical))
    unconstrained["fields"][0]["choices"] = []
    assert not ObjectSchema.model_validate(unconstrained).narrows(PROPOSAL_SCHEMA)
    reordered = {"fields": list(reversed(canonical["fields"]))}
    assert not ObjectSchema.model_validate(reordered).narrows(PROPOSAL_SCHEMA)
    retyped = json.loads(json.dumps(canonical))
    retyped["fields"][2]["kind"] = "number"
    assert not ObjectSchema.model_validate(retyped).narrows(PROPOSAL_SCHEMA)
    assert PROPOSAL_SCHEMA.narrows(PROPOSAL_SCHEMA)


def test_generator_request_carries_only_the_approved_operations(
    tmp_path: Path,
) -> None:
    fixture = Fixture(tmp_path)
    value = draft(
        allowed_operations=("revise-instructions", "compress-prompt"),
        limits=ONE,
    )
    plan = fixture.host.optimizations.preflight(value).plan
    assert plan.protocol == GENERATION_PROTOCOL_V2
    assert plan.proposal_schema is not None
    run(fixture.host, value)
    (generation,) = fixture.generations
    properties = generation["text"]["format"]["schema"]["properties"]
    assert properties["operation"]["enum"] == [
        "revise-instructions",
        "compress-prompt",
    ]
    assert properties["strategy"]["enum"] == [""]
    assert properties["reasoning_effort"]["enum"] == ["unchanged"]
    assert "enum" not in properties["system_prompt"]
    document = json.loads(generation["input"])
    assert document["protocol"] == GENERATION_PROTOCOL_V2
    assert document["allowed_operations"] == ["revise-instructions", "compress-prompt"]
    assert set(document["field_rules"]) == {"revise-instructions", "compress-prompt"}
    assert document["unchanged_values"] == BLANK
    assert [example["operation"] for example in document["examples"]] == [
        "revise-instructions",
        "compress-prompt",
    ]
    for example in document["examples"]:
        assert set(example) == {field.name for field in PROPOSAL_SCHEMA.fields}
        assert example["max_output_tokens"] == 0
        assert example["strategy"] == ""
    assert document["alternatives"] == []


def test_live_run_one_unapproved_operation_is_invalid_output(tmp_path: Path) -> None:
    # Live run 1 proposed an output limit of 32 while only prompt changes were
    # approved. The narrowed schema makes that reply invalid output.
    fixture = Fixture(
        tmp_path,
        lambda document: {
            **BLANK,
            "operation": "adjust-output-limit",
            "max_output_tokens": 32,
            "rationale": "Shorter answers.",
        },
    )
    value = draft(
        allowed_operations=("revise-instructions", "compress-prompt"),
        limits=ONE,
    )
    _, report = run(fixture.host, value)
    (row,) = report.candidates
    assert row.candidate.validation_reasons == ("generator-output-invalid",)
    assert row.generation.observation.status == "failed"
    assert row.generation.observation.valid_output is False
    assert row.generation.proposal is None
    assert row.evaluation is None
    assert report.recommendation == "abstain"
    # Three cases, one generation: every call is accounted.
    assert report.usage.model_calls == 4
    assert report.usage.accounted_cost_usd > 0


def test_live_run_two_copied_current_prompt_is_read_as_unchanged(
    tmp_path: Path,
) -> None:
    # Live run 2 proposed 64 -> 128 and also filled another field. Repeating
    # the field's current value changes nothing and is recorded as normalized.
    fixture = Fixture(
        tmp_path,
        lambda document: {
            **BLANK,
            "operation": "adjust-output-limit",
            "max_output_tokens": 128,
            "system_prompt": document["incumbent"]["system_prompt"],
            "rationale": "Allow longer answers.",
        },
    )
    value = draft(
        allowed_operations=("revise-instructions", "adjust-output-limit"),
        limits=ONE,
    )
    _, report = run(fixture.host, value)
    (row,) = report.candidates
    assert row.candidate.accepted is True
    assert row.candidate.normalized_fields == ("system_prompt",)
    assert row.candidate.offending_fields == ()
    assert row.candidate.provider is not None
    assert row.candidate.provider.max_output_tokens == 128
    assert row.candidate.provider.system_prompt == "Answer as JSON."
    assert row.evaluation is not None
    assert row.evaluation.observed == 3


def test_live_run_two_changed_extra_field_names_the_offending_field(
    tmp_path: Path,
) -> None:
    fixture = Fixture(
        tmp_path,
        lambda document: {
            **BLANK,
            "operation": "adjust-output-limit",
            "max_output_tokens": 128,
            "system_prompt": "Answer as JSON, in more detail.",
            "rationale": "Allow longer answers.",
        },
    )
    value = draft(
        allowed_operations=("revise-instructions", "adjust-output-limit"),
        limits=ONE,
    )
    _, report = run(fixture.host, value)
    (row,) = report.candidates
    assert row.candidate.validation_reasons == ("unexpected-field-change",)
    assert row.candidate.offending_fields == ("system_prompt",)
    assert row.candidate.normalized_fields == ()
    assert row.evaluation is None


def test_missing_target_change_is_reported_on_the_target_field(
    tmp_path: Path,
) -> None:
    fixture = Fixture(
        tmp_path,
        lambda document: {
            **BLANK,
            "operation": "adjust-output-limit",
            "rationale": "Forgot the value.",
        },
    )
    value = draft(allowed_operations=("adjust-output-limit",), limits=ONE)
    _, report = run(fixture.host, value)
    (row,) = report.candidates
    assert row.candidate.validation_reasons == ("unexpected-field-change",)
    assert row.candidate.offending_fields == ("max_output_tokens",)


def test_v1_plans_keep_exact_field_semantics(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    value = draft(allowed_operations=("adjust-output-limit",), limits=ONE)
    plan = fixture.host.optimizations.preflight(value).plan
    stored = plan.model_dump(mode="json")
    stored["protocol"] = GENERATION_PROTOCOL
    del stored["proposal_schema"]
    legacy = ProviderOptimizationPlan.model_validate(stored)
    # A stored v1 plan round-trips without gaining the v2 field.
    assert "proposal_schema" not in legacy.model_dump(mode="json")
    with pytest.raises(ValidationError):
        ProviderOptimizationPlan.model_validate(
            {**stored, "protocol": GENERATION_PROTOCOL_V2}
        )
    _, cases = fixture.host.optimizations._cases(value)
    generation = GenerationRecord(
        iteration=1,
        index=1,
        request_id="fictional-generation",
        generator=value.generator,
        generator_model=plan.generator_provider,
        protocol=GENERATION_PROTOCOL,
        input_sha256="0" * 64,
        observation=RecordedStudyObservation(
            request_id="fictional-generation", status="executed", valid_output=True
        ),
        proposal={
            **BLANK,
            "operation": "adjust-output-limit",
            "max_output_tokens": 128,
            "system_prompt": "Answer as JSON.",
            "rationale": "Copies the current prompt.",
        },
    )
    optimizations = fixture.host.optimizations
    old = optimizations._validate(legacy, cases, {}, generation)
    assert old.validation_reasons == ("unexpected-field-change",)
    assert old.offending_fields == ("system_prompt",)
    new = optimizations._validate(plan, cases, {}, generation)
    assert new.accepted is True
    assert new.normalized_fields == ("system_prompt",)


def test_gateway_admits_only_narrowing_generator_schemas(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    host = fixture.host
    generator_ref = StrategyRef(strategy_id="generator", version="v1")
    strategy = host.registry.get_strategy(OPTIMIZATION_PROJECT, 1, generator_ref)
    assert strategy and strategy.provider
    request = RuntimeRequest(
        scope=GENERATION_SCOPE,
        request_id="probe-narrowing",
        input={"text": "Fictional"},
        deadline=datetime.now(UTC) + timedelta(minutes=5),
    )

    def intent(schema: ObjectSchema | None) -> Any:
        assert strategy and strategy.provider
        candidate = ResearchCandidate(
            parent=generator_ref,
            candidate_id="constrained-generator",
            provider=strategy.provider.model_copy(update={"output_schema": schema}),
        )
        return host.gateway.study_intent(
            request, candidate.ref, max_cost=Decimal("1"), candidate=candidate
        )

    narrowed = constrained_proposal_schema(("revise-instructions",))
    assert intent(narrowed).reservation_usd > 0
    widened = PROPOSAL_SCHEMA.model_dump(mode="json")
    widened["fields"][0]["choices"].append("run-shell")
    for schema in (ObjectSchema.model_validate(widened), None):
        with pytest.raises(RuntimeGatewayError, match="candidate-out-of-scope"):
            intent(schema)


def test_diagnosis_explains_a_rejected_only_run(tmp_path: Path) -> None:
    fixture = Fixture(
        tmp_path,
        lambda document: {
            **BLANK,
            "operation": "adjust-output-limit",
            "max_output_tokens": 128,
            "system_prompt": "Answer as JSON, in more detail.",
            "rationale": "Allow longer answers.",
        },
    )
    value = draft(
        allowed_operations=("revise-instructions", "adjust-output-limit"),
        limits=ONE,
    )
    _, report = run(fixture.host, value)
    plan = fixture.host.optimizations.plan(OPTIMIZATION_PROJECT, value.optimization_id)
    diagnosis = diagnose(plan, report)
    assert diagnosis.outcome == "rejected-without-evaluation"
    assert "not optimization evidence" in diagnosis.summary
    assert diagnosis.baseline_preserved_reason is not None
    assert diagnosis.allowed_operations == value.allowed_operations
    (row,) = diagnosis.candidates
    assert row.evaluated is False and row.accepted is False
    assert row.offending_fields == ("system_prompt",)
    (finding,) = row.findings
    assert finding.field == "system_prompt"
    assert finding.expected == "unchanged ('')"
    assert finding.observed == "new instructions, 31 characters"
    assert "not evaluated" in row.explanation
    assert row.next_step
    assert diagnosis.report_sha256 == report.digest


def test_diagnosis_derives_offending_fields_for_older_records(
    tmp_path: Path,
) -> None:
    fixture = Fixture(
        tmp_path,
        lambda document: {
            **BLANK,
            "operation": "adjust-output-limit",
            "max_output_tokens": 128,
            "system_prompt": "Answer as JSON.",
            "rationale": "Copies the prompt.",
        },
    )
    value = draft(
        allowed_operations=("revise-instructions", "adjust-output-limit"),
        limits=ONE,
    )
    _, report = run(fixture.host, value)
    plan = fixture.host.optimizations.plan(OPTIMIZATION_PROJECT, value.optimization_id)
    # Simulate a v1 record written before offending fields were recorded.
    (row,) = report.candidates
    old_candidate = row.candidate.model_copy(
        update={
            "accepted": False,
            "validation_reasons": ("unexpected-field-change",),
            "offending_fields": (),
            "normalized_fields": (),
        }
    )
    legacy_report = report.model_copy(
        update={
            "candidates": (
                row.model_copy(update={"candidate": old_candidate, "evaluation": None}),
            ),
            "recommendation": "abstain",
            "recommended_candidate_id": None,
        }
    )
    legacy_plan = plan.model_copy(
        update={"protocol": GENERATION_PROTOCOL, "proposal_schema": None}
    )
    (explained,) = diagnose(legacy_plan, legacy_report).candidates
    assert explained.offending_fields == ("system_prompt",)
    assert explained.findings[0].expected == "unchanged ('')"


def test_diagnosis_of_a_recommendation_points_to_held_out(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    value = draft()
    _, report = run(fixture.host, value)
    plan = fixture.host.optimizations.plan(OPTIMIZATION_PROJECT, value.optimization_id)
    diagnosis = diagnose(plan, report)
    assert diagnosis.outcome == "recommended-awaiting-held-out"
    assert diagnosis.baseline_preserved_reason is None
    assert any("held-out" in step for step in diagnosis.next_steps)
    assert any(row.evaluated for row in diagnosis.candidates)


def test_new_reports_split_tokens_and_old_formats_still_verify(
    tmp_path: Path,
) -> None:
    fixture = Fixture(tmp_path)
    value = draft(
        limits=ONE,
        phase_limits={
            "generation_calls": 1,
            "reflection_calls": 0,
            "evaluation_calls": 6,
        },
    )
    _, report = run(fixture.host, value)
    assert report.format_version == 4
    assert report.search_consumption is not None
    assert report.search_consumption.unsettled_cost_requests == 0
    assert report.baseline.input_tokens is not None
    assert report.baseline.output_tokens is not None
    assert report.baseline.total_tokens == (
        report.baseline.input_tokens + report.baseline.output_tokens
    )
    optimizations = fixture.host.optimizations
    # Verify the fields and digests of the previous report formats.
    plan = optimizations.plan(OPTIMIZATION_PROJECT, value.optimization_id)
    records = optimizations._records(plan)
    with optimizations._providers.transaction() as db:
        approval = optimizations._approval(
            optimizations._row(db, OPTIMIZATION_PROJECT, value.optimization_id)
        )
    three = optimizations._report(plan, approval, records, 3)
    three_payload = three.model_dump(mode="json")
    assert "unsettled_cost_requests" not in three_payload["search_consumption"]
    # Format 2 omits case error codes; a stored format 2 report still verifies.
    two = optimizations._report(plan, approval, records, 2)
    assert two.model_dump(mode="json")["format_version"] == 2
    assert all(
        "error_code" not in row
        for row in two.model_dump(mode="json")["baseline"]["case_results"]
    )
    old = optimizations._report(plan, approval, records, 1)
    dumped = old.model_dump(mode="json")
    assert "format_version" not in dumped
    assert "input_tokens" not in dumped["baseline"]
    for historical in (three, two, old):
        with optimizations._providers.transaction(write=True) as db:
            db.execute(
                """UPDATE provider_optimizations SET report_sha256 = ?, report = ?
                WHERE project_id = ? AND optimization_id = ?""",
                (
                    historical.digest,
                    historical.model_dump_json(),
                    OPTIMIZATION_PROJECT,
                    value.optimization_id,
                ),
            )
        assert (
            optimizations.report(OPTIMIZATION_PROJECT, value.optimization_id)
            == historical
        )
        assert (
            optimizations.recover(OPTIMIZATION_PROJECT, value.optimization_id).digest
            == historical.digest
        )


def test_proposal_schema_endpoint_serves_the_canonical_schema(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from api_auth import _headers, _token

    host = Fixture(tmp_path).host
    with TestClient(host.app(), base_url="https://testserver") as client:
        assert client.get("/v1/optimization-proposal-schema").status_code == 401
        reader = _headers(_token(host, "schema-reader", OPTIMIZATION_PROJECT))
        served = client.get("/v1/optimization-proposal-schema", headers=reader)
    assert served.status_code == 200
    assert ObjectSchema.model_validate(served.json()) == PROPOSAL_SCHEMA


class _Rejecting(Fixture):
    """Fictional provider that rejects the credential for selected requests."""

    def __init__(self, tmp_path: Path, rejects: Any) -> None:
        self.rejects = rejects
        super().__init__(tmp_path)

    def transport(self, kind, method, path, body, key, timeout):
        fields = json.loads(body)
        if self.rejects(fields):
            self.calls.append(fields)
            raise ProviderError(
                "provider-authentication-failed", status=401, detail="invalid_api_key"
            )
        return super().transport(kind, method, path, body, key, timeout)


def _is_generation(fields: dict[str, Any]) -> bool:
    return "operation" in fields["text"]["format"]["schema"]["properties"]


def test_unmeasurable_baseline_stops_before_any_generation(tmp_path: Path) -> None:
    fixture = _Rejecting(tmp_path, lambda fields: True)
    value = draft(allowed_operations=("revise-instructions",), limits=ONE)
    _, report = run(fixture.host, value)
    assert report.stopping_reason == "baseline-unavailable"
    assert fixture.generations == [] and report.candidates == ()
    assert report.recommendation == "abstain"
    assert report.baseline.total_tokens is None
    assert {row.error_code for row in report.baseline.case_results} == {
        "provider-authentication-failed"
    }
    plan = fixture.host.optimizations.plan(OPTIMIZATION_PROJECT, value.optimization_id)
    diagnosis = diagnose(plan, report)
    assert diagnosis.outcome == "baseline-unavailable"
    assert diagnosis.baseline_errors == ("provider-authentication-failed",)
    assert any("rotate the credential" in step for step in diagnosis.next_steps)
    assert not any("structured" in step for step in diagnosis.next_steps)
    assert (
        fixture.host.optimizations.recover(
            OPTIMIZATION_PROJECT, value.optimization_id
        ).digest
        == report.digest
    )


def test_failed_generation_dispatch_is_not_blamed_on_the_schema(
    tmp_path: Path,
) -> None:
    fixture = _Rejecting(tmp_path, _is_generation)
    value = draft(
        allowed_operations=("revise-instructions", "adjust-output-limit"),
        limits=ONE,
    )
    _, report = run(fixture.host, value)
    (summary,) = report.candidates
    assert summary.candidate.validation_reasons == ("generator-output-invalid",)
    assert summary.generation.observation.error_code == (
        "provider-authentication-failed"
    )
    plan = fixture.host.optimizations.plan(OPTIMIZATION_PROJECT, value.optimization_id)
    (row,) = diagnose(plan, report).candidates
    assert row.explanation.startswith(
        "The generator request failed (provider-authentication-failed), so no "
        "proposal was received."
    )
    assert row.next_step is not None
    assert "credential" in row.next_step
    assert "structured" not in row.next_step and "fewer" not in row.next_step


def test_fewer_operations_advice_needs_more_than_one_operation(
    tmp_path: Path,
) -> None:
    def proposal(document: dict[str, Any]) -> dict[str, Any]:
        return {
            **BLANK,
            "operation": "revise-instructions",
            "system_prompt": "Answer as JSON.",
            "max_output_tokens": 128,
            "rationale": "Change two fields.",
        }

    for operations, advised in (
        (("revise-instructions",), False),
        (("revise-instructions", "adjust-output-limit"), True),
    ):
        fixture = Fixture(tmp_path / str(len(operations)), proposal)
        value = draft(allowed_operations=operations, limits=ONE)
        _, report = run(fixture.host, value)
        plan = fixture.host.optimizations.plan(
            OPTIMIZATION_PROJECT, value.optimization_id
        )
        (row,) = diagnose(plan, report).candidates
        assert row.reasons == ("unexpected-field-change",)
        assert ("fewer operations" in (row.next_step or "")) is advised
