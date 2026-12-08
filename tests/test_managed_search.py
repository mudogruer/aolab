"""Acceptance of native random and official GEPA searches through the gateway."""

import json
from pathlib import Path

import pytest

from agent_optimizer_lab.providers.vault import ProviderError
from test_comparative import ComparativeFixture, _submission
from test_provider_optimization import draft, run


def test_seeded_search_validation_and_selection(tmp_path: Path) -> None:
    summaries = []
    for name in ("first", "second"):
        fixture = ComparativeFixture(tmp_path / name)
        value = draft(
            generation_mode="random",
            prompt_space={
                "seed": 77,
                "prompts": ["Answer fixture.", "", "Answer fixture."],
            },
            phase_limits={
                "generation_calls": 0,
                "reflection_calls": 0,
                "evaluation_calls": 6,
            },
            allowed_operations=("revise-instructions",),
            limits={
                "max_iterations": 1,
                "candidates_per_iteration": 3,
                "max_candidates": 3,
            },
        )
        _, report = run(fixture.host, value)
        assert not fixture.generations
        assert report.search_consumption is not None
        assert report.search_consumption.evaluation_calls == report.usage.requests == 6
        assert report.search_consumption.reflection_calls == 0
        assert [row.candidate.accepted for row in report.candidates].count(True) == 1
        assert [row.generation.sample_index for row in report.candidates] == [1, 2, 0]
        assert report.recommendation == "recommend"
        summaries.append([row.candidate.candidate_sha256 for row in report.candidates])
    assert summaries[0] == summaries[1]


def test_official_gepa_with_governed_reflection(tmp_path: Path) -> None:
    pytest.importorskip("gepa")
    fixture = ComparativeFixture(tmp_path)
    value = draft(
        generation_mode="gepa",
        gepa={
            "seed": 7,
            "training_case_ids": ["dev-1", "dev-2"],
            "validation_case_ids": ["dev-3"],
            "max_metric_calls": 10,
        },
        phase_limits={
            "generation_calls": 0,
            "reflection_calls": 1,
            "evaluation_calls": 6,
        },
        allowed_operations=("revise-instructions",),
        limits={
            "max_iterations": 1,
            "candidates_per_iteration": 1,
            "max_candidates": 1,
        },
    )
    before = len(fixture.calls)
    prepared = fixture.host.optimizations.preflight(value)
    assert prepared.plan.draft.gepa is not None
    assert prepared.plan.draft.gepa.version == "0.1.4"
    assert len(fixture.calls) == before
    _, report = run(fixture.host, value)
    assert report.gepa_selection is not None and report.gepa_selection.scores == (
        0.0,
        1.0,
    )
    assert report.gepa_selection.candidate_id == report.recommended_candidate_id
    assert report.search_consumption is not None
    assert report.search_consumption.reflection_calls == 1
    assert report.search_consumption.generation_calls == 0
    assert report.search_consumption.evaluation_calls == 6
    assert report.usage.requests == 7
    reflection = json.loads(fixture.generations[0]["input"])
    assert "dev-" in reflection["reflection"]
    assert "Fictional development question" not in reflection["reflection"]
    assert "expected_answer" not in reflection["reflection"]


def test_comparison_rejects_mismatched_selection_provenance(tmp_path: Path) -> None:
    fixture = ComparativeFixture(tmp_path)
    fixture.winner = "none"
    submission = _submission(fixture)
    payload = submission.model_dump(mode="json")
    next(arm for arm in payload["draft"]["finalists"] if arm["method"] == "aolab")[
        "selection_sha256"
    ] = "f" * 64
    with pytest.raises(ProviderError, match="source-mismatch"):
        fixture.host.comparisons.preflight(type(submission).model_validate(payload))


@pytest.mark.parametrize("blocked", ["authorization", "usage"])
def test_gepa_refusal_and_missing_usage_are_conservative(
    tmp_path, monkeypatch, blocked
):
    from agent_optimizer_lab.runtime.gateway import RuntimeGatewayError

    pytest.importorskip("gepa")
    fixture = ComparativeFixture(tmp_path)
    host = fixture.host
    value = draft(
        generation_mode="gepa",
        gepa={
            "seed": 7,
            "training_case_ids": ["dev-1", "dev-2"],
            "validation_case_ids": ["dev-3"],
            "max_metric_calls": 10,
        },
        phase_limits={
            "generation_calls": 0,
            "reflection_calls": 1,
            "evaluation_calls": 6,
        },
        allowed_operations=("revise-instructions",),
        limits={
            "max_iterations": 1,
            "candidates_per_iteration": 1,
            "max_candidates": 1,
        },
    )
    hidden = value.gepa.model_copy(update={"validation_case_ids": ("held-out",)})
    with pytest.raises(ProviderError, match="development-split-mismatch"):
        host.optimizations.preflight(value.model_copy(update={"gepa": hidden}))
    assert not fixture.calls

    if blocked == "authorization":
        execute = host.gateway.execute_study_attempt

        def guarded(request, intent, **kwargs):
            if request.request_id.endswith("-r1"):
                raise RuntimeGatewayError("research-intent-mismatch")
            return execute(request, intent, **kwargs)

        monkeypatch.setattr(host.gateway, "execute_study_attempt", guarded)
    else:
        constructor = fixture.transport

        def missing(kind, method, path, body, key, timeout):
            result = constructor(kind, method, path, body, key, timeout)
            if "reflection" in json.loads(body)["input"]:
                result.pop("usage", None)
            return result

        monkeypatch.setattr(host.gateway, "_provider_transport", missing)

    _, report = run(host, value)
    assert report.search_consumption is not None
    if blocked == "authorization":
        assert report.stopping_reason == "dispatch-refused"
        assert not fixture.generations
        assert report.search_consumption.reflection_calls == 0
        assert report.candidates[0].generation.observation.error_code == (
            "research-intent-mismatch"
        )
    else:
        assert report.search_consumption.reflection_calls == 1
        assert report.search_consumption.input_tokens is None
        assert report.search_consumption.retained_reservation_usd > 0


def test_gepa_guard_rejects_an_extra_reflection(tmp_path):
    from agent_optimizer_lab.runtime.gateway import RuntimeGatewayError

    pytest.importorskip("gepa")
    fixture = ComparativeFixture(tmp_path)
    value = draft(
        generation_mode="gepa",
        gepa={
            "seed": 7,
            "training_case_ids": ["dev-1", "dev-2"],
            "validation_case_ids": ["dev-3"],
            "max_metric_calls": 10,
        },
        phase_limits={
            "generation_calls": 0,
            "reflection_calls": 1,
            "evaluation_calls": 6,
        },
        allowed_operations=("revise-instructions",),
        limits={
            "max_iterations": 1,
            "candidates_per_iteration": 1,
            "max_candidates": 1,
        },
    )
    approval, report = run(fixture.host, value)
    assert report.search_consumption.reflection_calls == 1
    service = fixture.host.optimizations
    plan = service.plan(value.scope.project_id, value.optimization_id)
    request_id = service.namespace(value.scope, value.optimization_id) + "r2"
    intent = plan.baseline_attempts[0].intent.model_copy(
        update={"request_id": request_id}
    )
    with (
        fixture.host.providers.transaction() as connection,
        pytest.raises(RuntimeGatewayError, match="phase-limit"),
    ):
        service._guard(plan, approval)(connection, intent)
    assert len(fixture.generations) == 1
