"""Public labelled datasets: declared origin, approval and separation from evidence.

All data here is fictional; the "public" declaration describes a made-up source.
"""

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from agent_optimizer_lab.control import input_digest
from agent_optimizer_lab.providers.catalog import RecordRef
from agent_optimizer_lab.providers.vault import ProviderError
from agent_optimizer_lab.service.provider_fixture import (
    OPTIMIZATION_PROJECT,
    OPTIMIZATION_SCOPE,
    optimization_suite,
)
from agent_optimizer_lab.service.provider_studies import (
    DevelopmentSuite,
    StudyReport,
)
from agent_optimizer_lab.service.research_assets import (
    AssetError,
    DatasetDefinition,
    DatasetSource,
    RegisterManagedSuite,
    ResearchAssets,
)
from api_auth import _headers, _token
from test_provider_holdout import evaluator, execute, holdout, optimized
from test_provider_optimization import Fixture, draft, run

SOURCE: dict[str, Any] = {
    "origin": "public-labelled",
    "name": "Fictional public corpus",
    "source_url": "https://example.invalid/fictional-corpus",
    "revision": "0123456789abcdef0123456789abcdef01234567",
    "license": "CC-BY-4.0",
    "attribution": "Fictional Authors, 2020, Fictional Corpus.",
    "content_sha256": "a" * 64,
    "data_use": "Six-class pilot; screened; no personal data.",
    "provider_transmission": True,
}


def _development_cases() -> list[dict[str, Any]]:
    # The fixture model answers with the marker once the prompt names it.
    return [
        {
            "case_id": case.case_id,
            "split": "development",
            "input": case.text,
            "expected": case.expected_answer,
        }
        for case in optimization_suite().cases
    ]


def _publish(
    fixture: Fixture,
    asset: str,
    cases: list[dict[str, Any]],
    source: dict[str, Any] | None,
) -> RecordRef:
    assets = ResearchAssets(fixture.path)
    definition = DatasetDefinition.model_validate(
        {"title": asset, "cases": cases} | ({"source": source} if source else {})
    )
    edit = assets.save(OPTIMIZATION_PROJECT, "datasets", asset, 0, definition).edit
    return assets.publish(OPTIMIZATION_PROJECT, "datasets", asset, edit).ref


def _link(fixture: Fixture, dataset: RecordRef, **attestation: Any):
    return fixture.host.studies.link_assets(
        RegisterManagedSuite(
            **attestation,
            source_task=OPTIMIZATION_SCOPE,
            task_version=2,
            dataset=dataset,
            evaluator=evaluator(fixture),
        )
    )


def test_synthetic_records_keep_their_digests() -> None:
    cases = _development_cases()
    plain = DatasetDefinition.model_validate({"title": "t", "cases": cases})
    # No source key is serialized, so earlier revisions verify unchanged.
    assert input_digest(plain.model_dump(mode="json")) == input_digest(
        {"title": "t", "cases": cases}
    )
    assert plain.origin == "synthetic-development"
    suite = optimization_suite()
    assert suite.provenance == "synthetic-development"
    assert "source" not in suite.model_dump(mode="json")
    assert StudyReport.model_fields["source"].default == "synthetic-development"


def test_public_dataset_is_linked_and_labelled_separately_from_evidence(
    tmp_path: Path,
) -> None:
    fixture = Fixture(tmp_path)
    dataset = _publish(fixture, "public", _development_cases(), SOURCE)
    link = _link(fixture, dataset, public_dataset_use=True)
    suite = DevelopmentSuite.model_validate(link.definition)
    assert suite.provenance == "public-labelled"
    assert suite.source == DatasetSource.model_validate(SOURCE)
    summary = fixture.host.studies.summary(suite)
    assert summary.provenance == "public-labelled" and summary.source is not None

    value = draft(
        scope=link.scope,
        suite=link.ref,
        limits={
            "max_iterations": 1,
            "candidates_per_iteration": 1,
            "max_candidates": 1,
        },
    )
    _, report = run(fixture.host, value)
    plan = fixture.host.optimizations.plan(OPTIMIZATION_PROJECT, value.optimization_id)
    # Dataset origin travels with the digest-pinned plan; the execution evidence
    # still comes from the fixture transport, not from the data's origin.
    assert plan.suite.provenance == "public-labelled"
    assert plan.suite.source == suite.source
    # This test host's transport is labelled unverified; a public dataset origin
    # never turns execution evidence into measured or synthetic evidence.
    assert report.evidence == "unverified"

    with TestClient(fixture.host.app(), base_url="https://testserver") as client:
        reader = _headers(
            _token(fixture.host, "reader", OPTIMIZATION_PROJECT, role="research")
        )
        items = client.get(
            "/v1/research-history",
            params={"project_id": OPTIMIZATION_PROJECT, "project_version": 1},
            headers=reader,
        ).json()["items"]
    entry = next(item for item in items if item["kind"] == "optimization")
    assert entry["dataset_origin"] == "public-labelled"
    assert entry["dataset_source"]["license"] == "CC-BY-4.0"
    assert entry["evidence"] == report.evidence


@pytest.mark.parametrize(
    ("source", "attestation", "code"),
    [
        # A public dataset may never be attested as fictional data ...
        (SOURCE, {"synthetic_development": True}, "provenance-mismatch"),
        # ... nor a fictional one presented as an approved public dataset.
        (None, {"public_dataset_use": True}, "provenance-mismatch"),
        # Without recorded transmission permission it never reaches a provider.
        (
            SOURCE | {"provider_transmission": False},
            {"public_dataset_use": True},
            "transmission-not-authorized",
        ),
    ],
)
def test_unapproved_or_mislabelled_data_is_refused_before_dispatch(
    tmp_path: Path,
    source: dict[str, Any] | None,
    attestation: dict[str, Any],
    code: str,
) -> None:
    fixture = Fixture(tmp_path)
    dataset = _publish(fixture, "data", _development_cases(), source)
    with pytest.raises(AssetError, match=code):
        _link(fixture, dataset, **attestation)
    assert fixture.calls == []


def test_attestation_requires_exactly_one_declaration() -> None:
    base = {
        "source_task": OPTIMIZATION_SCOPE,
        "task_version": 2,
        "dataset": RecordRef(identity="d", revision=1),
        "evaluator": RecordRef(identity="e", revision=1),
    }
    with pytest.raises(ValidationError):
        RegisterManagedSuite.model_validate(base)
    with pytest.raises(ValidationError):
        RegisterManagedSuite.model_validate(
            base | {"synthetic_development": True, "public_dataset_use": True}
        )
    # A suite record cannot claim a public origin without an approved source.
    record = optimization_suite().model_dump(mode="json")
    for change in (
        {"provenance": "public-labelled"},
        {"source": SOURCE | {"provider_transmission": False}},
        {
            "provenance": "public-labelled",
            "source": SOURCE | {"provider_transmission": False},
        },
    ):
        with pytest.raises(ValidationError):
            DevelopmentSuite.model_validate(record | change)


def _held_out(count: int = 3) -> list[dict[str, Any]]:
    return [
        {
            "case_id": f"public-held-{number}",
            "split": "evaluation",
            "input": f"Fictional public held-out question {number}",
            "expected": {"answer": "fixture"},
        }
        for number in range(1, count + 1)
    ]


def test_public_held_out_dataset_is_recorded_and_stays_independent(
    tmp_path: Path,
) -> None:
    fixture, _, _, optimization = optimized(tmp_path)
    refused = _publish(
        fixture, "unapproved", _held_out(), SOURCE | {"provider_transmission": False}
    )
    with pytest.raises(ProviderError, match="transmission-not-authorized"):
        fixture.host.holdouts.preflight(holdout(fixture, optimization, refused))
    leaked = _held_out()
    leaked[0]["input"] = "Fictional development question 1"
    overlapping = _publish(fixture, "overlapping", leaked, SOURCE)
    with pytest.raises(ProviderError, match="not-independent"):
        fixture.host.holdouts.preflight(holdout(fixture, optimization, overlapping))

    approved = _publish(fixture, "approved", _held_out(), SOURCE)
    calls = len(fixture.calls)
    plan, report = execute(fixture, holdout(fixture, optimization, approved))
    assert plan.dataset_source == DatasetSource.model_validate(SOURCE)
    assert report.evidence == optimization.evidence == plan.evidence
    assert len(fixture.calls) - calls == 2 * 3
    # Earlier fictional held-out plans omit the field and keep their digests.
    legacy = plan.model_copy(update={"dataset_source": None})
    assert "dataset_source" not in legacy.model_dump(mode="json")
    assert Decimal(plan.reservation_usd) > 0
