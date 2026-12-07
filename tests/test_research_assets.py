from pathlib import Path

import pytest

from agent_optimizer_lab.providers.catalog import ProviderKind, RecordRef
from agent_optimizer_lab.providers.http_transport import HttpMethod
from agent_optimizer_lab.service.provider_studies import StudyDraft
from agent_optimizer_lab.service.research_assets import PromptDefinition, ResearchAssets
from api_auth import _headers, _token
from test_provider_runtime import _echo_provider, _study_approval, _study_fixture

TestClient = pytest.importorskip("fastapi.testclient").TestClient
_PROMPTS = "/v1/research-assets/prompts"


def test_prompt_revisions_are_scoped_immutable_and_idempotent(tmp_path: Path) -> None:
    host, _, study = _study_fixture(tmp_path, _echo_provider)
    project = study.scope.project_id
    owner = _headers(_token(host, "prompt-owner"))
    operator = _headers(_token(host, "prompt-operator", project, role="operator"))
    foreign = _headers(
        _token(host, "prompt-foreign", "fixture-gemini", role="research")
    )
    destination = f"{_PROMPTS}/answer"
    params = {"project_id": project}
    original = {"title": "Synthetic prompt", "template": "Answer {{topic}}."}
    with TestClient(host.app(), base_url="https://testserver") as client:
        assert client.get(_PROMPTS, params=params, headers=foreign).status_code == 403
        draft = client.put(
            destination + "/draft",
            params=params,
            headers=operator,
            json={"expected_edit": 0, "definition": original},
        )
        assert draft.status_code == 200 and draft.json()["edit"] == 1
        to_publish = {"expected_edit": 1}
        assert (
            client.post(
                destination + "/publish",
                params=params,
                headers=operator,
                json=to_publish,
            ).status_code
            == 403
        )
        published = client.post(
            destination + "/publish", params=params, headers=owner, json=to_publish
        )
        assert published.status_code == 200
        assert (
            client.post(
                destination + "/publish", params=params, headers=owner, json=to_publish
            ).json()
            == published.json()
        )
        changed = {"title": "New draft", "template": "Cite {{topic}}."}
        assert (
            client.put(
                destination + "/draft",
                params=params,
                headers=operator,
                json={"expected_edit": 1, "definition": changed},
            ).json()["edit"]
            == 2
        )
        assert (
            client.put(
                destination + "/draft",
                params=params,
                headers=operator,
                json={"expected_edit": 1, "definition": original},
            ).status_code
            == 409
        )
        resolved = client.post(
            destination + "/preview",
            params=params,
            headers=operator,
            json={"revision": 1, "variables": {"topic": "a fictional record"}},
        )
        assert resolved.json()["content"] == "Answer a fictional record."
        assert (
            client.post(
                destination + "/preview",
                params=params,
                headers=operator,
                json={"revision": 1, "variables": {"other": "ignored"}},
            ).status_code
            == 422
        )
    reopened = ResearchAssets(host.ledger.path)
    assert reopened.draft(project, "prompt", "answer").edit == 2
    assert (
        reopened.revision(
            project, "prompt", RecordRef(identity="answer", revision=1)
        ).definition["template"]
        == original["template"]
    )


def test_prompt_bound_strategy_is_registered_atomically(tmp_path: Path) -> None:
    host, _, study = _study_fixture(tmp_path, _echo_provider)
    project = study.scope.project_id
    owner = _headers(_token(host, "prompt-bind-owner"))
    definition = host.registry.get_project(project, 1)
    strategy = host.registry.get_strategy(project, 1, study.baseline)
    assert definition is not None and strategy is not None and strategy.provider
    host.registry.register_project(definition.model_copy(update={"version": 2}))
    store = ResearchAssets(host.ledger.path)
    record = store.save(
        project,
        "prompt",
        "bound",
        0,
        PromptDefinition(title="Bound prompt", template="Evaluate {{case}}."),
    )
    published = store.publish(project, "prompt", "bound", record.edit)
    body = {
        "strategy": strategy.model_copy(update={"project_version": 2}).model_dump(
            mode="json"
        ),
        "prompt": published.ref.model_dump(mode="json"),
        "variables": {"case": "the fixture"},
    }
    with TestClient(host.app(), base_url="https://testserver") as client:
        bound = client.post("/v1/strategies/from-prompt", headers=owner, json=body)
        assert bound.status_code == 200, bound.json()
        assert bound.json()["provider"]["system_prompt"] == "Evaluate the fixture."
        assert (
            client.post("/v1/strategies/from-prompt", headers=owner, json=body).json()
            == bound.json()
        )
        original_inline = {**body, "strategy": strategy.model_dump(mode="json")}
        assert (
            client.post(
                "/v1/strategies/from-prompt", headers=owner, json=original_inline
            ).status_code
            == 409
        )
        assert store.prompt_bindings(project, 1) == ()
    (binding,) = store.prompt_bindings(project, 2)
    assert binding.prompt == published.ref
    assert binding.prompt_sha256 == published.definition_sha256


@pytest.mark.parametrize(
    ("format_name", "content"),
    [
        (
            "json",
            '[{"case_id":"case-a","split":"development","input":"a","expected":"b"}]',
        ),
        (
            "jsonl",
            '{"case_id":"case-a","split":"development","input":"a","expected":"b"}',
        ),
        ("csv", 'case_id,split,input,expected\ncase-a,development,"""a""","""b"""\n'),
    ],
)
def test_dataset_import_formats(format_name: str, content: str) -> None:
    from agent_optimizer_lab.service.research_assets import ImportDataset

    parsed = ImportDataset.model_validate(
        {"format": format_name, "title": "Synthetic", "content": content}
    ).definition()
    assert parsed.cases[0].input == "a"
    assert parsed.cases[0].expected == "b"


@pytest.mark.parametrize(
    ("method", "expected", "passed"),
    [
        ("exact-match", "fixture", True),
        ("exact-match", " FIXTURE ", False),
        ("normalized-string", " FIXTURE ", True),
        ("normalized-string", "wrong", False),
        ("json-fields", "fixture", True),
        ("json-fields", "wrong", False),
    ],
)
def test_managed_study_suite_excludes_held_out_expected_values(
    tmp_path: Path, method: str, expected: str, passed: bool
) -> None:
    calls: list[ProviderKind] = []

    def fixture_transport(
        kind: ProviderKind,
        method: HttpMethod,
        path: str,
        body: bytes | None,
        key: str,
        timeout: float,
    ) -> dict[str, object]:
        assert body is not None
        assert b"Fictional input" in body
        assert b"Held-out" not in body and b"held-out-gold" not in body
        assert b"expected_answer" not in body
        calls.append(kind)
        return _echo_provider(kind, method, path, body, key, timeout)

    host, _, study = _study_fixture(tmp_path, fixture_transport)
    project = study.scope.project_id
    owner = _headers(_token(host, "evidence-owner"))
    operator = _headers(_token(host, "evidence-operator", project, role="operator"))
    params = {"project_id": project}
    root = "/v1/research-assets/evidence"
    cases = [
        {
            "case_id": "managed-dev",
            "split": "development",
            "input": "Fictional input",
            "expected": expected,
        },
        {
            "case_id": "managed-held-out",
            "split": "evaluation",
            "input": "Held-out input",
            "expected": "held-out-gold",
        },
    ]
    assets = {
        "datasets/fictional": {"title": "Fictional dataset", "cases": cases},
        "evaluators/strict": {
            "title": "Published answer evaluation",
            "method": method,
            "fields": ["answer"] if method == "json-fields" else [],
        },
    }
    with TestClient(host.app(), base_url="https://testserver") as client:
        for path, definition in assets.items():
            saved = client.put(
                f"{root}/{path}/draft",
                params=params,
                headers=owner,
                json={"definition": definition},
            )
            assert saved.status_code == 200, saved.json()
            assert (
                client.post(
                    f"{root}/{path}/publish",
                    params=params,
                    headers=owner,
                    json={"expected_edit": 1},
                ).status_code
                == 200
            )
        duplicate = {**cases[1], "input": cases[0]["input"]}
        invalid = client.put(
            f"{root}/datasets/fictional/draft",
            params=params,
            headers=owner,
            json={
                "expected_edit": 1,
                "definition": {"title": "Duplicate", "cases": [cases[0], duplicate]},
            },
        )
        assert invalid.status_code == 422
        assert (
            client.get(f"{root}/datasets", params=params, headers=operator).status_code
            == 403
        )
        path = "/v1/research-assets/study-suites"
        body = {
            "synthetic_development": True,
            "source_task": study.scope.model_dump(mode="json"),
            "task_version": 2,
            "dataset": {"identity": "fictional", "revision": 1},
            "evaluator": {"identity": "strict", "revision": 1},
        }
        added = client.post(path, headers=owner, json=body)
        assert added.status_code == 200, added.json()
        assert client.post(path, headers=owner, json=body).json() == added.json()
        assert "definition" not in added.json()
        assert "held-out" not in client.get(path, params=params, headers=operator).text
        suites = client.get(
            "/v1/provider-studies/suites", params=params, headers=operator
        )
        linked = next(row for row in suites.json() if row["ref"] == added.json()["ref"])
        assert linked["case_ids"] == ["managed-dev"]
        draft = {
            **study.model_dump(mode="json"),
            "scope": linked["scope"],
            "suite": linked["ref"],
        }
        review = client.post(
            "/v1/provider-studies/preflight", headers=operator, json=draft
        )
        assert review.status_code == 200, review.json()
        assert "expected_answer" not in review.text
        assert "held-out" not in review.text
        assert {row["case_id"] for row in review.json()["plan"]["attempts"]} == {
            "managed-dev"
        }

        prepared = StudyDraft.model_validate(draft)
        approval = _study_approval(host, prepared)
        host.studies.enqueue(project, prepared.study_id, approval)
        job = host.worker.run_one()
        assert job is not None and job.status == "completed"
        assert len(calls) == len(review.json()["plan"]["attempts"])
        recovered = host.studies.recover(project, prepared.study_id)
        assert recovered.view().counts.scored == len(calls)
        assert all(item.passed is passed for item in recovered.observations)
        analysis = client.get(
            f"/v1/provider-studies/{prepared.study_id}/analysis",
            params=params,
            headers=operator,
        )
        assert analysis.status_code == 200, analysis.json()
        shown = analysis.json()
        assert shown["artifact_sha256"] == recovered.digest
        assert shown["research_assets"]["dataset"] == body["dataset"]
        assert shown["research_assets"]["evaluator"] == body["evaluator"]
        assert len(shown["arm_provenance"]) == 2
        assert "held-out" not in analysis.text


def test_invalid_dataset_and_evaluator_cannot_create_drafts(tmp_path: Path) -> None:
    host, _, study = _study_fixture(tmp_path, _echo_provider)
    owner = _headers(_token(host, "invalid-evidence-owner"))
    params = {"project_id": study.scope.project_id}
    root = "/v1/research-assets/evidence"
    case = {"case_id": "left", "split": "development", "input": "a", "expected": "b"}
    invalid = {
        "datasets": {
            "title": "Overlapping inputs",
            "cases": [case, {**case, "case_id": "right", "split": "evaluation"}],
        },
        "evaluators": {"title": "Missing field names", "method": "json-fields"},
    }
    with TestClient(host.app(), base_url="https://testserver") as client:
        for kind, definition in invalid.items():
            reply = client.put(
                f"{root}/{kind}/invalid/draft",
                json={"definition": definition},
                params=params,
                headers=owner,
            )
            assert reply.status_code == 422
            listing = client.get(f"{root}/{kind}", params=params, headers=owner)
            assert listing.json() == []
