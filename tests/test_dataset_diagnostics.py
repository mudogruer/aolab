"""Sanitized dataset import and draft diagnostics, and explained evaluator previews."""

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agent_optimizer_lab.service.research_assets import (
    AssetError,
    EvaluatorDefinition,
    ImportDataset,
)
from api_auth import _headers, _token
from test_provider_runtime import _echo_provider, _study_fixture

SECRET = "private-case-marker"
ROOT = "/v1/research-assets/evidence/datasets"


def _cases() -> list[dict[str, Any]]:
    # The owner's report: two development and two evaluation cases, plain strings.
    return [
        {
            "case_id": case_id,
            "split": split,
            "input": f"{SECRET} question {case_id}",
            "expected": f"{SECRET} answer {case_id}",
        }
        for case_id, split in (
            ("dev-01", "development"),
            ("dev-02", "development"),
            ("eval-01", "evaluation"),
            ("eval-02", "evaluation"),
        )
    ]


def _changed(**changes: Any) -> list[dict[str, Any]]:
    cases = _cases()
    for index, update in changes.items():
        position = int(index[1:])
        for name, value in update.items():
            if value is None:
                del cases[position][name]
            else:
                cases[position][name] = value
    return cases


def _csv(rows: list[str]) -> str:
    return "\n".join(rows) + "\n"


_QUOTED = '"""' + SECRET + ' {}"""'
VARIANTS: list[tuple[str, str, str, int | None, str | None]] = [
    # (format, content, problem code, row, field)
    (
        "jsonl",
        json.dumps(_cases(), indent=2),
        "format-mismatch",
        1,
        None,
    ),
    (
        "json",
        "\n".join(json.dumps(case) for case in _cases()),
        "invalid-json-syntax",
        2,
        None,
    ),
    ("json", json.dumps({"cases": _cases()}), "json-root-not-array", None, None),
    (
        "json",
        json.dumps(_cases(), indent=1)[:-2] + ",\n]",
        "invalid-json-syntax",
        None,
        None,
    ),
    ("json", "﻿" + json.dumps(_cases()), "byte-order-mark", 1, None),
    (
        "json",
        json.dumps(_changed(c2={"split": "held-out"})),
        "invalid-split",
        3,
        "split",
    ),
    (
        "json",
        json.dumps(_changed(c3={"case_id": "dev-01"})),
        "duplicate-case-id",
        4,
        "case_id",
    ),
    (
        "json",
        json.dumps(_changed(c3={"input": f"{SECRET} question dev-01"})),
        "duplicate-input",
        4,
        "input",
    ),
    (
        "json",
        json.dumps(_changed(c0={"case_id": "dev 01"})),
        "invalid-case-id",
        1,
        "case_id",
    ),
    (
        "json",
        json.dumps(_changed(c1={"expected": None})),
        "missing-field",
        2,
        "expected",
    ),
    ("json", json.dumps(_changed(c1={"notes": SECRET})), "unknown-field", 2, "notes"),
    ("json", json.dumps(_changed(c2={"case_id": 7})), "wrong-type", 3, "case_id"),
    ("json", json.dumps([SECRET]), "case-not-object", 1, None),
    ("json", "[]", "no-cases", None, "cases"),
    (
        "json",
        json.dumps(
            [
                {"case_id": f"c{n}", "split": "development", "input": n, "expected": 1}
                for n in range(1001)
            ]
        ),
        "too-many-cases",
        None,
        "cases",
    ),
    (
        "json",
        '[{"case_id":"a","split":"development","input":NaN,"expected":"x"}]',
        "non-finite-number",
        None,
        None,
    ),
    (
        "jsonl",
        json.dumps(_cases()[0]) + "\n{" + SECRET + "\n",
        "invalid-json-syntax",
        2,
        None,
    ),
    (
        "csv",
        _csv(["case_id,split,input,expected", f"dev-01,development,{SECRET},x"]),
        "invalid-json-cell",
        1,
        "input",
    ),
    ("csv", _csv(["id,split,input,expected"]), "missing-column", 1, "case_id"),
    ("csv", _csv(["split,case_id,input,expected"]), "csv-header-order", 1, None),
    (
        "csv",
        _csv(
            [
                "case_id,split,input,expected",
                "dev-01,development," + _QUOTED.format("q"),
            ]
        ),
        "csv-column-count",
        1,
        None,
    ),
    (
        "csv",
        _csv(["case_id,split,input,expected", f'dev-01,development,"{SECRET}"x,"y"']),
        "invalid-csv-syntax",
        2,
        None,
    ),
]


def test_reported_owner_dataset_imports_as_json() -> None:
    parsed = ImportDataset(
        format="json", title="Owner", content=json.dumps(_cases())
    ).definition()
    assert [case.split for case in parsed.cases] == [
        "development",
        "development",
        "evaluation",
        "evaluation",
    ]
    assert parsed.cases[0].expected == f"{SECRET} answer dev-01"


@pytest.mark.parametrize(("fmt", "content", "code", "row", "field"), VARIANTS)
def test_import_failures_are_actionable_and_sanitized(
    fmt: str, content: str, code: str, row: int | None, field: str | None
) -> None:
    with pytest.raises(AssetError) as caught:
        ImportDataset(format=fmt, title="Synthetic", content=content).definition()
    error = caught.value
    assert error.code == "dataset-import-invalid" and error.status == 422
    matches = [issue for issue in error.issues if issue.problem.startswith(code + ": ")]
    assert matches, [issue.problem for issue in error.issues]
    if row is not None:
        assert matches[0].row == row
    assert matches[0].field == field
    rendered = json.dumps([issue.model_dump() for issue in error.issues])
    assert SECRET not in rendered


def test_issue_lists_are_bounded() -> None:
    cases = [{"case_id": f"c {n}", "split": "x", "input": n} for n in range(200)]
    with pytest.raises(AssetError) as caught:
        ImportDataset(
            format="json", title="Synthetic", content=json.dumps(cases)
        ).definition()
    issues = caught.value.issues
    assert len(issues) == 50
    assert issues[-1].problem.startswith("more-issues: ")


def test_api_import_and_draft_failures_return_issues(tmp_path: Path) -> None:
    host, _, study = _study_fixture(tmp_path, _echo_provider)
    owner = _headers(_token(host, "dataset-owner"))
    params = {"project_id": study.scope.project_id}
    with TestClient(host.app(), base_url="https://testserver") as client:

        def submit(path: str, body: dict[str, Any], method: str = "POST") -> Any:
            response = client.request(
                method,
                f"{ROOT}/owner-cases/{path}",
                params=params,
                headers=owner,
                json=body,
            )
            if response.status_code != 200:
                # Refusals never echo case content; a saved draft returns it.
                assert SECRET not in response.text
            return response

        # The reported content as the dashboard's default format (JSONL).
        body = {"format": "jsonl", "title": "Owner", "content": json.dumps(_cases())}
        refused = submit("import", body)
        assert refused.status_code == 422
        assert refused.json()["code"] == "dataset-import-invalid"
        (issue,) = refused.json()["issues"]
        assert issue["problem"].startswith("format-mismatch: ")
        assert issue == {"row": 1, "field": None, "problem": issue["problem"]}
        imported = submit("import", {**body, "format": "json"})
        assert imported.status_code == 200, imported.text

        too_large = submit("import", {**body, "content": "x" * 900_001})
        assert too_large.status_code == 422
        assert too_large.json()["code"] == "invalid-request"
        assert too_large.json()["issues"] == [
            {
                "row": None,
                "field": "content",
                "problem": "content-too-large: the content may hold at most "
                "900,000 characters",
            }
        ]
        unsupported = submit("import", {**body, "format": "xlsx"})
        assert unsupported.json()["issues"][0]["problem"].startswith(
            "unsupported-format: use json, jsonl or csv"
        )

        definition = {
            "title": "Draft",
            "cases": _changed(
                c1={"split": "test"}, c3={"input": f"{SECRET} question dev-01"}
            ),
        }
        draft = submit(
            "draft", {"expected_edit": 1, "definition": definition}, method="PUT"
        )
        assert draft.status_code == 422
        assert draft.json()["code"] == "invalid-request"
        problems = {
            (issue["row"], issue["field"], issue["problem"].split(":")[0])
            for issue in draft.json()["issues"]
        }
        assert problems == {
            (2, "split", "invalid-split"),
            (4, "input", "duplicate-input"),
        }
        definition["cases"][1]["split"] = "development"
        draft = submit(
            "draft", {"expected_edit": 1, "definition": definition}, method="PUT"
        )
        assert [
            (issue["row"], issue["field"], issue["problem"].split(":")[0])
            for issue in draft.json()["issues"]
        ] == [(4, "input", "duplicate-input")]
        # Other refusals keep their response unchanged.
        other = client.put(
            "/v1/research-assets/prompts/x/draft",
            params=params,
            headers=owner,
            json={"definition": {}},
        )
        assert other.status_code == 422 and "issues" not in other.json()


@pytest.mark.parametrize(
    ("definition", "actual", "expected", "details"),
    [
        (
            {"method": "exact-match"},
            {"answer": "a"},
            {"answer": "a"},
            [(True, "actual equals expected exactly (canonical JSON comparison)")],
        ),
        (
            {"method": "exact-match"},
            {"answer": "a", "note": "n"},
            {"answer": "b"},
            [(False, "fields differ: answer, note")],
        ),
        (
            {"method": "exact-match"},
            "a",
            {"answer": "a"},
            [(False, "actual is text but expected is an object")],
        ),
        (
            {"method": "normalized-string"},
            " A  b ",
            "a B",
            [
                (
                    True,
                    "normalized actual equals normalized expected (case and "
                    "spacing ignored)",
                )
            ],
        ),
        (
            {"method": "normalized-string"},
            {"answer": "a"},
            "a",
            [
                (
                    False,
                    "normalized-string compares text; actual is an object and "
                    "expected is text",
                )
            ],
        ),
        (
            {"method": "json-fields", "fields": ["answer", "score"]},
            {"answer": "a", "score": 2},
            {"answer": "a", "score": 1},
            [
                (True, "field answer equals expected"),
                (False, "field score differs from expected"),
            ],
        ),
        (
            {
                "method": "schema",
                "output_schema": {
                    "fields": [
                        {"name": "answer", "kind": "string"},
                        {"name": "score", "kind": "integer"},
                    ]
                },
            },
            {"answer": 1, "extra": True},
            {},
            [
                (
                    False,
                    "schema: missing required field score; field extra is not "
                    "allowed; field answer must be text",
                )
            ],
        ),
    ],
)
def test_evaluator_preview_explains_each_check(
    definition: dict[str, Any], actual: Any, expected: Any, details: list[Any]
) -> None:
    evaluator = EvaluatorDefinition.model_validate({"title": "Preview", **definition})
    preview = evaluator.preview(actual, expected)
    assert preview.passed is evaluator.compare(actual, expected)
    assert preview.method == definition["method"]
    assert [(check.passed, check.detail) for check in preview.checks] == details
    assert preview.passed is all(check.passed for check in preview.checks)


def test_evaluator_preview_endpoint_keeps_passed_and_adds_checks(
    tmp_path: Path,
) -> None:
    host, _, study = _study_fixture(tmp_path, _echo_provider)
    owner = _headers(_token(host, "preview-owner"))
    body = {
        "definition": {
            "title": "Combined",
            "method": "all",
            "criteria": [
                {"method": "json-fields", "fields": ["answer"]},
                {
                    "method": "schema",
                    "output_schema": {"fields": [{"name": "answer", "kind": "string"}]},
                },
            ],
        },
        "actual": {"answer": "x"},
        "expected": {"answer": "y"},
    }
    with TestClient(host.app(), base_url="https://testserver") as client:
        response = client.post(
            "/v1/research-assets/evaluator-preview",
            params={"project_id": study.scope.project_id},
            headers=owner,
            json=body,
        )
    assert response.status_code == 200, response.text
    assert response.json() == {
        "passed": False,
        "method": "all",
        "checks": [
            {
                "rule": "json-fields",
                "passed": False,
                "detail": "field answer differs from expected",
            },
            {
                "rule": "schema",
                "passed": True,
                "detail": "schema: actual has every required field with the "
                "declared type",
            },
        ],
    }
