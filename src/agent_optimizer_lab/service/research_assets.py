"""Project-scoped drafts and immutable research asset revisions."""

from __future__ import annotations

import csv
import json
import re
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from typing import Annotated, Literal, Self, cast

from pydantic import Field, JsonValue, ValidationError, model_validator

from agent_optimizer_lab.contracts import Count, JsonData, RequiredText
from agent_optimizer_lab.control import input_digest
from agent_optimizer_lab.providers.catalog import RecordRef
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel, Timestamp
from agent_optimizer_lab.runtime.registry import (
    DeploymentScope,
    StrategyDefinition,
    StrategyRef,
)
from agent_optimizer_lab.structured import ObjectSchema

type AssetKind = Literal["prompt", "datasets", "evaluators"]
type PromptVariable = Annotated[str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,31}$")]
type PromptVariables = Annotated[
    dict[PromptVariable, Annotated[str, Field(max_length=2048)]], Field(max_length=32)
]
_VARIABLE = re.compile(r"\{\{([a-zA-Z][a-zA-Z0-9_]{0,31})\}\}")


class AssetError(ValueError):
    def __init__(
        self,
        code: str,
        *,
        status: int = 409,
        issues: tuple[DatasetIssue, ...] = (),
    ) -> None:
        self.code = code
        self.status = status
        self.issues = issues
        super().__init__(code)


class DatasetIssue(ResearchModel):
    """One sanitized dataset problem. It never carries case inputs or answers.

    ``row`` is the 1-based case number, or the 1-based line of a syntax error.
    ``problem`` starts with a stable machine code, then plain language.
    """

    row: Annotated[int, Field(ge=1)] | None = None
    field: str | None = None
    problem: str


class PromptDefinition(ResearchModel):
    title: Annotated[RequiredText, Field(max_length=150)]
    template: Annotated[RequiredText, Field(max_length=8192)]
    based_on: RecordRef | None = None

    @property
    def variables(self) -> tuple[str, ...]:
        return tuple(sorted(set(_VARIABLE.findall(self.template))))

    def resolve(self, variables: PromptVariables) -> str:
        if set(variables) != set(self.variables):
            raise AssetError("prompt-variables-mismatch", status=422)
        rendered = _VARIABLE.sub(lambda match: variables[match[1]], self.template)
        if not rendered.strip() or len(rendered) > 8192:
            raise AssetError("prompt-resolution-out-of-range", status=422)
        return rendered


class WritePromptDraft(ResearchModel):
    expected_edit: Count = 0
    definition: PromptDefinition


class PublishAsset(ResearchModel):
    expected_edit: Annotated[Count, Field(gt=0)]


class PromptPreview(ResearchModel):
    revision: Annotated[Count, Field(gt=0)] | None = None
    variables: PromptVariables = Field(default_factory=dict)


class ResolvedPrompt(ResearchModel):
    content: str
    character_count: Count
    content_sha256: Digest


class AssetDraft(ResearchModel):
    asset_id: PublicId
    edit: Annotated[Count, Field(gt=0)]
    definition: dict[str, JsonData]
    updated_at: Timestamp


class AssetRevision(ResearchModel):
    ref: RecordRef
    definition: dict[str, JsonData]
    definition_sha256: Digest
    published_at: Timestamp


class PromptBinding(ResearchModel):
    strategy: StrategyRef
    prompt: RecordRef
    prompt_sha256: Digest
    resolved_sha256: Digest


class PromptStrategyRegistration(ResearchModel):
    strategy: StrategyDefinition
    prompt: RecordRef
    variables: PromptVariables = Field(default_factory=dict)


def normalized_case_digest(text: str) -> str:
    """Identify case text across punctuation, spacing and case differences."""
    normalized = " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())
    return input_digest(normalized)


class DatasetCase(ResearchModel):
    case_id: PublicId
    split: Literal["development", "evaluation"]
    input: JsonValue
    expected: JsonValue


DatasetOrigin = Literal["synthetic-development", "public-labelled"]


class DatasetSource(ResearchModel):
    """Owner-declared origin of a published labelled dataset that is not fictional.

    A dataset without this declaration is fictional or synthetic and is linked
    only under the synthetic-development attestation, as before. A declared
    public dataset is never relabelled synthetic, and it reaches a provider only
    when the owner recorded that transmission is permitted. Dataset origin is
    independent of execution evidence (synthetic fixture or measured provider).
    """

    origin: Literal["public-labelled"]
    name: Annotated[RequiredText, Field(max_length=150)]
    source_url: Annotated[str, Field(pattern=r"^https://[^\s]{1,1000}$")]
    # The exact pinned revision, for example a commit or dataset version.
    revision: Annotated[RequiredText, Field(max_length=200)]
    license: Annotated[RequiredText, Field(max_length=100)]
    attribution: Annotated[RequiredText, Field(max_length=1000)]
    # Digest of the retrieved source content the cases were sampled from.
    content_sha256: Digest
    data_use: Annotated[RequiredText, Field(max_length=1000)]
    provider_transmission: bool


class DatasetDefinition(ResearchModel):
    title: Annotated[RequiredText, Field(max_length=150)]
    cases: Annotated[tuple[DatasetCase, ...], Field(min_length=1, max_length=1000)]
    # Omitted for fictional or synthetic datasets, so their digests are unchanged.
    source: DatasetSource | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @property
    def origin(self) -> DatasetOrigin:
        return "synthetic-development" if self.source is None else "public-labelled"

    @model_validator(mode="after")
    def unique_cases(self) -> Self:
        if len({case.case_id for case in self.cases}) != len(self.cases):
            raise ValueError("case identities must be unique across splits")
        if len({input_digest(case.input) for case in self.cases}) != len(self.cases):
            raise ValueError("case inputs must be unique across splits")
        for case in self.cases:
            input_digest(case.expected)
        return self


class EvaluationRule(ResearchModel):
    method: Literal["exact-match", "normalized-string", "json-fields", "schema"]
    fields: Annotated[tuple[PublicId, ...], Field(max_length=32)] = ()
    output_schema: ObjectSchema | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def valid_fields(self) -> Self:
        if bool(self.fields) != (self.method == "json-fields"):
            raise ValueError("JSON field comparison requires field names")
        if len(set(self.fields)) != len(self.fields):
            raise ValueError("field names must be distinct")
        if (self.output_schema is not None) != (self.method == "schema"):
            raise ValueError("schema criteria require a bounded object schema")
        return self

    def compare(self, actual: JsonValue, expected: JsonValue) -> bool:
        if self.method == "schema":
            assert self.output_schema is not None
            return self.output_schema.accepts(actual)
        if self.method == "normalized-string":
            return (
                isinstance(actual, str)
                and isinstance(expected, str)
                and " ".join(actual.casefold().split())
                == " ".join(expected.casefold().split())
            )
        if self.method == "json-fields":
            return (
                isinstance(actual, dict)
                and isinstance(expected, dict)
                and all(
                    key in actual
                    and key in expected
                    and input_digest(actual[key]) == input_digest(expected[key])
                    for key in self.fields
                )
            )
        return input_digest(actual) == input_digest(expected)

    def explain(
        self, actual: JsonValue, expected: JsonValue
    ) -> tuple[EvaluationCheck, ...]:
        """Describe what this rule compared. Agrees with ``compare`` exactly."""
        method = self.method
        if method == "schema":
            assert self.output_schema is not None
            return (_schema_check(self.output_schema, actual),)
        if method == "normalized-string":
            if not isinstance(actual, str) or not isinstance(expected, str):
                detail = (
                    "normalized-string compares text; actual is "
                    f"{_kind(actual)} and expected is {_kind(expected)}"
                )
                return (EvaluationCheck(rule=method, passed=False, detail=detail),)
            passed = self.compare(actual, expected)
            detail = (
                "normalized actual equals normalized expected (case and spacing "
                "ignored)"
                if passed
                else "normalized actual differs from normalized expected (case and "
                "spacing ignored)"
            )
            return (EvaluationCheck(rule=method, passed=passed, detail=detail),)
        if method == "json-fields":
            if not isinstance(actual, dict) or not isinstance(expected, dict):
                detail = (
                    "json-fields compares object fields; actual is "
                    f"{_kind(actual)} and expected is {_kind(expected)}"
                )
                return (EvaluationCheck(rule=method, passed=False, detail=detail),)
            checks = []
            for key in self.fields:
                if key not in actual:
                    passed, detail = False, f"field {key} is missing from actual"
                elif key not in expected:
                    passed, detail = False, f"field {key} is missing from expected"
                elif input_digest(actual[key]) == input_digest(expected[key]):
                    passed, detail = True, f"field {key} equals expected"
                else:
                    passed, detail = False, f"field {key} differs from expected"
                checks.append(
                    EvaluationCheck(rule=method, passed=passed, detail=detail)
                )
            return tuple(checks)
        if input_digest(actual) == input_digest(expected):
            detail = "actual equals expected exactly (canonical JSON comparison)"
            return (EvaluationCheck(rule=method, passed=True, detail=detail),)
        if _kind(actual) != _kind(expected):
            detail = f"actual is {_kind(actual)} but expected is {_kind(expected)}"
        elif isinstance(actual, dict) and isinstance(expected, dict):
            names = sorted(
                key
                for key in set(actual) | set(expected)
                if key not in actual
                or key not in expected
                or input_digest(actual[key]) != input_digest(expected[key])
            )
            shown = [name for name in names if _safe_name(name)][:8]
            detail = (
                "fields differ: " + ", ".join(shown)
                if shown
                else "object fields differ"
            )
        else:
            detail = f"actual and expected are both {_kind(actual)} but differ"
        return (EvaluationCheck(rule=method, passed=False, detail=detail),)


class EvaluationCheck(ResearchModel):
    """One explained comparison of an evaluator preview."""

    rule: str
    passed: bool
    detail: str


class EvaluatorPreviewResult(ResearchModel):
    passed: bool
    method: str
    checks: tuple[EvaluationCheck, ...]


def _kind(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "a boolean"
    if isinstance(value, int | float):
        return "a number"
    if isinstance(value, str):
        return "text"
    if isinstance(value, list):
        return "an array"
    return "an object"


def _schema_check(schema: ObjectSchema, actual: JsonValue) -> EvaluationCheck:
    if schema.accepts(actual):
        detail = "schema: actual has every required field with the declared type"
        return EvaluationCheck(rule="schema", passed=True, detail=detail)
    if not isinstance(actual, dict):
        detail = f"schema: actual is {_kind(actual)}, not an object"
        return EvaluationCheck(rule="schema", passed=False, detail=detail)
    problems = [
        f"missing required field {field.name}"
        for field in schema.fields
        if field.name not in actual
    ]
    declared = {field.name for field in schema.fields}
    extra = sorted(key for key in actual if key not in declared)
    problems.extend(
        f"field {name} is not allowed"
        if _safe_name(name)
        else "extra fields are not allowed"
        for name in extra
    )
    kinds = {
        "string": "text",
        "integer": "an integer",
        "number": "a number",
        "boolean": "a boolean",
    }
    for field in schema.fields:
        if field.name in actual and not field.accepts(actual[field.name]):
            wanted = (
                "one of the listed choices"
                if field.choices and isinstance(actual[field.name], str)
                else kinds[field.kind]
            )
            problems.append(f"field {field.name} must be {wanted}")
    detail = "schema: " + "; ".join(dict.fromkeys(problems[:8]) or ["does not match"])
    return EvaluationCheck(rule="schema", passed=False, detail=detail)


class EvaluatorDefinition(ResearchModel):
    title: Annotated[RequiredText, Field(max_length=150)]
    method: Literal["exact-match", "normalized-string", "json-fields", "schema", "all"]
    fields: Annotated[tuple[PublicId, ...], Field(max_length=32)] = ()
    output_schema: ObjectSchema | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    criteria: tuple[EvaluationRule, ...] = Field(
        default=(), max_length=8, exclude_if=lambda value: not value
    )

    @model_validator(mode="after")
    def valid_fields(self) -> Self:
        if self.method == "all":
            if len(self.criteria) < 2 or self.fields or self.output_schema is not None:
                raise ValueError("all requires two to eight simple criteria")
        else:
            if self.criteria:
                raise ValueError("only all accepts combined criteria")
            EvaluationRule.model_validate(
                self.model_dump(exclude={"title", "criteria"})
            )
        return self

    def rules(self) -> tuple[EvaluationRule, ...]:
        if self.method == "all":
            return self.criteria
        return (
            EvaluationRule.model_validate(
                self.model_dump(exclude={"title", "criteria"})
            ),
        )

    def compare(self, actual: JsonValue, expected: JsonValue) -> bool:
        return all(rule.compare(actual, expected) for rule in self.rules())

    def preview(self, actual: JsonValue, expected: JsonValue) -> EvaluatorPreviewResult:
        """Return the verdict with one explained check per comparison made."""
        return EvaluatorPreviewResult(
            passed=self.compare(actual, expected),
            method=self.method,
            checks=tuple(
                check
                for rule in self.rules()
                for check in rule.explain(actual, expected)
            ),
        )


class WriteEvidenceAsset(ResearchModel):
    expected_edit: Count = 0
    definition: DatasetDefinition | EvaluatorDefinition


class ImportDataset(ResearchModel):
    format: Literal["json", "jsonl", "csv"]
    expected_edit: Count = 0
    title: Annotated[RequiredText, Field(max_length=150)]
    content: Annotated[str, Field(min_length=1, max_length=900_000)]
    source: DatasetSource | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    def definition(self) -> DatasetDefinition:
        """Parse and validate the content, or explain every problem found.

        Issues name case numbers, lines and fields only. Accepted content is
        unchanged from earlier releases: diagnostics never relax or tighten it.
        """
        if self.format == "json":
            cases, lines, issues = _parse_json_document(self.content)
        elif self.format == "jsonl":
            cases, lines, issues = _parse_json_lines(self.content)
        else:
            cases, lines, issues = _parse_csv(self.content)
        if not issues:
            try:
                return DatasetDefinition.model_validate(
                    {"title": self.title, "cases": cases}
                    | ({"source": self.source} if self.source is not None else {})
                )
            except ValidationError as error:
                issues = _model_issues(error, cases, lines)
            except (ValueError, RecursionError):
                issues = []
        raise AssetError(
            "dataset-import-invalid",
            status=422,
            issues=_bounded(issues or [_issue("invalid-dataset", _UNREADABLE)]),
        )


_ISSUE_LIMIT = 50
_CASE_LIMIT = 1000
_CSV_HEADER = ["case_id", "split", "input", "expected"]
_FIELDS_TEXT = "case_id, split, input and expected"
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_UNREADABLE = "the cases could not be validated"
_SPLIT_TEXT = (
    "allowed labels are development and evaluation; use evaluation for held-out cases"
)
_CASE_ID_TEXT = (
    "use 1 to 128 letters, digits, dots, dashes or underscores, starting with a "
    "letter or digit"
)


def _issue(
    code: str, text: str, *, row: int | None = None, field: str | None = None
) -> DatasetIssue:
    return DatasetIssue(row=row, field=field, problem=f"{code}: {text}")


def _bounded(issues: list[DatasetIssue]) -> tuple[DatasetIssue, ...]:
    if len(issues) <= _ISSUE_LIMIT:
        return tuple(issues)
    hidden = len(issues) - _ISSUE_LIMIT + 1
    return (
        *issues[: _ISSUE_LIMIT - 1],
        _issue("more-issues", f"{hidden} further issues are not shown"),
    )


def _safe_name(value: object) -> str | None:
    """Echo a field name only when it is a plain identifier, never free text."""
    return value if isinstance(value, str) and _SAFE_NAME.match(value) else None


def _syntax_issue(error: json.JSONDecodeError, line: int | None = None) -> DatasetIssue:
    # json module messages are fixed templates without document content.
    message = error.msg if len(error.msg) <= 80 else "invalid JSON"
    number = error.lineno if line is None else line
    text = f"line {number}, column {error.colno}: {message}"
    if error.msg.startswith("Unexpected UTF-8 BOM"):
        text = "remove the byte order mark at the start of the content"
        return _issue("byte-order-mark", text, row=number)
    if error.msg.startswith("Expecting property name enclosed in double quotes"):
        text += "; JSON needs straight double quotes and no trailing commas"
    return _issue("invalid-json-syntax", text, row=number)


def _value_issue(error: Exception, line: int | None = None) -> DatasetIssue:
    reason = str(error)
    where = f"line {line}: " if line is not None else ""
    if reason == "duplicate JSON field":
        return _issue(
            "duplicate-json-field", where + "an object repeats a field name", row=line
        )
    if reason == "JSON numbers must be finite":
        return _issue(
            "non-finite-number", where + "NaN and Infinity are not JSON", row=line
        )
    if isinstance(error, RecursionError):
        return _issue("nesting-too-deep", where + "values are nested too deeply")
    return _issue("invalid-json-syntax", where + "the JSON could not be read", row=line)


def _parse_json_document(
    content: str,
) -> tuple[object, list[int] | None, list[DatasetIssue]]:
    try:
        value = _read_json(content)
    except json.JSONDecodeError as error:
        issue = _syntax_issue(error)
        if error.msg == "Extra data":
            issue = issue.model_copy(
                update={
                    "problem": issue.problem
                    + "; the content holds more than one JSON value. For one case "
                    "object per line, choose the jsonl format"
                }
            )
        return None, None, [issue]
    except (ValueError, RecursionError) as error:
        return None, None, [_value_issue(error)]
    if isinstance(value, dict):
        text = "the content must be a JSON array of case objects"
        if "cases" in value:
            text += "; submit the cases array itself, not an object that contains it"
        return None, None, [_issue("json-root-not-array", text)]
    if not isinstance(value, list):
        text = "the content must be a JSON array of case objects"
        return None, None, [_issue("json-root-not-array", text)]
    return value, None, []


def _parse_json_lines(
    content: str,
) -> tuple[object, list[int] | None, list[DatasetIssue]]:
    numbered = [
        (number, line)
        for number, line in enumerate(content.splitlines(), 1)
        if line.strip()
    ]
    if numbered and numbered[0][1].lstrip().startswith("["):
        text = (
            "the content looks like a JSON array; choose the json format, or put "
            "one case object on each line"
        )
        return None, None, [_issue("format-mismatch", text, row=numbered[0][0])]
    cases: list[object] = []
    lines: list[int] = []
    issues: list[DatasetIssue] = []
    for number, line in numbered:
        try:
            value = _read_json(line)
        except json.JSONDecodeError as error:
            issues.append(_syntax_issue(error, number))
            continue
        except (ValueError, RecursionError) as error:
            issues.append(_value_issue(error, number))
            continue
        cases.append(value)
        lines.append(number)
    return cases, lines, issues


def _parse_csv(content: str) -> tuple[object, list[int] | None, list[DatasetIssue]]:
    rows = csv.DictReader(StringIO(content, newline=""), strict=True)
    try:
        names = rows.fieldnames
    except csv.Error:
        text = "line 1: the header row could not be read; check quoting"
        return None, None, [_issue("invalid-csv-syntax", text, row=1)]
    if names != _CSV_HEADER:
        return None, None, _header_issues(names)
    cases: list[object] = []
    lines: list[int] = []
    issues: list[DatasetIssue] = []
    try:
        for number, item in enumerate(rows, 1):
            line = rows.line_num
            if None in item or any(value is None for value in item.values()):
                text = f"line {line}: each row needs exactly 4 columns"
                issues.append(_issue("csv-column-count", text, row=number))
            else:
                case: dict[str, object] = {
                    "case_id": item["case_id"],
                    "split": item["split"],
                }
                for name in ("input", "expected"):
                    try:
                        case[name] = _read_json(item[name])
                    except (ValueError, RecursionError):
                        text = (
                            f"line {line}: cells must hold JSON values; write text "
                            'in double quotes, for example "text" (doubled inside '
                            "a quoted CSV cell)"
                        )
                        issues.append(
                            _issue("invalid-json-cell", text, row=number, field=name)
                        )
                cases.append(case)
                lines.append(line)
            if number > _CASE_LIMIT:
                text = f"a dataset holds at most {_CASE_LIMIT:,} cases"
                return None, None, [*issues, _issue("too-many-cases", text)]
    except csv.Error:
        # The reader counts lines read before the one it could not parse.
        line = rows.line_num + 1
        text = f"line {line}: the row could not be read; check quoting"
        issues.append(_issue("invalid-csv-syntax", text, row=line))
    return cases, lines, issues


def _header_issues(names: Sequence[str] | None) -> list[DatasetIssue]:
    expected = ",".join(_CSV_HEADER)
    if not names:
        text = f"the first line must be the header {expected}"
        return [_issue("missing-csv-header", text, row=1)]
    if names[0].startswith("﻿"):
        text = "remove the byte order mark at the start of the content"
        return [_issue("byte-order-mark", text, row=1)]
    if sorted(names) == sorted(_CSV_HEADER):
        text = f"use the column order {expected}"
        return [_issue("csv-header-order", text, row=1)]
    issues = [
        _issue("missing-column", f"the header must be {expected}", row=1, field=name)
        for name in _CSV_HEADER
        if name not in names
    ]
    issues.extend(
        _issue(
            "unknown-column",
            f"the header must be exactly {expected}",
            row=1,
            field=_safe_name(name),
        )
        for name in names
        if name not in _CSV_HEADER
    )
    if not issues:
        text = f"each column must appear once: {expected}"
        issues.append(_issue("csv-header-mismatch", text, row=1))
    return issues


def _where(index: int, lines: list[int] | None) -> str:
    if lines is not None and 0 <= index < len(lines):
        return f" (line {lines[index]})"
    return ""


def _model_issues(
    error: ValidationError, cases: object, lines: list[int] | None = None
) -> list[DatasetIssue]:
    """Map validation errors by location and type only, never by input value."""
    issues: list[DatasetIssue] = []
    for entry in error.errors(
        include_url=False, include_input=False, include_context=False
    ):
        loc = entry["loc"]
        kind = entry["type"]
        if not loc:
            # Uniqueness across splits: explained by the duplicate scan below.
            continue
        if loc[0] == "title":
            if kind == "missing":
                issues.append(
                    _issue("missing-field", "enter a dataset title", field="title")
                )
            else:
                text = "enter 1 to 150 characters of text"
                issues.append(_issue("invalid-title", text, field="title"))
            continue
        if loc[0] != "cases":
            issues.append(
                _issue("invalid-value", "unexpected field", field=_safe_name(loc[0]))
            )
            continue
        if len(loc) == 1:
            if kind == "too_short" and isinstance(cases, list | tuple) and cases:
                # Reported when every submitted case failed; the cases say why.
                continue
            if kind == "too_short":
                issues.append(_issue("no-cases", "add at least 1 case", field="cases"))
            elif kind == "too_long":
                text = f"a dataset holds at most {_CASE_LIMIT:,} cases"
                issues.append(_issue("too-many-cases", text, field="cases"))
            else:
                text = "cases must be a JSON array of case objects"
                issues.append(_issue("cases-not-array", text, field="cases"))
            continue
        index = loc[1] if isinstance(loc[1], int) else -1
        row = index + 1 if index >= 0 else None
        where = _where(index, lines)
        if len(loc) == 2:
            text = f"each case must be an object with {_FIELDS_TEXT}{where}"
            issues.append(_issue("case-not-object", text, row=row))
            continue
        name = loc[2]
        if kind == "missing":
            text = f"each case needs {_FIELDS_TEXT}{where}"
            issues.append(_issue("missing-field", text, row=row, field=str(name)))
        elif kind == "extra_forbidden":
            text = f"allowed fields are {_FIELDS_TEXT}{where}"
            issues.append(
                _issue("unknown-field", text, row=row, field=_safe_name(name))
            )
        elif name == "case_id":
            code, text = (
                ("wrong-type", "case_id must be text")
                if kind == "string_type"
                else ("invalid-case-id", _CASE_ID_TEXT)
            )
            issues.append(_issue(code, text + where, row=row, field="case_id"))
        elif name == "split":
            issues.append(
                _issue("invalid-split", _SPLIT_TEXT + where, row=row, field="split")
            )
        else:
            text = f"the value must be JSON{where}"
            issues.append(
                _issue("unsupported-value", text, row=row, field=_safe_name(name))
            )
    if isinstance(cases, list | tuple):
        # Duplicates are reported with other problems, not one round later.
        issues.extend(_duplicate_issues(cases, lines))
    return issues


def _duplicate_issues(
    cases: Sequence[object], lines: list[int] | None
) -> list[DatasetIssue]:
    issues: list[DatasetIssue] = []
    identities: dict[str, int] = {}
    inputs: dict[str, int] = {}
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            continue
        where = _where(index, lines)
        identity = case.get("case_id")
        if isinstance(identity, str):
            first = identities.setdefault(identity, index)
            if first != index:
                text = f"repeats the case_id of case {first + 1}{where}"
                issues.append(
                    _issue("duplicate-case-id", text, row=index + 1, field="case_id")
                )
        if "input" not in case:
            continue
        try:
            digest = input_digest(case["input"])
        except ValueError:
            continue
        first = inputs.setdefault(digest, index)
        if first != index:
            text = (
                f"repeats the input of case {first + 1}; inputs must be unique "
                f"across splits{where}"
            )
            issues.append(_issue("duplicate-input", text, row=index + 1, field="input"))
    return issues


def dataset_definition_issues(definition: object) -> tuple[DatasetIssue, ...]:
    """Explain why a submitted dataset definition does not validate."""
    if not isinstance(definition, dict):
        text = (
            f"the definition must be an object with a title and cases ({_FIELDS_TEXT})"
        )
        return (_issue("definition-not-object", text, field="definition"),)
    try:
        DatasetDefinition.model_validate(definition)
    except ValidationError as error:
        issues = _model_issues(error, definition.get("cases"))
        return _bounded(issues or [_issue("invalid-dataset", _UNREADABLE)])
    except (ValueError, RecursionError):
        return (_issue("invalid-dataset", _UNREADABLE),)
    return ()


_IMPORT_FIELDS: dict[str, dict[str, tuple[str, str]]] = {
    "content": {
        "string_too_long": (
            "content-too-large",
            "the content may hold at most 900,000 characters",
        ),
        "string_too_short": ("missing-content", "paste cases or choose a file"),
        "missing": ("missing-content", "paste cases or choose a file"),
        "string_type": ("wrong-type", "the content must be text"),
    },
    "format": {
        "missing": ("unsupported-format", "use json, jsonl or csv"),
        "literal_error": ("unsupported-format", "use json, jsonl or csv"),
    },
}


def request_issues(
    errors: Sequence[Mapping[str, object]],
    body: object,
    *,
    route: Literal["dataset-draft", "dataset-import"],
) -> tuple[DatasetIssue, ...]:
    """Explain a refused dataset request from error locations and types only."""
    issues: list[DatasetIssue] = []
    definition_failed = False
    for entry in errors:
        loc = entry.get("loc")
        kind = entry.get("type")
        if not isinstance(loc, list | tuple) or len(loc) < 2:
            continue
        section, name = loc[0], loc[1]
        if route == "dataset-draft" and section == "body" and name == "definition":
            definition_failed = True
            continue
        if section == "body" and name in _IMPORT_FIELDS and route == "dataset-import":
            known = _IMPORT_FIELDS[str(name)].get(str(kind))
            if known is not None:
                issues.append(_issue(*known, field=str(name)))
                continue
        if section == "body" and name == "title":
            text = "enter 1 to 150 characters of text"
            issues.append(_issue("invalid-title", text, field="title"))
        elif kind == "missing":
            issues.append(
                _issue(
                    "missing-field",
                    "a required value is missing",
                    field=_safe_name(name),
                )
            )
        elif kind == "extra_forbidden":
            issues.append(
                _issue(
                    "unknown-field",
                    "this field is not accepted",
                    field=_safe_name(name),
                )
            )
        else:
            issues.append(
                _issue(
                    "invalid-value", "the value is not valid", field=_safe_name(name)
                )
            )
    if definition_failed:
        submitted = body.get("definition") if isinstance(body, dict) else None
        issues.extend(dataset_definition_issues(submitted))
    unique = list(dict.fromkeys(issues))
    return _bounded(unique or [_issue("invalid-dataset", _UNREADABLE)])


def _invalid_constant(value: str) -> JsonValue:
    raise ValueError("JSON numbers must be finite")


def _read_json(value: str) -> JsonValue:
    return cast(
        JsonValue,
        json.loads(
            value, object_pairs_hook=_unique_json, parse_constant=_invalid_constant
        ),
    )


def _unique_json(entries: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    value = dict(entries)
    if len(value) != len(entries):
        raise ValueError("duplicate JSON field")
    return value


class EvaluatorPreview(ResearchModel):
    definition: EvaluatorDefinition
    actual: JsonValue
    expected: JsonValue


class RegisterManagedSuite(ResearchModel):
    # Exactly one attestation, matching the dataset's declared origin: fictional
    # or synthetic development data, or an owner-approved public labelled dataset.
    synthetic_development: Literal[True] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    public_dataset_use: Literal[True] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    source_task: DeploymentScope
    task_version: Annotated[Count, Field(gt=0)]
    dataset: RecordRef
    evaluator: RecordRef

    @model_validator(mode="after")
    def _one_attestation(self) -> Self:
        if (self.synthetic_development is None) == (self.public_dataset_use is None):
            raise ValueError(
                "attest either synthetic development data or public dataset use"
            )
        return self


class ManagedSuiteView(ResearchModel):
    ref: RecordRef
    scope: DeploymentScope
    dataset: RecordRef
    evaluator: RecordRef


class ManagedSuite(ManagedSuiteView):
    definition: dict[str, JsonData]


class ResearchAssets:
    def __init__(self, path: Path) -> None:
        self.path = path
        with self.transaction() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS research_asset_drafts (
                    project_id TEXT NOT NULL, kind TEXT NOT NULL,
                    asset_id TEXT NOT NULL,
                    payload TEXT NOT NULL, PRIMARY KEY (project_id, kind, asset_id)
                );
                CREATE TABLE IF NOT EXISTS research_asset_revisions (
                    project_id TEXT NOT NULL, kind TEXT NOT NULL,
                    asset_id TEXT NOT NULL,
                    revision INTEGER NOT NULL, source_edit INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    PRIMARY KEY (project_id, kind, asset_id, revision),
                    UNIQUE (project_id, kind, asset_id, source_edit)
                );
                CREATE TABLE IF NOT EXISTS research_managed_suites (
                    project_id TEXT NOT NULL, suite_id TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    PRIMARY KEY (project_id, suite_id)
                );
                CREATE TABLE IF NOT EXISTS research_prompt_bindings (
                    project_id TEXT NOT NULL, project_version INTEGER NOT NULL,
                    strategy_id TEXT NOT NULL, strategy_version TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    PRIMARY KEY (project_id, project_version,
                        strategy_id, strategy_version)
                );
                """
            )

    @contextmanager
    def transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            if write:
                connection.execute("BEGIN IMMEDIATE")
            with connection:
                yield connection
        finally:
            connection.close()

    def drafts(self, project: str, kind: AssetKind) -> tuple[AssetDraft, ...]:
        with self.transaction() as connection:
            return tuple(
                AssetDraft.model_validate_json(row[0])
                for row in connection.execute(
                    "SELECT payload FROM research_asset_drafts WHERE project_id = ? "
                    "AND kind = ? ORDER BY asset_id",
                    (project, kind),
                )
            )

    def revisions(
        self, project: str, kind: AssetKind, asset: str
    ) -> tuple[AssetRevision, ...]:
        with self.transaction() as connection:
            return tuple(
                self._revision(row[0])
                for row in connection.execute(
                    "SELECT payload FROM research_asset_revisions WHERE project_id = ? "
                    "AND kind = ? AND asset_id = ? ORDER BY revision DESC",
                    (project, kind, asset),
                )
            )

    @staticmethod
    def _revision(payload: str) -> AssetRevision:
        revision = AssetRevision.model_validate_json(payload)
        if input_digest(revision.definition) != revision.definition_sha256:
            raise AssetError("asset-revision-integrity", status=503)
        return revision

    def revision(self, project: str, kind: AssetKind, ref: RecordRef) -> AssetRevision:
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT payload FROM research_asset_revisions WHERE project_id = ? "
                "AND kind = ? AND asset_id = ? AND revision = ?",
                (project, kind, ref.identity, ref.revision),
            ).fetchone()
            if row is None:
                raise AssetError("asset-revision-not-found", status=404)
            return self._revision(row[0])

    @staticmethod
    def _draft(
        connection: sqlite3.Connection, project: str, kind: AssetKind, asset: str
    ) -> AssetDraft | None:
        row = connection.execute(
            "SELECT payload FROM research_asset_drafts WHERE project_id = ? "
            "AND kind = ? AND asset_id = ?",
            (project, kind, asset),
        ).fetchone()
        return AssetDraft.model_validate_json(row[0]) if row else None

    def draft(self, project: str, kind: AssetKind, asset: str) -> AssetDraft:
        with self.transaction() as connection:
            draft = self._draft(connection, project, kind, asset)
        if draft is None:
            raise AssetError("asset-draft-not-found", status=404)
        return draft

    def save(
        self,
        project: str,
        kind: AssetKind,
        asset: str,
        expected_edit: int,
        definition: ResearchModel,
    ) -> AssetDraft:
        with self.transaction(write=True) as connection:
            prior = self._draft(connection, project, kind, asset)
            if (prior.edit if prior else 0) != expected_edit:
                raise AssetError("asset-draft-changed")
            draft = AssetDraft(
                asset_id=asset,
                edit=expected_edit + 1,
                definition=definition.model_dump(mode="json"),
                updated_at=datetime.now(UTC),
            )
            connection.execute(
                "INSERT INTO research_asset_drafts VALUES (?, ?, ?, ?) "
                "ON CONFLICT(project_id, kind, asset_id) DO UPDATE "
                "SET payload = excluded.payload",
                (project, kind, asset, draft.model_dump_json()),
            )
        return draft

    def publish(
        self, project: str, kind: AssetKind, asset: str, expected_edit: int
    ) -> AssetRevision:
        with self.transaction(write=True) as connection:
            same = connection.execute(
                "SELECT payload FROM research_asset_revisions WHERE project_id = ? "
                "AND kind = ? AND asset_id = ? AND source_edit = ?",
                (project, kind, asset, expected_edit),
            ).fetchone()
            if same is not None:
                return self._revision(same[0])
            draft = self._draft(connection, project, kind, asset)
            if draft is None or draft.edit != expected_edit:
                raise AssetError("asset-draft-changed")
            next_revision = connection.execute(
                "SELECT coalesce(max(revision), 0) + 1 FROM research_asset_revisions "
                "WHERE project_id = ? AND kind = ? AND asset_id = ?",
                (project, kind, asset),
            ).fetchone()[0]
            current = AssetRevision(
                ref=RecordRef(identity=asset, revision=next_revision),
                definition=draft.definition,
                definition_sha256=input_digest(draft.definition),
                published_at=datetime.now(UTC),
            )
            connection.execute(
                "INSERT INTO research_asset_revisions VALUES (?, ?, ?, ?, ?, ?)",
                (
                    project,
                    kind,
                    asset,
                    next_revision,
                    expected_edit,
                    current.model_dump_json(),
                ),
            )
        return current

    def managed_suites(self, project: str) -> tuple[ManagedSuite, ...]:
        with self.transaction() as connection:
            return tuple(
                ManagedSuite.model_validate_json(row[0])
                for row in connection.execute(
                    "SELECT payload FROM research_managed_suites WHERE project_id = ? "
                    "ORDER BY suite_id",
                    (project,),
                )
            )

    @staticmethod
    def add_suite(connection: sqlite3.Connection, suite: ManagedSuite) -> None:
        keys = (suite.scope.project_id, suite.ref.identity)
        previous = connection.execute(
            "SELECT payload FROM research_managed_suites WHERE project_id = ? "
            "AND suite_id = ?",
            keys,
        ).fetchone()
        if previous is not None:
            if ManagedSuite.model_validate_json(previous[0]) != suite:
                raise AssetError("study-suite-conflict")
            return
        connection.execute(
            "INSERT INTO research_managed_suites VALUES (?, ?, ?)",
            (*keys, suite.model_dump_json()),
        )

    def prompt_bindings(
        self, project: str, project_version: int
    ) -> tuple[PromptBinding, ...]:
        with self.transaction() as connection:
            return tuple(
                PromptBinding.model_validate_json(row[0])
                for row in connection.execute(
                    "SELECT payload FROM research_prompt_bindings WHERE project_id = ? "
                    "AND project_version = ? ORDER BY strategy_id, strategy_version",
                    (project, project_version),
                )
            )

    @staticmethod
    def bind_prompt(
        connection: sqlite3.Connection,
        project: str,
        project_version: int,
        binding: PromptBinding,
        *,
        registered: bool,
    ) -> None:
        keys = (
            project,
            project_version,
            binding.strategy.strategy_id,
            binding.strategy.version,
        )
        if not registered:
            previous = connection.execute(
                "SELECT payload FROM research_prompt_bindings WHERE project_id = ? "
                "AND project_version = ? AND strategy_id = ? AND strategy_version = ?",
                keys,
            ).fetchone()
            if (
                previous is None
                or PromptBinding.model_validate_json(previous[0]) != binding
            ):
                raise AssetError("prompt-binding-conflict")
            return
        connection.execute(
            "INSERT INTO research_prompt_bindings VALUES (?, ?, ?, ?, ?)",
            (*keys, binding.model_dump_json()),
        )
