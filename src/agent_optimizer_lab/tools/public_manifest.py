"""Validation for the one-URL H004 public manifest.

An unacquired slot has an empty URL list. An acquired case has exactly one
HTTPS URL and the retrieval record. Development and evaluation URLs must be
disjoint. This module does not fetch a page.
"""

from collections.abc import Mapping, Sequence
from typing import Any

_ACQUIRED_FIELDS = (
    "source_version",
    "retrieval_timestamp",
    "content_sha256",
    "content_length",
    "content_type",
    "snapshot_location",
    "license_note",
    "extraction_profile_id",
    "question",
    "expected_answer_kind",
)


def validate_public_manifest(payload: Mapping[str, Any]) -> None:
    """Reject a multi-source primary case or an overlapping URL."""
    if payload.get("one_url_per_case") is not True:
        raise ValueError("public manifest must require one url per case")
    if payload.get("multi_source_rejected") is not True:
        raise ValueError("public manifest must reject multi-source cases")
    development = _cases(payload, "development_cases")
    evaluation = _cases(payload, "evaluation_cases")
    if len(development) != 12 or len(evaluation) != 36:
        raise ValueError("public manifest must contain 12 and 36 cases")
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    for case in (*development, *evaluation):
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or case_id in seen_ids:
            raise ValueError("public case id is missing or duplicated")
        seen_ids.add(case_id)
        urls = case.get("permitted_source_urls")
        if not isinstance(urls, list) or len(urls) > 1:
            raise ValueError("a primary public case permits one url")
        if (
            case.get("category") == "contradiction"
            and len(urls) != 1
            and case.get("status") == "acquired"
        ):
            raise ValueError("a contradiction must use one page")
        if len(urls) == 1:
            url = urls[0]
            if not isinstance(url, str) or not url.startswith("https://"):
                raise ValueError("a public url must be https")
            if url in seen_urls:
                raise ValueError("development and evaluation urls overlap")
            seen_urls.add(url)
            _require_acquired(case)
        elif case.get("status") == "acquired":
            raise ValueError("an acquired case is missing its url")


def _cases(payload: Mapping[str, Any], key: str) -> Sequence[Mapping[str, Any]]:
    value = payload.get(key)
    if not isinstance(value, list):
        raise ValueError(f"public manifest is missing {key}")
    cases: list[Mapping[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError("public case must be an object")
        cases.append(item)
    return cases


def _require_acquired(case: Mapping[str, Any]) -> None:
    if case.get("status") != "acquired":
        raise ValueError("a case with a url must be marked acquired")
    for field in _ACQUIRED_FIELDS:
        value = case.get(field)
        if value is None or value == "":
            raise ValueError(f"acquired case is missing {field}")
    if case.get("raw_http_snapshot") is not True:
        raise ValueError("an excerpt is not a raw http snapshot")
    length = case.get("content_length")
    digest = case.get("content_sha256")
    if not isinstance(length, int) or length < 0:
        raise ValueError("acquired content length is invalid")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("acquired content hash is invalid")
