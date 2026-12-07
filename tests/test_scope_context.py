"""Scope-context selection uses synthetic inputs, not the held-out split."""

import json

from agent_optimizer_lab.transforms.scope_context import (
    TRANSFORMATION_ID,
    ScopeContextTransformation,
    context_character_count,
)

_STRATEGY = ScopeContextTransformation()


def _document(identifier: str, kind: str, text: str, scope: str | None = None) -> dict:
    applicability: dict[str, str] = {"kind": kind}
    if scope is not None:
        applicability["scope_id"] = scope
    return {
        "document_id": identifier,
        "applicability": applicability,
        "text": text,
    }


def _case(
    question: str,
    kind: str,
    identifiers: list[str],
    documents: list[dict],
) -> dict:
    return {
        "question": question,
        "scope": {"kind": kind, "ids": identifiers},
        "documents": documents,
    }


def _attempt(payload: dict):
    original = json.loads(json.dumps(payload))
    attempt = _STRATEGY.attempt(input_data=payload)
    assert payload == original
    return attempt


def test_a_later_invalid_document_preserves_the_whole_collection() -> None:
    documents = [
        _document("DOC-1", "scoped", "keep the hold", "SITE-A"),
        _document("DOC-2", "global", "report the exception"),
        {
            "document_id": "DOC-3",
            "applicability": {"kind": "global", "extra": "unsupported"},
            "text": "late invalid document",
        },
    ]

    attempt = _attempt(_case("What is the hold?", "single", ["SITE-A"], documents))

    assert attempt.outcome == "preserved"
    assert attempt.reason == "invalid-metadata"
    assert attempt.output is None


def test_scope_identifiers_are_case_sensitive() -> None:
    documents = [
        _document("DOC-A", "scoped", "mint hold is 4 days", "SITE-MINT"),
        _document("DOC-G", "global", "report losses in one day"),
    ]

    attempt = _attempt(_case("What is the hold?", "single", ["site-mint"], documents))

    assert attempt.outcome == "preserved"
    assert attempt.reason == "scope-unmatched"
    assert attempt.output is None
    observations = attempt.observations
    assert observations is not None
    assert observations["retained_document_count"] == 2
    assert observations["removed_document_count"] == 0


def test_unsupported_global_metadata_preserves_the_input() -> None:
    document = _document("DOC-G", "global", "report losses in one day")
    document["applicability"]["note"] = "unsupported"

    attempt = _attempt(_case("What is the hold?", "single", ["SITE-MINT"], [document]))

    assert attempt.outcome == "preserved"
    assert attempt.reason == "invalid-metadata"
    assert attempt.output is None
    observations = attempt.observations
    assert observations is not None
    assert observations["original_document_count"] is None


def test_single_scope_keeps_globals_and_exact_matches_in_order() -> None:
    payload = _case(
        "What is the hold?",
        "single",
        ["SITE-MINT"],
        [
            _document("DOC-B", "scoped", "other site", "SITE-QUAY"),
            _document("DOC-A", "scoped", "mint hold is 4 days", "SITE-MINT"),
            _document("DOC-G", "global", "report losses in one day"),
            _document("DOC-C", "scoped", "mint exception stays", "SITE-MINT"),
        ],
    )

    attempt = _attempt(payload)

    assert attempt.transformation_id == TRANSFORMATION_ID
    assert attempt.outcome == "transformed"
    assert attempt.reason == "scope-selected"
    assert isinstance(attempt.output, dict)
    retained = attempt.output["documents"]
    assert [item["document_id"] for item in retained] == ["DOC-A", "DOC-G", "DOC-C"]
    assert retained[0]["text"] == "mint hold is 4 days"
    observations = attempt.observations
    assert observations is not None
    assert observations["original_document_count"] == 4
    assert observations["retained_document_count"] == 3
    assert observations["removed_document_count"] == 1
    assert observations["selected_document_ids"] == ["DOC-A", "DOC-G", "DOC-C"]
    assert observations["removed_document_ids"] == ["DOC-B"]
    assert observations["original_context_characters"] == context_character_count(
        payload["documents"]
    )
    assert observations["retained_context_characters"] == context_character_count(
        retained
    )


def test_applicable_exception_and_conflict_stay() -> None:
    payload = _case(
        "What is the storm hold?",
        "single",
        ["SITE-PLOVER"],
        [
            _document("DOC-BASE", "scoped", "standard hold is 10 days", "SITE-PLOVER"),
            _document("DOC-STORM", "scoped", "storm hold is 1 day", "SITE-PLOVER"),
            _document("DOC-OTHER", "scoped", "other storm hold is 2 days", "SITE-FEN"),
        ],
    )

    attempt = _attempt(payload)

    assert [item["document_id"] for item in attempt.output["documents"]] == [
        "DOC-BASE",
        "DOC-STORM",
    ]
    assert attempt.output["documents"][0]["text"] == "standard hold is 10 days"
    assert attempt.output["documents"][1]["text"] == "storm hold is 1 day"


def test_similar_scope_identifiers_do_not_match() -> None:
    payload = _case(
        "How many crates?",
        "single",
        ["SITE-NORTH"],
        [
            _document("DOC-EXACT", "scoped", "12 crates", "SITE-NORTH"),
            _document("DOC-SUFFIX", "scoped", "99 crates", "SITE-NORTH-2"),
            _document("DOC-WORD", "scoped", "2 crates", "SITE-NORTHERN"),
            _document("DOC-PREFIX", "scoped", "7 crates", "NORTH"),
        ],
    )

    attempt = _attempt(payload)

    assert attempt.reason == "scope-selected"
    retained = attempt.output["documents"]
    assert [item["document_id"] for item in retained] == ["DOC-EXACT"]


def test_full_context_reasons_preserve_every_document() -> None:
    documents = [
        _document("DOC-1", "scoped", "alpha", "SITE-A"),
        _document("DOC-2", "scoped", "beta", "SITE-B"),
        _document("DOC-G", "global", "global rule"),
    ]
    payloads = {
        "multiple-scope": _case(
            "Compare?",
            "multiple",
            ["SITE-A", "SITE-B"],
            documents,
        ),
        "scope-unspecified": _case("What applies?", "unspecified", [], documents),
        "scope-unmatched": _case("What applies?", "single", ["SITE-NONE"], documents),
        "nothing-to-remove": _case(
            "What applies?",
            "single",
            ["SITE-A"],
            [
                _document("DOC-1", "scoped", "alpha", "SITE-A"),
                _document("DOC-G", "global", "global rule"),
            ],
        ),
    }

    for reason, payload in payloads.items():
        attempt = _attempt(payload)
        assert attempt.outcome == "preserved"
        assert attempt.reason == reason
        assert attempt.output is None
        assert attempt.observations["removed_document_count"] == 0
        assert attempt.observations["selected_document_ids"] == [
            item["document_id"] for item in payload["documents"]
        ]


def test_invalid_metadata_and_duplicates_preserve_without_repair() -> None:
    duplicate = _case(
        "What is posted?",
        "single",
        ["SITE-A"],
        [
            _document("DOC-1", "scoped", "first", "SITE-A"),
            _document("DOC-1", "global", "second"),
        ],
    )
    spaced = _case(
        "What is posted?",
        "single",
        ["SITE-A"],
        [_document("DOC-1", "scoped", "text", " SITE-A")],
    )
    extra = _case(
        "What is posted?",
        "single",
        ["SITE-A"],
        [_document("DOC-1", "scoped", "text", "SITE-A")],
    )
    extra["note"] = "do not keep this by deleting it"

    for payload in (duplicate, spaced, extra):
        attempt = _attempt(payload)
        assert attempt.outcome == "preserved"
        assert attempt.output is None

    assert _attempt(duplicate).reason == "duplicate-document-id"
    assert _attempt(duplicate).observations["original_document_count"] == 2
    assert _attempt(spaced).reason == "invalid-metadata"
    assert _attempt(extra).reason == "invalid-input"
    assert _attempt(extra).observations["original_document_count"] is None


def test_ambiguous_scope_requests_are_not_repaired() -> None:
    documents = [_document("DOC-1", "scoped", "alpha", "SITE-A")]
    one_of_many = _attempt(_case("Which?", "multiple", ["SITE-A"], documents))
    specified = _attempt(_case("Which?", "unspecified", ["SITE-A"], documents))
    empty = _attempt(_case("Which?", "single", ["SITE-A"], []))

    assert one_of_many.reason == "invalid-metadata"
    assert specified.reason == "invalid-metadata"
    assert empty.reason == "scope-unmatched"
    assert empty.observations["original_document_count"] == 0
    assert empty.output is None


def test_character_count_uses_the_documented_json_boundary() -> None:
    documents = [_document("DOC-1", "global", "caf\u00e9")]
    encoded = json.dumps(
        documents,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )

    assert context_character_count(documents) == len(encoded)
    assert "\\u00e9" not in encoded
