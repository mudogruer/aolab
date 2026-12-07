"""Select grounded-QA documents by exact applicability metadata.

This is not a semantic search, a ranker, or a token estimator. A document is
kept or removed only from its declared applicability. Scope identifiers are
compared as exact strings. They are not trimmed, lower-cased, or matched as
substrings.

The metadata is a trusted application contract. This strategy does not decide
whether a natural-language question or a mislabeled document actually belongs
to that scope. When the contract is missing, ambiguous, contradictory, or
would leave the requested scope without a scoped document, the original input
is preserved.

Character counts use one serialization of the document array:
``json.dumps(documents, ensure_ascii=False, sort_keys=True, separators=(",", ":"))``.
Object key order is normalized. Document order is not. The count is a
character count of that JSON text. It is not a provider token count.
Removed document text is not copied into the observations.
"""

import json
from collections.abc import Mapping, Sequence

from agent_optimizer_lab.contracts import JsonValue
from agent_optimizer_lab.transforms.contract import (
    TransformationAttempt,
    TransformationOutcome,
)

TRANSFORMATION_ID = "scope-context-v1"
_TOP_KEYS = frozenset({"question", "scope", "documents"})
_SCOPE_KEYS = frozenset({"kind", "ids"})
_DOCUMENT_KEYS = frozenset({"document_id", "applicability", "text"})
_GLOBAL_KEYS = frozenset({"kind"})
_SCOPED_KEYS = frozenset({"kind", "scope_id"})


class ScopeContextTransformation:
    """Keep globally applicable and exactly scoped documents, or keep all."""

    @property
    def transformation_id(self) -> str:
        """Stable identifier recorded on every attempt."""
        return TRANSFORMATION_ID

    def attempt(self, *, input_data: JsonValue) -> TransformationAttempt:
        """Return a filtered input, or the decision to keep the original."""
        decision = _decide(input_data)
        output = decision.output if decision.outcome == "transformed" else None
        return TransformationAttempt(
            transformation_id=self.transformation_id,
            outcome=decision.outcome,
            reason=decision.reason,
            output=output,
            observations=decision.observations,
        )


class _Decision:
    def __init__(
        self,
        *,
        outcome: TransformationOutcome,
        reason: str,
        output: JsonValue | None,
        observations: dict[str, JsonValue],
    ) -> None:
        self.outcome = outcome
        self.reason = reason
        self.output = output
        self.observations = observations


def context_character_count(documents: Sequence[Mapping[str, JsonValue]]) -> int:
    """Return the canonical JSON character length of a document array."""
    payload = [dict(document) for document in documents]
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return len(encoded)


def _decide(input_data: JsonValue) -> _Decision:
    parsed = _parse(input_data)
    if isinstance(parsed, _Decision):
        return parsed
    if isinstance(parsed, str):
        return _Decision(
            outcome="preserved",
            reason=parsed,
            output=None,
            observations=_unknown_observations(),
        )
    question, scope_kind, scope_ids, documents = parsed
    reason = _preservation_reason(scope_kind, scope_ids, documents)
    if reason is not None:
        return _Decision(
            outcome="preserved",
            reason=reason,
            output=None,
            observations=_known_observations(documents, documents),
        )
    requested = scope_ids[0]
    matching = [document for document in documents if _scoped_id(document) == requested]
    if not matching:
        return _Decision(
            outcome="preserved",
            reason="scope-unmatched",
            output=None,
            observations=_known_observations(documents, documents),
        )
    retained = [
        document
        for document in documents
        if _is_global(document) or _scoped_id(document) == requested
    ]
    if len(retained) == len(documents):
        return _Decision(
            outcome="preserved",
            reason="nothing-to-remove",
            output=None,
            observations=_known_observations(documents, documents),
        )
    output = _transformed_input(input_data, retained)
    return _Decision(
        outcome="transformed",
        reason="scope-selected",
        output=output,
        observations=_known_observations(documents, retained),
    )


def _parse(
    input_data: JsonValue,
) -> str | _Decision | tuple[str, str, list[str], list[dict[str, JsonValue]]]:
    if not isinstance(input_data, dict) or set(input_data) != _TOP_KEYS:
        return "invalid-input"
    question = input_data["question"]
    if not isinstance(question, str) or question.strip() == "":
        return "invalid-input"
    scope = input_data["scope"]
    if not isinstance(scope, dict) or set(scope) != _SCOPE_KEYS:
        return "invalid-metadata"
    kind = scope["kind"]
    identifiers = scope["ids"]
    if kind not in {"single", "multiple", "unspecified"}:
        return "invalid-metadata"
    if not isinstance(identifiers, list) or not _identifiers(identifiers):
        return "invalid-metadata"
    raw_documents = input_data["documents"]
    if not isinstance(raw_documents, list):
        return "invalid-input"
    documents: list[dict[str, JsonValue]] = []
    seen: set[str] = set()
    duplicate = False
    for item in raw_documents:
        document = _document(item)
        if document is None:
            return "invalid-metadata"
        document_id = document["document_id"]
        if not isinstance(document_id, str):
            return "invalid-metadata"
        duplicate = duplicate or document_id in seen
        seen.add(document_id)
        documents.append(document)
    if duplicate:
        return _duplicate(documents)
    return (
        question,
        kind,
        [item for item in identifiers if isinstance(item, str)],
        documents,
    )


def _duplicate(documents: list[dict[str, JsonValue]]) -> _Decision:
    return _Decision(
        outcome="preserved",
        reason="duplicate-document-id",
        output=None,
        observations=_known_observations(documents, documents),
    )


def _preservation_reason(
    kind: str,
    identifiers: list[str],
    documents: list[dict[str, JsonValue]],
) -> str | None:
    del documents
    if kind == "unspecified":
        if identifiers:
            return "invalid-metadata"
        return "scope-unspecified"
    if kind == "multiple":
        if len(identifiers) < 2 or len(set(identifiers)) != len(identifiers):
            return "invalid-metadata"
        return "multiple-scope"
    if len(identifiers) != 1:
        return "invalid-metadata"
    return None


def _document(item: object) -> dict[str, JsonValue] | None:
    if not isinstance(item, dict) or set(item) != _DOCUMENT_KEYS:
        return None
    document_id = item["document_id"]
    text = item["text"]
    applicability = item["applicability"]
    if not _exact_identifier(document_id) or not isinstance(text, str):
        return None
    if not isinstance(applicability, dict):
        return None
    kind = applicability.get("kind")
    if kind == "global" and set(applicability) == _GLOBAL_KEYS:
        return {
            "document_id": document_id,
            "applicability": {"kind": "global"},
            "text": text,
        }
    scope_id = applicability.get("scope_id")
    if (
        kind == "scoped"
        and set(applicability) == _SCOPED_KEYS
        and _exact_identifier(scope_id)
    ):
        return {
            "document_id": document_id,
            "applicability": {"kind": "scoped", "scope_id": scope_id},
            "text": text,
        }
    return None


def _identifiers(values: Sequence[object]) -> bool:
    return all(_exact_identifier(item) for item in values)


def _exact_identifier(value: object) -> bool:
    return isinstance(value, str) and value != "" and value == value.strip()


def _is_global(document: Mapping[str, JsonValue]) -> bool:
    applicability = document["applicability"]
    return isinstance(applicability, dict) and applicability.get("kind") == "global"


def _scoped_id(document: Mapping[str, JsonValue]) -> str | None:
    applicability = document["applicability"]
    if not isinstance(applicability, dict) or applicability.get("kind") != "scoped":
        return None
    scope_id = applicability.get("scope_id")
    if not isinstance(scope_id, str):
        return None
    return scope_id


def _transformed_input(
    original: JsonValue,
    retained: Sequence[Mapping[str, JsonValue]],
) -> dict[str, JsonValue]:
    if not isinstance(original, dict):
        return {"question": "", "scope": {}, "documents": []}
    question = original["question"]
    scope = original["scope"]
    scope_copy: dict[str, JsonValue] = {}
    if isinstance(scope, dict):
        scope_copy = dict(scope)
        identifiers = scope_copy.get("ids")
        if isinstance(identifiers, list):
            scope_copy["ids"] = list(identifiers)
    documents: list[JsonValue] = []
    for document in retained:
        applicability = document["applicability"]
        if isinstance(applicability, dict):
            applicability_copy: dict[str, JsonValue] = dict(applicability)
        else:
            applicability_copy = {}
        copied: dict[str, JsonValue] = {
            "document_id": document["document_id"],
            "text": document["text"],
            "applicability": applicability_copy,
        }
        documents.append(copied)
    return {
        "question": question,
        "scope": scope_copy,
        "documents": documents,
    }


def _known_observations(
    original: Sequence[Mapping[str, JsonValue]],
    retained: Sequence[Mapping[str, JsonValue]],
) -> dict[str, JsonValue]:
    retained_ids = {_document_id(document) for document in retained}
    selected: list[JsonValue] = [
        _document_id(document)
        for document in original
        if _document_id(document) in retained_ids
    ]
    removed: list[JsonValue] = [
        _document_id(document)
        for document in original
        if _document_id(document) not in retained_ids
    ]
    return {
        "original_document_count": len(original),
        "retained_document_count": len(retained),
        "removed_document_count": len(original) - len(retained),
        "original_context_characters": context_character_count(original),
        "retained_context_characters": context_character_count(retained),
        "selected_document_ids": selected,
        "removed_document_ids": removed,
    }


def _unknown_observations() -> dict[str, JsonValue]:
    return {
        "original_document_count": None,
        "retained_document_count": None,
        "removed_document_count": None,
        "original_context_characters": None,
        "retained_context_characters": None,
        "selected_document_ids": None,
        "removed_document_ids": None,
    }


def _document_id(document: Mapping[str, JsonValue]) -> str:
    value = document["document_id"]
    if not isinstance(value, str):
        return ""
    return value
