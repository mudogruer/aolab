"""Versioned lexical selection for the QuALITY H006 protocol.

The LongBench selector remains ``h006-lexical-context-v1``. This version uses
the same overlap rule and original chunk order, with a cap chosen from the
eligible article lengths. It does not read gold labels or model output.
"""

from copy import deepcopy

from agent_optimizer_lab.contracts import JsonValue
from agent_optimizer_lab.datasets.longbench_v2 import lexical_tokens
from agent_optimizer_lab.transforms.contract import TransformationAttempt

BENCHMARK = "quality-v1.0.1"
STRATEGY_ID = "h006-lexical-context-v2"
_HIDDEN_FIELDS = {"answer", "expected_output", "gold", "gold_label"}


class QualityLexicalSelector:
    """Keep high-overlap chunks, in source order, within a character cap."""

    def __init__(self, *, chunk_chars: int, max_chars: int) -> None:
        if chunk_chars < 1 or max_chars < chunk_chars:
            raise ValueError("context budget is smaller than one chunk")
        self._chunk_chars = chunk_chars
        self._max_chars = max_chars

    @property
    def transformation_id(self) -> str:
        return STRATEGY_ID

    def attempt(self, *, input_data: JsonValue) -> TransformationAttempt:
        """Select article text or preserve it. Gold keys are ignored."""
        visible = _visible(input_data)
        if visible is None:
            return TransformationAttempt(
                transformation_id=self.transformation_id,
                outcome="preserved",
                reason="unsupported-input",
            )
        question, choices, context = visible
        chunks = _chunks(context, self._chunk_chars)
        query = lexical_tokens(question, *choices.values())
        ranked = sorted(
            (
                (len(query & lexical_tokens(chunk)), index)
                for index, chunk in enumerate(chunks)
            ),
            key=lambda item: (-item[0], item[1]),
        )
        selected: list[int] = []
        used = 0
        for score, index in ranked:
            if score <= 0:
                break
            addition = len(chunks[index]) + (2 if selected else 0)
            if used + addition <= self._max_chars:
                selected.append(index)
                used += addition
        selected.sort()
        replacement = "\n\n".join(chunks[index] for index in selected)
        reduced = bool(selected) and len(replacement) < len(context)
        if not reduced:
            replacement = context
        if not isinstance(input_data, dict):
            raise ValueError("lexical selector requires an input object")
        if not reduced and _HIDDEN_FIELDS.isdisjoint(input_data):
            return TransformationAttempt(
                transformation_id=self.transformation_id,
                outcome="preserved",
                reason=(
                    "selection-preserves-context" if selected else "no-lexical-overlap"
                ),
                observations=_retention(len(context), len(context)),
            )
        output = deepcopy(
            {key: val for key, val in input_data.items() if key not in _HIDDEN_FIELDS}
        )
        output["context"] = replacement
        return TransformationAttempt(
            transformation_id=self.transformation_id,
            outcome="transformed",
            reason="lexical-chunks-selected" if reduced else "excluded-hidden-fields",
            output=output,
            observations=_retention(len(replacement), len(context)),
        )


def _visible(value: JsonValue) -> tuple[str, dict[str, str], str] | None:
    if not isinstance(value, dict) or value.get("benchmark") != BENCHMARK:
        return None
    question = value.get("question")
    choices = value.get("choices")
    context = value.get("context")
    if not isinstance(question, str) or not isinstance(context, str):
        return None
    if not isinstance(choices, dict):
        return None
    normalized: dict[str, str] = {}
    for key in ("A", "B", "C", "D"):
        choice = choices.get(key)
        if not isinstance(choice, str):
            return None
        normalized[key] = choice
    return question, normalized, context


def _chunks(context: str, chunk_chars: int) -> list[str]:
    pieces = [piece for piece in context.split("\n\n") if piece != ""]
    if not pieces:
        pieces = [context]
    chunks: list[str] = []
    for piece in pieces:
        if len(piece) <= chunk_chars:
            chunks.append(piece)
            continue
        for start in range(0, len(piece), chunk_chars):
            chunks.append(piece[start : start + chunk_chars])
    return chunks


def _retention(retained: int, source: int) -> dict[str, JsonValue]:
    return {"retained_chars": retained, "source_chars": source}
