"""Local LongBench v2 ingestion.

The loader reads a JSON array that was already downloaded. It does not fetch
data, execute dataset scripts, or import the Hugging Face ``datasets``
package. Gold stays on ``expected_output`` and is not copied into ``input``.
"""

import codecs
import hashlib
import json
import random
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Protocol, Self, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent_optimizer_lab.contracts import BenchmarkCase, Count, JsonValue, RequiredText

_ANSWERS = frozenset({"A", "B", "C", "D"})
_DIFFICULTIES = frozenset({"easy", "hard"})
_LENGTHS = frozenset({"short", "medium", "long"})
_FIELDS = (
    "_id",
    "domain",
    "sub_domain",
    "difficulty",
    "length",
    "question",
    "choice_A",
    "choice_B",
    "choice_C",
    "choice_D",
    "answer",
    "context",
)
_TOKEN = re.compile(r"[A-Za-z0-9]{3,}")
_CHUNK_SIZE = 1024 * 1024
_MAX_ROW_CHARS = 64 * _CHUNK_SIZE
_SOURCE = "https://huggingface.co/datasets/zai-org/LongBench-v2"
_WHITESPACE = " \r\n\t"
H006_PROVENANCE_SHA256 = (
    "6879495990eae9bd2515e3ff57278ccd2d7341fc3f56e1bb06d0020c8eb335d6"
)

type Quota = tuple[Literal["easy", "hard"], Literal["short", "medium", "long"], Count]


class LongBenchSampling(BaseModel):
    """Pinned stratum quotas, seed, and ordered split identities."""

    model_config = ConfigDict(frozen=True)

    seed: Count
    development_quota: tuple[Quota, ...]
    evaluation_quota: tuple[Quota, ...]
    development_ids: tuple[RequiredText, ...]
    evaluation_ids: tuple[RequiredText, ...]

    @model_validator(mode="after")
    def _identity_counts(self) -> Self:
        for quota, identifiers in (
            (self.development_quota, self.development_ids),
            (self.evaluation_quota, self.evaluation_ids),
        ):
            if not identifiers or len(identifiers) != sum(
                count for _, _, count in quota
            ):
                raise ValueError("LongBench split ids must match their quota count")
        all_ids = (*self.development_ids, *self.evaluation_ids)
        if len(set(all_ids)) != len(all_ids):
            raise ValueError("LongBench split ids must be unique and disjoint")
        return self


class LongBenchPin(BaseModel):
    """Required provenance fields for a local LongBench v2 corpus."""

    model_config = ConfigDict(frozen=True)

    source_url: Literal["https://huggingface.co/datasets/zai-org/LongBench-v2"]
    dataset_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    download_url: str
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    content_bytes: Annotated[Count, Field(gt=0)]
    record_count: Annotated[Count, Field(gt=0)]
    approved_context_limit_chars: Annotated[Count, Field(gt=0)]
    eligible_count: Count
    excluded_count: Count
    sampling: LongBenchSampling

    @model_validator(mode="after")
    def _revision_and_counts(self) -> Self:
        if self.download_url != f"{_SOURCE}/resolve/{self.dataset_revision}/data.json":
            raise ValueError(
                "LongBench download URL does not match the pinned revision"
            )
        if self.eligible_count + self.excluded_count != self.record_count:
            raise ValueError("LongBench provenance counts do not add up")
        return self


def read_longbench_pin(path: Path, *, expected_sha256: str) -> LongBenchPin:
    """Read repository provenance after checking its raw-byte digest."""
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError("LongBench provenance digest does not match the pinned record")
    return LongBenchPin.model_validate_json(content)


class LongBenchRecord(BaseModel):
    """One normalized sample. ``visible_input`` has no gold."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, revalidate_instances="always"
    )

    source_id: str = Field(min_length=1)
    domain: str = Field(min_length=1)
    sub_domain: str = Field(min_length=1)
    difficulty: Literal["easy", "hard"]
    length: Literal["short", "medium", "long"]
    context_chars: int = Field(ge=0)
    excluded: bool
    exclusion_reason: str | None = None
    visible_input: dict[str, JsonValue]
    expected_output: dict[str, JsonValue]

    @model_validator(mode="after")
    def _gold_stays_separate(self) -> Self:
        if {"answer", "expected_output", "gold"} & self.visible_input.keys():
            raise ValueError("visible input contains an answer")
        context = self.visible_input.get("context")
        if not isinstance(context, str) or len(context) != self.context_chars:
            raise ValueError(
                "visible context does not match the recorded character count"
            )
        answer = self.expected_output.get("answer")
        if (
            set(self.expected_output) != {"answer"}
            or not isinstance(answer, str)
            or answer not in _ANSWERS
        ):
            raise ValueError("expected output must be one answer letter")
        if self.excluded != (self.exclusion_reason is not None):
            raise ValueError("exclusion reason must match the excluded flag")
        return self

    def as_case(self) -> BenchmarkCase:
        """Build a benchmark case. Excluded samples are not cases."""
        if self.excluded:
            raise ValueError("excluded sample is not a benchmark case")
        checked = self.model_validate(self)
        return BenchmarkCase(
            case_id=checked.source_id,
            input=checked.visible_input,
            expected_output=checked.expected_output,
        )


def load_longbench_v2(
    path: Path,
    *,
    max_context_chars: int | None = None,
) -> tuple[LongBenchRecord, ...]:
    """Normalize a local LongBench v2 JSON array.

    Records above ``max_context_chars`` are excluded. Their context is not
    truncated. Invalid records raise instead of being dropped quietly.
    """
    with path.open(encoding="utf-8", newline="") as stream:
        chunks = iter(lambda: stream.read(_CHUNK_SIZE), "")
        return tuple(_records(chunks, max_context_chars=max_context_chars))


@dataclass(frozen=True)
class _SampleMetadata:
    source_id: str
    difficulty: str
    length: str
    excluded: bool


def load_pinned_development(
    path: Path, *, pin: LongBenchPin
) -> tuple[LongBenchRecord, ...]:
    """Verify the local corpus, retain only pinned development inputs and gold."""
    pin = LongBenchPin.model_validate(pin.model_dump())
    digest = hashlib.sha256()
    size = 0
    metadata = []
    selected: dict[str, LongBenchRecord] = {}
    development_ids = set(pin.sampling.development_ids)
    with path.open("rb") as stream:

        def chunks() -> Iterator[str]:
            nonlocal size
            decode = codecs.getincrementaldecoder("utf-8")()
            for chunk in iter(lambda: stream.read(_CHUNK_SIZE), b""):
                size += len(chunk)
                if size > pin.content_bytes:
                    raise ValueError("LongBench corpus size exceeds the pinned size")
                digest.update(chunk)
                yield decode.decode(chunk)
            yield decode.decode(b"", final=True)

        for row in _records(
            chunks(), max_context_chars=pin.approved_context_limit_chars
        ):
            metadata.append(
                _SampleMetadata(row.source_id, row.difficulty, row.length, row.excluded)
            )
            if row.source_id in development_ids:
                selected[row.source_id] = row
    if size != pin.content_bytes or digest.hexdigest() != pin.content_sha256:
        raise ValueError(
            "LongBench corpus bytes do not match the pinned digest and size"
        )
    if len(metadata) != pin.record_count:
        raise ValueError("LongBench corpus record count does not match provenance")
    if sum(row.excluded for row in metadata) != pin.excluded_count:
        raise ValueError("LongBench corpus exclusion count does not match provenance")
    development, evaluation = sample_quotas(
        tuple(metadata),
        development=pin.sampling.development_quota,
        evaluation=pin.sampling.evaluation_quota,
        seed=pin.sampling.seed,
    )
    if (
        tuple(row.source_id for row in development) != pin.sampling.development_ids
        or tuple(row.source_id for row in evaluation) != pin.sampling.evaluation_ids
    ):
        raise ValueError("LongBench sampled split ids do not reproduce provenance")
    return tuple(selected[row.source_id] for row in development)


def _records(
    chunks: Iterable[str], *, max_context_chars: int | None
) -> Iterator[LongBenchRecord]:
    if max_context_chars is not None and max_context_chars < 1:
        raise ValueError("LongBench context limit must be positive")
    seen: set[str] = set()
    for item in _json_rows(chunks):
        record = _record(item, max_context_chars=max_context_chars)
        if record.source_id in seen:
            raise ValueError("LongBench v2 source identifier is duplicated")
        seen.add(record.source_id)
        yield record


def _json_rows(chunks: Iterable[str]) -> Iterator[object]:
    """Read one complete JSON object at a time from a top-level array."""
    remainder = iter(chunks)
    decoder = json.JSONDecoder()
    text = ""
    index = 0

    def advance() -> bool:
        nonlocal text, index
        chunk = next(remainder, None)
        if chunk is None:
            return False
        text = text[index:] + chunk
        index = 0
        return True

    def token() -> str:
        nonlocal index
        while True:
            while index < len(text) and text[index] in _WHITESPACE:
                index += 1
            if index < len(text) or not advance():
                return text[index : index + 1]

    if token() != "[":
        raise ValueError("LongBench v2 file must be a JSON array")
    index += 1
    if token() != "]":
        while True:
            if token() != "{":
                raise ValueError("LongBench v2 array must contain record objects")
            while True:
                try:
                    item, end = decoder.raw_decode(text, index)
                except json.JSONDecodeError as exc:
                    if len(text) - index >= _MAX_ROW_CHARS or not advance():
                        raise ValueError(
                            "invalid or oversized LongBench JSON record"
                        ) from exc
                else:
                    if end - index > _MAX_ROW_CHARS:
                        raise ValueError("oversized LongBench JSON record")
                    index = end
                    break
            yield item
            if token() == "]":
                break
            if token() != ",":
                raise ValueError("LongBench v2 array is missing a record separator")
            index += 1
    index += 1
    if token():
        raise ValueError("LongBench v2 file contains trailing data")


def sample_disjoint(
    records: tuple[LongBenchRecord, ...],
    *,
    development_count: int,
    evaluation_count: int,
    seed: int,
    lengths: frozenset[str] = frozenset({"short", "medium", "long"}),
    difficulties: frozenset[str] = frozenset({"easy", "hard"}),
) -> tuple[tuple[LongBenchRecord, ...], tuple[LongBenchRecord, ...]]:
    """Draw two disjoint samples from eligible metadata.

    The eligible pool is sorted by source id before the seeded shuffle.
    Evaluation ids are drawn first. Neither draw uses model outputs.
    """
    if development_count < 1 or evaluation_count < 1:
        raise ValueError("sample counts must be positive")
    pool = [
        record
        for record in records
        if not record.excluded
        and record.length in lengths
        and record.difficulty in difficulties
    ]
    pool.sort(key=lambda record: record.source_id)
    if len(pool) < development_count + evaluation_count:
        raise ValueError("not enough eligible LongBench records")
    order = list(pool)
    random.Random(seed).shuffle(order)
    evaluation = tuple(order[:evaluation_count])
    development = tuple(order[evaluation_count : evaluation_count + development_count])
    return development, evaluation


class _SamplingRecord(Protocol):
    @property
    def source_id(self) -> str: ...
    @property
    def difficulty(self) -> str: ...
    @property
    def length(self) -> str: ...
    @property
    def excluded(self) -> bool: ...


def sample_quotas[Record: _SamplingRecord](
    records: tuple[Record, ...],
    *,
    development: tuple[tuple[str, str, int], ...],
    evaluation: tuple[tuple[str, str, int], ...],
    seed: int,
) -> tuple[tuple[Record, ...], tuple[Record, ...]]:
    """Draw disjoint metadata quotas after one seeded shuffle per stratum.

    Quotas name difficulty and length only. They do not use answers or model
    outputs. Evaluation is drawn from the records left after development.
    """
    groups: dict[tuple[str, str], list[Record]] = {}
    for record in sorted(
        (record for record in records if not record.excluded),
        key=lambda item: item.source_id,
    ):
        groups.setdefault((record.difficulty, record.length), []).append(record)
    for bucket in groups.values():
        random.Random(seed).shuffle(bucket)

    def take(quotas: tuple[tuple[str, str, int], ...]) -> tuple[Record, ...]:
        chosen: list[Record] = []
        for difficulty, length, count in quotas:
            bucket = groups.get((difficulty, length), [])
            if count < 0 or len(bucket) < count:
                raise ValueError("metadata quota is not available")
            chosen.extend(bucket[:count])
            del bucket[:count]
        return tuple(chosen)

    return take(development), take(evaluation)


def lexical_tokens(*parts: str) -> frozenset[str]:
    """Return lowercase lexical tokens used by the context candidate."""
    return frozenset(
        token.group(0).lower() for token in _TOKEN.finditer(" ".join(parts))
    )


def _record(item: object, *, max_context_chars: int | None) -> LongBenchRecord:
    if not isinstance(item, dict) or any(field not in item for field in _FIELDS):
        raise ValueError("LongBench v2 record is missing a required field")
    source_id = _text(item["_id"], "source id")
    difficulty = _text(item["difficulty"], "difficulty")
    length = _text(item["length"], "length")
    answer = _text(item["answer"], "answer")
    if (
        difficulty not in _DIFFICULTIES
        or length not in _LENGTHS
        or answer not in _ANSWERS
    ):
        raise ValueError("LongBench v2 record has an invalid label")
    question = _text(item["question"], "question")
    choices: dict[str, JsonValue] = {
        "A": _text(item["choice_A"], "choice"),
        "B": _text(item["choice_B"], "choice"),
        "C": _text(item["choice_C"], "choice"),
        "D": _text(item["choice_D"], "choice"),
    }
    context = item["context"]
    if not isinstance(context, str):
        raise ValueError("LongBench v2 context must be a string")
    domain = _text(item["domain"], "domain")
    sub_domain = _text(item["sub_domain"], "sub_domain")
    excluded = max_context_chars is not None and len(context) > max_context_chars
    visible: dict[str, JsonValue] = {
        "benchmark": "longbench-v2",
        "question": question,
        "choices": choices,
        "context": context,
        "metadata": {
            "domain": domain,
            "sub_domain": sub_domain,
            "difficulty": difficulty,
            "length": length,
            "source_id": source_id,
            "context_chars": len(context),
        },
    }
    return LongBenchRecord(
        source_id=source_id,
        domain=domain,
        sub_domain=sub_domain,
        difficulty="easy" if difficulty == "easy" else "hard",
        length="short"
        if length == "short"
        else "medium"
        if length == "medium"
        else "long",
        context_chars=len(context),
        excluded=excluded,
        exclusion_reason="context exceeds approved limit" if excluded else None,
        visible_input=visible,
        expected_output=cast(dict[str, JsonValue], {"answer": answer}),
    )


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or value.strip() == "":
        raise ValueError(f"LongBench v2 {label} must be text")
    return value
