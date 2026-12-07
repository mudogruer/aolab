"""Bounded search over registered declarative candidates in a synthetic table."""

import hashlib
import json
from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import Field, StrictBool, model_validator

from agent_optimizer_lab.contracts import (
    CostUsd,
    Count,
    NonNegativeFloat,
    UnitScore,
)
from agent_optimizer_lab.research import (
    Digest,
    PublicId,
    ResearchModel,
    _add_reservation,
)

type Verdict = Literal[
    "feasible",
    "quality-failure",
    "evaluation-failure",
    "unavailable",
    "reservation-exceeded",
    "over-budget",
]
type Stop = Literal[
    "exhausted",
    "iteration-limit",
    "candidate-limit",
    "repeated-failure",
    "reservation-exceeded",
    "budget-exhausted",
]


class Parameter(ResearchModel):
    key: PublicId
    value: StrictBool | Count | PublicId


class Candidate(ResearchModel):
    candidate_id: PublicId
    version: PublicId
    parameters: tuple[Parameter, ...]
    reservation_usd: CostUsd

    @model_validator(mode="after")
    def _unique_parameters(self) -> Self:
        if len({p.key for p in self.parameters}) != len(self.parameters):
            raise ValueError("candidate parameters must have unique names")
        return self

    @property
    def configuration_sha256(self) -> str:
        serialized = json.dumps(
            {p.key: p.value for p in self.parameters},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class SyntheticObservation(ResearchModel):
    configuration_sha256: Digest
    source: Literal["synthetic"] = "synthetic"
    quality: UnitScore | None = None
    cost_usd: CostUsd | None = None
    latency_ms: NonNegativeFloat | None = None
    failed: StrictBool = False


class SyntheticEnvironment(ResearchModel):
    environment_id: PublicId
    source: Literal["synthetic"] = "synthetic"
    observations: tuple[SyntheticObservation, ...]

    @model_validator(mode="after")
    def _unique_configurations(self) -> Self:
        if len({row.configuration_sha256 for row in self.observations}) != len(
            self.observations
        ):
            raise ValueError("duplicate synthetic observations")
        return self


class SearchLimits(ResearchModel):
    max_iterations: Annotated[Count, Field(gt=0)]
    max_candidates: Annotated[Count, Field(gt=0)]
    budget_usd: CostUsd
    repeated_failure_limit: Annotated[Count, Field(gt=0)]
    min_quality: UnitScore


class Attempt(ResearchModel):
    candidate: Candidate
    observation: SyntheticObservation | None
    verdict: Verdict
    reserved_total_usd: CostUsd


class SearchResult(ResearchModel):
    source: Literal["synthetic"] = "synthetic"
    environment_sha256: Digest
    limits: SearchLimits
    attempted: int
    candidates_considered: int
    duplicate_configurations: int
    reserved_total_usd: CostUsd
    trace: tuple[Attempt, ...]
    pareto_front: tuple[Candidate, ...]
    proposal: Candidate | None
    stop: Stop


def _register(candidates: tuple[Candidate, ...]) -> tuple[tuple[Candidate, ...], int]:
    validated = sorted(
        (Candidate.model_validate(candidate) for candidate in candidates),
        key=lambda c: (c.candidate_id, c.version),
    )
    if len({(c.candidate_id, c.version) for c in validated}) != len(validated):
        raise ValueError("duplicate candidate identity or version substitution")
    unique: dict[str, Candidate] = {}
    for c in validated:
        previous = unique.setdefault(c.configuration_sha256, c)
        if c.reservation_usd != previous.reservation_usd:
            raise ValueError("equivalent configurations require identical reservations")
    return tuple(unique.values()), len(validated) - len(unique)


def _verdict(
    row: SyntheticObservation | None, candidate: Candidate, limits: SearchLimits
) -> Verdict:
    if row is None:
        return "unavailable"
    if row.cost_usd is not None and row.cost_usd > candidate.reservation_usd:
        return "reservation-exceeded"
    if row.failed:
        return "evaluation-failure"
    if row.quality is not None and row.quality < limits.min_quality:
        return "quality-failure"
    if row.quality is None or row.cost_usd is None or row.latency_ms is None:
        return "unavailable"
    return "feasible"


def _pareto(trace: list[Attempt]) -> tuple[Candidate, ...]:
    rows = []
    for attempt in trace:
        row = attempt.observation
        if attempt.verdict != "feasible" or row is None:
            continue
        if (
            row.quality is not None
            and row.cost_usd is not None
            and row.latency_ms is not None
        ):
            rows.append(
                ((-row.quality, row.cost_usd, row.latency_ms), attempt.candidate)
            )
    front = [
        (scores, candidate)
        for scores, candidate in rows
        if not any(
            other != scores
            and other[0] <= scores[0]
            and other[1] <= scores[1]
            and other[2] <= scores[2]
            for other, _ in rows
        )
    ]
    return tuple(
        candidate
        for _, candidate in sorted(
            front, key=lambda row: (row[0], row[1].candidate_id, row[1].version)
        )
    )


def simulate(
    candidates: tuple[Candidate, ...],
    environment: SyntheticEnvironment,
    limits: SearchLimits,
) -> SearchResult:
    """Evaluate a bounded registry against the supplied synthetic table."""
    environment = SyntheticEnvironment.model_validate(environment)
    limits = SearchLimits.model_validate(limits)
    registry, duplicates = _register(candidates)
    observations = {row.configuration_sha256: row for row in environment.observations}
    trace: list[Attempt] = []
    charged = Decimal(0)
    attempted = 0
    failure_counts: dict[Verdict, int] = {}
    stop: Stop = "exhausted"
    for candidate in registry:
        if len(trace) >= limits.max_candidates:
            stop = "candidate-limit"
            break
        if attempted >= limits.max_iterations:
            stop = "iteration-limit"
            break
        reserved = _add_reservation(charged, candidate.reservation_usd)
        if reserved > limits.budget_usd:
            trace.append(
                Attempt(
                    candidate=candidate,
                    observation=None,
                    verdict="over-budget",
                    reserved_total_usd=charged,
                )
            )
            continue
        charged = reserved
        attempted += 1
        row = observations.get(candidate.configuration_sha256)
        verdict = _verdict(row, candidate, limits)
        trace.append(
            Attempt(
                candidate=candidate,
                observation=row,
                verdict=verdict,
                reserved_total_usd=charged,
            )
        )
        if verdict == "reservation-exceeded":
            stop = "reservation-exceeded"
            break
        if verdict in {"evaluation-failure", "quality-failure"}:
            failure_counts[verdict] = failure_counts.get(verdict, 0) + 1
            if failure_counts[verdict] >= limits.repeated_failure_limit:
                stop = "repeated-failure"
                break
    if stop == "exhausted" and any(row.verdict == "over-budget" for row in trace):
        stop = "budget-exhausted"
    pareto = _pareto(trace)
    return SearchResult(
        environment_sha256=hashlib.sha256(
            environment.model_dump_json().encode("utf-8")
        ).hexdigest(),
        limits=limits,
        attempted=attempted,
        candidates_considered=len(trace),
        duplicate_configurations=duplicates,
        reserved_total_usd=charged,
        trace=tuple(trace),
        pareto_front=pareto,
        proposal=pareto[0] if pareto else None,
        stop=stop,
    )
