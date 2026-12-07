"""Pair policy choices with recorded outcomes without filling in missing cells."""

import hashlib
from collections.abc import Mapping
from pathlib import Path
from statistics import fmean
from typing import Literal, Protocol, Self

from pydantic import Field, model_validator

from agent_optimizer_lab.contracts import (
    CostUsd,
    Count,
    MetricResult,
    NonNegativeFloat,
    SignedDecimal,
    UnitScore,
    _money_subtract,
    _money_sum,
)
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel, Timestamp
from agent_optimizer_lab.research.lifecycle import EvidenceTarget, StrategyIdentity

type Split = Literal["development", "held-out"]
type Source = Literal["recorded", "synthetic"]


class Constraints(ResearchModel):
    min_quality: UnitScore | None = None
    max_cost_usd: CostUsd | None = None
    max_latency_ms: NonNegativeFloat | None = None
    max_model_calls: Count | None = None


class Alternative(ResearchModel):
    target: EvidenceTarget
    reserved_cost_usd: CostUsd

    @property
    def action(self) -> StrategyIdentity:
        return self.target.strategy


class Opportunity(ResearchModel):
    """Only pre-decision information is available to policies."""

    opportunity_id: PublicId
    case_sha256: Digest
    split: Split
    decision_at: Timestamp
    alternatives: tuple[Alternative, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _paired_scope(self) -> Self:
        first = self.alternatives[0].target
        if first.scope.dataset_revision is None:
            raise ValueError("replay requires an explicit dataset revision")
        common_scope = first.scope.model_dump(
            exclude={"configuration_sha256", "provider_id", "model_id"}
        )
        if len({option.action for option in self.alternatives}) != len(
            self.alternatives
        ):
            raise ValueError("duplicate alternative in an opportunity")
        for option in self.alternatives:
            target = option.target
            scope = target.scope.model_dump(
                exclude={"configuration_sha256", "provider_id", "model_id"}
            )
            if (
                target.evaluator_sha256 != first.evaluator_sha256
                or scope != common_scope
            ):
                raise ValueError(
                    "paired alternatives require common task, dataset and evaluator"
                )
        return self


class Observation(ResearchModel):
    """A protected, observation-level aggregate associated with one action and case."""

    opportunity_id: PublicId
    action: StrategyIdentity
    source: Source
    observed_at: Timestamp
    available_at: Timestamp
    run_sha256: Digest | None = None
    quality: UnitScore | None = None
    usage: MetricResult = Field(default_factory=MetricResult)

    @model_validator(mode="after")
    def _provenance(self) -> Self:
        if self.source == "recorded" and self.run_sha256 is None:
            raise ValueError("recorded observations require raw run provenance")
        if self.observed_at > self.available_at:
            raise ValueError("observation release cannot precede measurement")
        if self.source == "synthetic" and self.run_sha256 is not None:
            raise ValueError("synthetic observations cannot claim raw run provenance")
        return self

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()


class Corpus(ResearchModel):
    study_id: PublicId
    source: Source
    opportunities: tuple[Opportunity, ...] = Field(min_length=1)
    observations: tuple[Observation, ...] = ()

    @model_validator(mode="after")
    def _alignment(self) -> Self:
        cases = {case.opportunity_id: case for case in self.opportunities}
        if len(cases) != len(self.opportunities):
            raise ValueError("duplicate replay opportunity")
        if len({case.case_sha256 for case in self.opportunities}) != len(cases):
            raise ValueError("duplicate case identity across replay opportunities")
        alternatives = {
            key: {opt.action for opt in case.alternatives}
            for key, case in cases.items()
        }
        seen = set()
        for row in self.observations:
            key = (row.opportunity_id, row.action)
            case = cases.get(row.opportunity_id)
            if (
                row.source != self.source
                or case is None
                or key in seen
                or row.action not in alternatives[row.opportunity_id]
                or row.observed_at <= case.decision_at
            ):
                raise ValueError(
                    "incompatible, duplicate or premature replay observation"
                )
            seen.add(key)
        return self

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()


class Decision(ResearchModel):
    action: StrategyIdentity | None = None
    proposes_promotion: bool = False

    @model_validator(mode="after")
    def _proposal(self) -> Self:
        if self.action is None and self.proposes_promotion:
            raise ValueError("promotion recommendation requires a selected action")
        return self


class Policy(Protocol):
    def choose(self, opportunity: Opportunity) -> Decision: ...


class ReplayPlan(ResearchModel):
    baseline_id: PublicId
    candidate_id: PublicId
    split: Split
    constraints: Constraints

    @model_validator(mode="after")
    def _different_policies(self) -> Self:
        if self.baseline_id == self.candidate_id:
            raise ValueError("baseline and candidate policies need distinct identities")
        return self


class Outcome(ResearchModel):
    opportunity_id: PublicId
    decision: Decision
    status: Literal["observed", "unavailable", "abstained"]
    observation: Observation | None = None


class ReplaySummary(ResearchModel):
    opportunities: int
    selections: int
    abstentions: int
    decision_coverage: float | None
    abstention_rate: float | None
    observed: int
    missing_outcomes: int
    quality_observed: int
    mean_quality: float | None
    floor_violations: int
    floor_assessed: int
    cost_observed: int
    observed_cost_usd: CostUsd | None
    latency_observed: int
    mean_latency_ms: float | None
    p95_latency_ms: float | None
    calls_observed: int
    observed_model_calls: int | None


class PairedComparison(ResearchModel):
    shared_opportunities: int
    paired_observed: int
    baseline_abstentions: int
    candidate_abstentions: int
    baseline_unavailable: int
    candidate_unavailable: int
    paired_quality_observed: int
    paired_mean_quality_delta: float | None
    quality_improvements: int
    quality_regressions: int
    quality_ties: int
    floor_improvements: int | None
    floor_regressions: int | None
    paired_cost_observed: int
    paired_cost_delta_usd: SignedDecimal | None
    paired_latency_observed: int
    paired_mean_latency_delta_ms: float | None
    paired_calls_observed: int
    paired_model_call_delta: int | None
    assessment: Literal["fully-observed-paired", "partially-observed"]


class ReplayResult(PairedComparison):
    corpus_sha256: Digest
    plan: ReplayPlan
    source: Source
    baseline: tuple[Outcome, ...]
    candidate: tuple[Outcome, ...]
    baseline_summary: ReplaySummary
    candidate_summary: ReplaySummary


class CorpusCustody:
    """Independent host snapshot of the source manifest and original run paths."""

    def __init__(self, corpus: Corpus, *, run_paths: Mapping[str, Path] | None = None):
        self._corpus = Corpus.model_validate(corpus)
        self._paths = dict(run_paths or {})

    def bind(self, submitted: Corpus) -> Corpus:
        if Corpus.model_validate(submitted).digest != self._corpus.digest:
            raise ValueError("corpus differs from the host source manifest")
        if self._corpus.source == "recorded":
            for digest in {row.run_sha256 for row in self._corpus.observations}:
                path = self._paths.get(digest) if digest is not None else None
                if path is None:
                    raise ValueError(
                        "recorded corpus lacks original runs in host custody"
                    )
                try:
                    with path.open("rb") as stream:
                        actual = hashlib.file_digest(stream, "sha256").hexdigest()
                except OSError as exc:
                    raise ValueError("recorded corpus run is unavailable") from exc
                if actual != digest:
                    raise ValueError("recorded corpus run digest differs")
        return self._corpus


class Playback:
    """The research host owns this index and gives policies only opportunities."""

    def __init__(self, corpus: Corpus, *, custody: CorpusCustody | None = None) -> None:
        self.corpus = (
            Corpus.model_validate(corpus) if custody is None else custody.bind(corpus)
        )
        if self.corpus.source == "recorded" and custody is None:
            raise ValueError("recorded replay requires host corpus custody")
        self._cases = {case.opportunity_id: case for case in self.corpus.opportunities}
        self._observations = {
            (row.opportunity_id, row.action): row for row in self.corpus.observations
        }

    def opportunity(self, opportunity_id: str) -> Opportunity | None:
        return self._cases.get(opportunity_id)

    def observation(
        self, opportunity_id: str, action: StrategyIdentity
    ) -> Observation | None:
        return self._observations.get((opportunity_id, action))

    def opportunities(self, split: Split) -> tuple[Opportunity, ...]:
        rows = tuple(
            sorted(
                (case for case in self.corpus.opportunities if case.split == split),
                key=lambda case: (case.decision_at, case.opportunity_id),
            )
        )
        if not rows:
            raise ValueError("selected replay split has no opportunities")
        return rows

    def apply_policy(
        self, case: Opportunity, policy: Policy, limits: Constraints
    ) -> Outcome:
        offers = eligible_alternatives(case, limits)
        if not offers:
            return self.resolve(case.opportunity_id, Decision())
        visible = case.model_copy(update={"alternatives": offers})
        decision = Decision.model_validate(policy.choose(visible))
        if decision.action is not None and decision.action not in {
            opt.action for opt in offers
        }:
            raise ValueError("policy selected outside the matched allocation")
        return self.resolve(case.opportunity_id, decision)

    def resolve(self, opportunity_id: str, decision: Decision) -> Outcome:
        case = self._cases[opportunity_id]
        decision = Decision.model_validate(decision)
        if decision.action is None:
            return Outcome(
                opportunity_id=opportunity_id, decision=decision, status="abstained"
            )
        if decision.action not in {option.action for option in case.alternatives}:
            raise ValueError(
                "policy selected an unregistered or incompatible alternative"
            )
        observation = self.observation(opportunity_id, decision.action)
        return Outcome(
            opportunity_id=opportunity_id,
            decision=decision,
            observation=observation,
            status="observed" if observation is not None else "unavailable",
        )


def summarize(rows: tuple[Outcome, ...], constraints: Constraints) -> ReplaySummary:
    observations = [row.observation for row in rows if row.observation is not None]
    quality = [row.quality for row in observations if row.quality is not None]
    costs = [
        row.usage.cost_usd for row in observations if row.usage.cost_usd is not None
    ]
    latency = sorted(
        row.usage.latency_ms for row in observations if row.usage.latency_ms is not None
    )
    calls = [
        row.usage.model_calls
        for row in observations
        if row.usage.model_calls is not None
    ]
    floor = constraints.min_quality
    selections = sum(row.status != "abstained" for row in rows)
    return ReplaySummary(
        opportunities=len(rows),
        selections=selections,
        abstentions=len(rows) - selections,
        decision_coverage=selections / len(rows) if rows else None,
        abstention_rate=(len(rows) - selections) / len(rows) if rows else None,
        observed=len(observations),
        missing_outcomes=selections - len(observations),
        quality_observed=len(quality),
        mean_quality=fmean(quality) if quality else None,
        floor_violations=sum(value < floor for value in quality)
        if floor is not None
        else 0,
        floor_assessed=len(quality) if floor is not None else 0,
        cost_observed=len(costs),
        observed_cost_usd=_money_sum(costs) if costs else None,
        latency_observed=len(latency),
        mean_latency_ms=fmean(latency) if latency else None,
        p95_latency_ms=latency[(95 * len(latency) + 99) // 100 - 1]
        if latency
        else None,
        calls_observed=len(calls),
        observed_model_calls=sum(calls) if calls else None,
    )


def compare_outcomes(
    baseline: tuple[Outcome, ...],
    candidate: tuple[Outcome, ...],
    constraints: Constraints,
) -> PairedComparison:
    """Summarize aligned decisions without filling in absent rows or measurements."""
    ids = tuple(row.opportunity_id for row in baseline)
    if len(set(ids)) != len(ids) or ids != tuple(
        row.opportunity_id for row in candidate
    ):
        raise ValueError("paired comparisons require identical ordered opportunities")
    pairs = [
        (left.observation, right.observation)
        for left, right in zip(baseline, candidate, strict=True)
        if left.observation is not None and right.observation is not None
    ]
    quality_pairs = [
        (left.quality, right.quality)
        for left, right in pairs
        if left.quality is not None and right.quality is not None
    ]
    quality_deltas = [right - left for left, right in quality_pairs]
    cost_deltas = [
        _money_subtract(right.usage.cost_usd, left.usage.cost_usd)
        for left, right in pairs
        if left.usage.cost_usd is not None and right.usage.cost_usd is not None
    ]
    latency_deltas = [
        right.usage.latency_ms - left.usage.latency_ms
        for left, right in pairs
        if left.usage.latency_ms is not None and right.usage.latency_ms is not None
    ]
    calls_deltas = [
        right.usage.model_calls - left.usage.model_calls
        for left, right in pairs
        if left.usage.model_calls is not None and right.usage.model_calls is not None
    ]
    metric_coverage = tuple(
        len(values)
        for values in (quality_deltas, cost_deltas, latency_deltas, calls_deltas)
    )
    floor = constraints.min_quality
    return PairedComparison(
        shared_opportunities=len(ids),
        baseline_abstentions=sum(r.status == "abstained" for r in baseline),
        candidate_abstentions=sum(r.status == "abstained" for r in candidate),
        baseline_unavailable=sum(r.status == "unavailable" for r in baseline),
        candidate_unavailable=sum(r.status == "unavailable" for r in candidate),
        quality_improvements=sum(d > 0 for d in quality_deltas),
        quality_regressions=sum(d < 0 for d in quality_deltas),
        quality_ties=sum(d == 0 for d in quality_deltas),
        floor_improvements=sum(a < floor <= b for a, b in quality_pairs)
        if floor is not None
        else None,
        floor_regressions=sum(b < floor <= a for a, b in quality_pairs)
        if floor is not None
        else None,
        paired_observed=len(pairs),
        paired_quality_observed=len(quality_deltas),
        paired_mean_quality_delta=fmean(quality_deltas) if quality_deltas else None,
        paired_cost_observed=len(cost_deltas),
        paired_cost_delta_usd=_money_sum(cost_deltas) if cost_deltas else None,
        paired_latency_observed=len(latency_deltas),
        paired_mean_latency_delta_ms=fmean(latency_deltas) if latency_deltas else None,
        paired_calls_observed=len(calls_deltas),
        paired_model_call_delta=sum(calls_deltas) if calls_deltas else None,
        assessment="fully-observed-paired"
        if all(n == len(baseline) for n in metric_coverage)
        else "partially-observed",
    )


def compare_policies(
    corpus: Corpus,
    plan: ReplayPlan,
    *,
    baseline: Policy,
    candidate: Policy,
    custody: CorpusCustody | None = None,
) -> ReplayResult:
    """Hold opportunity IDs and alternative availability fixed across both policies."""
    plan = ReplayPlan.model_validate(plan)
    playback = Playback(corpus, custody=custody)
    cases = playback.opportunities(plan.split)
    before = tuple(
        playback.apply_policy(case, baseline, plan.constraints) for case in cases
    )
    after = tuple(
        playback.apply_policy(case, candidate, plan.constraints) for case in cases
    )
    return ReplayResult(
        corpus_sha256=playback.corpus.digest,
        plan=plan,
        source=playback.corpus.source,
        baseline=before,
        candidate=after,
        baseline_summary=summarize(before, plan.constraints),
        candidate_summary=summarize(after, plan.constraints),
        **compare_outcomes(before, after, plan.constraints).model_dump(),
    )


def eligible_alternatives(
    case: Opportunity, limits: Constraints
) -> tuple[Alternative, ...]:
    return tuple(
        option
        for option in case.alternatives
        if limits.max_cost_usd is None
        or option.reserved_cost_usd <= limits.max_cost_usd
    )


def feasibility(row: Observation | None, limits: Constraints) -> bool | None:
    """True or false for known feasibility, unknown for unobserved requirements."""
    if row is None:
        return None
    checks = (
        (row.quality, limits.min_quality, True),
        (row.usage.cost_usd, limits.max_cost_usd, False),
        (row.usage.latency_ms, limits.max_latency_ms, False),
        (row.usage.model_calls, limits.max_model_calls, False),
    )
    unknown = False
    for observed, threshold, minimum in checks:
        if threshold is None:
            continue
        if observed is None:
            unknown = True
        elif observed < threshold if minimum else observed > threshold:
            return False
    return None if unknown else True
