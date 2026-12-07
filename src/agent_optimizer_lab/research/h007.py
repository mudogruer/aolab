"""H007 chronological matched-budget evidence exposure experiment."""

import hashlib
from datetime import datetime
from decimal import Decimal
from typing import Literal, Self

from pydantic import Field, model_validator

from agent_optimizer_lab.contracts import CostUsd, Count
from agent_optimizer_lab.memory import ObservedMetrics
from agent_optimizer_lab.memory import Outcome as EvidenceOutcome
from agent_optimizer_lab.research import (
    Digest,
    ResearchModel,
    Timestamp,
    _add_reservation,
)
from agent_optimizer_lab.research.lifecycle import (
    EvidenceAuthority,
    EvidenceEntry,
    EvidenceLane,
    EvidenceRef,
    EvidenceTarget,
    Freshness,
    History,
    StrategyIdentity,
    StudyMembership,
    _assess,
    _bind_history,
    _provenance,
)
from agent_optimizer_lab.research.replay import (
    Alternative,
    Constraints,
    Corpus,
    CorpusCustody,
    Decision,
    Observation,
    Opportunity,
    Outcome,
    Playback,
    ReplaySummary,
    Source,
    Split,
    eligible_alternatives,
    feasibility,
    summarize,
)

type Arm = Literal["memoryless", "positive-only", "positive-and-negative", "lifecycle"]
_ARMS: tuple[Arm, ...] = (
    "memoryless",
    "positive-only",
    "positive-and-negative",
    "lifecycle",
)


class EpisodePlan(ResearchModel):
    split: Split
    constraints: Constraints
    freshness: Freshness
    budget_usd: CostUsd
    max_experiments: Count = Field(gt=0)

    @model_validator(mode="after")
    def _quality_floor(self) -> Self:
        if self.constraints.min_quality is None:
            raise ValueError(
                "H007 requires a quality floor to score failed experiments"
            )
        return self


class Feedback(ResearchModel):
    opportunity_id: str
    entry: EvidenceEntry
    run_sha256: Digest | None = None


class EvidenceExposure(ResearchModel):
    ref: EvidenceRef
    membership: StudyMembership
    available_at: Timestamp


class EpisodeStep(ResearchModel):
    result: Outcome
    exposure: tuple[EvidenceRef, ...]
    exposure_sources: tuple[EvidenceExposure, ...]
    snapshot_sha256: Digest
    candidates_assessed: int
    records_examined: int
    reserved_usd: CostUsd
    reason: str


class EpisodeArm(ResearchModel):
    arm: Arm
    steps: tuple[EpisodeStep, ...]
    summary: ReplaySummary
    failed_experiments: int
    avoidable_failures: int
    avoidability_assessed: int
    repeated_failed_choices: int


class EpisodeResult(ResearchModel):
    corpus_sha256: Digest
    plan: EpisodePlan
    source: Source
    arms: tuple[EpisodeArm, ...]


def lane_for(source: Source) -> EvidenceLane:
    return "synthetic" if source == "synthetic" else "empirical"


def _study_measurements(
    row: Observation, limits: Constraints
) -> tuple[EvidenceOutcome, ObservedMetrics]:
    feasible = feasibility(row, limits)
    outcome: EvidenceOutcome = (
        "PASS" if feasible is True else "FAIL" if feasible is False else "INCONCLUSIVE"
    )
    floor = limits.min_quality
    measured = row.quality is not None and floor is not None
    metrics = ObservedMetrics(
        evaluated=1 if measured else None,
        passed=int(row.quality >= floor)
        if row.quality is not None and floor is not None
        else None,
        input_tokens=row.usage.input_tokens,
        output_tokens=row.usage.output_tokens,
        cost_usd=row.usage.cost_usd,
        mean_latency_ms=row.usage.latency_ms,
    )
    return outcome, metrics


def _study_observation(
    playback: Playback, entry: EvidenceEntry, limits: Constraints
) -> tuple[Opportunity, Alternative]:
    signal, receipt = entry.signal, entry.receipt
    member = receipt.membership
    if member is None or member.study_id != playback.corpus.study_id:
        raise ValueError("evidence lacks unambiguous study membership")
    case = playback.opportunity(member.opportunity_id)
    if (
        case is None
        or member.split != case.split
        or member.case_sha256 != case.case_sha256
    ):
        raise ValueError("evidence differs from the authoritative source split or case")
    offer = next((opt for opt in case.alternatives if opt.target.matches(signal)), None)
    if offer is None or signal.source != lane_for(playback.corpus.source):
        raise ValueError(
            "evidence differs from the authoritative study scope or source"
        )
    row = playback.observation(case.opportunity_id, offer.action)
    if (
        row is None
        or member.observation_sha256 != row.digest
        or member.run_sha256 != row.run_sha256
        or receipt.observed_at != row.observed_at
        or receipt.available_at < row.available_at
    ):
        raise ValueError(
            "evidence lacks an exact, chronologically available observation"
        )
    outcome, expected = _study_measurements(row, limits)
    if signal.outcome != outcome or signal.metrics != expected:
        raise ValueError(
            "evidence outcome or measurements differ from the observed result"
        )
    return case, offer


def _study_seed(
    playback: Playback,
    history: History | None,
    *,
    split: Split,
    at: datetime,
    limits: Constraints,
    evidence_custody: EvidenceAuthority | None,
) -> History:
    bound = _bind_history(History() if history is None else history, evidence_custody)
    seen = set()
    for entry in bound.entries:
        case, offer = _study_observation(playback, entry, limits)
        if split != "held-out" or case.split != "development":
            raise ValueError(
                "seed evidence cannot come from the evaluated or held-out split"
            )
        if entry.receipt.available_at >= at:
            raise ValueError("seed evidence must predate the evaluated split")
        key = (case.opportunity_id, offer.action)
        if key in seen:
            raise ValueError("duplicate seed observation")
        seen.add(key)
    refs = {entry.receipt.ref for entry in bound.entries}
    if any(event.ref not in refs for event in bound.revocations) or any(
        event.previous not in refs or event.replacement not in refs
        for event in bound.supersessions
    ):
        raise ValueError("seed lineage must reference evidence in the seed snapshot")
    return bound


def _visible(
    entries: tuple[EvidenceEntry, ...], case: Opportunity, lane: EvidenceLane
) -> tuple[EvidenceEntry, ...]:
    scope = case.alternatives[0].target.scope
    return tuple(
        sorted(
            (
                e
                for e in entries
                if e.receipt.available_at <= case.decision_at
                and e.signal.source == lane
                and e.signal.scope.task_family == scope.task_family
                and e.signal.scope.scope == scope.scope
            ),
            key=lambda e: (e.signal.experiment_id, e.signal.version),
        )
    )


def _choose_evidence(
    case: Opportunity,
    offers: tuple[Alternative, ...],
    history: History,
    *,
    arm: Arm,
    lane: EvidenceLane,
    freshness: Freshness,
) -> tuple[Alternative | None, tuple[EvidenceExposure, ...], int]:
    """Rank eligible alternatives and return the exposed references."""
    if arm == "memoryless":
        selected = min(
            offers, key=lambda a: (a.reserved_cost_usd, a.action.key), default=None
        )
        return selected, (), 0
    visible = _visible(history.entries, case, lane)
    if arm == "positive-only":
        visible = tuple(e for e in visible if e.signal.outcome == "PASS")
    exposed: dict[EvidenceRef, EvidenceExposure] = {}
    ranked: list[tuple[int, Decimal, tuple[str, str, str], Alternative]] = []
    examined = 0
    for offer in offers:
        considered = tuple(e for e in visible if offer.target.matches(e.signal))
        examined += len(visible)
        if arm == "lifecycle":
            # Keep the custodian's full history to validate lineage. Only assessed
            # records and as-of references form optimization-facing exposure.
            lifecycle = _assess(
                history,
                offer.target,
                at=case.decision_at,
                freshness=freshness,
                lane=lane,
            )
            states = {a.ref: a.outcome for a in lifecycle.assessments}
        else:
            states = {
                e.receipt.ref: "positive" if e.signal.outcome == "PASS" else "negative"
                for e in considered
                if _provenance(e, case.decision_at, lane) is None
            }
        for entry in considered:
            receipt = entry.receipt
            if receipt.membership is None:
                raise ValueError("study exposure lacks verified source membership")
            exposed[receipt.ref] = EvidenceExposure(
                ref=receipt.ref,
                membership=receipt.membership,
                available_at=receipt.available_at,
            )
        if arm != "positive-only" and any(
            state in {"negative", "conflict"} for state in states.values()
        ):
            continue
        if (
            arm == "lifecycle"
            and any(
                ref in states and states[ref] == "insufficient"
                for ref in (e.receipt.ref for e in considered)
            )
            and "positive" not in states.values()
        ):
            continue
        support = "positive" in states.values()
        ranked.append(
            (0 if support else 1, offer.reserved_cost_usd, offer.action.key, offer)
        )
    best = min(ranked, key=lambda row: row[:3], default=None)
    return None if best is None else best[3], tuple(exposed.values()), examined


def _feedback_index(
    playback: Playback,
    feedback: tuple[Feedback, ...],
    limits: Constraints,
    evidence_custody: EvidenceAuthority | None,
) -> dict[tuple[str, StrategyIdentity], EvidenceEntry]:
    feedback = tuple(Feedback.model_validate(item) for item in feedback)
    bound = _bind_history(
        History(entries=tuple(item.entry for item in feedback)), evidence_custody
    )
    index: dict[tuple[str, StrategyIdentity], EvidenceEntry] = {}
    for item, entry in zip(feedback, bound.entries, strict=True):
        case, offer = _study_observation(playback, entry, limits)
        key = (case.opportunity_id, offer.action)
        member = entry.receipt.membership
        if (
            case.opportunity_id != item.opportunity_id
            or member is None
            or member.run_sha256 != item.run_sha256
            or key in index
        ):
            raise ValueError("feedback differs from its authoritative observation")
        index[key] = entry
    return index


def run_h007(
    corpus: Corpus,
    plan: EpisodePlan,
    *,
    seed: History | None = None,
    feedback: tuple[Feedback, ...] = (),
    custody: CorpusCustody | None = None,
    evidence_custody: EvidenceAuthority | None = None,
) -> EpisodeResult:
    plan = EpisodePlan.model_validate(plan)
    if custody is None and (seed is not None or feedback):
        raise ValueError("H007 evidence requires a host source manifest")
    playback = Playback(corpus, custody=custody)
    opportunities = playback.opportunities(plan.split)
    seed = _study_seed(
        playback,
        seed,
        split=plan.split,
        at=opportunities[0].decision_at,
        limits=plan.constraints,
        evidence_custody=evidence_custody,
    )
    released = _feedback_index(playback, feedback, plan.constraints, evidence_custody)
    lane = lane_for(playback.corpus.source)
    floor = plan.constraints.min_quality
    arms = []
    for arm in _ARMS:
        entries = list(seed.entries)
        steps = []
        charged = Decimal(0)
        runs = failures = avoidable = diagnosed = repeated = 0
        observed_failures: dict[EvidenceTarget, datetime] = {}
        for case in opportunities:
            offers = tuple(
                opt
                for opt in eligible_alternatives(case, plan.constraints)
                if runs < plan.max_experiments
                and _add_reservation(charged, opt.reserved_cost_usd) <= plan.budget_usd
            )
            history = History(
                entries=tuple(entries),
                supersessions=seed.supersessions,
                revocations=seed.revocations,
            )
            picked, exposure, examined = _choose_evidence(
                case,
                offers,
                history,
                arm=arm,
                lane=lane,
                freshness=plan.freshness,
            )
            result = playback.resolve(
                case.opportunity_id, Decision(action=picked.action if picked else None)
            )
            if picked is not None:
                charged = _add_reservation(charged, picked.reserved_cost_usd)
                runs += 1
                if (
                    picked.target in observed_failures
                    and observed_failures[picked.target] <= case.decision_at
                ):
                    repeated += 1
                if arm != "memoryless" and (
                    entry := released.get((case.opportunity_id, picked.action))
                ):
                    entries.append(entry)
                observation = result.observation
                if (
                    observation is not None
                    and observation.quality is not None
                    and (floor is not None and observation.quality < floor)
                ):
                    failures += 1
                    earlier = observed_failures.get(
                        picked.target, observation.available_at
                    )
                    observed_failures[picked.target] = min(
                        earlier, observation.available_at
                    )
                    alternatives = [
                        feasibility(
                            playback.resolve(
                                case.opportunity_id, Decision(action=other.action)
                            ).observation,
                            plan.constraints,
                        )
                        for other in offers
                        if other.action != picked.action
                    ]
                    if any(flag is True for flag in alternatives):
                        avoidable += 1
                        diagnosed += 1
                    elif alternatives and all(flag is False for flag in alternatives):
                        diagnosed += 1
            snapshot = hashlib.sha256(
                b"\n".join(
                    source.model_dump_json().encode("utf-8") for source in exposure
                )
            ).hexdigest()
            reason = (
                "selected"
                if picked
                else "evidence-abstention"
                if offers
                else "budget-abstention"
            )
            steps.append(
                EpisodeStep(
                    result=result,
                    exposure=tuple(source.ref for source in exposure),
                    exposure_sources=exposure,
                    snapshot_sha256=snapshot,
                    candidates_assessed=len(offers),
                    records_examined=examined,
                    reserved_usd=charged,
                    reason=reason,
                )
            )
        arms.append(
            EpisodeArm(
                arm=arm,
                steps=tuple(steps),
                summary=summarize(
                    tuple(step.result for step in steps), plan.constraints
                ),
                failed_experiments=failures,
                avoidable_failures=avoidable,
                avoidability_assessed=diagnosed,
                repeated_failed_choices=repeated,
            )
        )
    return EpisodeResult(
        corpus_sha256=playback.corpus.digest,
        plan=plan,
        source=playback.corpus.source,
        arms=tuple(arms),
    )
