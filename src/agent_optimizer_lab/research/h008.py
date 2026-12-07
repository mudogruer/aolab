"""H008 matched-opportunity comparison and retrospective diagnostics."""

from itertools import combinations
from statistics import fmean
from typing import Literal, Self

from pydantic import model_validator

from agent_optimizer_lab.contracts import CostUsd, _money_subtract, _money_sum
from agent_optimizer_lab.research import Digest, ResearchModel
from agent_optimizer_lab.research.h007 import (
    EvidenceExposure,
    _choose_evidence,
    _study_seed,
    lane_for,
)
from agent_optimizer_lab.research.lifecycle import (
    EvidenceAuthority,
    Freshness,
    History,
    StrategyIdentity,
)
from agent_optimizer_lab.research.replay import (
    Constraints,
    Corpus,
    CorpusCustody,
    Decision,
    Observation,
    Opportunity,
    Outcome,
    PairedComparison,
    Playback,
    Policy,
    ReplaySummary,
    Source,
    Split,
    compare_outcomes,
    eligible_alternatives,
    feasibility,
    summarize,
)

type Arm = Literal[
    "fixed-standard",
    "fixed-economical",
    "static-heuristic",
    "evidence-driven",
    "lifecycle-aware",
]
_ARMS: tuple[Arm, ...] = (
    "fixed-standard",
    "fixed-economical",
    "static-heuristic",
    "evidence-driven",
    "lifecycle-aware",
)


class DecisionStudyPlan(ResearchModel):
    split: Split
    standard: StrategyIdentity
    economical: StrategyIdentity
    constraints: Constraints
    freshness: Freshness

    @model_validator(mode="after")
    def _comparable_baselines(self) -> Self:
        if self.standard == self.economical or self.constraints.min_quality is None:
            raise ValueError("H008 requires distinct baselines and a quality floor")
        return self


class OracleDiagnostic(ResearchModel):
    opportunity_id: str
    status: Literal["unavailable", "no-feasible-action", "observed"]
    economical_feasible: bool | None
    cheapest: StrategyIdentity | None = None
    best_quality: float | None = None
    lowest_cost_usd: CostUsd | None = None


class DecisionDiagnostics(ResearchModel):
    quality_regret_assessed: int
    mean_quality_regret: float | None
    cost_regret_assessed: int
    observed_cost_regret_usd: CostUsd | None
    promotion_recommendations: int
    incorrect_promotions: int
    promotions_unavailable: int
    expensive_choices_assessed: int
    unnecessary_expensive_choices: int


class DecisionArm(ResearchModel):
    arm: Arm
    results: tuple[Outcome, ...]
    summary: ReplaySummary
    diagnostics: DecisionDiagnostics
    exposure_sources: tuple[tuple[EvidenceExposure, ...], ...]


class PolicyComparison(PairedComparison):
    baseline: Arm
    candidate: Arm


class DecisionStudy(ResearchModel):
    corpus_sha256: Digest
    plan: DecisionStudyPlan
    source: Source
    arms: tuple[DecisionArm, ...]
    paired_comparisons: tuple[PolicyComparison, ...]
    retrospective_oracle: tuple[OracleDiagnostic, ...]


def _diagnose_oracle(
    case: Opportunity, playback: Playback, plan: DecisionStudyPlan
) -> OracleDiagnostic:
    observed: list[Observation] = []
    missing = False
    economical_feasible = None
    for offer in eligible_alternatives(case, plan.constraints):
        row = playback.resolve(
            case.opportunity_id, Decision(action=offer.action)
        ).observation
        feasible = feasibility(row, plan.constraints)
        if offer.action == plan.economical:
            economical_feasible = feasible
        if feasible is None:
            missing = True
        elif feasible and row is not None:
            if row.quality is None or row.usage.cost_usd is None:
                missing = True
            else:
                observed.append(row)
    status: Literal["unavailable", "no-feasible-action"]
    if missing:
        status = "unavailable"
    elif not observed:
        status = "no-feasible-action"
    else:
        # Above the quality floor, compare cost first. Quality regret is a
        # separate diagnostic against the highest observed feasible quality.
        cost_rows = [
            (r.usage.cost_usd, r.action.key, r)
            for r in observed
            if r.usage.cost_usd is not None
        ]
        cost, _, cheapest = min(cost_rows, key=lambda item: item[:2])
        return OracleDiagnostic(
            opportunity_id=case.opportunity_id,
            status="observed",
            economical_feasible=economical_feasible,
            cheapest=cheapest.action,
            best_quality=max(r.quality for r in observed if r.quality is not None),
            lowest_cost_usd=cost,
        )
    return OracleDiagnostic(
        opportunity_id=case.opportunity_id,
        status=status,
        economical_feasible=economical_feasible,
    )


def _diagnose_decisions(
    cases: tuple[Opportunity, ...],
    rows: tuple[Outcome, ...],
    playback: Playback,
    plan: DecisionStudyPlan,
    oracle: tuple[OracleDiagnostic, ...],
) -> DecisionDiagnostics:
    """Owner-side scoring of advisory promotion signals and economic choices."""
    quality_regrets, cost_regrets = [], []
    proposed = incorrect = missing = expensive = assessed = 0
    for case, selected, diagnostic in zip(cases, rows, oracle, strict=True):
        row = selected.observation
        feasible = feasibility(row, plan.constraints)
        if selected.decision.proposes_promotion:
            proposed += 1
            incorrect += feasible is False
            missing += feasible is None
        if row is None:
            continue
        if row.quality is not None and diagnostic.best_quality is not None:
            quality_regrets.append(max(0.0, diagnostic.best_quality - row.quality))
        cost = row.usage.cost_usd
        if feasible and cost is not None and diagnostic.lowest_cost_usd is not None:
            cost_regrets.append(_money_subtract(cost, diagnostic.lowest_cost_usd))
        if (
            row.action != plan.economical
            and cost is not None
            and row.quality is not None
            and (diagnostic.economical_feasible is not None)
        ):
            baseline = playback.resolve(
                case.opportunity_id, Decision(action=plan.economical)
            ).observation
            if (
                baseline is not None
                and baseline.usage.cost_usd is not None
                and baseline.quality is not None
            ):
                assessed += 1
                expensive += (
                    diagnostic.economical_feasible
                    and cost > baseline.usage.cost_usd
                    and row.quality <= baseline.quality
                )
    return DecisionDiagnostics(
        quality_regret_assessed=len(quality_regrets),
        mean_quality_regret=fmean(quality_regrets) if quality_regrets else None,
        cost_regret_assessed=len(cost_regrets),
        observed_cost_regret_usd=_money_sum(cost_regrets) if cost_regrets else None,
        promotion_recommendations=proposed,
        incorrect_promotions=incorrect,
        promotions_unavailable=missing,
        expensive_choices_assessed=assessed,
        unnecessary_expensive_choices=expensive,
    )


def score_advice(
    corpus: Corpus,
    plan: DecisionStudyPlan,
    policy: Policy,
    *,
    custody: CorpusCustody | None = None,
) -> DecisionDiagnostics:
    """Resolve advisory promotion recommendations using only replay observations."""
    playback = Playback(corpus, custody=custody)
    plan = DecisionStudyPlan.model_validate(plan)
    cases = playback.opportunities(plan.split)
    rows = tuple(
        playback.apply_policy(case, policy, plan.constraints) for case in cases
    )
    oracle = tuple(_diagnose_oracle(case, playback, plan) for case in cases)
    return _diagnose_decisions(cases, rows, playback, plan, oracle)


def run_h008(
    corpus: Corpus,
    plan: DecisionStudyPlan,
    *,
    history: History | None = None,
    custody: CorpusCustody | None = None,
    evidence_custody: EvidenceAuthority | None = None,
) -> DecisionStudy:
    if custody is None and history is not None:
        raise ValueError("H008 evidence requires a host source manifest")
    playback = Playback(corpus, custody=custody)
    plan = DecisionStudyPlan.model_validate(plan)
    cases = playback.opportunities(plan.split)
    history = _study_seed(
        playback,
        history,
        split=plan.split,
        at=cases[0].decision_at,
        limits=plan.constraints,
        evidence_custody=evidence_custody,
    )
    lane = lane_for(playback.corpus.source)
    results: list[
        tuple[Arm, tuple[Outcome, ...], tuple[tuple[EvidenceExposure, ...], ...]]
    ] = []
    for arm in _ARMS:
        rows = []
        releases = []
        for case in cases:
            offers = eligible_alternatives(case, plan.constraints)
            exposure: tuple[EvidenceExposure, ...] = ()
            if arm in {"fixed-standard", "fixed-economical"}:
                fixed = plan.standard if arm == "fixed-standard" else plan.economical
                picked = next((opt for opt in offers if opt.action == fixed), None)
            else:
                rule: Literal["memoryless", "positive-and-negative", "lifecycle"]
                if arm == "static-heuristic":
                    rule = "memoryless"
                elif arm == "evidence-driven":
                    rule = "positive-and-negative"
                else:
                    rule = "lifecycle"
                picked, exposure, _ = _choose_evidence(
                    case,
                    offers,
                    history,
                    arm=rule,
                    lane=lane,
                    freshness=plan.freshness,
                )
            rows.append(
                playback.resolve(
                    case.opportunity_id,
                    Decision(action=picked.action if picked else None),
                )
            )
            releases.append(exposure)
        results.append((arm, tuple(rows), tuple(releases)))
    oracle = tuple(_diagnose_oracle(case, playback, plan) for case in cases)
    return DecisionStudy(
        corpus_sha256=playback.corpus.digest,
        source=playback.corpus.source,
        plan=plan,
        paired_comparisons=tuple(
            PolicyComparison(
                baseline=baseline,
                candidate=candidate,
                **compare_outcomes(before, after, plan.constraints).model_dump(),
            )
            for (baseline, before, _), (candidate, after, _) in combinations(results, 2)
        ),
        arms=tuple(
            DecisionArm(
                arm=arm,
                results=rows,
                summary=summarize(rows, plan.constraints),
                diagnostics=_diagnose_decisions(cases, rows, playback, plan, oracle),
                exposure_sources=releases,
            )
            for arm, rows, releases in results
        ),
        retrospective_oracle=oracle,
    )
