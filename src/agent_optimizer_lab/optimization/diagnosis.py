"""Diagnose measured weaknesses and propose reviewable development checks."""

from datetime import datetime
from typing import Literal, Self

from pydantic import TypeAdapter, model_validator

from agent_optimizer_lab.contracts import (
    CaseRunResult,
    CostUsd,
    Count,
    MetricResult,
    NonNegativeFloat,
    UnitScore,
)
from agent_optimizer_lab.control import input_digest
from agent_optimizer_lab.research import Digest, ResearchModel, Timestamp
from agent_optimizer_lab.research.lifecycle import StrategyIdentity
from agent_optimizer_lab.research.replay import Corpus, CorpusCustody, Playback, Split

type CheckedFailure = Literal[
    "output-contract-violation",
    "incorrect-answer",
    "missing-required-information",
    "context-evidence-loss",
    "deterministic-resolution-error",
    "unnecessary-model-capability",
    "latency-regression",
    "cache-related-cost-regression",
    "provider-incompatibility",
    "uncertain-billing",
    "strategy-interaction-failure",
]
type FailureCategory = (
    CheckedFailure
    | Literal[
        "evaluator-rejected-output",
        "quality-below-floor",
        "excessive-model-calls",
        "excessive-tool-calls",
        "excessive-token-consumption",
        "latency-above-limit",
        "cost-above-limit",
        "execution-failure",
        "incomplete-telemetry",
    ]
)
type MetricName = Literal[
    "quality",
    "model_calls",
    "tool_calls",
    "input_tokens",
    "output_tokens",
    "latency_ms",
    "cost_usd",
]
type Measurement = Count | NonNegativeFloat | CostUsd
type Source = Literal["host-run", "recorded", "synthetic"]
type Basis = Literal[
    "execution-status",
    "evaluator-verdict",
    "measurement-limit",
    "missing-measurement",
    "independent-check",
]
type Certainty = Literal["observed", "uncertain", "conflicting"]

_TIME = TypeAdapter(Timestamp)
_COUNT = TypeAdapter(Count)
_OBJECTIVES: dict[FailureCategory, str] = {
    "output-contract-violation": "Check the output against its declared contract.",
    "incorrect-answer": "Check answers against independently defined expected values.",
    "missing-required-information": "Check for required information in the response.",
    "context-evidence-loss": "Check whether selection retains required context.",
    "deterministic-resolution-error": "Test edges of the deterministic path.",
    "unnecessary-model-capability": "Check a simpler model against the quality gate.",
    "latency-regression": "Compare measured latency under matched conditions.",
    "cache-related-cost-regression": "Compare cost under matched cache conditions.",
    "provider-incompatibility": "Check provider capabilities against requirements.",
    "uncertain-billing": "Reconcile usage against the documented billing estimate.",
    "strategy-interaction-failure": "Compare individual stages and their composition.",
    "evaluator-rejected-output": "Independently evaluate the rejected behavior.",
    "quality-below-floor": "Check the quality floor on comparable development cases.",
    "excessive-model-calls": "Measure model calls against the configured ceiling.",
    "excessive-tool-calls": "Measure tool calls against the configured ceiling.",
    "excessive-token-consumption": "Measure tokens against the configured ceiling.",
    "latency-above-limit": "Measure latency against the configured ceiling.",
    "cost-above-limit": "Measure cost against the configured ceiling.",
    "execution-failure": "Exercise the failed path with controlled inputs.",
    "incomplete-telemetry": "Check required measurements and preserve unknown values.",
}


class DiagnosisLimits(ResearchModel):
    min_quality: UnitScore | None = None
    max_model_calls: Count | None = None
    max_tool_calls: Count | None = None
    max_input_tokens: Count | None = None
    max_output_tokens: Count | None = None
    max_latency_ms: NonNegativeFloat | None = None
    max_cost_usd: CostUsd | None = None


class DiagnosticFact(ResearchModel):
    """Result of an independent check bound by the host to the current run."""

    category: CheckedFailure
    evidence_sha256: Digest
    outcome: Literal["present", "absent", "uncertain"]


class _Provenance(ResearchModel):
    source: Source
    split: Split
    evidence_sha256: Digest


class Diagnosis(_Provenance):
    """Allowlisted facts and measurement comparisons that identify a weakness."""

    category: FailureCategory
    basis: Basis
    certainty: Certainty
    metric: MetricName | None = None
    observed: Measurement | None = None
    limit: Measurement | None = None
    supporting_sha256: tuple[Digest, ...] = ()


class DevelopmentTestProposal(ResearchModel):
    """A declarative review item with no executable code or case data."""

    category: FailureCategory
    metric: MetricName | None = None
    evidence_sha256: tuple[Digest, ...]
    objective: str
    split: Literal["development"] = "development"
    independent_validation: Literal[False] = False

    @property
    def proposal_sha256(self) -> str:
        return input_digest({"category": self.category, "metric": self.metric})

    @model_validator(mode="after")
    def _reviewable(self) -> Self:
        if self.objective != _OBJECTIVES[self.category]:
            raise ValueError(
                "development objective differs from its registered category"
            )
        if not self.evidence_sha256 or self.evidence_sha256 != tuple(
            sorted(set(self.evidence_sha256))
        ):
            raise ValueError("development proposal requires ordered, distinct evidence")
        return self


def _measurement_diagnoses(
    provenance: _Provenance,
    usage: MetricResult,
    quality: float | None,
    limits: DiagnosisLimits,
) -> list[Diagnosis]:
    comparisons: tuple[
        tuple[MetricName, FailureCategory, Measurement | None, Measurement | None], ...
    ] = (
        ("quality", "quality-below-floor", quality, limits.min_quality),
        (
            "model_calls",
            "excessive-model-calls",
            usage.model_calls,
            limits.max_model_calls,
        ),
        ("tool_calls", "excessive-tool-calls", usage.tool_calls, limits.max_tool_calls),
        (
            "input_tokens",
            "excessive-token-consumption",
            usage.input_tokens,
            limits.max_input_tokens,
        ),
        (
            "output_tokens",
            "excessive-token-consumption",
            usage.output_tokens,
            limits.max_output_tokens,
        ),
        ("latency_ms", "latency-above-limit", usage.latency_ms, limits.max_latency_ms),
        ("cost_usd", "cost-above-limit", usage.cost_usd, limits.max_cost_usd),
    )
    found = []
    for metric, category, observed, limit in comparisons:
        if limit is None:
            continue
        if observed is None:
            found.append(
                _diagnosis(
                    provenance,
                    "incomplete-telemetry",
                    "missing-measurement",
                    "uncertain",
                    metric=metric,
                    limit=limit,
                )
            )
        elif (metric == "quality" and observed < limit) or (
            metric != "quality" and observed > limit
        ):
            found.append(
                _diagnosis(
                    provenance,
                    category,
                    "measurement-limit",
                    "observed",
                    metric=metric,
                    observed=observed,
                    limit=limit,
                )
            )
    return found


def _diagnosis(
    provenance: _Provenance,
    category: FailureCategory,
    basis: Basis,
    certainty: Certainty,
    *,
    metric: MetricName | None = None,
    observed: Measurement | None = None,
    limit: Measurement | None = None,
    supporting_sha256: tuple[str, ...] = (),
) -> Diagnosis:
    return Diagnosis(
        source=provenance.source,
        split=provenance.split,
        evidence_sha256=provenance.evidence_sha256,
        category=category,
        basis=basis,
        certainty=certainty,
        metric=metric,
        observed=observed,
        limit=limit,
        supporting_sha256=supporting_sha256,
    )


def _checked_diagnoses(
    provenance: _Provenance, facts: tuple[DiagnosticFact, ...]
) -> list[Diagnosis]:
    groups: dict[CheckedFailure, set[DiagnosticFact]] = {}
    for fact in facts:
        validated = DiagnosticFact.model_validate(fact)
        groups.setdefault(validated.category, set()).add(validated)
    found = []
    for category, checks in sorted(groups.items()):
        outcomes = {check.outcome for check in checks}
        if outcomes == {"absent"}:
            continue
        certainty: Certainty
        if {"present", "absent"} <= outcomes:
            certainty = "conflicting"
        elif outcomes == {"present"}:
            certainty = "observed"
        else:
            certainty = "uncertain"
        found.append(
            _diagnosis(
                provenance,
                category,
                "independent-check",
                certainty,
                supporting_sha256=tuple(sorted({c.evidence_sha256 for c in checks})),
            )
        )
    return found


def diagnose_case(
    result: CaseRunResult,
    *,
    limits: DiagnosisLimits,
    split: Split,
    facts: tuple[DiagnosticFact, ...] = (),
) -> tuple[Diagnosis, ...]:
    """Project a trusted host run and its independently supplied findings."""
    result = CaseRunResult.model_validate(result)
    limits = DiagnosisLimits.model_validate(limits)
    execution, evaluation = result.execution, result.evaluation
    passed = evaluation.passed if evaluation is not None else None
    quality = evaluation.score if evaluation is not None else None
    evidence = input_digest(
        {
            "version": "diagnosis-host-run-v1",
            "case_id": execution.case_id,
            "split": split,
            "execution_status": execution.status,
            "evaluated": evaluation is not None,
            "passed": passed,
            "quality": quality,
            "usage": execution.metrics.model_dump(mode="json"),
        }
    )
    provenance = _Provenance(source="host-run", split=split, evidence_sha256=evidence)
    found = _measurement_diagnoses(provenance, execution.metrics, quality, limits)
    if execution.status != "success":
        found.append(
            _diagnosis(provenance, "execution-failure", "execution-status", "observed")
        )
    elif passed is False:
        found.append(
            _diagnosis(
                provenance, "evaluator-rejected-output", "evaluator-verdict", "observed"
            )
        )
    elif evaluation is None and limits.min_quality is None:
        found.append(
            _diagnosis(
                provenance,
                "incomplete-telemetry",
                "missing-measurement",
                "uncertain",
                metric="quality",
            )
        )
    found.extend(_checked_diagnoses(provenance, facts))
    return tuple(found)


def diagnose_observation(
    corpus: Corpus,
    *,
    custody: CorpusCustody,
    opportunity_id: str,
    action: StrategyIdentity,
    at: datetime,
    limits: DiagnosisLimits,
) -> tuple[Diagnosis, ...]:
    """Diagnose only the released measurements in a host-bound replay row."""
    clock = _TIME.validate_python(at)
    action = StrategyIdentity.model_validate(action)
    limits = DiagnosisLimits.model_validate(limits)
    playback = Playback(corpus, custody=custody)
    opportunity = playback.opportunity(opportunity_id)
    if opportunity is None or action not in {
        option.action for option in opportunity.alternatives
    }:
        raise ValueError("diagnosis requires an offered action in the verified corpus")
    observation = playback.observation(opportunity_id, action)
    if observation is None or observation.available_at > clock:
        return ()
    provenance = _Provenance(
        source=observation.source,
        split=opportunity.split,
        evidence_sha256=observation.digest,
    )
    return tuple(
        _measurement_diagnoses(
            provenance, observation.usage, observation.quality, limits
        )
    )


def propose_development_tests(
    diagnoses: tuple[Diagnosis, ...],
    *,
    max_proposals: int,
    existing: tuple[DevelopmentTestProposal, ...] = (),
) -> tuple[DevelopmentTestProposal, ...]:
    """Produce bounded, distinct review items from development evidence."""
    limit = _COUNT.validate_python(max_proposals)
    known = {
        DevelopmentTestProposal.model_validate(item).proposal_sha256
        for item in existing
    }
    groups: dict[tuple[FailureCategory, MetricName | None], set[str]] = {}
    for supplied in diagnoses:
        diagnosis = Diagnosis.model_validate(supplied)
        if diagnosis.split == "development" and diagnosis.certainty != "conflicting":
            groups.setdefault((diagnosis.category, diagnosis.metric), set()).update(
                (diagnosis.evidence_sha256, *diagnosis.supporting_sha256)
            )
    proposals: list[DevelopmentTestProposal] = []
    for (category, metric), refs in sorted(
        groups.items(), key=lambda item: (item[0][0], item[0][1] or "")
    ):
        if len(proposals) == limit:
            break
        proposal = DevelopmentTestProposal(
            category=category,
            metric=metric,
            evidence_sha256=tuple(sorted(refs)),
            objective=_OBJECTIVES[category],
        )
        if proposal.proposal_sha256 not in known:
            proposals.append(proposal)
    return tuple(proposals)
