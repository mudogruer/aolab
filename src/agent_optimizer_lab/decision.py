"""Deterministic, offline strategy recommendations from applicable evidence."""

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agent_optimizer_lab.composition.contract import CompositionConfig
from agent_optimizer_lab.contracts import (
    CostUsd,
    Count,
    NonNegativeFloat,
    RequiredText,
    UnitScore,
)
from agent_optimizer_lab.control import ControlPolicy, Digest, ModelAccess, input_digest
from agent_optimizer_lab.memory import EvidenceSignal, ExperimentMemory
from agent_optimizer_lab.routing.contract import ModelProfile, TaskRequirements
from agent_optimizer_lab.routing.registry import profile_meets

_CONFIG = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
type StrategyKind = Literal[
    "deterministic",
    "standard",
    "prompt",
    "context",
    "model-selection",
    "composition",
    "no-optimization",
]
_BASELINES = {"standard", "no-optimization"}


class DecisionTask(BaseModel):
    """Trusted task characteristics and the quality and resource requirements."""

    model_config = _CONFIG

    task_family: RequiredText
    scope: RequiredText
    dataset_id: RequiredText
    dataset_sha256: Digest
    dataset_revision: RequiredText | None = None
    evaluator_sha256: Digest
    requirements: TaskRequirements = Field(default_factory=TaskRequirements)
    min_quality: UnitScore | None = None
    max_cost_usd: CostUsd | None = None
    max_latency_ms: NonNegativeFloat | None = None
    deterministic_match: bool = False


class StrategyOption(BaseModel):
    """One host-installed strategy's applicability and expected resources."""

    model_config = _CONFIG

    strategy_id: RequiredText
    version: RequiredText
    kind: StrategyKind
    configuration_sha256: Digest
    task_families: frozenset[RequiredText] = Field(min_length=1)
    profile: ModelProfile
    estimated_cost_usd: CostUsd
    estimated_latency_ms: NonNegativeFloat
    verified_deterministic_contract: bool = False


class Recommendation(BaseModel):
    """Advisory decision. The control plane still authorizes execution."""

    model_config = _CONFIG

    kind: StrategyKind | Literal["abstain"]
    strategy_id: RequiredText | None = None
    configuration_sha256: Digest | None = None
    model: ModelAccess | None = None
    reason_codes: tuple[str, ...]
    evidence: tuple[tuple[str, int], ...] = ()
    limitations: tuple[str, ...] = ()
    estimated_cost_usd: CostUsd | None = None
    estimated_latency_ms: NonNegativeFloat | None = None
    policy_version: RequiredText
    policy_max_requests: Count
    policy_max_iterations: Count
    policy_max_cost_usd: CostUsd
    experiment_candidates: tuple[str, ...] = ()


def recommend(
    task: DecisionTask,
    options: tuple[StrategyOption, ...],
    *,
    memory: ExperimentMemory,
    policy: ControlPolicy,
    at: datetime | None = None,
    max_evidence_age_days: int = 90,
) -> Recommendation:
    """Select a scoped and economical strategy using transparent rules."""
    task = DecisionTask.model_validate(task.model_dump())
    policy = ControlPolicy.model_validate(policy)
    options = tuple(
        StrategyOption.model_validate(option.model_dump()) for option in options
    )
    if len({option.strategy_id for option in options}) != len(options):
        raise ValueError("strategy option identities must be unique")
    if max_evidence_age_days < 0:
        raise ValueError("evidence age must be non-negative")
    timestamp = at if at is not None else datetime.now(UTC)
    if timestamp.utcoffset() is None:
        raise ValueError("decision time must have a timezone")
    if (
        task.scope not in policy.scopes
        or task.evaluator_sha256 != policy.evaluator_sha256
        or timestamp >= policy.deadline
    ):
        return _recommendation(policy, reasons=("policy-refused",))

    signals = tuple(
        EvidenceSignal.from_record(record)
        for record in memory.find(task_family=task.task_family)
    )
    candidates = []
    considered: dict[tuple[str, int], EvidenceSignal] = {}
    experiments: list[str] = []
    reasons: set[str] = set()
    for option in options:
        if task.task_family not in option.task_families:
            reasons.add("unsupported-task")
            continue
        if (
            option.strategy_id not in policy.strategy_ids
            or _model(option) not in policy.allowed_models
        ):
            reasons.add("strategy-not-permitted")
            continue
        if not profile_meets(option.profile, task.requirements):
            reasons.add("capability-mismatch")
            continue
        estimate = option.estimated_cost_usd
        if (
            estimate > policy.max_cost_usd
            or (task.max_cost_usd is not None and estimate > task.max_cost_usd)
            or (
                task.max_latency_ms is not None
                and option.estimated_latency_ms > task.max_latency_ms
            )
        ):
            reasons.add("resource-limit")
            continue
        scoped = tuple(signal for signal in signals if _applies(signal, option, task))
        considered.update(
            {(signal.experiment_id, signal.version): signal for signal in scoped}
        )
        approved = tuple(
            signal
            for signal in scoped
            if signal.source == "empirical" and signal.owner_approval == "approved"
        )
        fresh = tuple(
            signal
            for signal in approved
            if signal.observed_on is not None
            and 0
            <= (timestamp.date() - signal.observed_on).days
            <= max_evidence_age_days
        )
        if any(signal.outcome == "PASS" for signal in fresh) and any(
            signal.outcome != "PASS" for signal in fresh
        ):
            reasons.add("contradictory-evidence")
            continue
        if any(signal.outcome != "PASS" for signal in fresh):
            reasons.add("negative-evidence")
            continue
        supported = (
            fresh
            if all(_quality_sufficient(signal, task.min_quality) for signal in fresh)
            else ()
        )
        if supported:
            candidates.append((option, supported, "applicable-empirical-evidence"))
        elif (
            option.kind == "deterministic"
            and option.verified_deterministic_contract
            and task.deterministic_match
            and task.min_quality is None
        ):
            candidates.append((option, (), "verified-deterministic-contract"))
        elif option.kind in _BASELINES and task.min_quality is None:
            candidates.append((option, (), "standard-baseline"))
        else:
            reasons.add(
                "stale-evidence" if approved and not fresh else "insufficient-evidence"
            )
            if option.kind not in _BASELINES:
                experiments.append(option.strategy_id)

    if not candidates:
        return _recommendation(
            policy,
            reasons=tuple(sorted(reasons or {"unsupported-task"})),
            signals=tuple(considered.values()),
            experiments=tuple(sorted(experiments)),
        )

    chosen, support, reason = min(
        candidates,
        key=lambda item: (
            item[0].estimated_cost_usd,
            item[0].estimated_latency_ms,
            item[0].kind not in _BASELINES,
            item[0].strategy_id,
        ),
    )
    if chosen.kind in _BASELINES and any(
        option.kind == "model-selection" for option, _, _ in candidates
    ):
        reasons.add("economical-baseline-satisfies-constraints")
    return _recommendation(
        policy,
        reasons=(reason, *sorted(reasons)),
        signals=support,
        option=chosen,
        experiments=tuple(sorted(experiments)),
    )


def _model(option: StrategyOption) -> ModelAccess:
    return ModelAccess(
        provider_id=option.profile.provider_id, model_id=option.profile.model_id
    )


def _applies(
    signal: EvidenceSignal, option: StrategyOption, task: DecisionTask
) -> bool:
    scope = signal.scope
    return (
        signal.strategy_id == option.strategy_id
        and signal.strategy_version == option.version
        and scope.task_family == task.task_family
        and scope.scope == task.scope
        and scope.dataset_id == task.dataset_id
        and scope.dataset_sha256 == task.dataset_sha256
        and scope.dataset_revision == task.dataset_revision
        and scope.provider_id == option.profile.provider_id
        and scope.model_id == option.profile.model_id
        and scope.configuration_sha256 == option.configuration_sha256
        and signal.evaluation_protocol_sha256 == task.evaluator_sha256
    )


def _quality_sufficient(signal: EvidenceSignal, minimum: float | None) -> bool:
    bound = signal.metrics.quality_lower_bound
    return signal.outcome == "PASS" and (
        minimum is None or (bound is not None and bound >= minimum)
    )


def _recommendation(
    policy: ControlPolicy,
    *,
    reasons: tuple[str, ...],
    signals: tuple[EvidenceSignal, ...] = (),
    option: StrategyOption | None = None,
    experiments: tuple[str, ...] = (),
) -> Recommendation:
    no_empirical = not signals and option is not None and option.kind in _BASELINES
    limitations: set[str] = {item for signal in signals for item in signal.limitations}
    if no_empirical:
        limitations.add("no-applicable-empirical-baseline-evidence")
    if option is None:
        limitations.add("execution-needs-a-qualified-strategy")
    return Recommendation(
        kind=option.kind if option is not None else "abstain",
        strategy_id=option.strategy_id if option is not None else None,
        configuration_sha256=option.configuration_sha256
        if option is not None
        else None,
        model=_model(option) if option is not None else None,
        reason_codes=reasons,
        evidence=tuple(
            sorted({(signal.experiment_id, signal.version) for signal in signals})
        ),
        limitations=tuple(sorted(limitations)),
        estimated_cost_usd=option.estimated_cost_usd if option is not None else None,
        estimated_latency_ms=option.estimated_latency_ms
        if option is not None
        else None,
        policy_version=policy.version,
        policy_max_requests=policy.max_requests,
        policy_max_iterations=policy.max_iterations,
        policy_max_cost_usd=policy.max_cost_usd,
        experiment_candidates=experiments,
    )


def configuration_digest(config: CompositionConfig, profile: ModelProfile) -> str:
    """Bind composition stage order and the host's model profile."""
    return input_digest(
        {
            "composition": config.model_dump(mode="json"),
            "model": profile.model_dump(mode="json"),
        }
    )
