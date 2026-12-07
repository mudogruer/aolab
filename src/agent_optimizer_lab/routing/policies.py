"""Routing policies for H005.

``FixedModelPolicy`` is the baseline. It is not a routing benefit.
``RuleBasedPolicy`` applies explicit thresholds. ``FeatureThresholdPolicy``
applies a weighted integer score. The two policies read the same features
and can select different models. Neither policy reads gold, case ids, or
a task-kind label.

A preferred model that is ineligible is a failure. The policy does not
replace it with another model.
"""

from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from agent_optimizer_lab.routing.contract import (
    RoutingDecision,
    RoutingStatus,
    TaskFeatures,
    TaskRequirements,
)
from agent_optimizer_lab.routing.features import feature_snapshot
from agent_optimizer_lab.routing.registry import ModelRegistry

_CONFIG = ConfigDict(extra="forbid", frozen=True)


class RoutingPolicy(Protocol):
    """One deterministic choice among eligible models."""

    @property
    def policy_id(self) -> str:
        """Stable policy name."""
        ...

    @property
    def policy_version(self) -> str:
        """Version recorded with every decision."""
        ...

    def decide(
        self,
        *,
        requirements: TaskRequirements,
        features: TaskFeatures,
        registry: ModelRegistry,
    ) -> RoutingDecision:
        """Select a model, abstain, or fail. Do not execute the model."""
        ...


class RulePolicyConfig(BaseModel):
    """Thresholds for the transparent rule policy."""

    model_config = _CONFIG

    policy_id: str = "rule-based"
    policy_version: str = "h005-v1"
    strong_model_id: str
    economical_model_id: str
    min_operations_for_strong: int = Field(ge=1)
    min_constraints_for_strong: int = Field(ge=1)
    min_fields_for_strong: int = Field(ge=1)
    route_insufficient_to_strong: bool = True


class FeaturePolicyConfig(BaseModel):
    """Integer weights. A score of 1000 would be the sum of the full weights."""

    model_config = _CONFIG

    policy_id: str = "feature-threshold"
    policy_version: str = "h005-v1"
    strong_model_id: str
    economical_model_id: str
    threshold_millis: int = Field(ge=0, le=1000)
    length_weight_millis: int = Field(ge=0)
    operation_weight_millis: int = Field(ge=0)
    constraint_weight_millis: int = Field(ge=0)
    structured_weight_millis: int = Field(ge=0)
    insufficient_weight_millis: int = Field(ge=0)
    length_cap_chars: int = Field(default=4000, ge=1)
    operation_cap: int = Field(default=5, ge=1)
    constraint_cap: int = Field(default=4, ge=1)


class FixedModelPolicy:
    """Always request one configured model. This is a baseline, not a router."""

    def __init__(self, model_id: str, *, version: str = "h005-v1") -> None:
        if model_id.strip() == "":
            raise ValueError("fixed model id is empty")
        self._model_id = model_id
        self._version = version

    @property
    def policy_id(self) -> str:
        return "fixed-model"

    @property
    def policy_version(self) -> str:
        return self._version

    def decide(
        self,
        *,
        requirements: TaskRequirements,
        features: TaskFeatures,
        registry: ModelRegistry,
    ) -> RoutingDecision:
        eligible = _ids(registry, requirements)
        if self._model_id not in eligible:
            return _decision(
                self,
                status="failed",
                selected=None,
                eligible=eligible,
                reason="preferred_model_ineligible",
                features=features,
            )
        return _decision(
            self,
            status="selected",
            selected=self._model_id,
            eligible=eligible,
            reason="fixed_model",
            features=features,
        )


class RuleBasedPolicy:
    """Send structurally larger tasks to the strong model."""

    def __init__(self, config: RulePolicyConfig) -> None:
        if config.strong_model_id == config.economical_model_id:
            raise ValueError("rule policy models must be different")
        self._config = config

    @property
    def policy_id(self) -> str:
        return self._config.policy_id

    @property
    def policy_version(self) -> str:
        return self._config.policy_version

    def decide(
        self,
        *,
        requirements: TaskRequirements,
        features: TaskFeatures,
        registry: ModelRegistry,
    ) -> RoutingDecision:
        config = self._config
        use_strong = (
            features.operation_count >= config.min_operations_for_strong
            or features.constraint_count >= config.min_constraints_for_strong
            or features.requested_field_count >= config.min_fields_for_strong
            or (
                config.route_insufficient_to_strong
                and features.insufficient_information
            )
        )
        preferred = config.strong_model_id if use_strong else config.economical_model_id
        reason = "rule_strong" if use_strong else "rule_economical"
        return _prefer(
            self,
            preferred=preferred,
            requirements=requirements,
            features=features,
            registry=registry,
            reason=reason,
        )


class FeatureThresholdPolicy:
    """Compare a weighted integer score with a configured threshold.

    The threshold in H005 v1 is declared configuration. It is not fitted
    on held-out outcomes.
    """

    def __init__(self, config: FeaturePolicyConfig) -> None:
        if config.strong_model_id == config.economical_model_id:
            raise ValueError("feature policy models must be different")
        self._config = config

    @property
    def policy_id(self) -> str:
        return self._config.policy_id

    @property
    def policy_version(self) -> str:
        return self._config.policy_version

    def decide(
        self,
        *,
        requirements: TaskRequirements,
        features: TaskFeatures,
        registry: ModelRegistry,
    ) -> RoutingDecision:
        score = score_millis(features, self._config)
        use_strong = score >= self._config.threshold_millis
        preferred = (
            self._config.strong_model_id
            if use_strong
            else self._config.economical_model_id
        )
        reason = "feature_score_strong" if use_strong else "feature_score_economical"
        decision = _prefer(
            self,
            preferred=preferred,
            requirements=requirements,
            features=features,
            registry=registry,
            reason=reason,
        )
        values = dict(decision.feature_values)
        values["score_millis"] = score
        values["threshold_millis"] = self._config.threshold_millis
        return decision.model_copy(update={"feature_values": values})


def score_millis(features: TaskFeatures, config: FeaturePolicyConfig) -> int:
    """Return the weighted score in thousandths of a full weight."""
    length = min(features.input_chars, config.length_cap_chars)
    length_score = length * config.length_weight_millis // config.length_cap_chars
    operations = min(features.operation_count, config.operation_cap)
    operation_score = (
        operations * config.operation_weight_millis // config.operation_cap
    )
    constraints = min(features.constraint_count, config.constraint_cap)
    constraint_score = (
        constraints * config.constraint_weight_millis // config.constraint_cap
    )
    structured = (
        config.structured_weight_millis if features.structured_output_required else 0
    )
    insufficient = (
        config.insufficient_weight_millis if features.insufficient_information else 0
    )
    return length_score + operation_score + constraint_score + structured + insufficient


def _prefer(
    policy: RoutingPolicy,
    *,
    preferred: str,
    requirements: TaskRequirements,
    features: TaskFeatures,
    registry: ModelRegistry,
    reason: str,
) -> RoutingDecision:
    eligible = _ids(registry, requirements)
    if not eligible:
        return _decision(
            policy,
            status="failed",
            selected=None,
            eligible=eligible,
            reason="no_eligible_model",
            features=features,
        )
    if preferred not in eligible:
        return _decision(
            policy,
            status="failed",
            selected=None,
            eligible=eligible,
            reason="preferred_model_ineligible",
            features=features,
        )
    return _decision(
        policy,
        status="selected",
        selected=preferred,
        eligible=eligible,
        reason=reason,
        features=features,
    )


def _ids(registry: ModelRegistry, requirements: TaskRequirements) -> tuple[str, ...]:
    return tuple(profile.model_id for profile in registry.eligible(requirements))


def _decision(
    policy: RoutingPolicy,
    *,
    status: RoutingStatus,
    selected: str | None,
    eligible: tuple[str, ...],
    reason: str,
    features: TaskFeatures,
) -> RoutingDecision:
    return RoutingDecision(
        status=status,
        selected_model_id=selected,
        eligible_model_ids=eligible,
        policy_id=policy.policy_id,
        policy_version=policy.policy_version,
        reason=reason,
        feature_values=feature_snapshot(features),
    )
