"""Versioned routing-policy file. The runner hashes the file it loads."""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from agent_optimizer_lab.routing.features import EXTRACTOR_VERSION
from agent_optimizer_lab.routing.policies import (
    FeaturePolicyConfig,
    FeatureThresholdPolicy,
    FixedModelPolicy,
    RoutingPolicy,
    RuleBasedPolicy,
    RulePolicyConfig,
)

_CONFIG = ConfigDict(extra="forbid", frozen=True)


class PolicyModels(BaseModel):
    model_config = _CONFIG

    strong_model_id: str
    economical_model_id: str


class FixedPolicyFile(BaseModel):
    model_config = _CONFIG

    policy_id: str
    policy_version: str


class RoutingPolicyFile(BaseModel):
    """The parameters a run is allowed to consume."""

    model_config = _CONFIG

    policy_set_id: str
    policy_set_version: str
    feature_extractor_version: str
    independently_validated: bool
    models: PolicyModels
    fixed_model: FixedPolicyFile
    rule: RulePolicyConfig
    feature: FeaturePolicyConfig


def load_policy_file(path: Path) -> RoutingPolicyFile:
    """Load and reject a file that claims independent validation."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    parsed = RoutingPolicyFile.model_validate(payload)
    if parsed.independently_validated:
        raise ValueError("routing policy is not independently validated")
    if parsed.feature_extractor_version != EXTRACTOR_VERSION:
        raise ValueError("feature extractor version does not match the code")
    if parsed.models.strong_model_id != parsed.rule.strong_model_id:
        raise ValueError("rule policy strong model does not match the file")
    if parsed.models.economical_model_id != parsed.rule.economical_model_id:
        raise ValueError("rule policy economical model does not match the file")
    if parsed.models.strong_model_id != parsed.feature.strong_model_id:
        raise ValueError("feature policy strong model does not match the file")
    if parsed.models.economical_model_id != parsed.feature.economical_model_id:
        raise ValueError("feature policy economical model does not match the file")
    return parsed


def policies_from_file(
    path: Path,
    *,
    strong_model_id: str | None = None,
    economical_model_id: str | None = None,
) -> dict[str, RoutingPolicy]:
    """Build the four arm policies from the hashed configuration."""
    parsed = load_policy_file(path)
    strong = strong_model_id or parsed.models.strong_model_id
    economical = economical_model_id or parsed.models.economical_model_id
    rule = parsed.rule.model_copy(
        update={"strong_model_id": strong, "economical_model_id": economical}
    )
    feature = parsed.feature.model_copy(
        update={"strong_model_id": strong, "economical_model_id": economical}
    )
    return {
        "A": FixedModelPolicy(
            strong,
            version=parsed.fixed_model.policy_version,
        ),
        "B": FixedModelPolicy(
            economical,
            version=parsed.fixed_model.policy_version,
        ),
        "C": RuleBasedPolicy(rule),
        "D": FeatureThresholdPolicy(feature),
    }


def policy_file_template() -> dict[str, object]:
    """The field set a valid file must contain. Not a second source of numbers."""
    return {
        "feature_extractor_version": EXTRACTOR_VERSION,
        "rule_fields": tuple(RulePolicyConfig.model_fields),
        "feature_fields": tuple(FeaturePolicyConfig.model_fields),
    }
