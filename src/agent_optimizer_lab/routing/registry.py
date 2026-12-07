"""Configured model profiles and hard eligibility checks.

Eligibility uses declared capabilities only. A cheaper profile is not
eligible when a hard requirement is unmet.
"""

import json
from pathlib import Path

from agent_optimizer_lab.routing.contract import ModelProfile, TaskRequirements


class ModelRegistry:
    """The models a policy is allowed to see, in configuration order."""

    def __init__(self, profiles: tuple[ModelProfile, ...]) -> None:
        identifiers = [profile.model_id for profile in profiles]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("model identifiers must be unique")
        self._profiles = profiles
        self._by_id = {profile.model_id: profile for profile in profiles}

    @property
    def profiles(self) -> tuple[ModelProfile, ...]:
        return self._profiles

    def get(self, model_id: str) -> ModelProfile:
        try:
            return self._by_id[model_id]
        except KeyError as exc:
            raise KeyError(model_id) from exc

    def eligible(self, requirements: TaskRequirements) -> tuple[ModelProfile, ...]:
        return tuple(
            profile
            for profile in self._profiles
            if profile_meets(profile, requirements)
        )


def load_registry(path: Path) -> ModelRegistry:
    """Load configured profiles. This does not contact a provider."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        raise ValueError("model registry file must contain a models array")
    profiles = tuple(ModelProfile.model_validate(item) for item in payload["models"])
    return ModelRegistry(profiles)


def profile_meets(profile: ModelProfile, requirements: TaskRequirements) -> bool:
    """Return whether the profile satisfies every hard requirement."""
    if not profile.availability.eligible:
        return False
    capabilities = profile.capabilities
    if requirements.text_input and not capabilities.text_input:
        return False
    if requirements.text_output and not capabilities.text_output:
        return False
    if requirements.structured_output and not capabilities.structured_output:
        return False
    if requirements.tool_calling and not capabilities.tool_calling:
        return False
    if requirements.reasoning and not capabilities.reasoning:
        return False
    if requirements.min_context_tokens > capabilities.max_context_tokens:
        return False
    return set(requirements.modalities) <= set(capabilities.modalities)
