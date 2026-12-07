"""Provider-neutral model routing.

The public package export stays unchanged. Callers import this package
directly.
"""

from agent_optimizer_lab.routing.adapter import RoutingExecutionAdapter
from agent_optimizer_lab.routing.contract import (
    ModelProfile,
    RoutingDecision,
    TaskFeatures,
    TaskRequirements,
)
from agent_optimizer_lab.routing.policies import (
    FeatureThresholdPolicy,
    FixedModelPolicy,
    RuleBasedPolicy,
)
from agent_optimizer_lab.routing.registry import ModelRegistry

__all__ = [
    "FeatureThresholdPolicy",
    "FixedModelPolicy",
    "ModelProfile",
    "ModelRegistry",
    "RoutingDecision",
    "RoutingExecutionAdapter",
    "RuleBasedPolicy",
    "TaskFeatures",
    "TaskRequirements",
]
