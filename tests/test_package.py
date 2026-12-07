"""Smoke tests for the agent_optimizer_lab package."""

from importlib.metadata import version

import agent_optimizer_lab


def test_version_matches_installed_distribution() -> None:
    """The exposed version is the installed distribution version."""
    assert agent_optimizer_lab.__version__ == version("agent-optimizer-lab")
