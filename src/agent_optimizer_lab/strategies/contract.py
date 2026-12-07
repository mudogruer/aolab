"""Provider-independent contract for one deterministic optimization attempt.

A strategy either resolves the whole input, abstains, or reports an internal
failure. It does not score confidence, read an expected output, or choose a
model provider.
"""

from typing import Literal, Protocol

from agent_optimizer_lab.contracts import JsonValue

StrategyOutcome = Literal["resolved", "abstained", "error"]


class StrategyAttempt:
    """One synchronous strategy decision.

    ``output`` is present only when ``outcome`` is ``resolved``. An abstention
    does not carry a partial extraction. ``reason`` is a machine-readable token,
    not a confidence score.
    """

    __slots__ = ("output", "outcome", "reason", "strategy_id")

    def __init__(
        self,
        *,
        strategy_id: str,
        outcome: StrategyOutcome,
        reason: str,
        output: JsonValue | None = None,
    ) -> None:
        self.strategy_id = strategy_id
        self.outcome = outcome
        self.reason = reason
        self.output = output


class OptimizationStrategy(Protocol):
    """Synchronous deterministic strategy.

    ``attempt`` receives the task input only. It does not receive a case id,
    an expected output, or an evaluation verdict.
    """

    @property
    def strategy_id(self) -> str:
        """Stable identifier for traces and reports."""
        ...

    def attempt(self, *, input_data: JsonValue) -> StrategyAttempt:
        """Resolve the input, abstain, or report an internal failure."""
        ...
