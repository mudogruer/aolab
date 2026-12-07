"""Provider-independent contract for one synchronous input transformation.

A transformation may replace the input, keep it, or report an internal
failure. It does not answer the task, score confidence, read an expected
output, or choose a model provider. Deterministic task resolution is a
separate contract: that strategy returns an answer, while a transformation
returns an input for some other adapter to execute.
"""

from typing import Literal, Protocol

from agent_optimizer_lab.contracts import JsonValue

TransformationOutcome = Literal["transformed", "preserved", "error"]


class TransformationAttempt:
    """One synchronous transformation decision.

    ``output`` is present only when ``outcome`` is ``transformed``. A
    preserved attempt does not carry a partial rewrite. ``reason`` is a
    machine-readable token, not a confidence score. ``observations`` are
    trace measurements. They are not part of the delegated input.
    """

    __slots__ = ("observations", "outcome", "output", "reason", "transformation_id")

    def __init__(
        self,
        *,
        transformation_id: str,
        outcome: TransformationOutcome,
        reason: str,
        output: JsonValue | None = None,
        observations: dict[str, JsonValue] | None = None,
    ) -> None:
        self.transformation_id = transformation_id
        self.outcome = outcome
        self.reason = reason
        self.output = output
        self.observations = observations


class InputTransformation(Protocol):
    """Synchronous input transformation.

    ``attempt`` receives the task input only. It does not receive a case id,
    an expected output, an evaluation verdict, or an experiment label.
    """

    @property
    def transformation_id(self) -> str:
        """Stable identifier for traces and reports."""
        ...

    def attempt(self, *, input_data: JsonValue) -> TransformationAttempt:
        """Replace the input, keep it, or report an internal failure."""
        ...
