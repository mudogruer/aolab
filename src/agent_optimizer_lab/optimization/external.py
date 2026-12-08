"""Development-only input contract for a future external optimizer adapter."""

from random import Random
from typing import Annotated, Protocol

from pydantic import Field

from agent_optimizer_lab.contracts import Count, RequiredText, UnitScore
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel


def sample_indices(size: int, *, seed: int, count: int) -> tuple[int, ...]:
    """Sample positions reproducibly, preserving invalid and duplicate proposals."""
    if not 1 <= count <= size:
        raise ValueError("search space must contain enough slots")
    return tuple(Random(seed).sample(range(size), count))


class DevelopmentFeedback(ResearchModel):
    case_id: PublicId
    score: UnitScore
    diagnostic: PublicId
    receipt_sha256: Digest


class ExternalDevelopmentHost(Protocol):
    """Implement with approved development dispatch and ledger-bound receipts.

    The optimizer sees opaque case IDs and structured scores. The host resolves
    inputs and expected answers inside the common evaluator. Reflection also
    needs a scoped authorization and shared budget before an adapter is enabled.
    """

    def evaluate(
        self, system_prompt: str, case_ids: tuple[str, ...]
    ) -> tuple[DevelopmentFeedback, ...]: ...

    def reflect(self, prompt: str) -> str: ...


class ExternalDevelopmentContract(ResearchModel):
    case_ids: tuple[PublicId, ...] = Field(min_length=1, max_length=1000)
    diagnostics: tuple[PublicId, ...] = Field(min_length=1, max_length=32)
    max_batch_cases: Annotated[Count, Field(gt=0, le=1000)]

    def evaluate(
        self,
        host: ExternalDevelopmentHost,
        system_prompt: RequiredText,
        batch: tuple[str, ...],
    ) -> tuple[DevelopmentFeedback, ...]:
        if not system_prompt.strip() or len(system_prompt) > 8192:
            raise ValueError("invalid candidate prompt")
        if (
            not 1 <= len(batch) <= self.max_batch_cases
            or len(batch) != len(set(batch))
            or set(batch) - set(self.case_ids)
        ):
            raise ValueError("optimizer batch escapes the approved development cases")
        rows = host.evaluate(system_prompt, batch)
        if tuple(row.case_id for row in rows) != batch or any(
            row.diagnostic not in self.diagnostics for row in rows
        ):
            raise ValueError("unexpected optimizer feedback")
        return rows
