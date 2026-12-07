"""Configuration for one ordered optimization composition.

A composition lists optional stages. It does not enable a historical
strategy by itself, and it does not claim that any stage improves quality.
"""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

StageKind = Literal["resolve", "transform", "prompt", "model", "execute"]
StageOutcome = Literal[
    "applied",
    "skipped",
    "preserved",
    "abstained",
    "resolved",
    "error",
]
_CONFIG = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class StageSpec(BaseModel):
    """One configured stage. ``stage_id`` selects an injected implementation."""

    model_config = _CONFIG

    stage_id: str = Field(min_length=1)
    kind: StageKind


class CompositionConfig(BaseModel):
    """Ordered stages for one composition.

    At most one resolve, prompt, model, and execute stage is allowed.
    Transformations stay in the listed order. Execute, when present, is last.
    """

    model_config = _CONFIG

    composition_id: str = Field(min_length=1)
    stages: tuple[StageSpec, ...] = ()

    @model_validator(mode="after")
    def _stages_are_bounded(self) -> Self:
        identifiers = [stage.stage_id for stage in self.stages]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("stage identifiers must be unique")
        counts = {kind: 0 for kind in ("resolve", "prompt", "model", "execute")}
        for stage in self.stages:
            if stage.kind in counts:
                counts[stage.kind] += 1
        if any(count > 1 for count in counts.values()):
            raise ValueError("resolve, prompt, model, and execute occur at most once")
        if (
            self.stages
            and self.stages[-1].kind != "execute"
            and any(stage.kind == "execute" for stage in self.stages)
        ):
            raise ValueError("the execute stage must be last")
        return self
