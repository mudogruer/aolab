"""Bridge to the official GEPA engine using only host-owned development callbacks."""

from collections.abc import Callable
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Final

GEPA_VERSION: Final = "0.1.4"
GEPA_REVISION: Final = "8b0ce6cd99a234f6b74daf37558a2ac0ce18f975"


def verify_gepa() -> None:
    try:
        if version("gepa") == GEPA_VERSION:
            return
    except PackageNotFoundError:
        pass
    raise ValueError(f"optional GEPA {GEPA_VERSION} is required")


class _GovernedAbort(BaseException):
    """Leave GEPA's reflection retry handler on a host refusal or interruption."""


def optimize_prompt(
    baseline: str,
    training: tuple[str, ...],
    validation: tuple[str, ...],
    *,
    evaluate: Callable[[str, tuple[str, ...]], list[float]],
    reflect: Callable[[str], str],
    reflection_limit_reached: Callable[[], bool],
    max_metric_calls: int,
    seed: int,
) -> tuple[str, list[float], int | None]:
    verify_gepa()
    engine = import_module("gepa")
    batch_type = import_module("gepa.core.adapter").EvaluationBatch
    allowed = set(training) | set(validation)

    class Adapter:
        propose_new_texts = (
            None  # Use the upstream stateless reflection implementation.
        )

        def evaluate(
            self,
            batch: list[str],
            candidate: dict[str, str],
            capture_traces: bool = False,
        ) -> Any:
            if set(batch) - allowed or set(candidate) != {"system_prompt"}:
                raise ValueError(
                    "GEPA requested an unapproved development case or component"
                )
            try:
                scores = evaluate(candidate["system_prompt"], tuple(batch))
            except Exception as exc:
                raise _GovernedAbort from exc
            # The engine needs scores and diagnostics. It gets neither raw
            # classification outputs nor the task inputs or gold labels.
            feedback = [
                {"case_id": case, "score": score}
                for case, score in zip(batch, scores, strict=True)
            ]
            return batch_type(
                outputs=feedback,
                scores=scores,
                trajectories=feedback if capture_traces else None,
            )

        def make_reflective_dataset(
            self,
            candidate: dict[str, str],
            eval_batch: Any,
            components_to_update: list[str],
        ) -> dict[str, Any]:
            if components_to_update != ["system_prompt"]:
                raise ValueError("GEPA requested an unapproved reflection component")
            return {"system_prompt": eval_batch.trajectories}

    class QuietLogger:
        def log(self, message: str) -> None:
            pass

    def governed_reflection(prompt: str) -> str:
        if not isinstance(prompt, str):
            raise ValueError("unsupported GEPA reflection payload")
        try:
            replacement = reflect(prompt)
        except Exception as exc:
            raise _GovernedAbort from exc
        # AOLAB's registered generator encodes the new instructions as JSON.
        # The official GEPA renderer/parser expects an LM text completion.
        return "```\n" + replacement + "\n```"

    try:
        result = engine.optimize(
            seed_candidate={"system_prompt": baseline},
            trainset=list(training),
            valset=list(validation),
            adapter=Adapter(),
            reflection_lm=governed_reflection,
            stop_callbacks=lambda _state: reflection_limit_reached(),
            max_metric_calls=max_metric_calls,
            seed=seed,
            reflection_minibatch_size=min(3, len(training)),
            logger=QuietLogger(),
            raise_on_exception=True,
            track_best_outputs=False,
        )
    except _GovernedAbort as exc:
        assert exc.__cause__ is not None
        raise exc.__cause__ from None
    selected: str = result.best_candidate["system_prompt"]
    scores: list[float] = result.val_aggregate_scores
    calls: int | None = result.total_metric_calls
    return selected, scores, calls
