"""Fake provider for offline H005 research runs.

It applies the written task contract and returns that JSON. It does not
call a network client. Both configured models receive the same task and
return the same contract answer, so a mock of this executor is a ceiling
check, not evidence that routing helps.
"""

from agent_optimizer_lab.contracts import JsonValue
from agent_optimizer_lab.routing.contract import ModelCompletion, TokenUsage
from agent_optimizer_lab.routing.features import canonical_json
from agent_optimizer_lab.routing.task_check import reference_answer


class ContractFakeExecutor:
    """One local response per call. The returned model id is the requested id."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def execute(self, *, model_id: str, task_input: JsonValue) -> ModelCompletion:
        self.calls.append(model_id)
        text = canonical_json(task_input)
        return ModelCompletion(
            model_id=model_id,
            output=reference_answer(task_input),
            usage=TokenUsage(
                input_tokens=max(1, len(text.encode("utf-8")) // 4),
                output_tokens=24,
                cached_input_tokens=0,
                cache_write_tokens=0,
                reasoning_tokens=0,
            ),
        )
