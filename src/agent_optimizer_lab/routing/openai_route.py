"""One OpenAI Responses call for an H005 routing decision.

Every arm sends the same task JSON. The selected model id is the only
request difference taken from the verified profile. This module does not
read credentials at import time.
"""

from collections.abc import Mapping

from agent_optimizer_lab.contracts import JsonValue
from agent_optimizer_lab.providers.openai_responses import (
    OpenAIResponsesAdapter,
    OpenAIResponsesSettings,
)
from agent_optimizer_lab.routing.contract import ModelCompletion, TokenUsage
from agent_optimizer_lab.routing.features import canonical_json


class OpenAIRoutingExecutor:
    """Call the existing Responses adapter once for the selected model."""

    def __init__(self, adapters: Mapping[str, OpenAIResponsesAdapter]) -> None:
        self._adapters = dict(adapters)
        self.case_id = "routed-task"

    def execute(self, *, model_id: str, task_input: JsonValue) -> ModelCompletion:
        adapter = self._adapters[model_id]
        result = adapter.execute(
            case_id=self.case_id,
            input_data={"text": canonical_json(task_input)},
        )
        diagnostic = adapter.diagnostics[-1]
        if result.status != "success":
            raise RuntimeError("provider execution failed")
        if diagnostic.returned_model is None:
            raise RuntimeError("provider returned no model identity")
        return ModelCompletion(
            model_id=diagnostic.returned_model,
            output=result.output,
            usage=TokenUsage(
                input_tokens=diagnostic.input_tokens,
                output_tokens=diagnostic.output_tokens,
                cached_input_tokens=diagnostic.cached_input_tokens,
                cache_write_tokens=diagnostic.cache_write_tokens,
                reasoning_tokens=diagnostic.reasoning_tokens,
            ),
        )


def build_live_executor(
    profiles: Mapping[str, Mapping[str, object]],
    prompt: str,
) -> OpenAIRoutingExecutor:
    """Build one adapter per verified model. The caller must already hold a key.

    ``profiles`` maps role-independent model ids to request settings. Prices
    are not read here. Construction reads ``OPENAI_API_KEY`` through
    ``OpenAIResponsesAdapter.from_environment``.
    """
    adapters: dict[str, OpenAIResponsesAdapter] = {}
    for model_id, settings in profiles.items():
        effort = settings.get("reasoning_effort")
        raw_tokens = settings.get("max_output_tokens")
        raw_timeout = settings.get("timeout_seconds")
        service_tier = settings.get("service_tier")
        adapters[model_id] = OpenAIResponsesAdapter.from_environment(
            settings=OpenAIResponsesSettings(
                model=model_id,
                timeout_seconds=float(raw_timeout)
                if isinstance(raw_timeout, int | float)
                else 60.0,
                max_output_tokens=raw_tokens if isinstance(raw_tokens, int) else None,
                reasoning_effort=effort if isinstance(effort, str) else None,
                service_tier=(service_tier if isinstance(service_tier, str) else None),
            ),
            instructions=prompt,
        )
    return OpenAIRoutingExecutor(adapters)
