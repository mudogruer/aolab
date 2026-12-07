"""The shipped provider-fixture catalogue matches the dashboard's presets."""

import json
import re
from pathlib import Path

import pytest

from agent_optimizer_lab.providers.vault import ProviderError
from agent_optimizer_lab.service.provider_fixture import (
    PRESET_FIXTURE_MODELS,
    fixture_transport,
)

ASSETS = Path(__file__).parents[1] / "src/agent_optimizer_lab/service/dashboard_assets"


def test_every_dashboard_preset_model_is_in_the_fixture_catalogue() -> None:
    script = (ASSETS / "app.js").read_text(encoding="utf-8")
    presets = set(
        re.findall(r'provider: "([a-z]+)", model: "([A-Za-z0-9._:/-]+)"', script)
    )
    assert presets, "no presets found"
    for provider, model in presets:
        listed = fixture_transport(provider, "GET", "/v1/models", None, "fake-k", 5)
        assert model in {row["id"] for row in listed["data"]}
        assert model in PRESET_FIXTURE_MODELS[provider]


def test_fixture_refuses_keys_without_the_fictional_prefix() -> None:
    with pytest.raises(ProviderError) as raised:
        fixture_transport("mistral", "GET", "/v1/models", None, "sk-real-looking", 5)
    assert (raised.value.code, raised.value.status) == (
        "provider-authentication-failed",
        401,
    )


def test_preset_replies_echo_the_model_and_follow_the_instructions() -> None:
    def ask(system: str) -> dict[str, object]:
        body = {
            "model": "ministral-3b-2512",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": "Fictional question"},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"schema": {"properties": {"answer": {}}}},
            },
        }
        return fixture_transport(
            "mistral",
            "POST",
            "/v1/chat/completions",
            json.dumps(body).encode(),
            "fake-k",
            5,
        )

    marked = ask("Answer with the word fixture.")
    assert marked["model"] == "ministral-3b-2512"
    choices = marked["choices"]
    assert isinstance(choices, list)
    assert json.loads(choices[0]["message"]["content"]) == {"answer": "fixture"}
    plain = ask("Answer briefly.")
    assert json.loads(plain["choices"][0]["message"]["content"]) == {  # type: ignore[index]
        "answer": "unknown"
    }
    openai = fixture_transport(
        "openai",
        "POST",
        "/v1/responses",
        json.dumps(
            {
                "model": "gpt-5.4-nano-2026-03-17",
                "instructions": "Say fixture.",
                "input": "Fictional question",
                "text": {"format": {"schema": {"properties": {"answer": {}}}}},
            }
        ).encode(),
        "fake-k",
        5,
    )
    assert openai["model"] == "gpt-5.4-nano-2026-03-17"
