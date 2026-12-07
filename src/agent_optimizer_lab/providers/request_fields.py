"""Shared request serialization for supported provider API operations."""

from typing import Any


def responses_fields(
    model: str,
    prompt: str,
    *,
    max_output_tokens: int | None,
    reasoning_effort: str | None,
    service_tier: str | None,
    text_format: dict[str, object] | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "input": prompt,
        "store": False,
        "stream": False,
        "tools": [],
    }
    if max_output_tokens is not None:
        payload["max_output_tokens"] = max_output_tokens
    if reasoning_effort is not None:
        payload["reasoning"] = {"effort": reasoning_effort}
    if service_tier is not None:
        payload["service_tier"] = service_tier
    if text_format is not None:
        payload["text"] = {"format": text_format}
    return payload


def messages_fields(
    model: str,
    text: str,
    *,
    max_tokens: int,
    system: str | None,
    output_schema: object,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": text}],
        "thinking": {"type": "disabled"},
        "stream": False,
        "service_tier": "standard_only",
        "inference_geo": "global",
    }
    if system is not None:
        payload["system"] = system
    if output_schema is not None:
        payload["output_config"] = {
            "format": {"type": "json_schema", "schema": output_schema}
        }
    return payload
