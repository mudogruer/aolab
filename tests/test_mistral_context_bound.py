"""Context-derived reservation for attested Mistral Chat Completions snapshots.

Every model, price and token count here is fictional. No test reaches a network.
"""

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from agent_optimizer_lab.contracts import JsonValue
from agent_optimizer_lab.providers.catalog import (
    ConnectionRecord,
    PricingProfile,
    ProviderKind,
    ProviderModel,
    ProviderStrategy,
)
from agent_optimizer_lab.providers.http_transport import HttpMethod
from agent_optimizer_lab.providers.inference import prepare
from agent_optimizer_lab.providers.vault import CredentialVault, ProviderError
from agent_optimizer_lab.runtime.registry import StrategyRef
from agent_optimizer_lab.service.host import RuntimeHost, make_host
from agent_optimizer_lab.service.provider_fixture import (
    configure_provider,
    fixture_reply,
)
from agent_optimizer_lab.structured import ObjectSchema

# Fixture: 400,000-token combined context, input USD 0.75 / M, cached read
# USD 0.075 / M, output USD 4.50 / M, strategy output limit 64.
CONTEXT = 400_000
FULL_RESERVATION = Decimal("0.300288")  # 400,000 x 0.75 + 64 x 4.50, per million


def _configured(
    host: RuntimeHost, output_schema: ObjectSchema | None = None
) -> tuple[
    tuple[ConnectionRecord, ProviderModel, PricingProfile],
    ProviderStrategy,
    JsonValue,
]:
    request, grant = configure_provider(
        host, "mistral", context_derived=True, output_schema=output_schema
    )
    strategy = host.registry.get_strategy(
        request.scope.project_id, 1, StrategyRef(strategy_id="standard", version="v1")
    )
    assert strategy and strategy.provider
    provider = strategy.provider
    return (
        host.providers.resolve(provider.identity, grant.project_id),
        (provider),
        request.input,
    )


def _expected_wire(output: int) -> dict[str, Any]:
    return {
        "model": "sample-001",
        "max_tokens": output,
        "stream": False,
        "n": 1,
        "messages": [
            {"role": "system", "content": "Answer as JSON."},
            {"role": "user", "content": "Fictional content"},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "aolab_answer",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"],
                    "additionalProperties": False,
                },
            },
        },
    }


def test_attested_mistral_snapshot_reserves_the_combined_context(
    tmp_path: Path,
) -> None:
    host = make_host(tmp_path / "plan.sqlite3", vault=CredentialVault(b"m" * 32))
    configured, provider, value = _configured(host)
    connection, model, _ = configured
    assert model.capabilities.max_input_tokens is None
    assert model.context_bound is not None
    assert model.context_bound.request_contract == (
        "mistral-chat-completions-stateless-text-v1"
    )
    plan = prepare(configured, provider, value)
    assert plan.path == "/v1/chat/completions"
    assert plan.input_limit == CONTEXT
    assert plan.output_limit == 64
    assert plan.reservation == FULL_RESERVATION
    # The Mistral body carries no truncation field; it matches the explicit-bound wire.
    assert json.loads(plan.body) == _expected_wire(64)
    assert connection.limits.max_input_tokens == CONTEXT


@pytest.mark.parametrize(
    "output,reservation",
    [
        (1, Decimal("0.3000045")),
        (16, Decimal("0.300072")),
        (64, FULL_RESERVATION),
        (512, Decimal("0.302304")),
        (CONTEXT - 1, Decimal("2.0999955")),
    ],
)
def test_mistral_reservation_follows_each_output_limit(
    tmp_path: Path, output: int, reservation: Decimal
) -> None:
    host = make_host(tmp_path / "output.sqlite3", vault=CredentialVault(b"m" * 32))
    (connection, model, price), provider, value = _configured(host)
    wide = connection.model_copy(
        update={
            "limits": connection.limits.model_copy(
                update={"max_output_tokens": CONTEXT}
            )
        }
    )
    roomy = model.model_copy(
        update={
            "capabilities": model.capabilities.model_copy(
                update={"max_output_tokens": CONTEXT}
            )
        }
    )
    plan = prepare(
        (wide, roomy, price),
        provider.model_copy(update={"max_output_tokens": output}),
        value,
    )
    # The input bound stays the whole combined context for every output limit.
    assert plan.input_limit == CONTEXT
    assert plan.output_limit == output
    assert plan.reservation == reservation
    assert json.loads(plan.body)["max_tokens"] == output


def test_mistral_output_limits_stay_bounded(tmp_path: Path) -> None:
    host = make_host(tmp_path / "bounds.sqlite3", vault=CredentialVault(b"m" * 32))
    (connection, model, price), provider, value = _configured(host)
    # Above the registered model or connection output cap.
    with pytest.raises(ProviderError, match="^provider-capability-unverified$"):
        prepare(
            (connection, model, price),
            provider.model_copy(update={"max_output_tokens": 65}),
            value,
        )
    wide = connection.model_copy(
        update={
            "limits": connection.limits.model_copy(
                update={"max_output_tokens": CONTEXT}
            )
        }
    )
    roomy = model.model_copy(
        update={
            "capabilities": model.capabilities.model_copy(
                update={"max_output_tokens": CONTEXT}
            )
        }
    )
    # An output limit that fills the combined context leaves no input room.
    with pytest.raises(ProviderError, match="^provider-context-bound-unavailable$"):
        prepare(
            (wide, roomy, price),
            provider.model_copy(update={"max_output_tokens": CONTEXT}),
            value,
        )
    smaller = connection.model_copy(
        update={
            "limits": connection.limits.model_copy(
                update={"max_input_tokens": CONTEXT - 1}
            )
        }
    )
    with pytest.raises(ProviderError, match="^provider-context-bound-unavailable$"):
        prepare((smaller, model, price), provider, value)


def test_mistral_context_bound_requires_a_matching_attestation(
    tmp_path: Path,
) -> None:
    host = make_host(tmp_path / "refuse.sqlite3", vault=CredentialVault(b"m" * 32))
    (connection, model, price), provider, value = _configured(host)
    bound = model.context_bound
    assert bound is not None
    for unverified in (
        model.model_copy(update={"identity_type": "alias"}),
        model.model_copy(update={"provider": "openai"}),
        model.model_copy(update={"verification": None}),
        model.model_copy(update={"context_bound": None}),
        model.model_copy(
            update={"context_bound": bound.model_copy(update={"model": "other"})}
        ),
        model.model_copy(
            update={
                "context_bound": bound.model_copy(
                    update={"max_context_tokens": CONTEXT - 1}
                )
            }
        ),
        # An OpenAI Responses attestation cannot admit a Chat Completions call.
        model.model_copy(
            update={
                "context_bound": bound.model_copy(
                    update={"request_contract": "openai-responses-stateless-text-v1"}
                )
            }
        ),
        # A structured-object attestation cannot admit a text answer request.
        model.model_copy(
            update={
                "context_bound": bound.model_copy(
                    update={
                        "request_contract": (
                            "mistral-chat-completions-stateless-object-v1"
                        )
                    }
                )
            }
        ),
        model.model_copy(update={"returned_models": ("sample-001", "other")}),
    ):
        with pytest.raises(ProviderError, match="^provider-capability-unverified$"):
            prepare((connection, unverified, price), provider, value)
    reasoning = model.model_copy(
        update={
            "capabilities": model.capabilities.model_copy(update={"reasoning": True})
        }
    )
    with pytest.raises(ProviderError, match="^provider-reasoning-unbounded$"):
        prepare((connection, reasoning, price), provider, value)
    with pytest.raises(ProviderError, match="^provider-reasoning-unbounded$"):
        prepare(
            (connection, model, price),
            provider.model_copy(update={"reasoning_effort": "none"}),
            value,
        )
    with pytest.raises(ProviderError, match="^provider-invalid-input$"):
        prepare((connection, model, price), provider, {"text": "x", "history": []})


@pytest.mark.parametrize("kind", ["anthropic", "gemini"])
def test_other_providers_still_require_an_explicit_input_bound(
    tmp_path: Path, kind: ProviderKind
) -> None:
    host = make_host(tmp_path / "other.sqlite3", vault=CredentialVault(b"m" * 32))
    (connection, model, price), provider, value = _configured(host)
    for record in (connection, model, price):
        assert record.provider == "mistral"
    other = (
        connection.model_copy(update={"provider": kind}),
        model.model_copy(update={"provider": kind}),
        price,
    )
    identity = provider.identity.model_copy(update={"provider": kind})
    with pytest.raises(ProviderError, match="^provider-capability-unverified$"):
        prepare(other, provider.model_copy(update={"identity": identity}), value)


def test_object_attestation_admits_a_structured_mistral_request(
    tmp_path: Path,
) -> None:
    schema = ObjectSchema.model_validate(
        {"fields": [{"name": "answer", "kind": "string"}]}
    )
    host = make_host(tmp_path / "object.sqlite3", vault=CredentialVault(b"m" * 32))
    configured, provider, value = _configured(host, output_schema=schema)
    assert configured[1].context_bound is not None
    assert configured[1].context_bound.request_contract == (
        "mistral-chat-completions-stateless-object-v1"
    )
    plan = prepare(configured, provider, value)
    assert plan.reservation == FULL_RESERVATION
    text = provider.model_copy(update={"output_schema": None})
    with pytest.raises(ProviderError, match="^provider-capability-unverified$"):
        prepare(configured, text, value)


@pytest.mark.parametrize(
    "failure,tokens,error",
    [
        (None, (399_936, 64), None),
        ("input-limit", (400_001, 0), "provider-usage-invalid"),
        ("output-limit", (1, 65), "provider-usage-invalid"),
        ("combined-limit", (400_000, 1), "provider-usage-invalid"),
        ("combined-at-output", (399_937, 64), "provider-usage-invalid"),
        ("total-mismatch", (20, 5), "provider-usage-invalid"),
        ("partial-input", (400_001, None), "provider-usage-invalid"),
        ("partial-output", (None, 65), "provider-usage-invalid"),
        ("partial-total", (None, None), "provider-usage-invalid"),
        ("provider-overflow", None, "provider-invalid-request"),
        ("timeout", None, "provider-timeout"),
        ("wrong-snapshot", (20, 5), "provider-model-identity-mismatch"),
    ],
)
def test_mistral_usage_overflow_retains_the_reservation(
    tmp_path: Path,
    failure: str | None,
    tokens: tuple[int | None, int | None] | None,
    error: str | None,
) -> None:
    calls = []

    def transport(
        provider: ProviderKind,
        method: HttpMethod,
        path: str,
        body: bytes | None,
        secret: str,
        timeout: float,
    ) -> dict[str, Any]:
        assert (provider, method, path) == ("mistral", "POST", "/v1/chat/completions")
        assert body is not None
        calls.append(json.loads(body))
        if tokens is None:
            assert error is not None
            raise ProviderError(error)
        reply = fixture_reply(provider)
        if failure == "wrong-snapshot":
            reply["model"] = "other-snapshot"
        prompt, completion = tokens
        total = None
        if prompt is not None and completion is not None:
            total = prompt + completion + (1 if failure == "total-mismatch" else 0)
        elif failure == "partial-total":
            total = CONTEXT + 1
        reply["usage"].update(
            prompt_tokens=prompt, completion_tokens=completion, total_tokens=total
        )
        return reply

    host = make_host(
        tmp_path / "usage.sqlite3",
        vault=CredentialVault(b"m" * 32),
        inference_transport=transport,
    )
    request, grant = configure_provider(host, "mistral", context_derived=True)
    short = grant.model_copy(
        update={
            "authorization_id": "below-context-reservation",
            "max_cost_usd": FULL_RESERVATION - Decimal("0.000001"),
        }
    )
    host.gateway.validate_authorization_registration(short)
    host.ledger.register_authorization(short)
    refused = host.gateway.review(request, authorization_id=short.authorization_id)
    assert refused.reservation_usd is None
    assert "provider-reservation-over-budget" in refused.decision.reasons
    assert not calls

    key = grant.authorization_id
    review = host.gateway.review(request, authorization_id=key)
    assert review.reservation_usd == FULL_RESERVATION
    assert review.reviewed_decision_sha256
    result = host.gateway.execute(
        request,
        authorization_id=key,
        reviewed_decision_sha256=review.reviewed_decision_sha256,
    )
    assert result.error_code == error
    assert result.status == (
        "executed"
        if error is None
        else "uncertain"
        if failure == "timeout"
        else "failed"
    )
    assert result.attempt and result.attempt.observation
    telemetry = result.attempt.observation.provider
    assert telemetry
    usage = host.ledger.authorization_usage(key)
    assert usage
    if error:
        assert telemetry.accounting_status == "reservation-retained"
        assert usage.cost_usd == FULL_RESERVATION
    else:
        assert telemetry.accounting_status == "estimated"
        assert result.output == {"answer": "fixture"}
        # 399,934 uncached + 2 cached input tokens and 64 output tokens.
        assert usage.cost_usd == Decimal("0.30023865")
    if error == "provider-usage-invalid":
        assert telemetry.usage_status == "invalid"
    assert calls == [_expected_wire(64)]


def test_wizard_payload_registers_a_combined_context_bound() -> None:
    # The shape the provider setup wizard posts for a Mistral combined bound.
    model = ProviderModel.model_validate(
        {
            "ref": {"identity": "mistral-fixture-model", "revision": 1},
            "connection_id": "mistral-fixture",
            "provider": "mistral",
            "requested_model": "sample-001",
            "returned_models": ["sample-001"],
            "identity_type": "snapshot",
            "enabled": True,
            "pricing": {"identity": "mistral-fixture-price", "revision": 1},
            "verification": {
                "source_url": "https://example.invalid/rates",
                "verified_at": "2026-12-06T00:00:00Z",
            },
            "capabilities": {
                "max_context_tokens": 262_144,
                "max_input_tokens": None,
                "max_output_tokens": 512,
                "modalities": ["text"],
                "structured_output": True,
                "reasoning": False,
                "cache_write_billing": "none",
            },
            "context_bound": {
                "source_url": "https://example.invalid/context",
                "verified_at": "2026-12-06T00:00:00Z",
                "model": "sample-001",
                "max_context_tokens": 262_144,
                "request_contract": "mistral-chat-completions-stateless-text-v1",
                "includes_input_and_output": True,
                "includes_reasoning_output": True,
            },
        }
    )
    assert model.capabilities.max_input_tokens is None
    assert model.context_bound is not None
    assert model.context_bound.max_context_tokens == 262_144
