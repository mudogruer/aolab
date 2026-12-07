"""Provider HTTP error classification, redaction and accounting.

Responses are simulated in memory with fictional bodies. No test reaches a
network.
"""

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from agent_optimizer_lab.providers import http_transport as transport
from agent_optimizer_lab.providers.http_transport import HttpMethod
from agent_optimizer_lab.providers.vault import CredentialVault, ProviderError
from agent_optimizer_lab.service.host import make_host
from agent_optimizer_lab.service.provider_fixture import configure_provider
from test_provider_http_transport import _simulate


def _response(status: int, reason: str, body: bytes) -> bytes:
    return (
        f"HTTP/1.1 {status} {reason}\r\nContent-Length: {len(body)}\r\n"
        "Connection: close\r\n\r\n"
    ).encode() + body


def _request(monkeypatch: pytest.MonkeyPatch, raw: bytes) -> ProviderError:
    _simulate(monkeypatch, [(0.1, raw)])
    with pytest.raises(ProviderError) as caught:
        transport.https_request(
            "openai", "POST", "/v1/responses", b"{}", "fixture", 1.0
        )
    return caught.value


@pytest.mark.parametrize(
    "status,reason,body,code,detail",
    [
        (
            402,
            "Payment Required",
            b'{"object":"error","type":"payment_required","message":"x"}',
            "provider-billing-rejected",
            "payment_required",
        ),
        (
            429,
            "Too Many Requests",
            b'{"error":{"code":"insufficient_quota","message":"Top up."}}',
            "provider-billing-rejected",
            "insufficient_quota",
        ),
        (
            429,
            "Too Many Requests",
            b'{"error":{"code":"rate_limit_exceeded"}}',
            "provider-rate-limited",
            "rate_limit_exceeded",
        ),
        (
            422,
            "Unprocessable Entity",
            b'{"object":"error","type":"invalid_request_error","code":3051}',
            "provider-invalid-request",
            "invalid_request_error",
        ),
        (413, "Payload Too Large", b"", "provider-request-too-large", None),
        (
            500,
            "Internal Server Error",
            b"<html>oops</html>",
            "provider-service-failure",
            None,
        ),
        (
            503,
            "Service Unavailable",
            b'{"error":{"status":"UNAVAILABLE"}}',
            "provider-service-failure",
            "UNAVAILABLE",
        ),
        (418, "Teapot", b"{}", "provider-http-failure", None),
        (
            401,
            "Unauthorized",
            b'{"detail":"x"}',
            "provider-authentication-failed",
            None,
        ),
    ],
)
def test_statuses_map_to_actionable_codes(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    reason: str,
    body: bytes,
    code: str,
    detail: str | None,
) -> None:
    error = _request(monkeypatch, _response(status, reason, body))
    assert error.code == code
    assert error.status == status
    assert error.detail == detail


@pytest.mark.parametrize(
    "body",
    [
        # Messages, unsafe identifiers and oversized values are never kept.
        b'{"error":{"message":"key sk-fictional-secret is invalid"}}',
        b'{"error":{"code":"has spaces in it"}}',
        b'{"error":{"code":"' + b"x" * 80 + b'"}}',
        b'{"error":"plain text message"}',
        b"not json",
        b'{"error":{"code":"-leading-dash"}}',
    ],
)
def test_error_bodies_never_leak_messages(
    monkeypatch: pytest.MonkeyPatch, body: bytes
) -> None:
    error = _request(monkeypatch, _response(400, "Bad Request", body))
    assert error.code == "provider-invalid-request"
    assert error.detail is None
    assert "fictional-secret" not in str(error)


def test_redirect_keeps_its_status(monkeypatch: pytest.MonkeyPatch) -> None:
    error = _request(monkeypatch, _response(307, "Temporary Redirect", b""))
    assert error.code == "provider-redirect-refused"
    assert error.status == 307


@pytest.mark.parametrize(
    "error,status,detail,result_status,recorded_detail",
    [
        # A definitive rejection: failed, not uncertain.
        (
            "provider-billing-rejected",
            402,
            "payment_required",
            "failed",
            "payment_required",
        ),
        # A server failure may have been processed: uncertain, never retried.
        ("provider-service-failure", 503, None, "uncertain", None),
        ("provider-http-failure", 418, None, "uncertain", None),
        # A detail equal to the credential is dropped.
        (
            "provider-invalid-request",
            400,
            "fake-key-provider-fixture",
            "failed",
            None,
        ),
    ],
)
def test_classified_errors_keep_conservative_accounting(
    tmp_path: Path,
    error: str,
    status: int,
    detail: str | None,
    result_status: str,
    recorded_detail: str | None,
) -> None:
    calls = []

    def failing(
        provider: Any,
        method: HttpMethod,
        path: str,
        body: bytes | None,
        secret: str,
        timeout: float,
    ) -> dict[str, Any]:
        calls.append(json.loads(body or b"{}"))
        raise ProviderError(error, status=status, detail=detail)

    host = make_host(
        tmp_path / "errors.sqlite3",
        vault=CredentialVault(b"e" * 32),
        inference_transport=failing,
    )
    request, grant = configure_provider(host, "mistral")
    review = host.gateway.review(request, authorization_id=grant.authorization_id)
    assert review.reservation_usd is not None and review.reviewed_decision_sha256
    result = host.gateway.execute(
        request,
        authorization_id=grant.authorization_id,
        reviewed_decision_sha256=review.reviewed_decision_sha256,
    )
    assert result.status == result_status
    assert result.error_code == error
    assert result.attempt and result.attempt.observation
    telemetry = result.attempt.observation.provider
    assert telemetry is not None
    assert telemetry.error_code == error
    assert telemetry.http_status == status
    assert telemetry.provider_error_code == recorded_detail
    # Unknown usage keeps the full reservation in every case.
    assert telemetry.accounting_status == "reservation-retained"
    usage = host.ledger.authorization_usage(grant.authorization_id)
    assert usage and usage.cost_usd == review.reservation_usd > Decimal(0)
    assert len(calls) == 1
    receipt = json.dumps(result.attempt.model_dump(mode="json"))
    assert "fake-key-provider-fixture" not in receipt
