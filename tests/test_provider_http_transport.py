from __future__ import annotations

import errno
import ssl
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from agent_optimizer_lab.providers import http_transport as transport
from agent_optimizer_lab.providers.vault import CredentialVault, ProviderError
from agent_optimizer_lab.service.host import make_host
from test_provider_runtime import configure_provider

_HEADERS = b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\nConnection: close\r\n\r\n"
_BODY = b'{"ok":true}'


@dataclass
class _Clock:
    value: float = 0

    def __call__(self) -> float:
        return self.value


class _TLS:
    def __init__(
        self, clock: _Clock, fragments: list[tuple[float, bytes]], *, handshake: float
    ) -> None:
        self.clock = clock
        self.fragments = deque(fragments)
        self.handshake_at = handshake
        self.handshake_done = False
        self.handshake_error: OSError | None = None
        self.closed = False
        self.sent = bytearray()
        self.waits = []

    def __enter__(self) -> _TLS:
        return self

    def __exit__(self, *args: object) -> None:
        self.closed = True

    def do_handshake(self) -> None:
        if self.handshake_error is not None:
            raise self.handshake_error
        if self.clock.value < self.handshake_at:
            raise ssl.SSLWantReadError
        self.handshake_done = True

    def send(self, data: bytes) -> int:
        # Simulate repeated partial writes through the actual HTTP request code.
        size = min(17, len(data))
        self.sent.extend(data[:size])
        return size

    def recv_into(self, buffer: bytearray) -> int:
        if not self.fragments:
            return 0
        ready, fragment = self.fragments[0]
        if self.clock.value < ready:
            raise ssl.SSLWantReadError
        self.fragments.popleft()
        assert len(fragment) <= len(buffer)
        buffer[: len(fragment)] = fragment
        return len(fragment)

    def select(
        self,
        readers: list[_TLS],
        writers: list[_TLS],
        errors: list[_TLS],
        remaining: float,
    ) -> tuple[list[_TLS], list[_TLS], list[_TLS]]:
        assert readers == errors == [self] and not writers
        self.waits.append(remaining)
        ready = self.fragments[0][0] if self.handshake_done else self.handshake_at
        if ready >= self.clock.value + remaining:
            self.clock.value += remaining
            return [], [], []
        self.clock.value = ready
        return readers, [], []

    def wrap_socket(
        self, raw: object, *, server_hostname: str, do_handshake_on_connect: bool
    ) -> _TLS:
        assert server_hostname == "api.openai.com"
        assert not do_handshake_on_connect
        return self


def _simulate(
    monkeypatch: pytest.MonkeyPatch,
    fragments: list[tuple[float, bytes]],
    *,
    handshake: float = 0,
) -> _TLS:
    clock = _Clock()
    secure = _TLS(clock, fragments, handshake=handshake)
    monkeypatch.setattr(transport, "monotonic", clock)
    monkeypatch.setattr(transport, "_connect", lambda *args: nullcontext(object()))
    monkeypatch.setattr(transport.ssl, "create_default_context", lambda: secure)
    monkeypatch.setattr(transport.select, "select", secure.select)
    return secure


@pytest.mark.parametrize(
    "fragments",
    [
        [(1.1, _HEADERS + _BODY)],
        [(0.2, _HEADERS), (1.1, _BODY)],
        [(0.1, _HEADERS), (0.35, b'{"ok'), (0.7, b'":tr'), (1.1, b"ue}")],
        [(0.3, _HEADERS + _BODY)],
    ],
)
def test_one_deadline_bounds_headers_body_and_repeated_delivery(
    monkeypatch: pytest.MonkeyPatch,
    fragments: list[tuple[float, bytes]],
) -> None:
    handshake = 1.1 if fragments == [(0.3, _HEADERS + _BODY)] else 0.05
    secure = _simulate(monkeypatch, fragments, handshake=handshake)
    with pytest.raises(ProviderError, match="^provider-timeout$"):
        transport.https_request(
            "openai", "POST", "/v1/responses", b"{}", "fixture", 1.0
        )
    assert secure.clock.value == pytest.approx(1)
    assert secure.closed
    assert secure.sent.count(b"POST /v1/responses HTTP/1.1") == int(handshake < 1)


def test_normal_response_within_shared_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    secure = _simulate(monkeypatch, [(0.35, _HEADERS), (0.65, _BODY)], handshake=0.2)
    assert transport.https_request(
        "openai", "GET", "/v1/models", None, "fixture", 1.0
    ) == {"ok": True}
    assert secure.clock.value == pytest.approx(0.65)
    assert secure.waits == pytest.approx([1, 0.8, 0.65])
    assert secure.closed
    assert bytes(secure.sent).startswith(b"GET /v1/models HTTP/1.1\r\n")


def test_tls_failure_is_sanitized_and_closes_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secure = _simulate(monkeypatch, [])
    secure.handshake_error = ssl.SSLCertVerificationError("synthetic private detail")
    with pytest.raises(ProviderError, match="^provider-network-failure$"):
        transport.https_request("openai", "GET", "/v1/models", None, "fixture", 1)
    assert secure.closed and not secure.sent


@pytest.mark.parametrize("late", [False, True])
def test_dns_failure_or_overrun_starts_no_socket(
    monkeypatch: pytest.MonkeyPatch,
    *,
    late: bool,
) -> None:
    clock = _Clock()

    def resolve(*args: object, **kwargs: object) -> Any:
        if late:
            clock.value = 2
        raise OSError("synthetic DNS detail")

    def no_socket(*args: object, **kwargs: object) -> Any:
        pytest.fail("DNS failure must not start TCP")

    monkeypatch.setattr(transport, "monotonic", clock)
    monkeypatch.setattr(transport.socket, "getaddrinfo", resolve)
    monkeypatch.setattr(transport.socket, "socket", no_socket)
    error = "provider-timeout" if late else "provider-network-failure"
    with pytest.raises(ProviderError, match=f"^{error}$"):
        transport.https_request("openai", "GET", "/v1/models", None, "fixture", 1)


def test_connection_wait_shares_deadline_and_fallback_closes_failed_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()
    created = []

    class ConnectSocket:
        def __init__(self, *args: object) -> None:
            self.closed = False
            created.append(self)

        def setblocking(self, blocking: bool) -> None:
            assert not blocking

        def connect_ex(self, address: tuple[str, int]) -> int:
            clock.value += 0.1
            if address[0] == "first":
                return errno.ECONNREFUSED
            return errno.EINPROGRESS

        def close(self) -> None:
            self.closed = True

    def wait(
        readers: list[ConnectSocket],
        writers: list[ConnectSocket],
        errors: list[ConnectSocket],
        remaining: float,
    ) -> tuple[list[ConnectSocket], list[ConnectSocket], list[ConnectSocket]]:
        assert not readers and writers == errors == [created[-1]]
        assert remaining == pytest.approx(0.8)
        clock.value += remaining
        return [], [], []

    monkeypatch.setattr(transport, "monotonic", clock)
    monkeypatch.setattr(
        transport.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (2, 1, 6, "", ("first", 443)),
            (2, 1, 6, "", ("second", 443)),
        ],
    )
    monkeypatch.setattr(transport.socket, "socket", ConnectSocket)
    monkeypatch.setattr(transport.select, "select", wait)
    with pytest.raises(ProviderError, match="^provider-timeout$"):
        transport.https_request("openai", "GET", "/v1/models", None, "fixture", 1)
    assert len(created) == 2 and all(sock.closed for sock in created)


def test_transport_deadline_retains_reservation_and_replay_does_not_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secure = _simulate(monkeypatch, [(121, _HEADERS + _BODY)])
    host = make_host(
        tmp_path / "runtime.sqlite3",
        vault=CredentialVault(b"d" * 32),
        inference_transport=transport.https_request,
    )
    request, grant = configure_provider(host, "openai")
    review = host.gateway.review(request, authorization_id=grant.authorization_id)
    result = host.gateway.execute(
        request,
        authorization_id=grant.authorization_id,
        reviewed_decision_sha256=review.reviewed_decision_sha256,
    )
    assert secure.closed
    assert result.status == "uncertain" and result.error_code == "provider-timeout"
    usage = host.ledger.authorization_usage(grant.authorization_id)
    assert usage is not None and usage.cost_usd == review.reservation_usd
    replay = host.gateway.execute(
        request,
        authorization_id=grant.authorization_id,
        reviewed_decision_sha256=review.reviewed_decision_sha256,
    )
    assert replay.status == "replayed"
    assert secure.sent.count(b"POST /v1/responses HTTP/1.1") == 1


def test_ipv6_socket_constructor_failure_falls_back_to_ipv4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connect = transport._connect
    secure = _simulate(monkeypatch, [(0.6, _HEADERS + _BODY)])
    families = []
    raw_closed = False

    class IPv4Socket:
        def __enter__(self) -> IPv4Socket:
            return self

        def __exit__(self, *args: object) -> None:
            nonlocal raw_closed
            raw_closed = True

        def setblocking(self, blocking: bool) -> None:
            assert not blocking

        def connect_ex(self, address: tuple[str, int]) -> int:
            assert address == ("127.0.0.1", 443)
            secure.clock.value += 0.1
            return 0

    def socket_for(family: int, *args: object) -> IPv4Socket:
        families.append(family)
        if family == transport.socket.AF_INET6:
            secure.clock.value += 0.25
            raise OSError(errno.EAFNOSUPPORT, "synthetic unsupported family")
        return IPv4Socket()

    monkeypatch.setattr(transport, "_connect", connect)
    monkeypatch.setattr(
        transport.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (transport.socket.AF_INET6, 1, 6, "", ("::1", 443, 0, 0)),
            (transport.socket.AF_INET, 1, 6, "", ("127.0.0.1", 443)),
        ],
    )
    monkeypatch.setattr(transport.socket, "socket", socket_for)
    assert transport.https_request(
        "openai", "POST", "/v1/responses", b"{}", "fixture", 1
    ) == {"ok": True}
    assert families == [transport.socket.AF_INET6, transport.socket.AF_INET]
    assert secure.waits == pytest.approx([0.65])
    assert raw_closed and secure.closed
    assert secure.sent.count(b"POST /v1/responses HTTP/1.1") == 1
