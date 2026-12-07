"""Direct, single-attempt HTTPS transport for registered providers."""

import errno
import http.client
import io
import json
import re
import select
import socket
import ssl
from collections.abc import Callable
from functools import partial
from time import monotonic
from typing import Any, Literal, cast
from urllib.parse import urlsplit

from agent_optimizer_lab.providers.catalog import ProviderKind
from agent_optimizer_lab.providers.vault import ProviderError

type HttpMethod = Literal["GET", "POST"]
type ProviderTransport = Callable[
    [ProviderKind, HttpMethod, str, bytes | None, str, float], dict[str, Any]
]

PROVIDER_HOSTS: dict[ProviderKind, str] = {
    "openai": "api.openai.com",
    "anthropic": "api.anthropic.com",
    "gemini": "generativelanguage.googleapis.com",
    "mistral": "api.mistral.ai",
}
_MAX_RESPONSE = 2_097_152
_STATUS_ERRORS = {
    400: "provider-invalid-request",
    401: "provider-authentication-failed",
    402: "provider-billing-rejected",
    403: "provider-permission-denied",
    404: "provider-model-unavailable",
    408: "provider-timeout",
    413: "provider-request-too-large",
    422: "provider-invalid-request",
    429: "provider-rate-limited",
}
# Documented provider identifiers for an account without usable credit.
_BILLING_CODES = frozenset({"insufficient_quota"})
_SAFE_CODE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_MAX_ERROR_BODY = 16_384


def _status_code(status: int) -> str:
    if 500 <= status < 600:
        return "provider-service-failure"
    return _STATUS_ERRORS.get(status, "provider-http-failure")


def provider_error_code(body: bytes) -> str | None:
    """Return a provider error identifier, never its message.

    Only ``code``, ``type`` and ``status`` identifiers are read, and only when
    they match a short identifier pattern. Anything else is discarded.
    """
    try:
        data = decode_object(body)
    except ProviderError:
        return None
    error = data.get("error")
    nested = error if isinstance(error, dict) else {}
    values = (
        nested.get("code"),
        nested.get("type"),
        nested.get("status"),
        data.get("code"),
        data.get("type"),
    )
    # Prefer descriptive identifiers; fall back to a numeric provider code.
    for value in values:
        if (
            isinstance(value, str)
            and not value.isdigit()
            and _SAFE_CODE.fullmatch(value)
        ):
            return value
    for value in values:
        if type(value) is int and 0 <= value < 1_000_000:
            return str(value)
        if isinstance(value, str) and value.isdigit() and len(value) <= 6:
            return value
    return None


def _headers(provider: ProviderKind, key: str) -> dict[str, str]:
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    if provider == "anthropic":
        headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
    elif provider == "gemini":
        headers["x-goog-api-key"] = key
    else:
        headers["Authorization"] = "Bearer " + key
    return headers


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate JSON keys")
    return result


def _reject_nonfinite(value: str) -> None:
    raise ValueError("invalid numeric constant")


def decode_object(value: bytes | str) -> dict[str, Any]:
    try:
        data = json.loads(
            value, object_pairs_hook=_unique, parse_constant=_reject_nonfinite
        )
    except (ValueError, UnicodeError, RecursionError):
        raise ProviderError("provider-invalid-response") from None
    if not isinstance(data, dict):
        raise ProviderError("provider-invalid-response")
    return data


class _Deadline:
    def __init__(self, timeout: float) -> None:
        self._end = monotonic() + timeout

    def remaining(self) -> float:
        remaining = self._end - monotonic()
        if remaining <= 0:
            raise TimeoutError
        return remaining

    def wait(self, sock: socket.socket, *, read: bool) -> None:
        readers, writers, exceptions = select.select(
            [sock] if read else [],
            [] if read else [sock],
            [sock],
            self.remaining(),
        )
        self.remaining()
        if not (readers or writers or exceptions):
            raise TimeoutError

    def tls_io[T](self, sock: ssl.SSLSocket, operation: Callable[[], T]) -> T:
        while True:
            self.remaining()
            try:
                result = operation()
            except ssl.SSLWantReadError:
                self.wait(sock, read=True)
            except ssl.SSLWantWriteError:
                self.wait(sock, read=False)
            else:
                self.remaining()
                return result


_CONNECT_PENDING = {
    errno.EINPROGRESS,
    errno.EWOULDBLOCK,
    errno.EALREADY,
    errno.EINTR,
    getattr(errno, "WSAEWOULDBLOCK", errno.EWOULDBLOCK),
}


def _connect(host: str, deadline: _Deadline) -> socket.socket:
    # System DNS is synchronous. If it overruns, no TCP or HTTPS is started.
    deadline.remaining()
    try:
        addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    finally:
        deadline.remaining()
    for family, kind, proto, _, address in addresses:
        deadline.remaining()
        sock = None
        try:
            sock = socket.socket(family, kind, proto)
            sock.setblocking(False)
            status = sock.connect_ex(address)
            if status in _CONNECT_PENDING:
                deadline.wait(sock, read=False)
                status = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
            if status:
                raise OSError(status, "connect failed")
            deadline.remaining()
        except TimeoutError:
            if sock is not None:
                sock.close()
            raise
        except OSError:
            if sock is not None:
                sock.close()
        else:
            return sock
    deadline.remaining()
    raise OSError("no usable provider address")


class _DeadlineReader(io.RawIOBase):
    def __init__(self, sock: ssl.SSLSocket, deadline: _Deadline) -> None:
        super().__init__()
        self._sock = sock
        self._deadline = deadline

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        return self._deadline.tls_io(self._sock, lambda: self._sock.recv_into(buffer))


class _DeadlineWire:
    """Socket operations used by http.client; the outer call owns the socket."""

    def __init__(self, sock: ssl.SSLSocket, deadline: _Deadline) -> None:
        self._sock = sock
        self._deadline = deadline

    def sendall(self, data: bytes) -> None:
        pending = memoryview(data)
        while pending:
            sent = self._deadline.tls_io(self._sock, partial(self._sock.send, pending))
            if not sent:
                raise OSError("provider connection closed while sending")
            pending = pending[sent:]

    def makefile(self, mode: str) -> io.BufferedReader:
        if mode != "rb":
            raise ValueError("provider HTTP reader must be binary")
        return io.BufferedReader(_DeadlineReader(self._sock, self._deadline))

    def close(self) -> None:
        # HTTPConnection may close its reference before the response body is read.
        # The enclosing socket context releases the descriptor after body parsing.
        pass


def https_request(
    provider: ProviderKind,
    method: HttpMethod,
    path: str,
    body: bytes | None,
    key: str,
    timeout: float,
) -> dict[str, Any]:
    """Use fixed HTTPS destinations and a single elapsed-time budget."""
    if (
        not path.startswith("/")
        or path.startswith("//")
        or "\\" in path
        or urlsplit(path).netloc
        or urlsplit(path).fragment
        or not 0 < timeout <= 120
    ):
        raise ProviderError("provider-endpoint-invalid")
    deadline = _Deadline(timeout)
    host = PROVIDER_HOSTS[provider]
    try:
        context = ssl.create_default_context()
        deadline.remaining()
        with (
            _connect(host, deadline) as raw,
            context.wrap_socket(
                raw, server_hostname=host, do_handshake_on_connect=False
            ) as secure,
        ):
            deadline.tls_io(secure, secure.do_handshake)
            connection = http.client.HTTPSConnection(host, context=context)
            connection.auto_open = 0
            connection.sock = cast(socket.socket, _DeadlineWire(secure, deadline))
            try:
                connection.request(
                    method, path, body=body, headers=_headers(provider, key)
                )
                with connection.getresponse() as response:
                    deadline.remaining()
                    if 300 <= response.status < 400:
                        raise ProviderError(
                            "provider-redirect-refused", status=response.status
                        )
                    if not 200 <= response.status < 300:
                        try:
                            detail = provider_error_code(response.read(_MAX_ERROR_BODY))
                        except (OSError, http.client.HTTPException, TimeoutError):
                            detail = None
                        code = _status_code(response.status)
                        if detail in _BILLING_CODES:
                            code = "provider-billing-rejected"
                        raise ProviderError(code, status=response.status, detail=detail)
                    data = response.read(_MAX_RESPONSE + 1)
                    deadline.remaining()
                    if len(data) > _MAX_RESPONSE:
                        raise ProviderError("provider-response-too-large")
                    return decode_object(data)
            finally:
                connection.close()
    except TimeoutError:
        raise ProviderError("provider-timeout") from None
    except (OSError, http.client.HTTPException):
        raise ProviderError("provider-network-failure") from None
