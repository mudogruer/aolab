"""Pinned HTTPS GET for a known-URL acquisition or a later experiment.

The benchmark constructor stays disabled. Acquisition can build the same
pinned path only when its command passes ``acquire=True``. Direct
construction of the system resolver or socket connector raises before any
lookup. Tests inject the resolver, connector, stream, and clock, so they do
not open a socket.

DNS runs in a child process. The parent joins that process for the time still
left on the deadline and terminates it if it is still alive. That bounds the
lookup the parent is willing to wait for. Starting the child is itself a
blocking call and is not claimed to be interruptible. Socket connect, TLS
handshake, request write, and each response read set the socket timeout to
the time still left before that call. The operating system then interrupts
that socket call. Checking the clock after a call returns does not make the
call that already blocked interruptible.

The connector receives an address that already passed the public-destination
check. It must not resolve the hostname again. TLS hostname verification and
SNI stay with the connector.
"""

import multiprocessing
import os
import socket
import ssl
import time
import zlib
from collections.abc import Callable, Mapping
from gzip import BadGzipFile, GzipFile
from io import BytesIO
from multiprocessing.connection import Connection
from typing import Protocol
from urllib.parse import urlsplit

from agent_optimizer_lab.tools.contract import ToolError
from agent_optimizer_lab.tools.execute import MAX_RESPONSE_BYTES, HttpResponse
from agent_optimizer_lab.tools.policy import require_public_destination

_HEADER_LIMIT = 8192
_CHUNK = 4096
ACQUISITION_RAW_LIMIT = 1_048_576
ACQUISITION_DECODED_LIMIT = 2_097_152
_RAW_LIMIT_REASON = "raw response exceeds the limit"
_DECODED_LIMIT_REASON = "decoded response exceeds the limit"
_AUTHORIZED_CONSTRUCTION = False


def external_io_blocked() -> bool:
    """True while pytest has isolated the process from live IO.

    Production commands do not set either variable. The test suite sets
    ``AOLAB_TEST_ISOLATION``. Pytest also sets ``PYTEST_CURRENT_TEST``.
    """
    return os.environ.get("AOLAB_TEST_ISOLATION") == "1" or (
        os.environ.get("PYTEST_CURRENT_TEST") is not None
    )


def _refuse_external_io() -> None:
    if external_io_blocked():
        raise ToolError("external network access is blocked during tests")


class ByteStream(Protocol):
    """One pinned connection. ``write`` sends the request."""

    def read(self, amount: int) -> bytes:
        """Return the next response bytes, or empty at EOF."""
        ...

    def write(self, data: bytes) -> None:
        """Send request bytes. There is no retry."""
        ...

    def close(self) -> None:
        """Release the connection."""
        ...


class Resolver(Protocol):
    """One DNS lookup. The result is checked before any connection."""

    def resolve(self, hostname: str, *, timeout_seconds: float) -> tuple[str, ...]:
        """Return the addresses for one hostname within the remaining time."""
        ...


class Connector(Protocol):
    """Connect to an already validated address and verify the certificate."""

    def connect(
        self,
        *,
        ip: str,
        hostname: str,
        port: int,
        timeout_seconds: float,
        refresh: Callable[[], float],
    ) -> ByteStream:
        """Open one TLS stream. ``hostname`` is the SNI and verification name."""
        ...


class _PinnedAddressResolver:
    """Repeat addresses that were resolved after authorization."""

    def __init__(self, addresses: Mapping[str, tuple[str, ...]]) -> None:
        self._addresses = {host: tuple(values) for host, values in addresses.items()}

    def resolve(self, hostname: str, *, timeout_seconds: float) -> tuple[str, ...]:
        del timeout_seconds
        found = self._addresses.get(hostname)
        if not found:
            raise ToolError("dns lookup failed")
        return found


class PinnedHttpsTransport:
    """One GET. Redirects, proxies, cookies, and credentials are not used."""

    performs_network_io = True

    def __init__(
        self,
        *,
        resolver: Resolver,
        connector: Connector,
        clock: Callable[[], float],
        raw_limit: int = MAX_RESPONSE_BYTES,
        decoded_limit: int = MAX_RESPONSE_BYTES,
    ) -> None:
        if raw_limit < 1 or decoded_limit < 1:
            raise ValueError("response limits must be positive")
        self._resolver = resolver
        self._connector = connector
        self._clock = clock
        self._raw_limit = raw_limit
        self._decoded_limit = decoded_limit

    def pin_addresses(self, addresses: Mapping[str, tuple[str, ...]]) -> None:
        """Use one authorized resolution for later fetches of those hosts."""
        self._resolver = _PinnedAddressResolver(addresses)

    def get(self, *, url: str, timeout_seconds: float) -> HttpResponse:
        """Fetch one exact URL, or raise before returning an unsafe body."""
        if timeout_seconds <= 0:
            raise TimeoutError
        started = self._clock()
        deadline = started + timeout_seconds

        def remaining() -> float:
            return _remaining(deadline, self._clock)

        host, addresses = _destinations(url, self._resolver, remaining())
        require_public_destination(url, addresses)
        stream: ByteStream | None = None
        try:
            stream = self._connector.connect(
                ip=addresses[0],
                hostname=host,
                port=443,
                timeout_seconds=remaining(),
                refresh=remaining,
            )
            stream.write(_request_bytes(url, host))
            status, content_type, encoding, headers, raw_body = _read_message(
                stream, deadline, self._clock, self._raw_limit
            )
        except TimeoutError:
            raise
        except ssl.SSLError as exc:
            raise ToolError("tls verification failed") from exc
        finally:
            if stream is not None:
                stream.close()
        body = raw_body
        if encoding == "gzip":
            body = _gunzip(raw_body, self._decoded_limit)
        elif encoding not in (None, "identity"):
            raise ToolError("unsupported content encoding")
        if len(raw_body) > self._raw_limit:
            raise ToolError(_RAW_LIMIT_REASON)
        if len(body) > self._decoded_limit:
            raise ToolError(_DECODED_LIMIT_REASON)
        return HttpResponse(
            status=status,
            content_type=content_type,
            body=body,
            raw_body=raw_body,
            content_encoding="identity" if encoding is None else encoding,
            headers=headers,
            duration_ms=max(0.0, (self._clock() - started) * 1000),
        )


def make_live_transport() -> PinnedHttpsTransport:
    """Refuse a benchmark connection. Acquisition has its own constructor."""
    raise ToolError("live http transport is disabled")


def make_public_transport(*, authorized: bool) -> PinnedHttpsTransport:
    """Build the experimental-limit transport only after explicit authorization.

    The generic tool cap stays ``MAX_RESPONSE_BYTES``. This constructor does
    not fetch a URL. Calling ``get`` is a network request and stays outside
    the unauthorized path.
    """
    if authorized is not True:
        raise ToolError("H004 public retrieval is not authorized")
    global _AUTHORIZED_CONSTRUCTION
    _AUTHORIZED_CONSTRUCTION = True
    try:
        return PinnedHttpsTransport(
            resolver=_SystemResolver(),
            connector=_SocketConnector(),
            clock=time.monotonic,
            raw_limit=ACQUISITION_RAW_LIMIT,
            decoded_limit=ACQUISITION_DECODED_LIMIT,
        )
    finally:
        _AUTHORIZED_CONSTRUCTION = False


def make_acquisition_transport(*, acquire: bool) -> PinnedHttpsTransport:
    """Build the pinned path only for an explicit acquisition command."""
    if acquire is not True:
        raise ToolError("public source acquisition is dry-run only")
    global _AUTHORIZED_CONSTRUCTION
    _AUTHORIZED_CONSTRUCTION = True
    try:
        return PinnedHttpsTransport(
            resolver=_SystemResolver(),
            connector=_SocketConnector(),
            clock=time.monotonic,
            raw_limit=ACQUISITION_RAW_LIMIT,
            decoded_limit=ACQUISITION_DECODED_LIMIT,
        )
    finally:
        _AUTHORIZED_CONSTRUCTION = False


def run_bounded(
    target: Callable[..., object],
    args: tuple[object, ...],
    timeout_seconds: float,
) -> object:
    """Run ``target`` in a child and stop waiting when the deadline expires.

    ``Process.start`` can block before the join begins. This function does not
    claim that startup is interruptible. After startup, ``join`` waits only
    for the time still left, and a live child is terminated.
    """
    if timeout_seconds <= 0:
        raise TimeoutError
    started = time.monotonic()
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(
        target=_bounded_entry,
        args=(target, args, child),
    )
    process.start()
    child.close()
    payload: object = None
    try:
        left = timeout_seconds - (time.monotonic() - started)
        if left <= 0:
            raise TimeoutError
        process.join(left)
        if process.is_alive():
            raise TimeoutError
        if process.exitcode not in (0, None):
            raise ToolError("dns lookup failed")
        if not parent.poll(0.2):
            raise ToolError("dns lookup failed")
        payload = parent.recv()
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)
        parent.close()
    if not isinstance(payload, tuple) or len(payload) != 2 or payload[0] != "ok":
        raise ToolError("dns lookup failed")
    return payload[1]


def _bounded_entry(
    target: Callable[..., object],
    args: tuple[object, ...],
    connection: Connection,
) -> None:
    try:
        connection.send(("ok", target(*args)))
    except Exception:
        try:
            connection.send(("error", "failed"))
        except Exception:
            return
    finally:
        connection.close()


def _lookup_addresses(hostname: str) -> tuple[str, ...]:
    _refuse_external_io()
    infos = socket.getaddrinfo(hostname, 443, type=socket.SOCK_STREAM)
    addresses: list[str] = []
    for info in infos:
        sockaddr = info[4]
        ip = sockaddr[0]
        if isinstance(ip, str) and ip not in addresses:
            addresses.append(ip)
    return tuple(addresses)


def _require_authorized_construction() -> None:
    if not _AUTHORIZED_CONSTRUCTION:
        raise ToolError("live http transport is disabled")


class _SystemResolver:
    def __init__(self) -> None:
        _require_authorized_construction()

    def resolve(self, hostname: str, *, timeout_seconds: float) -> tuple[str, ...]:
        _refuse_external_io()
        found = run_bounded(_lookup_addresses, (hostname,), timeout_seconds)
        if not isinstance(found, tuple):
            raise ToolError("dns lookup failed")
        addresses = tuple(item for item in found if isinstance(item, str))
        if len(addresses) != len(found):
            raise ToolError("dns lookup failed")
        return addresses


class _SocketConnector:
    def __init__(self) -> None:
        _require_authorized_construction()

    def connect(
        self,
        *,
        ip: str,
        hostname: str,
        port: int,
        timeout_seconds: float,
        refresh: Callable[[], float],
    ) -> ByteStream:
        _refuse_external_io()
        if timeout_seconds <= 0:
            raise TimeoutError
        raw = socket.create_connection((ip, port), timeout=timeout_seconds)
        context = ssl.create_default_context()
        context.check_hostname = True
        context.verify_mode = ssl.CERT_REQUIRED
        try:
            raw.settimeout(refresh())
            secured = context.wrap_socket(raw, server_hostname=hostname)
        except Exception:
            raw.close()
            raise
        return _SocketStream(secured, refresh)


class _SocketStream:
    def __init__(self, sock: ssl.SSLSocket, refresh: Callable[[], float]) -> None:
        self._sock = sock
        self._refresh = refresh

    def read(self, amount: int) -> bytes:
        self._arm()
        return self._sock.recv(amount)

    def write(self, data: bytes) -> None:
        self._arm()
        self._sock.sendall(data)

    def close(self) -> None:
        self._sock.close()

    def _arm(self) -> None:
        self._sock.settimeout(self._refresh())


def _destinations(
    url: str,
    resolver: Resolver,
    timeout_seconds: float,
) -> tuple[str, tuple[str, ...]]:
    parts = urlsplit(url)
    host = parts.hostname
    if host is None or host.strip() == "":
        raise ToolError("url host is missing")
    literal = _literal(host)
    if literal is not None:
        return host, (literal,)
    return host, tuple(resolver.resolve(host, timeout_seconds=timeout_seconds))


def _literal(host: str) -> str | None:
    try:
        socket.inet_pton(socket.AF_INET, host)
    except OSError:
        try:
            socket.inet_pton(socket.AF_INET6, host)
        except OSError:
            return None
    return host


def _request_bytes(url: str, host: str) -> bytes:
    path = urlsplit(url).path or "/"
    query = urlsplit(url).query
    target = path if query == "" else f"{path}?{query}"
    header_host = f"[{host}]" if ":" in host else host
    message = (
        f"GET {target} HTTP/1.1\r\n"
        f"Host: {header_host}\r\n"
        "User-Agent: agent-optimizer-lab\r\n"
        "Accept: text/html, text/plain, application/xhtml+xml\r\n"
        "Accept-Encoding: gzip, identity\r\n"
        "Connection: close\r\n"
        "\r\n"
    )
    return message.encode("ascii")


def _read_message(
    stream: ByteStream,
    deadline: float,
    clock: Callable[[], float],
    raw_limit: int,
) -> tuple[int, str, str | None, dict[str, str], bytes]:
    raw_header = _read_until(stream, b"\r\n\r\n", _HEADER_LIMIT, deadline, clock)
    split_at = raw_header.find(b"\r\n\r\n")
    if split_at < 0:
        raise ToolError("response header is incomplete")
    header = raw_header[:split_at].decode("latin-1", errors="replace")
    leftover = raw_header[split_at + 4 :]
    lines = header.split("\r\n")
    status = _status_code(lines[0])
    fields = _headers(lines[1:])
    encoding = fields.get("content-encoding")
    if encoding is not None:
        encoding = encoding.lower()
    content_type = fields.get("content-type", "application/octet-stream")
    if "chunked" in fields.get("transfer-encoding", "").lower():
        body = _read_chunked(stream, leftover, deadline, clock, raw_limit)
    elif "content-length" in fields:
        length = _content_length(fields["content-length"], raw_limit)
        if len(leftover) > raw_limit:
            raise ToolError(_RAW_LIMIT_REASON)
        body = leftover + _read_exact(
            stream, max(0, length - len(leftover)), deadline, clock
        )
    else:
        if len(leftover) > raw_limit:
            raise ToolError(_RAW_LIMIT_REASON)
        body = leftover + _read_capped(
            stream, raw_limit - len(leftover), deadline, clock
        )
    if len(body) > raw_limit:
        raise ToolError(_RAW_LIMIT_REASON)
    return status, content_type, encoding, fields, body


def _status_code(line: str) -> int:
    parts = line.split(" ")
    if len(parts) < 2 or not parts[0].startswith("HTTP/1."):
        raise ToolError("response status is malformed")
    try:
        return int(parts[1])
    except ValueError as exc:
        raise ToolError("response status is malformed") from exc


def _headers(lines: list[str]) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in lines:
        if ":" not in line:
            raise ToolError("response header is malformed")
        name, value = line.split(":", 1)
        key = name.strip().lower()
        if key in fields:
            raise ToolError("response header is malformed")
        fields[key] = value.strip()
    return fields


def _content_length(value: str, raw_limit: int) -> int:
    try:
        length = int(value)
    except ValueError as exc:
        raise ToolError("response header is malformed") from exc
    if length < 0 or length > raw_limit:
        raise ToolError(_RAW_LIMIT_REASON)
    return length


def _read_chunked(
    stream: ByteStream,
    leftover: bytes,
    deadline: float,
    clock: Callable[[], float],
    raw_limit: int,
) -> bytes:
    pending = bytearray(leftover)
    body = bytearray()
    while True:
        line, pending = _line_from(stream, pending, deadline, clock)
        size_text = line.split(b";", 1)[0].strip()
        try:
            size = int(size_text, 16)
        except ValueError as exc:
            raise ToolError("response body is malformed") from exc
        if size == 0:
            return bytes(body)
        if size < 0 or len(body) + size > raw_limit:
            raise ToolError(_RAW_LIMIT_REASON)
        chunk, pending = _take(stream, pending, size, deadline, clock)
        body.extend(chunk)
        marker, pending = _take(stream, pending, 2, deadline, clock)
        if marker != b"\r\n":
            raise ToolError("response body is malformed")


def _line_from(
    stream: ByteStream,
    pending: bytearray,
    deadline: float,
    clock: Callable[[], float],
) -> tuple[bytes, bytearray]:
    while b"\r\n" not in pending:
        if len(pending) > _HEADER_LIMIT:
            raise ToolError("response header exceeds the limit")
        _remaining(deadline, clock)
        chunk = stream.read(_CHUNK)
        if chunk == b"":
            raise ToolError("response body is malformed")
        pending.extend(chunk)
    line, _, rest = bytes(pending).partition(b"\r\n")
    return line, bytearray(rest)


def _take(
    stream: ByteStream,
    pending: bytearray,
    amount: int,
    deadline: float,
    clock: Callable[[], float],
) -> tuple[bytes, bytearray]:
    while len(pending) < amount:
        _remaining(deadline, clock)
        chunk = stream.read(min(_CHUNK, amount - len(pending)))
        if chunk == b"":
            raise ToolError("response body is malformed")
        pending.extend(chunk)
    taken = bytes(pending[:amount])
    return taken, bytearray(pending[amount:])


def _read_until(
    stream: ByteStream,
    marker: bytes,
    limit: int,
    deadline: float,
    clock: Callable[[], float],
) -> bytes:
    pending = bytearray()
    while marker not in pending:
        if len(pending) > limit:
            raise ToolError("response header exceeds the limit")
        _remaining(deadline, clock)
        chunk = stream.read(_CHUNK)
        if chunk == b"":
            break
        pending.extend(chunk)
    return bytes(pending)


def _read_exact(
    stream: ByteStream,
    amount: int,
    deadline: float,
    clock: Callable[[], float],
) -> bytes:
    pending = bytearray()
    while len(pending) < amount:
        _remaining(deadline, clock)
        chunk = stream.read(min(_CHUNK, amount - len(pending)))
        if chunk == b"":
            raise ToolError("response body is malformed")
        pending.extend(chunk)
    return bytes(pending)


def _read_capped(
    stream: ByteStream,
    limit: int,
    deadline: float,
    clock: Callable[[], float],
) -> bytes:
    """Read until EOF. A deadline expiry is a timeout, not a short body."""
    pending = bytearray()
    while len(pending) <= limit:
        _remaining(deadline, clock)
        chunk = stream.read(_CHUNK)
        if chunk == b"":
            return bytes(pending)
        pending.extend(chunk)
    raise ToolError(_RAW_LIMIT_REASON)


def _gunzip(payload: bytes, decoded_limit: int) -> bytes:
    try:
        with GzipFile(fileobj=BytesIO(payload)) as handle:
            decoded = handle.read(decoded_limit + 1)
    except (BadGzipFile, EOFError, zlib.error) as exc:
        raise ToolError("unsupported content encoding") from exc
    if len(decoded) > decoded_limit:
        raise ToolError(_DECODED_LIMIT_REASON)
    return decoded


def _remaining(deadline: float, clock: Callable[[], float]) -> float:
    left = deadline - clock()
    if left <= 0:
        raise TimeoutError
    return left
