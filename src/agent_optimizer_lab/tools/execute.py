"""Run the registered fetch-and-extract tool through an injected transport.

The transport is the only I/O boundary. Redirects are not followed. A live
socket transport is intentionally absent.
"""

import time
from collections.abc import Mapping
from typing import Literal, Protocol

from agent_optimizer_lab.tools.contract import (
    ExtractionProfile,
    RegisteredSource,
    ToolError,
    ToolResult,
)
from agent_optimizer_lab.tools.extract import (
    bounded,
    content_type_accepted,
    extract_text,
    sha256_bytes,
)
from agent_optimizer_lab.tools.policy import require_public_destination

MAX_RESPONSE_BYTES = 65536
LIVE_HTTP_ENABLED = False


class HttpResponse:
    """One response. ``body`` is content-decoded. ``raw_body`` is the wire body."""

    def __init__(
        self,
        *,
        status: int,
        content_type: str,
        body: bytes,
        duration_ms: float,
        raw_body: bytes | None = None,
        content_encoding: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self.status = status
        self.content_type = content_type
        self.body = body
        self.raw_body = body if raw_body is None else raw_body
        self.content_encoding = content_encoding
        self.headers = {} if headers is None else dict(headers)
        self.duration_ms = duration_ms


class HttpTransport(Protocol):
    """One GET. Implementations used in tests must not touch the network."""

    def get(self, *, url: str, timeout_seconds: float) -> HttpResponse:
        """Return one response or raise TimeoutError."""
        ...


def fetch_and_extract(
    source_id: str,
    *,
    sources: Mapping[str, RegisteredSource],
    profiles: Mapping[str, ExtractionProfile],
    transport: HttpTransport,
    timeout_seconds: float = 10.0,
) -> ToolResult:
    """Fetch one allowlisted source and extract with its trusted profile."""
    source = sources.get(source_id)
    if source is None or not isinstance(source_id, str):
        return _rejected(source_id if isinstance(source_id, str) else "")
    try:
        require_public_destination(source.url, source.resolved_addresses)
    except ToolError:
        return _rejected(source_id, source.url)
    profile = profiles.get(source.profile_id)
    if profile is None:
        return _rejected(source_id, source.url)
    started = time.perf_counter()
    try:
        response = transport.get(url=source.url, timeout_seconds=timeout_seconds)
    except TimeoutError:
        return ToolResult(
            source_id=source_id,
            url=source.url,
            status="timeout",
            text="",
            content_sha256=None,
            byte_length=0,
            character_length=0,
            truncated=False,
            duration_ms=_elapsed(started),
        )
    if response.status in range(300, 400):
        return _http(source, response, "http_error")
    if response.status != 200:
        return _http(source, response, "http_error")
    if (
        len(response.raw_body) > profile.max_raw_bytes
        or len(response.body) > profile.max_decoded_bytes
    ):
        return _http(source, response, "rejected")
    if not content_type_accepted(response.content_type):
        return _http(source, response, "unsupported_type")
    try:
        extracted = extract_text(response.body, profile, response.content_type)
    except ToolError:
        return _http(source, response, "rejected")
    if profile.require_complete_text and len(extracted) > profile.max_chars:
        return ToolResult(
            source_id=source_id,
            url=source.url,
            status="rejected",
            text="",
            content_sha256=sha256_bytes(response.body),
            byte_length=len(response.body),
            character_length=0,
            truncated=False,
            http_status=response.status,
            duration_ms=response.duration_ms,
        )
    text, truncated = bounded(extracted, profile.max_chars)
    return ToolResult(
        source_id=source_id,
        url=source.url,
        status="truncated" if truncated else "extracted",
        text=text,
        content_sha256=sha256_bytes(response.body),
        byte_length=len(response.body),
        character_length=len(text),
        truncated=truncated,
        http_status=response.status,
        duration_ms=response.duration_ms,
    )


def live_transport_available() -> bool:
    """Live HTTP stays off until a reviewed transport exists."""
    return LIVE_HTTP_ENABLED


def _rejected(source_id: str, url: str = "") -> ToolResult:
    return ToolResult(
        source_id=source_id,
        url=url,
        status="rejected",
        text="",
        content_sha256=None,
        byte_length=0,
        character_length=0,
        truncated=False,
    )


def _http(
    source: RegisteredSource,
    response: HttpResponse,
    status: Literal["http_error", "unsupported_type", "rejected"],
) -> ToolResult:
    return ToolResult(
        source_id=source.source_id,
        url=source.url,
        status=status,
        text="",
        content_sha256=sha256_bytes(response.body),
        byte_length=len(response.body),
        character_length=0,
        truncated=False,
        http_status=response.status,
        duration_ms=response.duration_ms,
    )


def _elapsed(started: float) -> float:
    return (time.perf_counter() - started) * 1000
