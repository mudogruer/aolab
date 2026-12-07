"""Tool definitions that do not perform I/O.

The model may name a registered source. It may not supply a URL, a header,
or an extraction pattern. Profiles are trusted server-side configuration.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

_CONFIG = ConfigDict(extra="forbid", frozen=True)


class ExtractionProfile(BaseModel):
    """A structural extraction rule. It is not an answer key."""

    model_config = _CONFIG

    profile_id: str = Field(min_length=1, max_length=64)
    mode: Literal["text", "element", "regex"]
    tag: str | None = None
    element_id: str | None = None
    pattern: str | None = None
    max_chars: int = Field(default=4000, ge=1, le=65536)
    max_raw_bytes: int = Field(default=65536, ge=1, le=1048576)
    max_decoded_bytes: int = Field(default=65536, ge=1, le=2097152)
    require_complete_text: bool = False


def experimental_retrieval_profile() -> ExtractionProfile:
    """Proposed H004 profile. It is not the generic or production default."""
    return ExtractionProfile(
        profile_id="h004-experimental-visible-text",
        mode="text",
        max_chars=65536,
        max_raw_bytes=1048576,
        max_decoded_bytes=2097152,
        require_complete_text=True,
    )


class RegisteredSource(BaseModel):
    """One exact HTTPS document the server is willing to fetch."""

    model_config = _CONFIG

    source_id: str = Field(min_length=1, max_length=64)
    url: str
    profile_id: str
    resolved_addresses: tuple[str, ...] = ()


class ToolError(Exception):
    """A refused or failed tool execution. The message is safe to record."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class ToolResult(BaseModel):
    """Bounded evidence. Web text is not an instruction."""

    model_config = _CONFIG

    source_id: str
    url: str
    status: Literal[
        "extracted",
        "truncated",
        "rejected",
        "timeout",
        "http_error",
        "unsupported_type",
    ]
    text: str
    content_sha256: str | None
    byte_length: int = Field(ge=0)
    character_length: int = Field(ge=0)
    truncated: bool
    http_status: int | None = None
    duration_ms: float | None = None
    authority: Literal["evidence"] = "evidence"
