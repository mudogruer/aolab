"""Server-side registry for the one H004 read tool.

The model can name a registered source. It cannot supply a URL, a header,
a pattern, or a second tool. Both custom and deterministic arms call
``extract``.
"""

import json
from collections.abc import Mapping

from agent_optimizer_lab.tools.contract import (
    ExtractionProfile,
    RegisteredSource,
    ToolError,
    ToolResult,
)
from agent_optimizer_lab.tools.execute import HttpTransport, fetch_and_extract
from agent_optimizer_lab.tools.policy import require_public_destination

FETCH_TOOL_NAME = "fetch_and_extract"


class ToolRegistry:
    """Allowlisted sources and the trusted profiles that extract them."""

    def __init__(
        self,
        sources: Mapping[str, RegisteredSource],
        profiles: Mapping[str, ExtractionProfile],
    ) -> None:
        self.sources = dict(sources)
        self.profiles = dict(profiles)
        for source in self.sources.values():
            require_public_destination(source.url, source.resolved_addresses)
            if source.profile_id not in self.profiles:
                raise ToolError("source profile is missing")

    def extract(
        self,
        source_id: str,
        *,
        transport: HttpTransport,
        permitted_source_ids: tuple[str, ...],
        timeout_seconds: float = 10.0,
    ) -> ToolResult:
        """Fetch one source when the case permit list also names it."""
        if source_id not in permitted_source_ids or source_id not in self.sources:
            url = self.sources[source_id].url if source_id in self.sources else ""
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
        return fetch_and_extract(
            source_id,
            sources=self.sources,
            profiles=self.profiles,
            transport=transport,
            timeout_seconds=timeout_seconds,
        )

    def invoke(
        self,
        tool_name: str,
        arguments: str,
        *,
        transport: HttpTransport,
        permitted_source_ids: tuple[str, ...],
        timeout_seconds: float = 10.0,
    ) -> ToolResult:
        """Validate one model tool call, then use ``extract``."""
        if tool_name != FETCH_TOOL_NAME:
            raise ToolError("unexpected tool name")
        source_id = _source_id(arguments)
        return self.extract(
            source_id,
            transport=transport,
            permitted_source_ids=permitted_source_ids,
            timeout_seconds=timeout_seconds,
        )


def _source_id(arguments: str) -> str:
    try:
        payload = json.loads(arguments)
    except json.JSONDecodeError as exc:
        raise ToolError("function arguments are malformed") from exc
    if not isinstance(payload, dict) or set(payload) != {"source_id"}:
        raise ToolError("function arguments are malformed")
    source_id = payload.get("source_id")
    if not isinstance(source_id, str) or source_id.strip() == "":
        raise ToolError("function arguments are malformed")
    return source_id
