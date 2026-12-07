"""Authenticated model listing. This module never issues inference requests."""

from datetime import UTC, datetime
from urllib.parse import urlencode

from pydantic import ValidationError

from agent_optimizer_lab.providers.catalog import (
    ConnectionDiagnostic,
    DiscoveredModel,
    ProviderKind,
    RecordRef,
)
from agent_optimizer_lab.providers.http_transport import ProviderTransport
from agent_optimizer_lab.providers.registry import ProviderRegistry
from agent_optimizer_lab.providers.vault import CredentialIdentity, ProviderError


def _discover(
    provider: ProviderKind,
    key: str,
    timeout: float,
    transport: ProviderTransport,
) -> tuple[DiscoveredModel, ...]:
    result: dict[str, DiscoveredModel] = {}
    seen: set[str] = set()
    parameters: dict[str, str] = {}
    path = "/v1beta/models" if provider == "gemini" else "/v1/models"
    for _ in range(16):
        query = f"?{urlencode(parameters)}" if parameters else ""
        reply = transport(provider, "GET", path + query, None, key, timeout)
        data = reply.get("models" if provider == "gemini" else "data")
        if not isinstance(data, list) or len(data) > 1000:
            raise ProviderError("provider-catalogue-invalid")
        for row in data:
            if not isinstance(row, dict):
                continue
            if provider == "gemini":
                identifier = row.get("name")
                if isinstance(identifier, str):
                    identifier = identifier.removeprefix("models/")
                fields = {
                    "display_name": row.get("displayName"),
                    "max_input_tokens": row.get("inputTokenLimit"),
                    "max_output_tokens": row.get("outputTokenLimit"),
                }
            else:
                identifier = row.get("id")
                fields = {"display_name": row.get("display_name")}
            if not isinstance(identifier, str) or key in identifier:
                continue
            title = fields.get("display_name")
            if isinstance(title, str) and (len(title) > 160 or key in title):
                fields["display_name"] = None
            try:
                item = DiscoveredModel.model_validate(
                    {"model_id": identifier, **fields}
                )
            except ValidationError:
                continue
            result[item.model_id] = item
        cursor = None
        if provider == "gemini":
            cursor = reply.get("nextPageToken")
            field = "pageToken"
        elif provider == "anthropic" and reply.get("has_more") is True:
            cursor = reply.get("last_id")
            field = "after_id"
            if not cursor:
                raise ProviderError("provider-catalogue-invalid")
        if not cursor:
            return tuple(result.values())
        if not isinstance(cursor, str) or len(cursor) > 1024 or cursor in seen:
            raise ProviderError("provider-catalogue-invalid")
        seen.add(cursor)
        parameters = {field: cursor}
    raise ProviderError("provider-catalogue-limit")


def diagnose_connection(
    registry: ProviderRegistry,
    ref: RecordRef,
    transport: ProviderTransport,
) -> ConnectionDiagnostic:
    """Resolve only the exact approved credential and persist safe status."""
    connection = registry.connection(ref)
    identity = CredentialIdentity(
        ref.identity, connection.provider, connection.credential
    )
    decryptable = False
    try:
        key = registry.resolve_credential(identity)
        decryptable = True
        models = _discover(
            connection.provider, key, connection.limits.timeout_seconds, transport
        )
    except ProviderError as exc:
        diagnostic = ConnectionDiagnostic(
            connection=ref,
            credential=connection.credential,
            checked_at=datetime.now(UTC),
            credential_decryptable=decryptable,
            error_code=exc.code,
        )
    else:
        diagnostic = ConnectionDiagnostic(
            connection=ref,
            credential=connection.credential,
            checked_at=datetime.now(UTC),
            credential_decryptable=True,
            authentication_verified=True,
            catalogue_retrieved=True,
            models=models,
        )
    registry.save_diagnostic(diagnostic)
    return diagnostic
