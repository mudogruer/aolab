"""Shared dashboard API key helpers for service tests."""

from datetime import UTC, datetime, timedelta

from agent_optimizer_lab.service.auth import ApiGrant
from agent_optimizer_lab.service.host import RuntimeHost

_CAPACITY = "X-AOLAB-Capacity-Details"


def _token(host: RuntimeHost, key_id: str, *projects: str, role="owner") -> str:
    return host.keys.issue(
        ApiGrant(
            key_id=key_id,
            role=role,
            project_ids=projects,
            expires_at=datetime.now(UTC) + timedelta(minutes=10),
        )
    )


def _headers(token: str, *, capacity: bool = False) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {token}"}
    if capacity:
        headers[_CAPACITY] = "1"
    return headers
