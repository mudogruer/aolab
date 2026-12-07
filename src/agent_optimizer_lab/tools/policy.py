"""Fail-closed checks for a known HTTPS URL and its connect addresses.

These checks do not open a socket and do not resolve DNS. A caller that has
no resolved address is rejected. That is the DNS-rebinding restriction for
this offline foundation: live fetching stays disabled until a transport can
prove the exact addresses it will connect to.
"""

import ipaddress
from urllib.parse import urlsplit

from agent_optimizer_lab.tools.contract import ToolError

_BLOCKED_HOSTS = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata.google.internal",
        "metadata.goog",
    }
)


def require_public_destination(url: str, addresses: tuple[str, ...]) -> str:
    """Return the hostname when every connect address is a public global IP."""
    parts = urlsplit(url)
    if parts.scheme != "https":
        raise ToolError("only https is permitted")
    if parts.username or parts.password:
        raise ToolError("url credentials are not permitted")
    if parts.query or parts.fragment:
        raise ToolError("url query and fragment are not permitted")
    host = parts.hostname
    if host is None or host.strip() == "":
        raise ToolError("url host is missing")
    if parts.port not in (None, 443):
        raise ToolError("only port 443 is permitted")
    lowered = host.lower().rstrip(".")
    if lowered in _BLOCKED_HOSTS or lowered.endswith(".local"):
        raise ToolError("host is not a public destination")
    if not addresses:
        raise ToolError("unresolved destination is rejected")
    literal = _literal_address(lowered)
    if literal is not None:
        _require_global(literal)
    for address in addresses:
        _require_global(address)
    return lowered


def _literal_address(host: str) -> str | None:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return None
    return host


def _require_global(address: str) -> None:
    try:
        parsed = ipaddress.ip_address(address)
    except ValueError as exc:
        raise ToolError("connect address is not an ip address") from exc
    if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None:
        raise ToolError("ipv4-mapped address is not permitted")
    if (
        parsed.is_multicast
        or parsed.is_unspecified
        or parsed.is_reserved
        or parsed.is_loopback
        or parsed.is_link_local
        or parsed.is_private
        or not parsed.is_global
    ):
        raise ToolError("connect address is not a public destination")
    if parsed.version == 4 and parsed in ipaddress.ip_network("192.88.99.0/24"):
        raise ToolError("connect address is not a public destination")
    if parsed.version == 6 and parsed in ipaddress.ip_network("2002::/16"):
        raise ToolError("connect address is not a public destination")
