"""Keep the automated suite off real credentials, providers, and the network."""

import socket
from contextvars import ContextVar
from typing import Any

import pytest

_CREDENTIAL_ENV = (
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_ORG_ID",
    "OPENAI_PROJECT_ID",
)


@pytest.fixture(autouse=True)
def _isolate_live_io(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AOLAB_TEST_ISOLATION", "1")
    for name in _CREDENTIAL_ENV:
        monkeypatch.delenv(name, raising=False)

    connect = socket.socket.connect
    make_pair = socket.socketpair
    making_pair = ContextVar("making_socketpair", default=False)

    def local_pair(*args: Any, **kwargs: Any) -> tuple[socket.socket, socket.socket]:
        # Windows asyncio uses a loopback socketpair for its wakeup pipe.
        token = making_pair.set(True)
        try:
            return make_pair(*args, **kwargs)
        finally:
            making_pair.reset(token)

    def blocked(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise OSError("external network access is blocked during tests")

    def blocked_connect(
        self: socket.socket,
        address: object,
        *args: object,
        **kwargs: object,
    ) -> None:
        if (
            making_pair.get()
            and isinstance(address, tuple)
            and address
            and address[0] in {"127.0.0.1", "::1"}
        ):
            connect(self, address, *args, **kwargs)
            return
        del self, address, args, kwargs
        raise OSError("external network access is blocked during tests")

    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.setattr(socket.socket, "connect", blocked_connect)
    monkeypatch.setattr(socket, "socketpair", local_pair)
