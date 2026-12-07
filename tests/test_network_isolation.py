"""Exercise local interprocess signaling under the offline pytest guard."""

import socket

import pytest


def test_socketpair_does_not_enable_direct_network_connections() -> None:
    left, right = socket.socketpair()
    with left, right:
        left.sendall(b"!")
        assert right.recv(1) == b"!"

    with (
        socket.socket() as outside_pair,
        pytest.raises(OSError, match="external network access is blocked"),
    ):
        outside_pair.connect(("127.0.0.1", 1))
