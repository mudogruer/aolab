"""Local AES-256-GCM encryption for connection-bound API keys."""

import base64
import binascii
import json
from dataclasses import dataclass
from os import urandom
from typing import Protocol

from agent_optimizer_lab.providers.catalog import ProviderKind, RecordRef


class ProviderError(RuntimeError):
    """A stable error safe to return across the provider boundary.

    ``status`` is an observed HTTP status. ``detail`` is a provider error
    identifier that passed a strict allowlist pattern; messages are never kept.
    """

    def __init__(
        self, code: str, *, status: int | None = None, detail: str | None = None
    ) -> None:
        self.code = code
        self.status = status
        self.detail = detail
        super().__init__(code)


class _Aead(Protocol):
    def encrypt(self, nonce: bytes, data: bytes, associated_data: bytes) -> bytes: ...
    def decrypt(self, nonce: bytes, data: bytes, associated_data: bytes) -> bytes: ...


@dataclass(frozen=True)
class CredentialIdentity:
    connection_id: str
    provider: ProviderKind
    reference: RecordRef

    def associated_data(self) -> bytes:
        return json.dumps(
            [
                "aolab-provider-key",
                1,
                self.connection_id,
                self.provider,
                self.reference.identity,
                self.reference.revision,
            ],
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("ascii")


def parse_master_key(encoded: str) -> bytes:
    """Decode an externally managed base64 AES-256 key."""
    try:
        key = base64.b64decode(encoded.strip(), validate=True)
    except (ValueError, binascii.Error):
        raise ProviderError("invalid-vault-master-key") from None
    if len(key) != 32:
        raise ProviderError("invalid-vault-master-key")
    return key


class CredentialVault:
    """No plaintext persistence and no automatic master-key discovery."""

    def __init__(self, master_key: bytes | None = None) -> None:
        self._cipher: _Aead | None = None
        if master_key is None:
            return
        if len(master_key) != 32:
            raise ProviderError("invalid-vault-master-key")
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError:
            raise ProviderError("vault-dependency-unavailable") from None
        self._cipher = AESGCM(master_key)

    @property
    def available(self) -> bool:
        return self._cipher is not None

    def seal(self, identity: CredentialIdentity, secret: str) -> bytes:
        if self._cipher is None:
            raise ProviderError("vault-unavailable")
        if not (1 <= len(secret) <= 4096) or any(
            not 33 <= ord(character) <= 126 for character in secret
        ):
            raise ProviderError("invalid-provider-api-key")
        nonce = urandom(12)
        return (
            b"\x01"
            + nonce
            + self._cipher.encrypt(
                nonce, secret.encode("ascii"), identity.associated_data()
            )
        )

    def unseal(self, identity: CredentialIdentity, ciphertext: bytes) -> str:
        if self._cipher is None:
            raise ProviderError("vault-unavailable")
        if not (30 <= len(ciphertext) <= 4125) or ciphertext[0] != 1:
            raise ProviderError("credential-unreadable")
        from cryptography.exceptions import InvalidTag

        try:
            return self._cipher.decrypt(
                ciphertext[1:13], ciphertext[13:], identity.associated_data()
            ).decode("ascii")
        except (InvalidTag, UnicodeError, ValueError):
            raise ProviderError("credential-unreadable") from None
