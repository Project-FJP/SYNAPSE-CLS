from __future__ import annotations

import hashlib
import hmac
from typing import Protocol, runtime_checkable


@runtime_checkable
class AgentSignatureProvider(Protocol):
    """Protokoll für künftige Post-Quanten-Signaturen (z. B. ML-DSA) verteilter Agenten-Writes."""

    @property
    def algorithm_id(self) -> str: ...

    def sign(self, agent_id: str, payload: bytes) -> bytes: ...

    def verify(self, agent_id: str, payload: bytes, signature: bytes) -> bool: ...


class NullSignatureProvider:
    """Abwärtskompatibler Standard-Provider ohne externe PQC-Abhängigkeiten."""

    @property
    def algorithm_id(self) -> str:
        return "none"

    def sign(self, agent_id: str, payload: bytes) -> bytes:
        _ = (agent_id, payload)
        return b""

    def verify(self, agent_id: str, payload: bytes, signature: bytes) -> bool:
        _ = (agent_id, payload, signature)
        return True


class HMACSHA256SignatureProvider:
    """Deterministischer symmetrischer Signatur-Provider als lokale Brücke bis ML-DSA."""

    def __init__(self, shared_secret: bytes) -> None:
        if not shared_secret:
            raise ValueError("shared_secret darf nicht leer sein.")
        self._secret = bytes(shared_secret)

    @property
    def algorithm_id(self) -> str:
        return "hmac-sha256"

    def sign(self, agent_id: str, payload: bytes) -> bytes:
        msg = agent_id.encode("utf-8") + b"\x00" + payload
        return hmac.new(self._secret, msg, hashlib.sha256).digest()

    def verify(self, agent_id: str, payload: bytes, signature: bytes) -> bool:
        expected = self.sign(agent_id, payload)
        return hmac.compare_digest(expected, signature)
