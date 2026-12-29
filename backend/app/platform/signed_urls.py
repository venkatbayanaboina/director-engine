"""HMAC-signed, time-limited media URLs (NFR-SEC-05).

Format: `/files/_s/{exp}/{n}/{sig}/{path}` where `path` is the workspace-relative file path,
`n` is the number of leading path segments the signature covers and
`sig = base64url(HMAC-SHA256(secret, "v1|{exp}|{n}|{first n segments}"))[:32]`.

Covering a *prefix* lets the API sign directory URLs (pass folders end in `/`) that clients extend
with frame file names. Expiries are rounded up to 15-minute boundaries so URLs are stable (and
browser-cacheable) within a window. Enforced only when auth is enabled (`DE_SIGNED_URLS` follows
`DE_AUTH_ENABLED`); production keeps the secret in the secret manager (docs/ops/production.md).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import math
import time
from dataclasses import dataclass
from typing import Any, Final

SIGNED_PREFIX: Final = "/files/_s/"
WINDOW_S: Final = 900


@dataclass(frozen=True)
class SignedPath:
    exp: int
    n: int
    sig: str
    rel: str  # workspace-relative path (no leading slash)


def _mac(secret: bytes, exp: int, n: int, scope: str) -> str:
    raw = hmac.new(secret, f"v1|{exp}|{n}|{scope}".encode(), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")[:32]


def _segments(rel: str) -> list[str]:
    return [s for s in rel.split("/") if s]


class UrlSigner:
    def __init__(self, secret: bytes, ttl_s: int = 3600) -> None:
        if len(secret) < 16:
            raise ValueError("signed-URL secret must be at least 16 bytes")
        self.secret = secret
        self.ttl_s = ttl_s

    def sign(self, url: str, *, now: float | None = None) -> str:
        """`/files/<rel>` (file or directory URL) -> signed URL. Other strings are returned unchanged."""
        if not url.startswith("/files/") or url.startswith(SIGNED_PREFIX):
            return url
        rel = url[len("/files/") :]
        query = ""
        if "?" in rel:
            rel, query = rel.split("?", 1)
            query = "?" + query
        segs = _segments(rel)
        if not segs or any(s in (".", "..") for s in segs):
            return url
        t = time.time() if now is None else now
        exp = int(math.ceil((t + self.ttl_s) / WINDOW_S) * WINDOW_S)
        n = len(segs)
        sig = _mac(self.secret, exp, n, "/".join(segs))
        return f"{SIGNED_PREFIX}{exp}/{n}/{sig}/{rel}{query}"

    @staticmethod
    def parse(path: str) -> SignedPath | None:
        if not path.startswith(SIGNED_PREFIX):
            return None
        parts = path[len(SIGNED_PREFIX) :].split("/", 3)
        if len(parts) != 4:
            return None
        exp_s, n_s, sig, rel = parts
        if not (exp_s.isdigit() and n_s.isdigit()):
            return None
        return SignedPath(int(exp_s), int(n_s), sig, rel)

    def verify(self, signed: SignedPath, *, now: float | None = None) -> bool:
        t = time.time() if now is None else now
        if signed.exp < t:
            return False
        segs = _segments(signed.rel)
        if signed.n < 1 or signed.n > len(segs) or any(s in (".", "..") for s in segs):
            return False
        expected = _mac(self.secret, signed.exp, signed.n, "/".join(segs[: signed.n]))
        return hmac.compare_digest(expected, signed.sig)

    def sign_json(self, value: Any, *, now: float | None = None) -> Any:
        """Sign every `/files/...` string inside a JSON-like value (API responses)."""
        if isinstance(value, str):
            return self.sign(value, now=now) if value.startswith("/files/") else value
        if isinstance(value, dict):
            return {k: self.sign_json(v, now=now) for k, v in value.items()}
        if isinstance(value, list):
            return [self.sign_json(v, now=now) for v in value]
        return value
