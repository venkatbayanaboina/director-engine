"""`Idempotency-Key` support for job-starting POSTs (docs/06 §1, FR-PLT-05).

Key scope = (caller, method, path, header value). The first request stores `sha256(body)` and, once
it finishes with a non-5xx status, its response; repeats within the TTL (24 h) replay that response
(`Idempotent-Replayed: true`). The same key with a different body is 409 `idempotency_conflict`; a
repeat while the first is still running is 409 `idempotency_in_progress`. 5xx responses are not
stored, so the client can retry with the same key.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Final

from app.platform.db import epoch
from app.store.db import Database

MAX_KEY_LEN: Final = 255
JOB_START_RE: Final = re.compile(
    r"^/api/v1/(?:"
    r"projects/[^/]+/scenes:generate"
    r"|scenes/[^/]+/chat-edit"
    r"|locks/[^/]+/shots/[^/]+/(?:passes|renders)"
    r"|renders/[^/]+/score"
    r"|jobs/[^/]+/retry"
    r")/?$"
)


@dataclass(frozen=True)
class StoredResponse:
    status_code: int
    content_type: str
    body: bytes


@dataclass(frozen=True)
class Begin:
    state: str  # "new" | "replay" | "conflict" | "in_progress"
    key_hash: str
    response: StoredResponse | None = None


def is_job_start(method: str, path: str) -> bool:
    return method.upper() == "POST" and JOB_START_RE.match(path) is not None


class IdempotencyStore:
    def __init__(self, db: Database, ttl_s: int = 86400) -> None:
        self.db = db
        self.ttl_s = ttl_s

    @staticmethod
    def key_hash(caller: str, method: str, path: str, key: str) -> str:
        return hashlib.sha256(f"{caller}\n{method}\n{path}\n{key}".encode()).hexdigest()

    def begin(self, caller: str, method: str, path: str, key: str, body: bytes) -> Begin:
        kh = self.key_hash(caller, method, path, key)
        rh = hashlib.sha256(body).hexdigest()
        cutoff = epoch() - self.ttl_s
        with self.db.tx() as c:
            c.execute("DELETE FROM platform_idempotency WHERE created_epoch < ?", (cutoff,))
            row = c.execute("SELECT * FROM platform_idempotency WHERE key_hash = ?", (kh,)).fetchone()
            if row is None:
                c.execute(
                    "INSERT INTO platform_idempotency(key_hash, request_hash, state, created_epoch) "
                    "VALUES (?, ?, 'in_progress', ?)",
                    (kh, rh, epoch()),
                )
                return Begin("new", kh)
        if row["request_hash"] != rh:
            return Begin("conflict", kh)
        if row["state"] != "done":
            return Begin("in_progress", kh)
        return Begin(
            "replay",
            kh,
            StoredResponse(
                int(row["status_code"]), str(row["content_type"] or "application/json"), bytes(row["body"])
            ),
        )

    def complete(self, key_hash: str, status_code: int, content_type: str, body: bytes) -> None:
        if status_code >= 500:
            self.abort(key_hash)
            return
        self.db.execute(
            "UPDATE platform_idempotency SET state = 'done', status_code = ?, content_type = ?, body = ? "
            "WHERE key_hash = ?",
            (status_code, content_type, body, key_hash),
        )

    def abort(self, key_hash: str) -> None:
        self.db.execute("DELETE FROM platform_idempotency WHERE key_hash = ?", (key_hash,))
