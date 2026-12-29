"""Structured JSON logs with request/job ids (NFR-OBS-01) and secret redaction (NFR-SEC-01).

- `configure_logging()` installs one JSON handler on the root logger (idempotent).
- `request_id_var` / `job_id_var` are context variables copied into every record.
- `RequestContextMiddleware` (pure ASGI) gives every HTTP request a `req_…` id, returns it in the
  `X-Request-ID` header, logs one access line, and turns any unhandled exception into the docs/06 §2
  error body (500, no stack trace in the response; the trace goes to the log).
- `redact()` masks API keys / tokens in any string before it is logged or stored.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from collections.abc import Awaitable, Callable, MutableMapping
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from app.ids import new_id

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
job_id_var: ContextVar[str | None] = ContextVar("job_id", default=None)

_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"), "sk-ant-***"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"), "sk-***"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}"), "AIza***"),
    (re.compile(r"\b(ak|as)-[A-Za-z0-9]{16,}"), r"\1-***"),  # Modal token id / secret
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}"), r"\1***"),
    (
        re.compile(
            r"(?i)\b([a-z_\-]*(?:api[_\-]?key|token|secret|password))(\"?\s*[:=]\s*\"?)([^\s\"',;&]{6,})"
        ),
        r"\1\2***",
    ),
]
_SECRET_ENV_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET", "_TOKEN_ID", "_TOKEN_SECRET", "_PASSWORD")
_env_secrets: list[str] = []

_RESERVED = set(logging.LogRecord("", 0, "", 0, "", None, None).__dict__) | {"message", "asctime"}


def _load_env_secrets() -> None:
    _env_secrets.clear()
    for name, value in os.environ.items():
        if name.upper().endswith(_SECRET_ENV_SUFFIXES) and len(value) >= 8:
            _env_secrets.append(value)


def redact(text: str) -> str:
    """Mask API keys, bearer tokens and secret-looking `key=value` pairs."""
    for secret in _env_secrets:
        if secret in text:
            text = text.replace(secret, "***")
    for pattern, repl in _SECRET_PATTERNS:
        text = pattern.sub(repl, text)
    return text


def redact_obj(value: Any) -> Any:
    """`redact` applied to every string inside a JSON-like value."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {k: redact_obj(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [redact_obj(v) for v in value]
    return value


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": redact(record.getMessage()),
        }
        rid = request_id_var.get()
        jid = job_id_var.get()
        if rid:
            out["request_id"] = rid
        if jid:
            out["job_id"] = jid
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                out[key] = redact_obj(value)
        if record.exc_info:
            out["exc"] = redact(self.formatException(record.exc_info))
        return json.dumps(out, default=str, ensure_ascii=False)


class _PlainFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def configure_logging(level: str = "INFO", json_logs: bool = True) -> None:
    """Install the JSON (or plain) handler on the root logger; safe to call repeatedly."""
    _load_env_secrets()
    root = logging.getLogger()
    for h in list(root.handlers):
        if getattr(h, "_de_handler", False):
            root.removeHandler(h)
    handler = logging.StreamHandler(sys.stderr)
    handler._de_handler = True  # type: ignore[attr-defined]
    handler.setFormatter(
        JsonFormatter() if json_logs else _PlainFormatter("%(levelname)s %(name)s %(message)s")
    )
    root.addHandler(handler)
    root.setLevel(level.upper())
    for name in ("uvicorn", "uvicorn.error"):
        lg = logging.getLogger(name)
        lg.handlers.clear()
        lg.propagate = True
    logging.getLogger("uvicorn.access").disabled = True  # replaced by our access line


Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

_access_log = logging.getLogger("app.access")


def internal_error_body(request_id: str) -> dict[str, Any]:
    return {
        "error": {
            "code": "internal_error",
            "message": (
                "Something went wrong on the server. Try again; if it keeps happening, "
                f"check the server log for request {request_id}."
            ),
            "details": [],
            "request_id": request_id,
        }
    }


class RequestContextMiddleware:
    """Assigns `req_…` ids, logs access lines and converts unhandled exceptions into a 500 body."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        rid = new_id("req")
        token = request_id_var.set(rid)
        scope.setdefault("state", {})["request_id"] = rid
        started = False
        status = 500
        t0 = time.perf_counter()

        async def send_wrapper(message: Message) -> None:
            nonlocal started, status
            if message["type"] == "http.response.start":
                started = True
                status = int(message["status"])
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", rid.encode()))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            _access_log.exception("unhandled error", extra={"path": scope.get("path", "")})
            if scope["type"] == "http" and not started:
                body = json.dumps(internal_error_body(rid)).encode()
                await send_wrapper(
                    {
                        "type": "http.response.start",
                        "status": 500,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode()),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": body})
            elif scope["type"] == "http":
                raise
        finally:
            if scope["type"] == "http":
                _access_log.info(
                    "%s %s %s",
                    scope.get("method", ""),
                    scope.get("path", ""),
                    status,
                    extra={
                        "method": scope.get("method", ""),
                        "path": scope.get("path", ""),
                        "status": status,
                        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    },
                )
            request_id_var.reset(token)
