"""Platform middleware (pure ASGI), installed in `app/main.py` inside CORS and the request-id
middleware. It wraps the P1–P7 routers without editing them:

1. **Auth** (NFR-SEC-05): `Authorization: Bearer <session token | API key>` -> `scope.state.principal`.
   When `DE_AUTH_ENABLED=true`, every `/api/v1` route except the public ones needs a principal (401).
2. **Rate limits** (FR-PLT-05): token buckets per API key / user / client IP, plus a stricter bucket
   for job-starting POSTs; 429 `rate_limited` with `retry_after_s` and `Retry-After`.
3. **Authorization** (FR-PLT-02/12): every `prj_/scn_/lck_/rnd_/job_/pas_` id in the path is resolved
   to its project and checked against the caller's workspace role (`authz.check_access`).
4. **Moderation** (FR-PLT-07): prompts / chat-edit instructions / shot prompt overrides; 400
   `content_blocked`.
5. **Quotas** (FR-PLT-03): render starts are checked against the workspace plan; 429 `quota_exceeded`.
6. **Idempotency** (docs/06 §1): `Idempotency-Key` on job-starting POSTs.
7. **Response hooks**: records the owner of projects created via `POST /projects`, filters
   `GET /projects` to the caller's workspaces, signs `/files/...` URLs in JSON responses, keeps the
   usage ledger before a project is deleted.
8. **Media URLs**: `/files/_s/...` signed URLs are verified and rewritten; unsigned `/files/...`
   requests need a bearer with access when signed URLs are enforced.
9. **Metrics + traces** for every HTTP request (FR-PLT-08).
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any, Final

from app.api.errors import error_body
from app.platform.auth import Principal
from app.platform.authz import check_access, workspace_access
from app.platform.context import PlatformContext
from app.platform.idempotency import is_job_start
from app.platform.metering import quota_check, seconds_until_next_period, sync_ledger, workspace_plan
from app.platform.moderation import (
    ModerationResult,
    block_message,
    log_decision,
    moderated_route,
    texts_to_moderate,
)
from app.platform.observability import route_label
from app.platform.signed_urls import UrlSigner

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

API: Final = "/api/v1"
MAX_BODY: Final = 10 * 1024 * 1024
PUBLIC_PREFIXES: Final = (
    "/api/v1/health",
    "/api/v1/openapi.json",
    "/api/v1/docs",
    "/api/v1/auth/",
    "/api/v1/plans",
    "/api/v1/billing/webhooks/",
    "/api/v1/platform/config",
)
_RENDER_START_RE: Final = re.compile(r"^/api/v1/locks/[^/]+/shots/[^/]+/renders/?$")
_PROJECT_DELETE_RE: Final = re.compile(r"^/api/v1/projects/(prj_[0-9a-z]{26})/?$")
_PROJECT_IN_FILE_RE: Final = re.compile(r"^projects/(prj_[0-9a-z]{26})(?:/|$)")
_PROJECT_WS_RE: Final = re.compile(r"/ws/projects/(prj_[0-9a-z]{26})/?$")
_IDEM_KEY_RE: Final = re.compile(r"^[\x21-\x7e]{1,255}$")


def _headers(scope: Scope) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in scope.get("headers", []):
        out[k.decode("latin-1").lower()] = v.decode("latin-1")
    return out


def _bearer(headers: dict[str, str]) -> str | None:
    auth = headers.get("authorization", "")
    scheme, _, token = auth.partition(" ")
    if scheme.lower() == "bearer" and token.strip():
        return token.strip()
    return None


def _client_ip(scope: Scope) -> str:
    client = scope.get("client")
    return str(client[0]) if client else "unknown"


def is_public(path: str) -> bool:
    return path == "/api/v1/plans" or path.startswith(PUBLIC_PREFIXES)


async def _send_json(
    send: Send, status: int, payload: Any, extra_headers: list[tuple[bytes, bytes]] | None = None
) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode()
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    await send({"type": "http.response.start", "status": status, "headers": headers + (extra_headers or [])})
    await send({"type": "http.response.body", "body": body})


async def _error(
    send: Send,
    status: int,
    code: str,
    message: str,
    details: list[dict[str, Any]] | None = None,
    *,
    retry_after_s: float | None = None,
) -> None:
    payload = error_body(code, message, details)
    extra: list[tuple[bytes, bytes]] = []
    if retry_after_s is not None:
        payload["error"]["retry_after_s"] = retry_after_s
        extra.append((b"retry-after", str(max(1, int(retry_after_s + 0.999))).encode()))
    if status == 401:
        extra.append((b"www-authenticate", b'Bearer realm="director-engine"'))
    await _send_json(send, status, payload, extra)


async def _read_body(receive: Receive) -> bytes | None:
    chunks: list[bytes] = []
    size = 0
    while True:
        msg = await receive()
        if msg["type"] == "http.disconnect":
            break
        chunk = msg.get("body", b"") or b""
        size += len(chunk)
        if size > MAX_BODY:
            return None
        chunks.append(chunk)
        if not msg.get("more_body", False):
            break
    return b"".join(chunks)


class PlatformMiddleware:
    def __init__(self, app: ASGIApp, platform: PlatformContext) -> None:
        self.app = app
        self.p = platform

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":
            await self._websocket(scope, receive, send)
            return
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        t0 = time.perf_counter()
        status = 500
        path = str(scope.get("path", ""))
        method = str(scope.get("method", "GET"))

        async def send_status(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = int(message["status"])
            await send(message)

        with self.p.tracer.span("http.request", method=method, path=path) as span:
            try:
                await self._http(scope, receive, send_status)
            finally:
                route = getattr(scope.get("route"), "path", None)
                label = route_label(path, route if isinstance(route, str) else None)
                span.set_attribute("route", label)
                span.set_attribute("status", status)
                if self.p.settings.metrics_enabled:
                    self.p.metrics.observe_request(method, label, status, time.perf_counter() - t0)

    # ------------------------------------------------------------ http
    async def _http(self, scope: Scope, receive: Receive, send: Send) -> None:
        p = self.p
        st = p.settings
        path = str(scope.get("path", ""))
        method = str(scope.get("method", "GET")).upper()
        headers = _headers(scope)

        if path.startswith("/files/"):
            await self._files(scope, receive, send, headers)
            return

        is_api = path.startswith(API + "/") or path == API
        if not is_api and path != "/metrics":
            await self.app(scope, receive, send)
            return

        # 1. authentication
        principal: Principal | None = None
        token = _bearer(headers)
        if token is not None:
            principal = p.accounts.resolve_token(token)
            if principal is None and st.auth_enabled:
                await _error(
                    send,
                    401,
                    "unauthorized",
                    "The session or API key is invalid, expired or revoked. "
                    "Sign in again or create a new API key.",
                )
                return
        if principal is not None and (ws := headers.get("x-workspace-id")):
            if not workspace_access(principal, ws, "viewer").allowed:
                await _error(
                    send,
                    404,
                    "not_found",
                    f"Workspace '{ws}' was not found. List yours with GET /workspaces.",
                )
                return
            principal.workspace_id = ws
        scope.setdefault("state", {})["principal"] = principal

        if path == "/metrics":
            if st.auth_enabled and (principal is None or not principal.is_admin):
                await _error(
                    send,
                    401 if principal is None else 403,
                    "unauthorized" if principal is None else "forbidden",
                    "Metrics need an admin session or admin API key.",
                )
                return
            await self.app(scope, receive, send)
            return

        if st.auth_enabled and principal is None and not is_public(path):
            await _error(
                send,
                401,
                "unauthorized",
                "Sign in first: send 'Authorization: Bearer <session token or "
                "API key>'. Create an account with POST /api/v1/auth/signup.",
            )
            return

        # 2. rate limits
        job_start = is_job_start(method, path)
        if st.rate_limit_enabled:
            denied = self._rate_limit(scope, principal, job_start)
            if denied is not None:
                p.metrics.inc("rate_limited", "jobs" if job_start and denied > 0 else "requests")
                await _error(
                    send,
                    429,
                    "rate_limited",
                    f"Too many requests. Retry in {denied:.1f} s.",
                    [{"path": "", "issue": "rate_limited"}],
                    retry_after_s=denied,
                )
                return

        # 3. authorization
        if st.auth_enabled and principal is not None:
            decision = check_access(principal, p.registry, p.store, method, path)
            if not decision.allowed:
                await _error(send, decision.status, decision.code, decision.message)
                return

        # body-dependent checks
        needs_body = method == "POST" and (
            moderated_route(method, path) or job_start or _RENDER_START_RE.match(path) is not None
        )
        body = b""
        parsed: Any = None
        if needs_body:
            raw = await _read_body(receive)
            if raw is None:
                await _error(send, 413, "payload_too_large", "The request body is larger than 10 MB.")
                return
            body = raw
            try:
                parsed = json.loads(body) if body else None
            except ValueError:
                parsed = None  # the route itself reports the invalid JSON

        # 4. moderation
        if st.moderation_enabled and moderated_route(method, path) and parsed is not None:
            result = self._moderate(path, parsed, principal)
            if result.blocked:
                p.metrics.inc("content_blocked", result.category or "")
                await _error(
                    send,
                    400,
                    "content_blocked",
                    block_message(result),
                    [
                        {
                            "path": "body",
                            "issue": "content_blocked",
                            "category": result.category,
                            "rule_id": result.rule_id,
                            "policy_version": result.policy_version,
                        }
                    ],
                )
                return

        # 5. render restrictions + quotas
        if _RENDER_START_RE.match(path) and principal is not None and isinstance(parsed, dict):
            backend = str(parsed.get("backend") or "fake_local")
            if principal.key_mode == "test" and backend != "fake_local":
                await _error(
                    send,
                    403,
                    "forbidden",
                    "Test API keys (de_test_…) can only render with the "
                    "fake_local backend. Use a live key for real renders.",
                )
                return
            if st.quotas_enabled:
                ok, msg = quota_check(p.db, principal.workspace_id, str(parsed.get("tier") or "standard"))
                if not ok:
                    p.metrics.inc("quota_exceeded", str(parsed.get("tier") or "standard"))
                    await _error(
                        send,
                        429,
                        "quota_exceeded",
                        msg,
                        [{"path": "tier", "issue": "quota_exceeded"}],
                        retry_after_s=float(seconds_until_next_period()),
                    )
                    return

        # 6. idempotency
        idem_hash: str | None = None
        idem_key = headers.get("idempotency-key")
        if idem_key is not None and job_start:
            if not _IDEM_KEY_RE.match(idem_key):
                await _error(
                    send, 400, "bad_request", "Idempotency-Key must be 1–255 printable ASCII characters."
                )
                return
            caller = principal.rate_key if principal else f"ip:{_client_ip(scope)}"
            begin = p.idempotency.begin(caller, method, path, idem_key, body)
            if begin.state == "replay" and begin.response is not None:
                r = begin.response
                await send(
                    {
                        "type": "http.response.start",
                        "status": r.status_code,
                        "headers": [
                            (b"content-type", r.content_type.encode()),
                            (b"content-length", str(len(r.body)).encode()),
                            (b"idempotent-replayed", b"true"),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": r.body})
                return
            if begin.state == "conflict":
                await _error(
                    send,
                    409,
                    "idempotency_conflict",
                    "This Idempotency-Key was already used with a "
                    "different request body. Use a new key for a new request.",
                )
                return
            if begin.state == "in_progress":
                await _error(
                    send,
                    409,
                    "idempotency_in_progress",
                    "A request with this Idempotency-Key is still running. Retry in a moment.",
                    retry_after_s=1.0,
                )
                return
            idem_hash = begin.key_hash

        # 7. keep usage records before a project (and its renders) is deleted
        m = _PROJECT_DELETE_RE.match(path)
        if method == "DELETE" and m:
            sync_ledger(p.db, m.group(1))

        await self._forward(scope, receive, send, body if needs_body else None, principal, idem_hash)

    def _rate_limit(self, scope: Scope, principal: Principal | None, job_start: bool) -> float | None:
        st = self.p.settings
        if principal is not None:
            plan = workspace_plan(self.p.db, principal.workspace_id)
            key, rate, burst = principal.rate_key, plan.rate_per_s, plan.burst
            job_rate, job_burst = plan.job_rate_per_s, plan.job_burst
        else:
            key, rate, burst = f"ip:{_client_ip(scope)}", st.anon_rate_per_s, st.anon_burst
            job_rate, job_burst = st.anon_rate_per_s / 10.0, max(1, st.anon_burst // 10)
        d = self.p.limiter.hit(key, rate_per_s=rate, burst=burst)
        if not d.allowed:
            return d.retry_after_s
        if job_start:
            dj = self.p.limiter.hit(key + ":jobs", rate_per_s=job_rate, burst=job_burst)
            if not dj.allowed:
                return dj.retry_after_s
        return None

    def _moderate(self, path: str, parsed: Any, principal: Principal | None) -> ModerationResult:
        worst = ModerationResult("allow", policy_version=self.p.moderator.version)
        worst_text = ""
        for text in texts_to_moderate(path, parsed):
            r = self.p.moderator.check_text(text)
            if r.decision == "block" or (r.decision == "flag" and worst.decision == "allow"):
                worst, worst_text = r, text
            if r.blocked:
                break
        if worst.decision != "allow":
            log_decision(
                self.p.db,
                worst,
                principal=principal.user_id if principal else None,
                route=path,
                text=worst_text,
            )
        return worst

    # ------------------------------------------------------------ downstream + response hooks
    async def _forward(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        body: bytes | None,
        principal: Principal | None,
        idem_hash: str | None,
    ) -> None:
        p = self.p
        st = p.settings
        path = str(scope.get("path", ""))
        method = str(scope.get("method", "GET")).upper()
        if body is not None:
            replayed = False

            async def receive_replay() -> Message:
                nonlocal replayed
                if not replayed:
                    replayed = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return await receive()

            downstream_receive: Receive = receive_replay
        else:
            downstream_receive = receive

        record_project = method == "POST" and path.rstrip("/") == f"{API}/projects" and principal is not None
        filter_projects = (
            method == "GET"
            and path.rstrip("/") == f"{API}/projects"
            and principal is not None
            and st.auth_enabled
        )
        sign_urls = st.signed_urls_enabled and principal is not None
        capture = record_project or filter_projects or sign_urls or idem_hash is not None
        delete_project = _PROJECT_DELETE_RE.match(path) if method == "DELETE" else None

        if not capture:
            status_box = [0]

            async def send_watch(message: Message) -> None:
                if message["type"] == "http.response.start":
                    status_box[0] = int(message["status"])
                await send(message)

            await self.app(scope, downstream_receive, send_watch)
            if delete_project and status_box[0] == 204:
                p.registry.forget(delete_project.group(1))
            return

        start: Message | None = None
        chunks: list[bytes] = []
        passthrough = False

        async def send_capture(message: Message) -> None:
            nonlocal start, passthrough
            if message["type"] == "http.response.start":
                start = message
                ctype = dict((k.lower(), v) for k, v in message.get("headers", [])).get(b"content-type", b"")
                if not ctype.startswith(b"application/json"):
                    passthrough = True
                    await send(message)
                return
            if message["type"] != "http.response.body":
                await send(message)
                return
            if passthrough:
                await send(message)
                return
            chunks.append(message.get("body", b"") or b"")
            if message.get("more_body", False):
                return
            assert start is not None
            out = self._post_process(
                b"".join(chunks),
                int(start["status"]),
                path,
                method,
                principal,
                record_project,
                filter_projects,
                sign_urls,
            )
            if idem_hash is not None:
                ctype = dict((k.lower(), v) for k, v in start.get("headers", [])).get(b"content-type", b"")
                p.idempotency.complete(idem_hash, int(start["status"]), ctype.decode(), out)
            headers = [(k, v) for k, v in start.get("headers", []) if k.lower() != b"content-length"]
            headers.append((b"content-length", str(len(out)).encode()))
            await send({"type": "http.response.start", "status": start["status"], "headers": headers})
            await send({"type": "http.response.body", "body": out})

        try:
            await self.app(scope, downstream_receive, send_capture)
        except BaseException:
            if idem_hash is not None:
                p.idempotency.abort(idem_hash)
            raise
        if idem_hash is not None and passthrough:
            p.idempotency.abort(idem_hash)
        if delete_project and start is not None and int(start["status"]) == 204:
            p.registry.forget(delete_project.group(1))

    def _post_process(
        self,
        raw: bytes,
        status: int,
        path: str,
        method: str,
        principal: Principal | None,
        record_project: bool,
        filter_projects: bool,
        sign_urls: bool,
    ) -> bytes:
        if not raw:
            return raw
        try:
            data = json.loads(raw)
        except ValueError:
            return raw
        changed = False
        if record_project and principal is not None and status == 201 and isinstance(data, dict):
            pid = data.get("id")
            if isinstance(pid, str):
                self.p.registry.record(pid, "project", principal.user_id, principal.workspace_id)
        if (
            filter_projects
            and principal is not None
            and isinstance(data, dict)
            and isinstance(data.get("items"), list)
        ):
            visible = self.p.registry.projects_in(list(principal.roles))
            data["items"] = [i for i in data["items"] if isinstance(i, dict) and i.get("id") in visible]
            changed = True
        if sign_urls and 200 <= status < 300:
            data = self.p.signer.sign_json(data)
            changed = True
        return json.dumps(data, ensure_ascii=False).encode() if changed else raw

    # ------------------------------------------------------------ media
    async def _files(self, scope: Scope, receive: Receive, send: Send, headers: dict[str, str]) -> None:
        p = self.p
        path = str(scope["path"])
        signed = UrlSigner.parse(path)
        if signed is not None:
            if not p.signer.verify(signed):
                await _error(
                    send,
                    403,
                    "forbidden",
                    "This media link has expired or is invalid. Reload the page to get fresh links.",
                )
                return
            new_path = "/files/" + signed.rel
            scope = dict(scope)
            scope["path"] = new_path
            scope["raw_path"] = new_path.encode()
            await self.app(scope, receive, send)
            return
        if not p.settings.signed_urls_enabled:
            await self.app(scope, receive, send)
            return
        token = _bearer(headers)
        principal = p.accounts.resolve_token(token) if token else None
        if principal is None:
            await _error(
                send, 401, "unauthorized", "Media URLs must be signed. Use the URLs returned by the API."
            )
            return
        m = _PROJECT_IN_FILE_RE.match(path[len("/files/") :])
        if m is not None:
            pid = m.group(1)
            decision = check_access(principal, p.registry, p.store, "GET", f"{API}/projects/{pid}")
            if not decision.allowed:
                await _error(send, 404, "not_found", "File not found.")
                return
        await self.app(scope, receive, send)

    # ------------------------------------------------------------ websockets
    async def _websocket(self, scope: Scope, receive: Receive, send: Send) -> None:
        p = self.p
        if not p.settings.auth_enabled:
            await self.app(scope, receive, send)
            return
        from urllib.parse import parse_qs

        qs = parse_qs((scope.get("query_string") or b"").decode())
        tokens = qs.get("access_token") or []
        token = tokens[0] if tokens else _bearer(_headers(scope))
        principal = p.accounts.resolve_token(token) if token else None
        if principal is None:
            await receive()  # websocket.connect
            await send({"type": "websocket.accept"})  # so the client sees the code
            await send({"type": "websocket.close", "code": 4401, "reason": "unauthorized"})
            return
        m = _PROJECT_WS_RE.search(str(scope.get("path", "")))
        if m is not None:
            d = check_access(principal, p.registry, p.store, "GET", f"{API}/projects/{m.group(1)}")
            if not d.allowed:
                await receive()  # websocket.connect
                await send({"type": "websocket.accept"})  # so the client sees the code
                await send({"type": "websocket.close", "code": 4404, "reason": "project not found"})
                return
        scope.setdefault("state", {})["principal"] = principal
        await self.app(scope, receive, send)
