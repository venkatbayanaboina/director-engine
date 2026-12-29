"""OpenAPI document (FR-PLT-05: "documented in OpenAPI"): security schemes, global security, public
routes marked `security: []`, tag descriptions, error schema. Served at `/api/v1/openapi.json`;
exported to `docs/openapi.json` by `scripts/export_openapi.py`.
"""

from __future__ import annotations

import re
import warnings
from typing import Any, Final

from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi

TAGS: Final[list[dict[str, str]]] = [
    {"name": "health", "description": "Liveness and versions."},
    {
        "name": "auth",
        "description": "Sign-up, sign-in (email + password; OAuth providers PENDING), sessions.",
    },
    {"name": "account", "description": "The caller's account, API keys, GDPR export and deletion."},
    {"name": "workspaces", "description": "Team workspaces with owner / editor / viewer roles."},
    {"name": "projects", "description": "Projects (owned by a workspace when auth is enabled)."},
    {"name": "scenes", "description": "Generate, edit, validate and version scene graphs."},
    {"name": "renders", "description": "Locks, passes, renders and Camera Lock scoring."},
    {"name": "jobs", "description": "Long-running jobs (queued → running → succeeded / failed / cancelled)."},
    {"name": "assets", "description": "Asset library."},
    {"name": "exports", "description": "Camera export to Nuke (.chan), USD (.usda) and FBX (ASCII)."},
    {"name": "provenance", "description": "C2PA content credentials + invisible watermark verification."},
    {"name": "billing", "description": "Plans, usage metering, subscriptions, invoices and webhooks."},
    {"name": "platform", "description": "Server configuration, content policy, feature flags."},
    {"name": "admin", "description": "Admin summary (admins only when auth is enabled)."},
    {"name": "files", "description": "Workspace media (signed, time-limited URLs when auth is enabled)."},
]
PUBLIC_PATH_PREFIXES: Final = (
    "/api/v1/health",
    "/api/v1/auth/",
    "/api/v1/plans",
    "/api/v1/billing/webhooks/",
    "/api/v1/platform/config",
)
ERROR_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "required": ["error"],
    "properties": {
        "error": {
            "type": "object",
            "required": ["code", "message", "details", "request_id"],
            "properties": {
                "code": {"type": "string", "examples": ["unauthorized", "rate_limited", "quota_exceeded"]},
                "message": {"type": "string"},
                "details": {"type": "array", "items": {"type": "object"}},
                "request_id": {"type": "string"},
                "retry_after_s": {"type": "number", "description": "429 responses only"},
            },
        }
    },
}


def build_openapi(app: FastAPI, *, auth_enabled: bool) -> dict[str, Any]:
    with warnings.catch_warnings():
        # duplicate ids of multi-method routes are made unique below (_dedupe_operation_ids)
        warnings.filterwarnings("ignore", message="Duplicate Operation ID", category=UserWarning)
        schema = _base_openapi(app)
    return _decorate(schema, auth_enabled=auth_enabled)


def _base_openapi(app: FastAPI) -> dict[str, Any]:
    auth_note = "see `GET /platform/config` (`auth_enabled`)"
    return get_openapi(
        title=app.title,
        version=app.version,
        description=(
            "Director Engine public API v1: text → 3D scene graph → controlled video with a Camera "
            "Lock Score.\n\n"
            "**Auth:** `Authorization: Bearer <token>` with a session token (`des_…`, from `POST "
            "/auth/login`) "
            "or an API key (`de_live_…` / `de_test_…`, from `POST /keys`). "
            f"Enforcement on a given server: {auth_note}.\n\n"
            "**Errors:** `{error: {code, message, details, request_id}}`; 429 `rate_limited` / "
            "`quota_exceeded` "
            "carry `retry_after_s` and a `Retry-After` header.\n\n"
            "**Idempotency:** send `Idempotency-Key` on job-starting POSTs; repeats within 24 h "
            "replay the first "
            "response (`Idempotent-Replayed: true`)."
        ),
        routes=app.routes,
        tags=TAGS,
    )


def _decorate(schema: dict[str, Any], *, auth_enabled: bool) -> dict[str, Any]:
    comps = schema.setdefault("components", {})
    comps.setdefault("securitySchemes", {})
    comps["securitySchemes"]["bearerAuth"] = {
        "type": "http",
        "scheme": "bearer",
        "description": "Session token (des_…) or API key (de_live_… / de_test_…).",
    }
    comps.setdefault("schemas", {})["Error"] = ERROR_SCHEMA
    schema["security"] = [{"bearerAuth": []}]
    for path, ops in schema.get("paths", {}).items():
        public = path.startswith(PUBLIC_PATH_PREFIXES)
        for method, op in ops.items():
            if not isinstance(op, dict):
                continue
            if public:
                op["security"] = []
            responses = op.setdefault("responses", {})
            if not public:
                responses.setdefault(
                    "401",
                    {
                        "description": "Missing or invalid credentials",
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Error"}}},
                    },
                )
            responses.setdefault(
                "429",
                {
                    "description": "rate_limited / quota_exceeded",
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Error"}}},
                },
            )
            if method == "post" and any(
                s in path for s in (":generate", "/passes", "/renders", "/score", "/retry", "/chat-edit")
            ):
                params = op.setdefault("parameters", [])
                if not any(p.get("name") == "Idempotency-Key" for p in params if isinstance(p, dict)):
                    params.append(
                        {
                            "name": "Idempotency-Key",
                            "in": "header",
                            "required": False,
                            "schema": {"type": "string", "maxLength": 255},
                            "description": "Replays the first response for 24 h.",
                        }
                    )
    _dedupe_operation_ids(schema)
    return schema


_METHOD_SUFFIX = re.compile(r"_(get|put|post|patch|delete|head|options)$")


def _dedupe_operation_ids(schema: dict[str, Any]) -> None:
    """Multi-method routes share an operationId whose method suffix depends on set ordering; make
    each one unique and deterministic (`<name>_<method>`) so the exported document is stable."""
    seen: dict[str, int] = {}
    ops = [
        (m, op)
        for item in schema.get("paths", {}).values()
        for m, op in item.items()
        if isinstance(op, dict) and "operationId" in op
    ]
    for _, op in ops:
        seen[op["operationId"]] = seen.get(op["operationId"], 0) + 1
    for method, op in ops:
        if seen[op["operationId"]] > 1:
            op["operationId"] = f"{_METHOD_SUFFIX.sub('', op['operationId'])}_{method}"


def install_openapi(app: FastAPI, *, auth_enabled: bool) -> None:
    def custom() -> dict[str, Any]:
        if app.openapi_schema is None:
            app.openapi_schema = build_openapi(app, auth_enabled=auth_enabled)
        return app.openapi_schema

    app.openapi = custom  # type: ignore[method-assign]
