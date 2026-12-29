"""Error responses exactly per docs/06 §2:
`{"error": {"code", "message", "details": [...], "request_id"}}`.

Every message says what happened and what to do next (NFR-USE-02). Stack traces never reach clients.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.llm.errors import LLMError, LLMOutputInvalid, LLMUnavailable
from app.logging_setup import internal_error_body, redact, redact_obj, request_id_var
from app.scene.patch_engine import PatchError, error_path
from app.store.files import UnsafePathError
from app.store.repo import NotFound, VersionConflict
from app.video.base import VideoError

log = logging.getLogger("app.api.errors")

_HTTP_CODES = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "payload_too_large",
    415: "unsupported_media_type",
    429: "rate_limited",
}
_VIDEO_STATUS = {
    "unsupported_backend_params": 422,
    "blocked_model": 422,
    "unknown_backend": 400,
    "gpu_unavailable": 503,
    "render_failed": 502,
    "cancelled": 409,
}
_KIND_HINT = {
    "project": "Refresh the project list.",
    "scene": "It may have been deleted; open the project again to see its scenes.",
    "version": "List the scene's versions to see which exist.",
    "lock": "Create a new lock from a scene version.",
    "job": "Refresh the job list.",
    "render": "Refresh the render gallery.",
    "pass set": "Render the passes again.",
    "asset": "Search the asset library to see which assets exist.",
    "shot": "Pick a shot that exists in this scene.",
}


class ApiError(Exception):
    def __init__(
        self, status: int, code: str, message: str, details: list[dict[str, Any]] | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = details or []


def not_found(kind: str, ident: str) -> ApiError:
    hint = _KIND_HINT.get(kind, "Check the id and try again.")
    return ApiError(404, "not_found", f"{kind.capitalize()} '{ident}' was not found. {hint}")


def error_body(code: str, message: str, details: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "error": {
            "code": code,
            "message": redact(message),
            "details": redact_obj(details or []),
            "request_id": request_id_var.get() or "",
        }
    }


def error_response(
    status: int, code: str, message: str, details: list[dict[str, Any]] | None = None
) -> JSONResponse:
    return JSONResponse(status_code=status, content=error_body(code, message, details))


def _path(loc: tuple[int | str, ...]) -> str:
    parts = list(loc)
    if parts and parts[0] == "body":
        parts = parts[1:]
    return error_path(parts) if parts else "body"


def validation_details(exc: RequestValidationError) -> list[dict[str, Any]]:
    out = []
    for err in exc.errors()[:50]:
        out.append(
            {
                "path": _path(tuple(err.get("loc", ()))),
                "issue": err.get("type", "invalid"),
                "message": err.get("msg", ""),
            }
        )
    return out


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return error_response(exc.status, exc.code, exc.message, exc.details)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _HTTP_CODES.get(exc.status_code, "error" if exc.status_code < 500 else "internal_error")
        if exc.status_code == 404:
            message = (
                f"No API route matches {request.method} {request.url.path}. "
                "Check the URL against docs/06-api-spec.md."
            )
        elif exc.status_code == 405:
            message = (
                f"{request.method} is not allowed on {request.url.path}. Check the HTTP method in docs/06."
            )
        else:
            message = exc.detail if isinstance(exc.detail, str) else "The request could not be processed."
        return error_response(exc.status_code, code, message)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        details = validation_details(exc)
        first = details[0] if details else {"path": "body", "message": "invalid request"}
        message = (
            f"The request is invalid: {first['path']}: {first['message']}. "
            "Fix the listed fields and send the request again."
        )
        return error_response(400, "validation_failed", message, details)

    @app.exception_handler(NotFound)
    async def _not_found(_: Request, exc: NotFound) -> JSONResponse:
        e = not_found(exc.kind, exc.ident)
        return error_response(e.status, e.code, e.message)

    @app.exception_handler(VersionConflict)
    async def _conflict(_: Request, exc: VersionConflict) -> JSONResponse:
        return error_response(
            409,
            "version_conflict",
            f"Scene {exc.scene_id} is at version {exc.latest}, but the change was based on version "
            f"{exc.base_version}. Load version {exc.latest} and apply your change again.",
            [{"path": "base_version", "issue": "stale", "latest_version": exc.latest}],
        )

    @app.exception_handler(PatchError)
    async def _patch_error(_: Request, exc: PatchError) -> JSONResponse:
        if exc.code == "object_locked":
            return error_response(
                409,
                "object_locked",
                f"{exc.message}. Unlock the object first, then repeat the edit.",
                exc.details,
            )
        return error_response(
            400,
            "invalid_patch",
            f"The edit could not be applied: {exc.message}. Fix the listed operation and retry.",
            exc.details,
        )

    @app.exception_handler(LLMError)
    async def _llm_error(_: Request, exc: LLMError) -> JSONResponse:
        if isinstance(exc, LLMOutputInvalid):
            return error_response(
                422,
                "llm_output_invalid",
                f"{exc.message} Rephrase the request (simpler or more specific) and try again.",
                exc.details,
            )
        status = 503 if isinstance(exc, LLMUnavailable) else 502
        return error_response(
            status,
            "llm_unavailable",
            f"The language model is unavailable: {exc.message} Check DE_LLM_PROVIDER and the provider's API "
            "key in the server environment, then retry.",
            exc.details,
        )

    @app.exception_handler(VideoError)
    async def _video_error(_: Request, exc: VideoError) -> JSONResponse:
        return error_response(_VIDEO_STATUS.get(exc.code, 400), exc.code, exc.message, exc.details)

    @app.exception_handler(UnsafePathError)
    async def _unsafe(_: Request, exc: UnsafePathError) -> JSONResponse:
        return error_response(400, "bad_request", f"Invalid path or id ({exc}). Use ids returned by the API.")

    @app.exception_handler(Exception)
    async def _unexpected(
        _: Request, exc: Exception
    ) -> JSONResponse:  # pragma: no cover - middleware catches first
        log.error("unhandled error", exc_info=exc)
        return JSONResponse(status_code=500, content=internal_error_body(request_id_var.get() or ""))
