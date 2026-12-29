"""FastAPI application (docs/04 §6.1): API v1 under `/api/v1`, WebSocket events under `/ws`, workspace
media under `/files/...`, and the built web client (`frontend/dist`) at `/` when present.

Run (from `backend/`):  ../.venv/bin/uvicorn app.main:app --reload --port 8000
or:                      ../.venv/bin/python -m app
"""

from __future__ import annotations

import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from app.api import assets, exports, jobs, platform, projects, realtime, renders, scenes
from app.api.deps import AppContext, Ctx, LLMFactory, default_llm_factory
from app.api.errors import ApiError, install_error_handlers
from app.jobs.events import EventBus
from app.jobs.handlers import JobServices, build_handlers
from app.jobs.runner import JobRunner
from app.logging_setup import RequestContextMiddleware, configure_logging
from app.platform.context import PlatformContext, build_platform
from app.platform.middleware import PlatformMiddleware
from app.platform.observability import render_prometheus
from app.platform.openapi import install_openapi
from app.platform.settings import PlatformSettings, get_platform_settings
from app.settings import Settings, get_settings
from app.store import open_store

API_PREFIX = "/api/v1"
VERSION = "0.1.0"
LOCALHOST_ORIGIN_RE = r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"

log = logging.getLogger("app.main")

files_router = APIRouter(tags=["files"])


@files_router.get("/files/{path:path}")
def get_file(ctx: Ctx, path: str) -> FileResponse:
    """Workspace media (pass frames, videos, camera.json). Only files under `projects/` are served."""
    resolved = ctx.store.ws.resolve_public(path)
    if resolved is None:
        raise ApiError(
            404, "not_found", "File not found. Use the urls returned by the API (they start with /files/)."
        )
    return FileResponse(resolved)


health_router = APIRouter(tags=["health"])
metrics_router = APIRouter(tags=["platform"])


@metrics_router.get("/metrics", response_class=PlainTextResponse)
def metrics(request: Request) -> PlainTextResponse:
    """Prometheus text format (FR-PLT-08). Admin-only when auth is enabled (checked by the middleware)."""
    p: PlatformContext = request.app.state.platform
    return PlainTextResponse(
        render_prometheus(p.metrics, p.db), media_type="text/plain; version=0.0.4; charset=utf-8"
    )


@health_router.get("/health")
def health(ctx: Ctx) -> dict[str, Any]:
    return {
        "status": "ok",
        "version": VERSION,
        "db_schema_version": ctx.store.db.schema_version,
        "llm_provider": ctx.settings.llm_provider,
        "video_executor": ctx.settings.video_executor,
    }


def create_app(
    settings: Settings | None = None,
    *,
    llm_factory: LLMFactory | None = None,
    platform_settings: PlatformSettings | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    platform_settings = platform_settings or get_platform_settings()
    configure_logging(settings.log_level, settings.log_json)
    store = open_store(settings.workspace_dir)
    events = EventBus()
    services = JobServices(
        store=store,
        settings=settings,
        blender_slot=threading.Semaphore(settings.max_blender_jobs),
        events=events,  # asset swaps publish `scene.updated`
    )
    runner = JobRunner(
        store,
        events,
        build_handlers(services),
        max_blender=settings.max_blender_jobs,
        max_other=settings.max_jobs,
    )
    ctx = AppContext(
        settings=settings,
        store=store,
        events=events,
        runner=runner,
        services=services,
        llm_factory=llm_factory or default_llm_factory,
    )
    platform_ctx = build_platform(platform_settings, store)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        log.info(
            "server started", extra={"workspace": str(store.ws.root), "llm_provider": settings.llm_provider}
        )
        yield
        runner.shutdown(wait=False)
        log.info("server stopped")

    app = FastAPI(
        title="Director Engine API",
        version=VERSION,
        lifespan=lifespan,
        openapi_url=f"{API_PREFIX}/openapi.json",
        docs_url=f"{API_PREFIX}/docs",
        redoc_url=None,
    )
    app.state.ctx = ctx
    app.state.platform = platform_ctx
    install_error_handlers(app)
    # innermost first: platform (auth, limits, authz, moderation, quotas, idempotency, metrics) runs inside
    # CORS (so 401/429 responses carry CORS headers) and inside the request-id middleware.
    app.add_middleware(PlatformMiddleware, platform=platform_ctx)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_origin_regex=LOCALHOST_ORIGIN_RE,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "Content-Disposition", "Retry-After", "Idempotent-Replayed"],
    )
    app.add_middleware(RequestContextMiddleware)

    for r in (
        health_router,
        projects.router,
        scenes.router,
        renders.router,
        jobs.router,
        assets.router,
        exports.router,
        platform.router,
    ):
        app.include_router(r, prefix=API_PREFIX)
    app.include_router(realtime.router)
    app.include_router(files_router)
    app.include_router(metrics_router)
    install_openapi(app, auth_enabled=platform_settings.auth_enabled)

    dist = settings.web_dist
    if (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(dist), html=True), name="web")
    return app


_app: FastAPI | None = None


def __getattr__(name: str) -> Any:
    """`app.main:app` is created lazily, so importing this module (e.g. in tests) has no side effects."""
    global _app
    if name == "app":
        if _app is None:
            _app = create_app()
        return _app
    raise AttributeError(name)
