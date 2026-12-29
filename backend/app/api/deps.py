"""Application context shared by the routers (store, job runner, event bus, LLM provider factory)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import Depends, Request
from starlette.requests import HTTPConnection

from app.ids import new_id
from app.jobs.events import EventBus
from app.jobs.handlers import JobServices
from app.jobs.runner import JobRunner
from app.llm.gateway import LLMProvider, get_provider
from app.logging_setup import redact
from app.settings import Settings
from app.store.db import utc_now
from app.store.repo import LLMCallRec, Store

llm_log = logging.getLogger("app.llm.calls")

LLMFactory = Callable[[str | None], LLMProvider]


@dataclass
class AppContext:
    settings: Settings
    store: Store
    events: EventBus
    runner: JobRunner
    services: JobServices
    llm_factory: LLMFactory

    def provider(self, name: str | None = None) -> LLMProvider:
        chosen = None if name in (None, "", "default") else name
        return self.llm_factory(chosen or self.settings.llm_provider)

    def llm_logger(self, project_id: str, scene_id: str | None) -> Callable[[dict[str, Any]], None]:
        """`log` callback for the planner/editor: one LLMCallLog row per call (FR-SCN-06)."""

        def log_fn(entry: dict[str, Any]) -> None:
            try:
                rec = LLMCallRec(
                    id=new_id("llm"),
                    project_id=project_id,
                    scene_id=str(entry.get("scene_id") or scene_id or "") or None,
                    purpose=str(entry.get("purpose", "")),
                    provider=str(entry.get("provider", "")),
                    model=str(entry.get("model", "")),
                    prompt_version=str(entry.get("prompt_version", "")),
                    prompt_hash=str(entry.get("prompt_hash", "")),
                    attempt=int(entry.get("attempt", 1)),
                    output=redact(str(entry.get("raw_output") or "")),
                    errors=[redact(str(e)) for e in (entry.get("errors") or [])],
                    input_tokens=int(entry.get("input_tokens") or 0),
                    output_tokens=int(entry.get("output_tokens") or 0),
                    latency_ms=float(entry.get("latency_ms") or 0.0),
                    validation_ok=bool(entry.get("ok")),
                    created_at=utc_now(),
                )
                self.store.insert_llm_call(rec)
                llm_log.info(
                    "llm call",
                    extra={
                        "purpose": rec.purpose,
                        "provider": rec.provider,
                        "model": rec.model,
                        "attempt": rec.attempt,
                        "ok": rec.validation_ok,
                        "input_tokens": rec.input_tokens,
                        "output_tokens": rec.output_tokens,
                        "latency_ms": round(rec.latency_ms, 1),
                        "project_id": project_id,
                        "scene_id": rec.scene_id,
                    },
                )
            except Exception:  # logging must never break the request
                llm_log.exception("could not store LLM call log")

        return log_fn


def default_llm_factory(name: str | None) -> LLMProvider:
    return get_provider(name)


def get_ctx(request: Request) -> AppContext:
    ctx: AppContext = request.app.state.ctx
    return ctx


def get_ctx_conn(conn: HTTPConnection) -> AppContext:
    ctx: AppContext = conn.app.state.ctx
    return ctx


Ctx = Annotated[AppContext, Depends(get_ctx)]
