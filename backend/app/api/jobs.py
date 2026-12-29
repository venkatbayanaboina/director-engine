"""Jobs (docs/06 §6, FR-PLT-01)."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from app.api.deps import Ctx
from app.api.errors import ApiError
from app.api.models import job_json, page

router = APIRouter(tags=["jobs"])

StatusFilter = Literal["queued", "running", "succeeded", "failed", "cancelled"]


@router.get("/jobs/{job_id}")
def get_job(ctx: Ctx, job_id: str) -> dict[str, Any]:
    return job_json(ctx.runner.status(job_id))


@router.get("/projects/{project_id}/jobs")
def list_jobs(
    ctx: Ctx,
    project_id: str,
    status: StatusFilter | None = None,
    limit: int = Query(50, ge=1, le=200),
    cursor: str | None = None,
) -> dict[str, Any]:
    ctx.store.get_project(project_id)
    items, nxt = ctx.store.list_jobs(project_id, status, limit, cursor)
    return page([job_json(j) for j in items], nxt)


@router.post("/jobs/{job_id}/cancel", status_code=202)
def cancel_job(ctx: Ctx, job_id: str) -> JSONResponse:
    before = ctx.runner.status(job_id)
    if before.status in ("succeeded", "failed", "cancelled"):
        raise ApiError(
            409,
            "job_not_cancellable",
            f"Job {job_id} already finished with status '{before.status}'; there is nothing to cancel.",
        )
    return JSONResponse(status_code=202, content=job_json(ctx.runner.cancel(job_id)))


@router.post("/jobs/{job_id}/retry", status_code=202)
def retry_job(ctx: Ctx, job_id: str) -> dict[str, Any]:
    rec = ctx.runner.status(job_id)
    if rec.status not in ("failed", "cancelled"):
        raise ApiError(
            409,
            "job_not_retryable",
            f"Job {job_id} is '{rec.status}'. Only failed or cancelled jobs can be retried; "
            "wait for it to finish or start a new job.",
        )
    new_id = ctx.runner.retry(job_id)
    return {"job_id": new_id, "id": new_id, "retry_of": job_id, "status": "queued"}
