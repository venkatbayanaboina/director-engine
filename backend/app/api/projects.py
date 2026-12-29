"""Projects (docs/06 §3, FR-PRJ-01) and the per-project LLM call log (FR-SCN-06)."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, File, Query, Response, UploadFile

from app.api.deps import Ctx
from app.api.errors import ApiError
from app.api.models import ProjectBody, page, project_json
from app.assets.images import ImageError, decode_reference_image
from app.ids import new_id
from app.store.db import utc_now
from app.store.repo import ReferenceImageRec, Store

router = APIRouter(tags=["projects"])


@router.post("/projects", status_code=201)
def create_project(ctx: Ctx, body: ProjectBody) -> dict[str, Any]:
    return project_json(ctx.store.create_project(body.name), [])


@router.get("/projects")
def list_projects(
    ctx: Ctx, limit: int = Query(50, ge=1, le=200), cursor: str | None = None
) -> dict[str, Any]:
    items, nxt = ctx.store.list_projects(limit, cursor)
    return page([project_json(p) for p in items], nxt)


@router.get("/projects/{project_id}")
def get_project(ctx: Ctx, project_id: str) -> dict[str, Any]:
    p = ctx.store.get_project(project_id)
    return project_json(p, ctx.store.list_scenes(project_id))


@router.patch("/projects/{project_id}")
def rename_project(ctx: Ctx, project_id: str, body: ProjectBody) -> dict[str, Any]:
    p = ctx.store.rename_project(project_id, body.name)
    return project_json(p, ctx.store.list_scenes(project_id))


@router.delete("/projects/{project_id}", status_code=204)
def delete_project(ctx: Ctx, project_id: str) -> Response:
    ctx.store.get_project(project_id)
    ctx.runner.cancel_project(project_id)
    ctx.store.delete_project(project_id)
    return Response(status_code=204)


@router.get("/projects/{project_id}/llm-calls")
def list_llm_calls(
    ctx: Ctx,
    project_id: str,
    limit: int = Query(50, ge=1, le=200),
    cursor: str | None = None,
) -> dict[str, Any]:
    ctx.store.get_project(project_id)
    items, nxt = ctx.store.list_llm_calls(project_id, limit, cursor)
    return page([i.model_dump(mode="json") for i in items], nxt)


# ---------------------------------------------------------------- identity references (FR-VID-11)
MAX_REFERENCE_BYTES = 10 * 1024 * 1024


def reference_json(rec: ReferenceImageRec, store: Store) -> dict[str, Any]:
    return {
        "image_id": rec.id,
        "project_id": rec.project_id,
        "url": store.ws.url(store.ws.abs(rec.path)),
        "width": rec.width,
        "height": rec.height,
        "format": rec.format,
        "bytes": rec.bytes,
        "sha256": rec.sha256,
        "created_at": rec.created_at,
    }


@router.post("/projects/{project_id}/references", status_code=201)
def upload_reference(ctx: Ctx, project_id: str, file: Annotated[UploadFile, File()]) -> dict[str, Any]:
    """A PNG/JPEG (≤ 10 MB) for `character.*` objects' `references.image_ids`. It is decoded with
    Pillow (decompression-bomb limit) and re-encoded as PNG, dropping metadata."""
    ctx.store.get_project(project_id)
    data = file.file.read(MAX_REFERENCE_BYTES + 1)
    if len(data) > MAX_REFERENCE_BYTES:
        raise ApiError(413, "payload_too_large", "The reference image is larger than 10 MB.")
    try:
        img = decode_reference_image(data)
    except ImageError as exc:
        raise ApiError(exc.status, exc.code, exc.message) from exc
    ws = ctx.store.ws
    image_id = "img_" + new_id("ast")[4:]
    path = ws.join(ws.project_dir(project_id), "references", f"{image_id}.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(img.png)
    rec = ctx.store.insert_reference_image(
        ReferenceImageRec(
            id=image_id,
            project_id=project_id,
            path=ws.rel(path),
            sha256=img.sha256,
            width=img.width,
            height=img.height,
            format=img.source_format,
            bytes=len(img.png),
            created_at=utc_now(),
        )
    )
    return reference_json(rec, ctx.store)


@router.get("/projects/{project_id}/references")
def list_references(ctx: Ctx, project_id: str) -> dict[str, Any]:
    ctx.store.get_project(project_id)
    return page([reference_json(r, ctx.store) for r in ctx.store.list_reference_images(project_id)], None)
