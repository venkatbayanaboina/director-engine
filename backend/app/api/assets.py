"""Assets (docs/06 §7): the CC0 library (FR-AST-02/04), generated hero assets (FR-AST-05/06) and user
.glb uploads (FR-AST-07, NFR-SEC-04). Every asset has license metadata and a .glb url."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, File, Form, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from app.api.deps import Ctx
from app.api.errors import ApiError, not_found
from app.api.models import AssetGenerateBody
from app.assets import store as asset_store
from app.assets.generate import (
    AssetError,
    AssetRequest,
    cache_key,
    default_generator_name,
    generator_version,
    get_generator,
)
from app.assets.upload import (
    MAX_UPLOAD_BYTES,
    UploadError,
    inspect_glb_isolated,
    needs_attribution,
    normalize_license,
)
from app.jobs.handlers import asset_rec_json
from app.store.db import utc_now
from app.store.repo import AssetRec, NotFound

router = APIRouter(tags=["assets"])

try:
    from app.assets import library as _library
except ImportError:  # pragma: no cover - asset package missing
    _library = None  # type: ignore[assignment]


def _lib() -> Any:
    if _library is None:  # pragma: no cover
        raise ApiError(503, "assets_unavailable", "The asset library module is not installed on this server.")
    return _library


def asset_json(item: Any) -> dict[str, Any]:
    d: dict[str, Any] = item.model_dump(mode="json")
    d.pop("glb_path", None)
    d["glb_url"] = f"/api/v1/assets/{item.asset_id}/glb"
    return d


@router.get("/assets")
def list_assets(
    category: str | None = Query(None, max_length=64), q: str | None = Query(None, max_length=200)
) -> dict[str, Any]:
    try:
        items = _lib().search(category=category, q=q)
    except (OSError, ValueError) as exc:
        raise ApiError(
            503,
            "assets_unavailable",
            f"The asset library could not be loaded ({exc}). Rebuild assets_library/.",
        ) from exc
    return {"items": [asset_json(i) for i in items], "next_cursor": None}


@router.get("/assets/{asset_id}")
def get_asset(ctx: Ctx, asset_id: str) -> dict[str, Any]:
    if asset_store.ID_RE.match(asset_id):
        return asset_rec_json(_stored(ctx, asset_id))
    item = _lib().get(asset_id)
    if item is None:
        raise not_found("asset", asset_id)
    return asset_json(item)


def _stored(ctx: Ctx, asset_id: str) -> AssetRec:
    try:
        return ctx.store.get_asset(asset_id)
    except NotFound as exc:
        raise not_found("asset", asset_id) from exc


@router.get("/assets/{asset_id}/glb")
def get_asset_glb(ctx: Ctx, asset_id: str) -> FileResponse:
    if asset_store.ID_RE.match(asset_id):
        rec = _stored(ctx, asset_id)
        path = ctx.store.ws.abs(rec.glb_path)
        if not path.is_file():
            raise ApiError(404, "not_found", f"The .glb file of asset '{asset_id}' is missing.")
        return FileResponse(path, media_type="model/gltf-binary", filename=f"{asset_id}.glb")
    lib = _lib()
    if lib.get(asset_id) is None:  # only ids from the index are ever turned into paths
        raise not_found("asset", asset_id)
    path = Path(lib.glb_path(asset_id)).resolve()
    root = Path(lib.library_root()).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ApiError(
            404, "not_found", f"The .glb file of asset '{asset_id}' is missing. Rebuild assets_library/."
        )
    return FileResponse(path, media_type="model/gltf-binary", filename=f"{asset_id}.glb")


# ---------------------------------------------------------------- generation (FR-AST-05/06)
@router.post("/assets:generate", status_code=202)
def generate_asset(ctx: Ctx, body: AssetGenerateBody) -> JSONResponse:
    """Start an `asset` job; when the result is already cached the job is recorded as done (200)."""
    asset_store.register_asset_dir(asset_store.asset_dir(ctx.store.ws.root))
    if (body.scene_id is None) != (body.object_id is None):
        raise ApiError(
            422,
            "validation_error",
            "Give both scene_id and object_id to swap the asset into a scene, or neither.",
            [{"path": "object_id" if body.object_id is None else "scene_id", "issue": "missing"}],
        )
    project_id: str | None = None
    if body.scene_id is not None and body.object_id is not None:
        scene = ctx.store.get_scene(body.scene_id)
        project_id = scene.project_id
        if ctx.store.get_version(body.scene_id).scene.object(body.object_id) is None:
            raise not_found("object", body.object_id)
    image_sha: str | None = None
    if body.image_ref is not None:
        try:
            ref = ctx.store.get_reference_image(body.image_ref)
        except NotFound as exc:
            raise not_found("reference image", body.image_ref) from exc
        if project_id is not None and ref.project_id != project_id:
            raise not_found("reference image", body.image_ref)
        project_id = project_id or ref.project_id
        image_sha = ref.sha256
    name = body.generator or default_generator_name(ctx.settings.video_executor)
    try:
        get_generator(name)
    except AssetError as exc:
        raise ApiError(422, exc.code, exc.message) from exc
    payload = body.model_dump(mode="json")
    payload["generator"] = name
    req = AssetRequest(
        object_name=body.object_name,
        category=body.category,
        dimensions=body.dimensions,
        image_sha256=image_sha,
    )
    cached = ctx.store.find_asset_by_cache_key(cache_key(req, generator_version(name)))
    if cached is not None and body.scene_id is None:
        result = {"asset_id": cached.id, "cached": True, "asset": asset_rec_json(cached)}
        job = ctx.runner.record_completed("asset", payload, result, project_id=project_id)
        return JSONResponse(
            status_code=200,
            content={"job_id": job.id, "cached": True, "status": job.status, "result": result},
        )
    job_id = ctx.runner.submit("asset", payload, project_id=project_id)
    return JSONResponse(status_code=202, content={"job_id": job_id, "cached": False, "status": "queued"})


# ---------------------------------------------------------------- upload (FR-AST-07, NFR-SEC-04)
CHUNK = 1024 * 1024


def _save_upload(file: UploadFile, folder: Path) -> tuple[Path, str, int]:
    """Stream the upload to a temp file (≤ 50 MB). Returns (path, sha256 hex, size)."""
    fd, tmp = tempfile.mkstemp(suffix=".glb.partial", dir=folder)
    digest = hashlib.sha256()
    size = 0
    try:
        with os.fdopen(fd, "wb") as out:
            while chunk := file.file.read(CHUNK):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise ApiError(
                        413, "payload_too_large", "The .glb is larger than 50 MB; simplify the model."
                    )
                digest.update(chunk)
                out.write(chunk)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return Path(tmp), digest.hexdigest(), size


@router.post("/assets:upload", status_code=201)
def upload_asset(
    ctx: Ctx,
    file: Annotated[UploadFile, File()],
    license: Annotated[str, Form(min_length=1, max_length=80)],
    author: Annotated[str, Form(max_length=200)] = "",
    source_url: Annotated[str, Form(max_length=500)] = "",
    name: Annotated[str | None, Form(max_length=120)] = None,
    category: Annotated[str, Form(min_length=1, max_length=64)] = "prop.uploaded",
    project_id: Annotated[str | None, Form(max_length=64)] = None,
) -> JSONResponse:
    """Validate a user .glb in an isolated child process and store it by content hash.

    Identical bytes uploaded again return the existing asset (200) — its first uploader's license
    metadata is kept."""
    filename = file.filename or ""
    if not filename.lower().endswith(".glb"):
        raise ApiError(
            415,
            "unsupported_media_type",
            "Only binary glTF (.glb) files can be uploaded. Convert .gltf/.fbx/.obj/.usdz to .glb first.",
        )
    try:
        lic = normalize_license(license)
    except UploadError as exc:
        raise ApiError(
            exc.status, exc.code, exc.message, [{"path": "license", "issue": "not_allowed"}]
        ) from exc
    author, source_url = author.strip(), source_url.strip()
    if needs_attribution(lic) and (not author or not source_url):
        raise ApiError(
            422,
            "validation_error",
            f"{lic} requires attribution: give the author and the source URL.",
            [{"path": "author" if not author else "source_url", "issue": "required"}],
        )
    if source_url and not source_url.startswith(("https://", "http://")):
        raise ApiError(
            422,
            "validation_error",
            "source_url must be an http(s) URL.",
            [{"path": "source_url", "issue": "url"}],
        )
    if project_id is not None:
        ctx.store.get_project(project_id)
    ws = ctx.store.ws
    folder = asset_store.asset_dir(ws.root)
    folder.mkdir(parents=True, exist_ok=True)
    asset_store.register_asset_dir(folder)
    tmp, hex_digest, size = _save_upload(file, folder)
    try:
        with tmp.open("rb") as fh:
            head = fh.read(12)
        if len(head) < 12 or head[:4] != b"glTF":
            raise ApiError(
                415, "unsupported_media_type", "Not a .glb file: the 'glTF' magic bytes are missing."
            )
        asset_id = asset_store.make_asset_id("upload", hex_digest)
        existing = ctx.store.find_asset(asset_id)
        if existing is not None and ws.abs(existing.glb_path).is_file():
            return JSONResponse(status_code=200, content={**asset_rec_json(existing), "deduplicated": True})
        try:
            info = inspect_glb_isolated(tmp)
        except UploadError as exc:
            raise ApiError(exc.status, exc.code, exc.message) from exc
        final = folder / f"{hex_digest}.glb"
        os.replace(tmp, final)
    finally:
        tmp.unlink(missing_ok=True)
    rec = ctx.store.insert_asset(
        AssetRec(
            id=asset_id,
            kind="upload",
            project_id=project_id,
            name=(name or Path(filename).stem or "uploaded asset").strip()[:120] or "uploaded asset",
            category=category,
            license=lic,
            author=author or "uploader",
            source_url=source_url or "upload",
            content_hash="sha256:" + hex_digest,
            cache_key=None,
            glb_path=ws.rel(final),
            bytes=size,
            dimensions=[float(d) for d in info["dimensions"]],
            meta={
                "stats": info.get("stats", {}),
                "warnings": info.get("warnings", []),
                "native_center": info.get("center"),
                "original_filename": Path(filename).name[:200],
            },
            created_at=utc_now(),
        )
    )
    return JSONResponse(status_code=201, content={**asset_rec_json(rec), "deduplicated": False})
