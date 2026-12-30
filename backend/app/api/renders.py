"""Locks, passes, renders, scoring and backends (docs/06 §5; FR-VID-01, FR-PAS-*, FR-VID-*, FR-LCK-*)."""

from __future__ import annotations

import secrets
from typing import Any

from fastapi import APIRouter, Response
from fastapi.responses import FileResponse, JSONResponse

from app.api.deps import AppContext, Ctx
from app.api.errors import ApiError, not_found
from app.api.models import (
    LockBody,
    LookDraftsBody,
    LookPickBody,
    PassesBody,
    RenderBody,
    RerenderBody,
    SequenceBody,
    UpscaleBody,
    job_json,
    lock_json,
    page,
    render_json,
)
from app.jobs.handlers import (
    PassRequest,
    default_render_passes,
    find_cached_pass_set,
    identity_references,
    normalize_passes,
    pass_input_hash,
    pass_set_result,
    sequence_json,
)
from app.jobs.look_job import clear_look, current_look, list_draft_sets, pick_look, with_urls
from app.jobs.runner import JobError
from app.jobs.upscale_job import cached_upscale
from app.media.archive import zip_pass_set
from app.media.encode import video_info
from app.store.repo import LockRec
from app.video.anchor import check_anchor_model
from app.video.backends.common import resolve_params
from app.video.base import BackendCaps, RenderParams, VideoError, list_backends
from app.video.executor import modal_token_configured
from app.video.resample import validate_duration
from app.video.upscale import check_upscale, list_upscalers, output_size

router = APIRouter(tags=["locks", "renders"])


# ---------------------------------------------------------------- locks
@router.post("/scenes/{scene_id}/locks", status_code=201)
def create_lock(ctx: Ctx, scene_id: str, body: LockBody | None = None) -> dict[str, Any]:
    lock = ctx.store.create_lock(scene_id, body.version if body else None)
    return lock_json(lock, with_scene=False)


@router.get("/scenes/{scene_id}/locks")
def list_locks(ctx: Ctx, scene_id: str) -> dict[str, Any]:
    ctx.store.get_scene(scene_id)
    return page([lock_json(lk, with_scene=False) for lk in ctx.store.list_locks(scene_id)], None)


@router.get("/locks/{lock_id}")
def get_lock(ctx: Ctx, lock_id: str) -> dict[str, Any]:
    return lock_json(ctx.store.get_lock(lock_id), with_scene=True)


@router.api_route("/locks/{lock_id}", methods=["PUT", "PATCH", "DELETE"])
def mutate_lock(ctx: Ctx, lock_id: str) -> Response:
    ctx.store.get_lock(lock_id)
    raise ApiError(
        409,
        "lock_immutable",
        f"Lock {lock_id} is an immutable snapshot and cannot be changed or deleted. "
        "Edit the scene and create a new lock from the new version instead.",
    )


def _lock_shot(ctx: AppContext, lock_id: str, shot_id: str) -> LockRec:
    lock = ctx.store.get_lock(lock_id)
    if lock.scene.shot(shot_id) is None:
        raise not_found("shot", shot_id)
    return lock


# ---------------------------------------------------------------- passes
@router.post("/locks/{lock_id}/shots/{shot_id}/passes", status_code=202)
def start_passes(ctx: Ctx, lock_id: str, shot_id: str, body: PassesBody) -> Response:
    lock = _lock_shot(ctx, lock_id, shot_id)
    res = body.resolution or (lock.scene.render.resolution[0], lock.scene.render.resolution[1])
    req = PassRequest(
        passes=normalize_passes(body.passes),
        resolution=(res[0], res[1]),
        preview_mp4=body.preview_mp4,
        frame_step=body.frame_step,
    )
    payload = {"lock_id": lock_id, "shot_id": shot_id, **req.settings(), "preview_mp4": req.preview_mp4}
    cached = find_cached_pass_set(ctx.store, lock, shot_id, req)
    if cached is not None:
        job = ctx.runner.record_completed(
            "passes", payload, pass_set_result(ctx.store, cached, True), project_id=lock.project_id
        )
        return JSONResponse(
            status_code=200,
            content={"job_id": job.id, "cached": True, "status": job.status, "result": job.result},
        )
    job_id = ctx.runner.submit("passes", payload, project_id=lock.project_id)
    return JSONResponse(status_code=202, content={"job_id": job_id, "cached": False, "status": "queued"})


@router.get("/pass-sets/{pass_set_id}")
def get_pass_set(ctx: Ctx, pass_set_id: str) -> dict[str, Any]:
    return pass_set_result(ctx.store, ctx.store.get_pass_set(pass_set_id), True)


@router.get("/pass-sets/{pass_set_id}/zip")
def pass_set_zip(ctx: Ctx, pass_set_id: str) -> FileResponse:
    """FR-PRJ-04: frames + camera.json (+ preview) as a zip, built on first download and kept."""
    rec = ctx.store.get_pass_set(pass_set_id)
    ws = ctx.store.ws
    pass_dir = ws.abs(rec.dir_path)
    if not (pass_dir / "camera.json").is_file():
        raise ApiError(404, "not_found", "These passes were replaced or deleted. Render the passes again.")
    out = ws.abs(rec.zip_path) if rec.zip_path else pass_dir / "passes.zip"
    if not out.is_file():
        zip_pass_set(pass_dir, out)
        ctx.store.set_pass_set_zip(rec.id, ws.rel(out))
    return FileResponse(out, media_type="application/zip", filename=f"{rec.lock_id}_{rec.shot_id}_passes.zip")


# ---------------------------------------------------------------- backends
def _backend_available(caps: BackendCaps, executor: str) -> bool:
    if not caps.remote:
        return True
    return executor == "modal" and modal_token_configured()


@router.get("/backends")
def backends(ctx: Ctx) -> dict[str, Any]:
    executor = ctx.settings.video_executor.strip().lower()
    items = []
    for caps in list_backends():
        d = caps.model_dump(mode="json")
        d.update(
            id=caps.name,
            available=_backend_available(caps, executor),
            simulated=caps.remote and executor == "fake",
            executor=("local" if not caps.remote else executor),
        )
        items.append(d)
    return page(items, None)


# ---------------------------------------------------------------- renders
@router.post("/locks/{lock_id}/shots/{shot_id}/renders", status_code=202)
def start_render(ctx: Ctx, lock_id: str, shot_id: str, body: RenderBody) -> dict[str, Any]:
    lock = _lock_shot(ctx, lock_id, shot_id)
    shot = lock.scene.shot(shot_id)
    assert shot is not None
    backend = ctx.services.backend_factory(body.backend)  # VideoError unknown_backend -> 400
    caps = backend.capabilities()
    seed = body.seed if body.seed is not None else secrets.randbelow(2**31 - 1)
    params = RenderParams(
        tier=body.tier,
        seed=seed,
        controls=list(body.controls),
        control_profile=body.control_profile,
        conditioning_scale=body.conditioning_scale,
    )
    resolve_params(caps, params)  # tier / controls / resolution -> 422 unsupported_backend_params
    validate_duration(shot.duration_s, caps)  # frame count vs backend limits -> 422
    if (
        caps.remote
        and ctx.settings.video_executor.strip().lower() == "modal"
        and not modal_token_configured()
    ):
        raise VideoError(
            "gpu_unavailable",
            f"{caps.display_name} runs on Modal, but no Modal token is configured. Configure Modal "
            "(see docs/phase-reports/P4.md) or choose the fake_local backend.",
        )
    anchor = _check_anchor(body, caps)
    look = current_look(ctx.store.ws, lock, shot_id) if body.use_look and anchor is None else None
    if look is not None and not caps.supports_reference_image:
        look = None  # this backend cannot start from an image: render without the look
    if caps.requires_reference_image and look is None and anchor is None:
        raise VideoError(
            "unsupported_backend_params",
            f"{caps.display_name} starts from a picked look: make look drafts for this shot and pick "
            "one first (or enable a first-frame anchor).",
            details=[{"path": "backend", "issue": "needs_reference_image"}],
        )
    if look is not None and body.seed is None and look.get("seed") is not None:
        seed = int(look["seed"])  # the picked draft's seed, so the render starts like the draft
    payload = {
        "lock_id": lock_id,
        "shot_id": shot_id,
        "backend": body.backend,
        "tier": body.tier,
        "controls": list(body.controls),
        "control_profile": body.control_profile,
        "conditioning_scale": body.conditioning_scale,
        "seed": seed,
        "shot_prompt_override": body.shot_prompt_override,
        "auto_retry": body.auto_retry.model_dump(),
        "side_by_side": body.side_by_side,
    }
    if anchor is not None:
        payload["first_frame_anchor"] = anchor
    if look is not None:
        payload["look"] = {k: look[k] for k in ("sha256", "image", "seed", "draft_set_id")}
    if body.upscale is not None:
        _check_upscale_request(ctx, body.upscale.target, body.upscale.model)
        payload["upscale"] = body.upscale.model_dump()
    _check_identity_refs(ctx, lock, shot_id)
    job_id = ctx.runner.submit("render", payload, project_id=lock.project_id)
    return {"job_id": job_id, "seed": seed, "status": "queued", "look": payload.get("look")}


# ---------------------------------------------------------------- look drafts (Q6)
def _check_gpu_ready(ctx: AppContext, caps: BackendCaps) -> None:
    if (
        caps.remote
        and ctx.settings.video_executor.strip().lower() == "modal"
        and not modal_token_configured()
    ):
        raise VideoError(
            "gpu_unavailable",
            f"{caps.display_name} runs on Modal, but no Modal token is configured. Configure Modal "
            "(see docs/phase-reports/P4.md) or choose the fake_local backend.",
        )


@router.post("/locks/{lock_id}/shots/{shot_id}/look-drafts", status_code=202)
def start_look_drafts(ctx: Ctx, lock_id: str, shot_id: str, body: LookDraftsBody) -> dict[str, Any]:
    lock = _lock_shot(ctx, lock_id, shot_id)
    shot = lock.scene.shot(shot_id)
    assert shot is not None
    backend = ctx.services.backend_factory(body.backend)
    caps = backend.capabilities()
    if not caps.supports_reference_image or not hasattr(backend, "render_still"):
        raise VideoError(
            "unsupported_backend_params",
            f"{caps.display_name} cannot start a render from a picked frame, so look drafts would not "
            "be used. Choose Wan VACE or the fake backend.",
            details=[{"path": "backend", "issue": "no_reference_image"}],
        )
    params = RenderParams(tier=body.tier, controls=list(body.controls), control_profile=body.control_profile)
    resolve_params(caps, params)  # tier / controls -> 422
    validate_duration(shot.duration_s, caps)
    _check_gpu_ready(ctx, caps)
    first = body.seed if body.seed is not None else secrets.randbelow(2**31 - 10)
    seeds = [first + i for i in range(body.count)]
    payload = {
        "lock_id": lock_id,
        "shot_id": shot_id,
        "backend": body.backend,
        "tier": body.tier,
        "controls": list(body.controls),
        "control_profile": body.control_profile,
        "conditioning_scale": body.conditioning_scale,
        "seeds": seeds,
        "shot_prompt_override": body.shot_prompt_override,
    }
    job_id = ctx.runner.submit("look", payload, project_id=lock.project_id)
    return {"job_id": job_id, "seeds": seeds, "status": "queued", "remote": caps.remote}


@router.get("/locks/{lock_id}/shots/{shot_id}/look")
def get_look(ctx: Ctx, lock_id: str, shot_id: str) -> dict[str, Any]:
    lock = _lock_shot(ctx, lock_id, shot_id)
    ws = ctx.store.ws
    look = current_look(ws, lock, shot_id)
    return {
        "look": with_urls(ws, look) if look else None,
        "draft_sets": list_draft_sets(ws, lock, shot_id),
    }


@router.put("/locks/{lock_id}/shots/{shot_id}/look")
def set_look(ctx: Ctx, lock_id: str, shot_id: str, body: LookPickBody) -> dict[str, Any]:
    lock = _lock_shot(ctx, lock_id, shot_id)
    try:
        look = pick_look(ctx.store.ws, lock, shot_id, body.draft_set_id, body.seed)
    except JobError as exc:
        raise ApiError(404, exc.code, exc.message) from exc
    return {"look": with_urls(ctx.store.ws, look)}


@router.delete("/locks/{lock_id}/shots/{shot_id}/look", status_code=204)
def delete_look(ctx: Ctx, lock_id: str, shot_id: str) -> Response:
    lock = _lock_shot(ctx, lock_id, shot_id)
    clear_look(ctx.store.ws, lock, shot_id)
    return Response(status_code=204)


def _check_upscale_request(ctx: AppContext, target: str, model: str) -> None:
    info = check_upscale(target, model)  # unknown target / model -> 422
    executor = ctx.settings.video_executor.strip().lower()
    if info.remote and executor == "modal" and not modal_token_configured():
        raise VideoError(
            "gpu_unavailable",
            f"{info.display_name} runs on Modal, but no Modal token is configured. Configure Modal "
            "(see docs/phase-reports/P4.md) or choose the lanczos upscaler.",
        )


@router.get("/upscalers")
def upscalers(ctx: Ctx) -> dict[str, Any]:
    """ADR-018: available upscalers and output targets (1080p / 1440p / 2160p)."""
    return page(list_upscalers(ctx.settings.video_executor.strip().lower()), None)


@router.post("/renders/{render_id}/upscale", status_code=202)
def start_upscale(ctx: Ctx, render_id: str, body: UpscaleBody) -> JSONResponse:
    """Upscale an existing render. 200 + the variant when it already exists, else 202 + a job."""
    render = ctx.store.get_render(render_id)  # 404
    _check_upscale_request(ctx, body.target, body.model)
    source = ctx.store.ws.abs(render.video_path)
    width, height, _fps, _n = video_info(source)
    output_size(width, height, body.target)  # 422 when the target is not larger than the render
    hit = cached_upscale(render, body.target, body.model, ctx.services)
    if hit is not None:
        url = ctx.store.ws.url(ctx.store.ws.abs(hit["path"]))
        return JSONResponse({"cached": True, "upscale": {**hit, "url": url}}, status_code=200)
    payload = {"render_id": render_id, "target": body.target, "model": body.model}
    job_id = ctx.runner.submit("upscale", payload, project_id=render.project_id)
    return JSONResponse({"job_id": job_id, "cached": False, "status": "queued"}, status_code=202)


def _check_anchor(body: RenderBody, caps: BackendCaps) -> dict[str, Any] | None:
    a = body.first_frame_anchor
    if a is None or not a.enabled:
        return None
    model = check_anchor_model(a.model)  # blocked_model / unsupported_backend_params -> 422
    if not caps.supports_reference_image:
        raise VideoError(
            "unsupported_backend_params",
            f"{caps.display_name} cannot start from a reference image, so a first-frame anchor cannot be "
            "used. Choose a backend with supports_reference_image, or disable the anchor.",
            details=[{"path": "first_frame_anchor.enabled", "issue": "unsupported"}],
        )
    return {"enabled": True, "model": model}


def _check_identity_refs(ctx: AppContext, lock: LockRec, shot_id: str) -> None:
    """Fail fast (404) when a character's reference image id is unknown or from another project."""
    try:
        identity_references(ctx.store, lock, shot_id)
    except JobError as exc:
        raise ApiError(404, exc.code, exc.message) from exc


@router.get("/renders/{render_id}")
def get_render(ctx: Ctx, render_id: str) -> dict[str, Any]:
    r = ctx.store.get_render(render_id)
    return render_json(r, ctx.store.latest_score(render_id), ctx.store.ws)


@router.get("/locks/{lock_id}/renders")
def list_renders(ctx: Ctx, lock_id: str) -> dict[str, Any]:
    ctx.store.get_lock(lock_id)
    items = [
        render_json(r, ctx.store.latest_score(r.id), ctx.store.ws) for r in ctx.store.list_renders(lock_id)
    ]
    return page(items, None)


@router.post("/renders/{render_id}/score", status_code=202)
def rescore(ctx: Ctx, render_id: str) -> dict[str, Any]:
    r = ctx.store.get_render(render_id)
    job_id = ctx.runner.submit("score", {"render_id": render_id}, project_id=r.project_id)
    return {"job_id": job_id, "status": "queued", "job": job_json(ctx.store.get_job(job_id))}


# ---------------------------------------------------------------- sequences (FR-VID-13)
@router.post("/locks/{lock_id}/sequence", status_code=202)
def start_sequence(ctx: Ctx, lock_id: str, body: SequenceBody) -> dict[str, Any]:
    lock = ctx.store.get_lock(lock_id)
    for sid in body.shot_ids:
        if lock.scene.shot(sid) is None:
            raise not_found("shot", sid)
    chosen = body.render_ids or {}
    for sid, rid in chosen.items():
        if sid not in body.shot_ids:
            raise ApiError(
                422, "validation_error", f"render_ids names shot '{sid}', which is not in shot_ids.",
                [{"path": f"render_ids.{sid}", "issue": "not_in_shot_ids"}],
            )  # fmt: skip
        r = ctx.store.get_render(rid)
        if r.lock_id != lock.id or r.shot_id != sid:
            raise ApiError(
                422,
                "invalid_render",
                f"Render '{rid}' is not a render of shot '{sid}' in lock {lock.id}.",
                [{"path": f"render_ids.{sid}", "issue": "wrong_shot"}],
            )
    payload = {"lock_id": lock.id, "shot_ids": list(body.shot_ids), "render_ids": chosen}
    job_id = ctx.runner.submit("sequence", payload, project_id=lock.project_id)
    return {"job_id": job_id, "status": "queued"}


@router.get("/locks/{lock_id}/sequences")
def list_sequences(ctx: Ctx, lock_id: str) -> dict[str, Any]:
    ctx.store.get_lock(lock_id)
    return page([sequence_json(s, ctx.store) for s in ctx.store.list_sequences(lock_id)], None)


@router.get("/sequences/{sequence_id}")
def get_sequence(ctx: Ctx, sequence_id: str) -> dict[str, Any]:
    return sequence_json(ctx.store.get_sequence(sequence_id), ctx.store)


# ---------------------------------------------------------------- selective re-render (FR-VID-12)
def shot_hashes(lock: LockRec) -> dict[str, str]:
    """shot id -> input hash of its default passes (only objects visible in the shot count)."""
    req = default_render_passes(lock.scene)
    return {s.id: pass_input_hash(lock.scene, s.id, req) for s in lock.scene.shots}


@router.post("/locks/{lock_id}/rerender")
def rerender(ctx: Ctx, lock_id: str, body: RerenderBody) -> dict[str, Any]:
    lock = ctx.store.get_lock(lock_id)
    base = ctx.store.get_lock(body.base_lock_id)
    if base.scene_id != lock.scene_id:
        raise ApiError(
            422,
            "validation_error",
            f"Lock {base.id} belongs to another scene; compare locks of the same scene.",
            [{"path": "base_lock_id", "issue": "other_scene"}],
        )
    new_h, old_h = shot_hashes(lock), shot_hashes(base)
    shots = sorted(lock.scene.shots, key=lambda s: (s.order, s.id))
    changed = [s.id for s in shots if old_h.get(s.id) != new_h[s.id]]
    unchanged = [s.id for s in shots if old_h.get(s.id) == new_h[s.id]]
    jobs: list[dict[str, Any]] = []
    if body.render is not None:
        for sid in changed:
            started = start_render(ctx, lock.id, sid, body.render)
            jobs.append({"shot_id": sid, **started})
    return {
        "lock_id": lock.id,
        "base_lock_id": base.id,
        "changed": changed,
        "unchanged": unchanged,
        "hashes": {sid: new_h[sid] for sid in [s.id for s in shots]},
        "jobs": jobs,
    }
