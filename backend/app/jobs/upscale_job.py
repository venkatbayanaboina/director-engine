"""`upscale` job and the shared upscale step of the render pipeline (ADR-018).

Output: ``<render dir>/video_<target>_<model>.mp4``. The invisible watermark of the 720p source
carries through the upscale (re-embedded only if it did not — see `ensure_watermark`), then the
file is C2PA-labelled with an extra ``c2pa.resized`` action. The variant is recorded under the render's
``params.upscales[<target>_<model>]``; asking again for the same variant returns it (cached).
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2

from app.jobs.runner import JobContext, JobError
from app.media.encode import iter_video, video_info, write_mp4
from app.store.db import utc_now
from app.store.repo import RenderRec
from app.video.base import ProgressCb, VideoError
from app.video.upscale import UpscaleMeta, check_upscale, upscale_key, upscale_video

if TYPE_CHECKING:
    from app.jobs.handlers import JobServices

log = logging.getLogger(__name__)


def cached_upscale(
    render: RenderRec, target: str, model: str, services: JobServices
) -> dict[str, Any] | None:
    entry = (render.params.get("upscales") or {}).get(upscale_key(target, model))
    if entry and services.store.ws.abs(entry["path"]).is_file():
        return dict(entry)
    return None


def perform_upscale(
    services: JobServices,
    render_id: str,
    target: str,
    model: str,
    *,
    progress_cb: ProgressCb | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[dict[str, Any], bool]:
    """Upscale one render (or return the cached variant). Returns (record, cached)."""
    store, ws = services.store, services.store.ws
    render = store.get_render(render_id)
    check_upscale(target, model)
    hit = cached_upscale(render, target, model, services)
    if hit is not None:
        return hit, True

    src = ws.abs(render.video_path)
    dst = src.with_name(f"video_{upscale_key(target, model)}.mp4")
    wm_ctx = _watermark_context(render)
    meta: UpscaleMeta = upscale_video(
        src,
        dst,
        target=target,
        model=model,
        executor=services.settings.video_executor.strip().lower(),
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )
    payload_hex: str | None = None
    pst: Any = None
    if wm_ctx is not None:
        payload, key, pst = wm_ctx
        payload_hex = f"{payload:016x}"
        meta.extra["watermark"] = ensure_watermark(dst, payload, key)
    meta.path = ws.rel(dst)
    meta.created_at = utc_now()
    meta.provenance = _label(dst, render, meta, payload_hex, pst, services)
    record = meta.model_dump(mode="json")
    params = dict(render.params)
    params["upscales"] = {**(params.get("upscales") or {}), meta.key: record}
    store.update_render_params(render_id, params)
    return record, False


def _watermark_context(render: RenderRec) -> tuple[int, str, Any] | None:
    """(payload, key, platform settings) for the render's invisible watermark, if provenance is on."""
    try:
        from app.platform import watermark as wm
        from app.platform.settings import get_platform_settings
    except ImportError:  # platform package absent: no labelling
        return None
    pst = get_platform_settings()
    if not pst.provenance_enabled:
        return None
    return wm.make_payload(render.id, pst.watermark_issuer), pst.watermark_key.get_secret_value(), pst


DETECT_FRAMES = 24
DETECT_WIDTH = 1280  # the detector is resize-robust; checking at 720p keeps memory low for 4K


def ensure_watermark(path: Path, payload: int, key: str) -> dict[str, Any]:
    """Make sure the upscaled video carries the render's watermark (CMP-04).

    The 720p source was watermarked when it was labelled, and the mark survives resampling (measured:
    detected at 1080p/1440p/2160p with confidence ≈ 0.87). Embedding a second mark at 4K leaves faint
    blotches on flat areas, so the mark is only re-embedded when it did not carry through — e.g. a
    diffusion upscaler repainted the fine detail, or the source was never labelled."""
    from app.platform import watermark as wm

    def sample() -> list[Any]:
        out = []
        for i, rgb in enumerate(iter_video(path)):
            if i >= DETECT_FRAMES:
                break
            h, w = rgb.shape[:2]
            scale = DETECT_WIDTH / w
            out.append(cv2.resize(rgb, (DETECT_WIDTH, round(h * scale)), interpolation=cv2.INTER_AREA))
        return out

    det = wm.detect_frames(sample(), key, expected=payload)
    if det.detected:
        return {"method": "carried_from_source", "confidence": round(float(det.confidence), 3)}
    tmp = path.with_name(path.stem + ".rewm.mp4")
    write_mp4((wm.embed_frame(rgb, payload, key) for rgb in iter_video(path)), tmp, video_info(path)[2])
    os.replace(tmp, path)
    det2 = wm.detect_frames(sample(), key, expected=payload)
    return {
        "method": "embedded_after_upscale",
        "confidence": round(float(det2.confidence), 3),
        "detected": bool(det2.detected),
    }


def _label(
    dst: Any, render: RenderRec, meta: UpscaleMeta, payload_hex: str | None, pst: Any, services: JobServices
) -> dict[str, Any] | None:
    if payload_hex is None:
        return None
    try:
        from app.platform.provenance import label_watermarked_output

        res = label_watermarked_output(
            dst,
            render,
            payload_hex=payload_hex,
            extra_actions=[
                {
                    "action": "c2pa.resized",
                    "softwareAgent": {"name": "Director Engine upscale", "version": meta.upscale_version},
                    "parameters": {
                        "upscaler": meta.model,
                        "model_versions": meta.model_versions,
                        "from": meta.source_resolution,
                        "to": meta.resolution,
                    },
                }
            ],
            settings=pst,
            keys_dir=pst.keys_dir(services.store.ws.root),
        )
        return res.summary()
    except Exception as exc:  # labelling problems never fail the upscale
        log.warning("provenance labelling of upscale failed", extra={"error": str(exc)})
        return {"error": str(exc)}


def upscale_handler(services: JobServices) -> Callable[[JobContext], dict[str, Any]]:
    def run(ctx: JobContext) -> dict[str, Any]:
        p = ctx.payload
        try:
            record, cached = perform_upscale(
                services,
                str(p["render_id"]),
                str(p["target"]),
                str(p["model"]),
                progress_cb=lambda frac, stage: ctx.progress(5.0 + 90.0 * frac, stage),
                cancel_event=ctx.cancel,
            )
        except VideoError as exc:
            raise JobError(exc.code, exc.message, details=exc.details, retryable=False) from exc
        if not cached:
            gpu = record["gpu"]
            ctx.add_gpu(gpu["type"], gpu["seconds"], gpu["cost_estimate_usd"], gpu.get("cold_start_s", 0.0))
        url = services.store.ws.url(services.store.ws.abs(record["path"]))
        return {"render_id": p["render_id"], "cached": cached, "upscale": {**record, "url": url}}

    return run
