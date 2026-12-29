"""Video upscaling to 1080p / 1440p / 4K (ADR-018).

The video models render at ≤ 720p (Wan 2.2 VACE 1280×720, LTX 1280×704). Higher output is a separate
stage that runs **after** Camera Lock scoring, so the score always measures what the video model made:

    render (720p) → score → label → [upscale → watermark → C2PA label]  (per target, cached)

Upscalers:

* ``lanczos`` — OpenCV Lanczos-4 + a light unsharp mask on the CPU. No model, no detail is invented;
  it is the local stand-in and a safe "plain resize" option.
* ``seedvr2_3b`` / ``seedvr2_7b`` — SeedVR2 one-step diffusion video restoration (ByteDance-Seed,
  Apache-2.0 per the Hub model cards; dependency audit pending, docs/09 rule 3). Default remote model.
  Its card warns it can over-sharpen lightly degraded input such as 720p AI video, so it stays a
  choice, not a fixed step.
* ``flashvsr`` — FlashVSR (Apache-2.0 per the Hub model card; built on Wan 2.1 1.3B), a faster
  streaming alternative. Dependency audit pending.

Remote models run in ``backend/gpu/upscale_app.py`` on Modal (**never run yet**). With
``DE_VIDEO_EXECUTOR=fake`` (the default) a remote model is *simulated* with the Lanczos path and
labelled ``cpu-fake``/``simulated`` — the same convention as the video backends.

Frames are streamed (decode → upscale → watermark → encode one frame at a time), so a 4K job never
holds the whole video in memory: an 81-frame 3840×2160 clip is ~2 GB of raw RGB.
"""

from __future__ import annotations

import importlib
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from app.media.encode import iter_video, video_info, write_mp4
from app.video.base import ProgressCb, VideoError
from app.video.executor import GPU_UNAVAILABLE_MESSAGE, modal_token_configured
from app.video.pricing import estimate_cost_usd

U8 = npt.NDArray[np.uint8]
FrameHook = Callable[[U8], U8]

UPSCALE_VERSION = "ups-1"
MODAL_UPSCALE_APP = "director-engine-upscale"
MODAL_UPSCALE_CLASS = "UpscaleWorker"

Target = Literal["1080p", "1440p", "2160p"]
TARGETS: dict[str, tuple[int, int]] = {"1080p": (1920, 1080), "1440p": (2560, 1440), "2160p": (3840, 2160)}
TARGET_LABELS: dict[str, str] = {"1080p": "Full HD", "1440p": "QHD", "2160p": "4K UHD"}


class UpscalerInfo(BaseModel):
    name: str
    display_name: str
    license: str
    model_versions: dict[str, str]
    remote: bool
    gpu_type: str
    est_gpu_s_per_mpix_frame: float = 0.0  # cost estimate input (unmeasured; see P4 report)
    notes: str = ""


UPSCALERS: dict[str, UpscalerInfo] = {
    "lanczos": UpscalerInfo(
        name="lanczos",
        display_name="Lanczos resize (CPU, no model)",
        license="n/a — OpenCV (Apache-2.0)",
        model_versions={"opencv": cv2.__version__, "method": "INTER_LANCZOS4+unsharp"},
        remote=False,
        gpu_type="cpu-fake",
        notes="Plain resize: sharp and artefact-free, but adds no detail.",
    ),
    "seedvr2_3b": UpscalerInfo(
        name="seedvr2_3b",
        display_name="SeedVR2 3B (one-step diffusion video SR)",
        license="Apache-2.0 (Hub model card; dependency audit pending)",
        model_versions={"ByteDance-Seed/SeedVR2-3B": "main"},
        remote=True,
        gpu_type="H100",
        est_gpu_s_per_mpix_frame=0.35,
        notes="Default. Adds real detail; may over-sharpen light-degradation input (model card).",
    ),
    "seedvr2_7b": UpscalerInfo(
        name="seedvr2_7b",
        display_name="SeedVR2 7B (one-step diffusion video SR)",
        license="Apache-2.0 (Hub model card; dependency audit pending)",
        model_versions={"ByteDance-Seed/SeedVR2-7B": "main"},
        remote=True,
        gpu_type="H100",
        est_gpu_s_per_mpix_frame=0.8,
        notes="Higher quality, ~2x the cost of 3B.",
    ),
    "flashvsr": UpscalerInfo(
        name="flashvsr",
        display_name="FlashVSR (streaming diffusion video SR)",
        license="Apache-2.0 (Hub model card; dependency audit pending)",
        model_versions={"JunhaoZhuang/FlashVSR": "main"},
        remote=True,
        gpu_type="H100",
        est_gpu_s_per_mpix_frame=0.12,
        notes="Fastest diffusion option.",
    ),
}
DEFAULT_UPSCALER = "seedvr2_3b"


class UpscaleMeta(BaseModel):
    """What one upscale produced (stored under the render's ``params.upscales[key]``)."""

    key: str
    target: str
    model: str
    simulated: bool
    resolution: list[int]
    source_resolution: list[int]
    frames: int
    fps: float
    model_versions: dict[str, str]
    gpu: dict[str, Any]
    upscale_version: str = UPSCALE_VERSION
    seconds_wall: float = 0.0
    path: str = ""  # workspace-relative, set by the caller
    created_at: str = ""
    provenance: dict[str, Any] | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


def upscale_key(target: str, model: str) -> str:
    return f"{target}_{model}"


def list_upscalers(executor: str) -> list[dict[str, Any]]:
    out = []
    for info in UPSCALERS.values():
        d = info.model_dump(mode="json")
        d.update(
            id=info.name,
            available=(not info.remote) or (executor == "modal" and modal_token_configured()),
            simulated=info.remote and executor != "modal",
            targets=list(TARGETS),
        )
        out.append(d)
    return out


def check_upscale(target: str, model: str) -> UpscalerInfo:
    if target not in TARGETS:
        raise VideoError(
            "unsupported_backend_params",
            f"Unknown upscale target {target!r}. Choose one of: {', '.join(TARGETS)}.",
            details=[{"path": "upscale.target", "issue": "unknown"}],
        )
    info = UPSCALERS.get(model)
    if info is None:
        raise VideoError(
            "unsupported_backend_params",
            f"Unknown upscaler {model!r}. Choose one of: {', '.join(UPSCALERS)}.",
            details=[{"path": "upscale.model", "issue": "unknown"}],
        )
    return info


def output_size(width: int, height: int, target: str) -> tuple[int, int]:
    """Largest size that fits the target box with the source aspect ratio, in multiples of 8."""
    box_w, box_h = TARGETS[target]
    scale = min(box_w / width, box_h / height)
    w, h = int(width * scale) // 8 * 8, int(height * scale) // 8 * 8
    if w <= width or h <= height:
        raise VideoError(
            "unsupported_backend_params",
            f"The render is already {width}×{height}; {target} would not make it larger.",
            details=[{"path": "upscale.target", "issue": "not_larger"}],
        )
    return w, h


def lanczos_frame(rgb: U8, size: tuple[int, int]) -> U8:
    up = cv2.resize(rgb, size, interpolation=cv2.INTER_LANCZOS4)
    blur = cv2.GaussianBlur(up, (0, 0), sigmaX=1.2)
    sharp = cv2.addWeighted(up, 1.35, blur, -0.35, 0)  # light unsharp mask; no ringing at 0.35
    return np.asarray(sharp, dtype=np.uint8)


def _lanczos_frames(src: Path, size: tuple[int, int]) -> Iterator[U8]:
    for rgb in iter_video(src):
        yield lanczos_frame(rgb, size)


def _modal_frames(
    src: Path, info: UpscalerInfo, size: tuple[int, int], fps: float, timing: dict[str, float]
) -> Iterator[U8]:
    """Stream upscaled frames from the Modal worker (JPEG chunks). Not run yet (needs Modal)."""
    try:
        modal = importlib.import_module("modal")
    except ImportError as exc:
        raise VideoError("gpu_unavailable", GPU_UNAVAILABLE_MESSAGE, retryable=False) from exc
    if not modal_token_configured():
        raise VideoError("gpu_unavailable", GPU_UNAVAILABLE_MESSAGE, retryable=False)
    request = {
        "model": info.name,
        "model_versions": info.model_versions,
        "width": size[0],
        "height": size[1],
        "fps": fps,
        "upscale_version": UPSCALE_VERSION,
    }
    try:
        cls = modal.Cls.from_name(MODAL_UPSCALE_APP, MODAL_UPSCALE_CLASS)
        worker = cls.with_options(gpu=info.gpu_type)()
        chunks = worker.upscale.remote_gen(request, src.read_bytes())
    except Exception as exc:
        raise VideoError(
            "gpu_unavailable",
            f"Could not start the Modal upscale job: {type(exc).__name__}. "
            "Deploy backend/gpu/upscale_app.py.",
        ) from exc
    for chunk in chunks:
        if isinstance(chunk, dict):  # final metadata message
            timing["gpu_seconds"] = float(chunk.get("gpu_seconds", 0.0))
            timing["cold_start_s"] = float(chunk.get("cold_start_s", 0.0))
            continue
        for jpeg in chunk:
            bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise VideoError("render_failed", "The upscale worker returned an undecodable frame.")
            yield np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)


def upscale_video(
    src: Path,
    dst: Path,
    *,
    target: str,
    model: str,
    executor: str = "fake",
    frame_hook: FrameHook | None = None,
    progress_cb: ProgressCb | None = None,
    cancel_event: threading.Event | None = None,
) -> UpscaleMeta:
    """Upscale ``src`` into ``dst`` (MP4), streaming frame by frame. ``frame_hook`` runs on every
    output frame before encoding (used to embed the invisible watermark at full resolution)."""
    info = check_upscale(target, model)
    width, height, fps, n_frames = video_info(src)
    size = output_size(width, height, target)
    t0 = time.monotonic()
    timing: dict[str, float] = {}
    use_modal = info.remote and executor == "modal"
    frames = _modal_frames(src, info, size, fps, timing) if use_modal else _lanczos_frames(src, size)

    def pipeline() -> Iterator[U8]:
        for i, rgb in enumerate(frames):
            if cancel_event is not None and cancel_event.is_set():
                raise VideoError("cancelled", "The upscale was cancelled.")
            if rgb.shape[1] != size[0] or rgb.shape[0] != size[1]:
                rgb = np.asarray(cv2.resize(rgb, size, interpolation=cv2.INTER_LANCZOS4), dtype=np.uint8)
            yield frame_hook(rgb) if frame_hook is not None else rgb
            if progress_cb is not None and n_frames > 0:
                progress_cb(min(1.0, (i + 1) / n_frames), f"upscale {target}")

    enc = write_mp4(pipeline(), dst, fps)
    gpu_type = info.gpu_type if use_modal else "cpu-fake"
    gpu_s = timing.get("gpu_seconds", 0.0)
    est_gpu_s = info.est_gpu_s_per_mpix_frame * (size[0] * size[1] / 1e6) * enc.frames
    return UpscaleMeta(
        key=upscale_key(target, model),
        target=target,
        model=model,
        simulated=info.remote and not use_modal,
        resolution=[enc.width, enc.height],
        source_resolution=[width, height],
        frames=enc.frames,
        fps=fps,
        model_versions=dict(info.model_versions)
        if use_modal or not info.remote
        else {**info.model_versions, "executor": "local lanczos (simulated, no model run)"},
        gpu={
            "type": gpu_type,
            "seconds": gpu_s,
            "cost_estimate_usd": estimate_cost_usd(gpu_type, gpu_s),
            "cold_start_s": timing.get("cold_start_s", 0.0),
            # what the same job would cost on the real GPU (unmeasured estimate, P4 report)
            "projected_cost_usd": estimate_cost_usd(info.gpu_type, est_gpu_s) if info.remote else 0.0,
        },
        seconds_wall=round(time.monotonic() - t0, 3),
    )
