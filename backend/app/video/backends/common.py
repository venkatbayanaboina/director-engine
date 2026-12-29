"""Shared render plumbing for all backends: validation, control packing, writing results."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from app.media.encode import write_mp4
from app.media.passes import PassKind, PassSet, PassSetError, U8Image
from app.video.base import (
    BackendCaps,
    GpuUsage,
    ProgressCb,
    RenderParams,
    RenderResult,
    ShotInputs,
    VideoError,
)
from app.video.controls import ControlPack, build_control_pack
from app.video.pricing import PRICE_TABLE_VERSION, estimate_cost_usd
from app.video.resample import validate_duration, validate_resolution


@dataclass
class Prepared:
    pack: ControlPack
    resolution: tuple[int, int]
    steps: int
    guidance: float
    n_frames: int
    timings_ms: dict[str, float]


def resolve_params(caps: BackendCaps, params: RenderParams) -> tuple[tuple[int, int], int, float]:
    if params.tier not in caps.tiers:
        raise VideoError(
            "unsupported_backend_params",
            f"{caps.display_name} does not offer the '{params.tier}' tier "
            f"(available: {', '.join(caps.tiers)}).",
            details=[{"path": "tier", "issue": "unsupported"}],
        )
    bad = [c for c in params.controls if c not in caps.controls]
    if bad or not params.controls:
        raise VideoError(
            "unsupported_backend_params",
            f"{caps.display_name} supports controls {list(caps.controls)}; got {params.controls}.",
            details=[{"path": "controls", "issue": "unsupported"}],
        )
    if "depth" not in params.controls:
        raise VideoError(
            "unsupported_backend_params",
            "The depth control is required (geometry lock).",
            details=[{"path": "controls", "issue": "depth_required"}],
        )
    res = validate_resolution(params.resolution or caps.resolutions[params.tier], caps)
    steps = params.steps or caps.default_steps[params.tier]
    guidance = params.guidance if params.guidance is not None else caps.default_guidance[params.tier]
    return res, steps, guidance


def prepare(
    caps: BackendCaps, inputs: ShotInputs, params: RenderParams, *, include_fake_extras: bool = False
) -> Prepared:
    t0 = time.perf_counter()
    resolution, steps, guidance = resolve_params(caps, params)
    if inputs.reference_image is not None and not caps.supports_reference_image:
        raise VideoError(
            "unsupported_backend_params",
            f"{caps.display_name} does not accept a reference image.",
            details=[{"path": "reference_image", "issue": "unsupported"}],
        )
    try:
        passes = PassSet(inputs.pass_dir)
        kinds: list[PassKind] = ["depth"]
        if "edge" in params.controls and passes.has("edge"):
            kinds.append("edge")
        passes.validate(kinds)
    except PassSetError as exc:
        raise VideoError("unsupported_backend_params", exc.message, details=[{"path": "passes"}]) from exc
    n = validate_duration(passes.camera.duration_s, caps)
    pack = build_control_pack(
        passes, n, caps.fps, resolution, list(params.controls), include_fake_extras=include_fake_extras
    )
    return Prepared(
        pack=pack,
        resolution=resolution,
        steps=steps,
        guidance=guidance,
        n_frames=n,
        timings_ms={"prepare_controls": (time.perf_counter() - t0) * 1000.0},
    )


def check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise VideoError("cancelled", "The render was cancelled.")


def finish(
    *,
    caps: BackendCaps,
    inputs: ShotInputs,
    params: RenderParams,
    prep: Prepared,
    frames: Iterable[U8Image],
    out_dir: Path,
    model_versions: dict[str, str],
    gpu_type: str,
    gpu_seconds: float,
    cold_start_s: float,
    progress_cb: ProgressCb | None,
) -> RenderResult:
    """Encode the MP4, write ``render.json`` (both before returning, NFR-REL-02), build the result."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    info = write_mp4(frames, out_dir / "video.mp4", caps.fps)
    prep.timings_ms["encode"] = (time.perf_counter() - t0) * 1000.0
    if info.frames != prep.n_frames:
        raise VideoError(
            "render_failed", f"The backend produced {info.frames} frames; expected {prep.n_frames}."
        )
    resolved = params.model_dump(mode="json")
    resolved.update(
        {
            "resolution": list(prep.resolution),
            "steps": prep.steps,
            "guidance": prep.guidance,
            "gpu_type": gpu_type,
        }
    )
    result = RenderResult(
        backend=caps.name,
        video_path=Path(info.path),
        frames=info.frames,
        fps=caps.fps,
        resolution=(info.width, info.height),
        codec=info.codec,
        model_versions=model_versions,
        params=resolved,
        seed=params.seed,
        prompt=inputs.prompt,
        template_version=inputs.template_version,
        input_hash=inputs.input_hash,
        gpu=GpuUsage(
            type=gpu_type,
            seconds=round(gpu_seconds, 3),
            cost_estimate_usd=estimate_cost_usd(gpu_type, gpu_seconds),
            cold_start_s=round(cold_start_s, 3),
            price_table_version=PRICE_TABLE_VERSION,
        ),
        timings_ms={k: round(v, 1) for k, v in prep.timings_ms.items()},
        control_frames=prep.pack.src_indices,
    )
    tmp = out_dir / "render.json.partial"
    tmp.write_text(json.dumps(result.record(), indent=1), encoding="utf-8")
    tmp.replace(out_dir / "render.json")
    if progress_cb:
        progress_cb(1.0, "done")
    return result
