"""Shared render plumbing for all backends: validation, control packing, writing results."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
from pydantic import BaseModel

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
from app.video.controls import (
    CONTROLS_VERSION,
    ControlPack,
    build_control_pack,
    control_depth_range,
    control_schedule,
)
from app.video.pricing import PRICE_TABLE_VERSION, estimate_cost_usd
from app.video.resample import nearest_indices, validate_duration, validate_resolution
from app.video.segments import SEGMENTS_VERSION, Segment, plan_segments


@dataclass
class Prepared:
    """Resolved render settings plus the control packs. A shot longer than the backend's
    ``max_frames`` has several ``segments`` (Q5); their packs are built one at a time
    (:meth:`pack_for`) so a 60 s shot never holds all its controls in memory."""

    resolution: tuple[int, int]
    steps: int
    guidance: float
    n_frames: int
    timings_ms: dict[str, float]
    segments: list[Segment]
    src_indices: list[int]
    build_pack: Callable[[Segment], ControlPack]
    _first: ControlPack | None = field(default=None, repr=False)

    @property
    def segmented(self) -> bool:
        return len(self.segments) > 1

    def pack_for(self, i: int) -> ControlPack:
        if i == 0:
            if self._first is None:
                self._first = self.build_pack(self.segments[0])
            return self._first
        return self.build_pack(self.segments[i])

    @property
    def pack(self) -> ControlPack:
        """The control pack of a one-segment shot."""
        if self.segmented:
            raise ValueError("a segmented shot has one pack per segment: use pack_for(i)")
        return self.pack_for(0)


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
    try:
        segments = plan_segments(n, caps.max_frames, caps.frame_step, caps.min_frames)
    except ValueError as exc:
        raise VideoError(
            "unsupported_backend_params",
            f"This shot cannot be split into {caps.display_name} clips: {exc}.",
            details=[{"path": "shots[].duration_s", "issue": "unsplittable"}],
        ) from exc
    depth_range = control_depth_range(passes, n)
    segmented = len(segments) > 1

    def build(seg: Segment) -> ControlPack:
        return build_control_pack(
            passes,
            n,
            caps.fps,
            resolution,
            list(params.controls),
            control_profile=params.control_profile,
            include_fake_extras=include_fake_extras,
            frame_range=seg if segmented else None,
            depth_range=depth_range,
        )

    prep = Prepared(
        resolution=resolution,
        steps=steps,
        guidance=guidance,
        n_frames=n,
        timings_ms={},
        segments=segments,
        src_indices=nearest_indices(passes.camera.frame_count, n),
        build_pack=build,
    )
    prep.pack_for(0)  # validates and times the (first) pack up front
    prep.timings_ms["prepare_controls"] = (time.perf_counter() - t0) * 1000.0
    return prep


def prepare_still(
    caps: BackendCaps, inputs: ShotInputs, params: RenderParams, *, include_fake_extras: bool = False
) -> Prepared:
    """Like :func:`prepare`, for the shot's **first frame only** (Q6 look drafts): a one-frame pack
    with the same depth code as the full render, so the draft matches how the render starts."""
    t0 = time.perf_counter()
    resolution, steps, guidance = resolve_params(caps, params)
    try:
        passes = PassSet(inputs.pass_dir)
        passes.validate(["depth"])
    except PassSetError as exc:
        raise VideoError("unsupported_backend_params", exc.message, details=[{"path": "passes"}]) from exc
    n = validate_duration(passes.camera.duration_s, caps)
    depth_range = control_depth_range(passes, n)

    def build(seg: Segment) -> ControlPack:
        return build_control_pack(
            passes,
            n,
            caps.fps,
            resolution,
            list(params.controls),
            control_profile=params.control_profile,
            include_fake_extras=include_fake_extras,
            frame_range=seg,
            depth_range=depth_range,
        )

    prep = Prepared(
        resolution=resolution,
        steps=steps,
        guidance=guidance,
        n_frames=1,
        timings_ms={},
        segments=[(0, 0)],
        src_indices=nearest_indices(passes.camera.frame_count, n)[:1],
        build_pack=build,
    )
    prep.pack_for(0)
    prep.timings_ms["prepare_controls"] = (time.perf_counter() - t0) * 1000.0
    return prep


class StillResult(BaseModel):
    """One look draft (Q6): the shot's first frame as the video model would start it."""

    path: Path
    seed: int
    resolution: tuple[int, int]
    gpu_type: str
    gpu_seconds: float
    cost_estimate_usd: float
    model_versions: dict[str, str]


def write_still(
    rgb: U8Image,
    out_path: Path,
    *,
    seed: int,
    gpu_type: str,
    gpu_seconds: float,
    model_versions: dict[str, str],
) -> StillResult:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".partial.png")
    if not cv2.imwrite(str(tmp), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise VideoError("render_failed", "Could not write the look draft image.")
    tmp.replace(out_path)
    return StillResult(
        path=out_path,
        seed=seed,
        resolution=(int(rgb.shape[1]), int(rgb.shape[0])),
        gpu_type=gpu_type,
        gpu_seconds=round(gpu_seconds, 3),
        cost_estimate_usd=estimate_cost_usd(gpu_type, gpu_seconds),
        model_versions=model_versions,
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
    segments: list[dict[str, Any]] | None = None,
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
            "control_schedule": control_schedule(
                params.control_profile, prep.steps, params.conditioning_scale
            ),
            "controls_version": CONTROLS_VERSION,
        }
    )
    if prep.segmented:
        resolved["segments_version"] = SEGMENTS_VERSION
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
        control_frames=prep.src_indices,
        segments=segments or [],
    )
    tmp = out_dir / "render.json.partial"
    tmp.write_text(json.dumps(result.record(), indent=1), encoding="utf-8")
    tmp.replace(out_dir / "render.json")
    if progress_cb:
        progress_cb(1.0, "done")
    return result
