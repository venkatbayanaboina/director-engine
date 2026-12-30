"""Base class for backends whose model runs on a remote GPU (Modal) via an executor.

A shot longer than the backend's ``max_frames`` (Q5, ``caps.supports_continuation``) is sent as
one executor call per segment (app/video/segments.py, seg-2). Segment i > 0 gets the previous
segment's frames where they overlap as **kept** frames (in the control pack, ``keep_rgb``), and the
overlap is cross-faded when stitching. A picked look / first-frame anchor is segment 0's kept frame
0, and (``STYLE_REFERENCE``) every segment also gets the look, or the shot's first rendered frame,
as a VACE reference image (``style_rgb``). Segments run one after another."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel

from app.video.backends.common import (
    StillResult,
    check_cancel,
    finish,
    prepare,
    prepare_still,
    write_still,
)
from app.video.base import BackendCaps, ProgressCb, RenderParams, RenderResult, ShotInputs, VideoError
from app.video.controls import ControlPack, control_schedule
from app.video.executor import Executor, ExecutorRequest, encode_jpeg, get_executor, run_with_infra_retry
from app.video.segments import Stitcher, keep_range

WRONG_RESOLUTION = "The GPU worker returned frames at the wrong resolution."
# Q6 fix: give every clip the look (or, without one, the shot's first frame) as a VACE reference
# image, so colour and lighting hold across the shot and across chained segments.
STYLE_REFERENCE = True

# Versions pinned in the GPU image (backend/gpu/video_app.py). TODO-verify on first deploy.
DIFFUSERS_VERSION = "0.43.0"
TORCH_VERSION = "2.8.0"


class ModelSpec(BaseModel):
    """One model artifact. ``revision`` must be a commit hash before production (docs/09 §4)."""

    role: str
    repo_id: str
    revision: str
    filename: str | None = None
    license: str
    license_status: str  # "approved" | "conditional" | "TODO-verify"

    def version_string(self) -> str:
        f = f"/{self.filename}" if self.filename else ""
        return f"{self.repo_id}{f}@{self.revision}"


class RemoteBackend:
    """Subclasses set ``name``, ``caps``, ``model_key`` and implement :meth:`models`."""

    name: str = ""
    caps: BackendCaps
    model_key: str = ""
    default_gpu: str = "H100"
    timeout_s: int = 900

    def __init__(self, executor: Executor | None = None) -> None:
        self._executor = executor

    def capabilities(self) -> BackendCaps:
        return self.caps

    def models(self, params: RenderParams) -> list[ModelSpec]:
        raise NotImplementedError

    def check_models(self, params: RenderParams) -> None:
        """Hook for license guards (e.g. LTX-2.x is blocked). Raise ``VideoError`` to refuse."""

    def request_extra(self, params: RenderParams) -> dict[str, object]:
        return {}

    def pack_extras(self, pack: ControlPack, inputs: ShotInputs, i: int) -> None:
        """Hook: add backend-specific arrays to segment ``i``'s control pack before it is sent."""

    def video_params(self, params: RenderParams) -> RenderParams:
        """Hook: adjust params for a (multi-frame) video render, e.g. a step floor. Stills are not
        adjusted (one frame holds up at fewer steps)."""
        return params

    def model_versions(self, params: RenderParams) -> dict[str, str]:
        versions = {m.role: m.version_string() for m in self.models(params)}
        versions["diffusers"] = DIFFUSERS_VERSION
        versions["torch"] = TORCH_VERSION
        return versions

    def render(
        self,
        inputs: ShotInputs,
        params: RenderParams,
        out_dir: Path,
        progress_cb: ProgressCb | None = None,
        cancel_event: threading.Event | None = None,
    ) -> RenderResult:
        self.check_models(params)
        params = self.video_params(params)
        executor = self._executor or get_executor()
        prep = prepare(self.caps, inputs, params, include_fake_extras=executor.name == "local_fake")
        gpu_type = params.gpu_type or self.default_gpu
        if gpu_type not in ("H100", "L40S", "A100-80GB"):
            raise VideoError(
                "unsupported_backend_params",
                f"GPU type {gpu_type!r} is not supported (use H100 or L40S).",
                details=[{"path": "gpu_type", "issue": "unsupported"}],
            )
        versions = self.model_versions(params)
        base_request = ExecutorRequest(
            backend=self.name,
            model_key=self.model_key,
            gpu_type=gpu_type,
            timeout_s=self.timeout_s,
            model_versions=versions,
            prompt=inputs.prompt,
            negative_prompt=inputs.negative_prompt,
            seed=params.seed,
            steps=prep.steps,
            guidance=prep.guidance,
            # LTX (and workers older than ctl-2) use this constant; the expert override or 1.0.
            conditioning_scale=1.0 if params.conditioning_scale is None else params.conditioning_scale,
            control_profile=params.control_profile,
            control_schedule=control_schedule(params.control_profile, prep.steps, params.conditioning_scale),
            num_frames=prep.n_frames,
            fps=self.caps.fps,
            width=prep.resolution[0],
            height=prep.resolution[1],
            controls=list(params.controls),
            weather=inputs.weather,
            time_of_day=inputs.time_of_day,
            extra={**self.request_extra(params), "models": [m.model_dump() for m in self.models(params)]},
        )
        look = _read_rgb(inputs.reference_image, prep.resolution) if inputs.reference_image else None
        k = len(prep.segments)
        stitcher = Stitcher(prep.segments)
        jpegs: list[bytes] = []  # stitched output, JPEG-encoded (decoded again while encoding the MP4)
        records: list[dict[str, object]] = []
        gpu_seconds = 0.0
        cold_start_s = 0.0
        worker_versions: dict[str, str] = {}
        prev: list[bytes] = []  # the previous segment's raw frames
        style: npt.NDArray[np.uint8] | None = look  # Q6: the picked look / anchor holds the colours
        t0 = time.perf_counter()
        for i, (first, last) in enumerate(prep.segments):
            check_cancel(cancel_event)
            n_seg = last - first + 1
            request = base_request
            if prep.segmented:
                request = base_request.model_copy(
                    update={
                        "num_frames": n_seg,
                        "extra": {**base_request.extra, "segment": [i, k], "segment_frames": [first, last]},
                    }
                )
            pack = prep.pack_for(i)
            if i == 0:
                pack.keep_rgb = look[None] if look is not None else None
            else:  # Q5: continue from the previous segment's frames (kept as given)
                ka, kb = keep_range(prep.segments, i)
                pack.keep_rgb = np.stack([_decode(prev[j]) for j in range(ka, kb)])
            pack.style_rgb = style if STYLE_REFERENCE else None
            self.pack_extras(pack, inputs, i)

            def seg_progress(frac: float, msg: str, i: int = i) -> None:
                if progress_cb:
                    label = f"{msg} (part {i + 1}/{k})" if k > 1 else msg
                    progress_cb(0.95 * (i + min(max(frac, 0.0), 1.0)) / k, label)

            response = run_with_infra_retry(
                executor,
                request,
                pack.to_npz_bytes(),
                # worker 4 reads kept frames and the style image from the pack; worker 3 (Modal v3)
                # only reads this PNG, which it keeps as frame 0
                _encode_png(pack.keep_rgb[0]) if pack.keep_rgb is not None else None,
                seg_progress if progress_cb else None,
                cancel_event,
            )
            if len(response.frames_jpeg) != n_seg:
                raise VideoError(
                    "render_failed",
                    f"The GPU worker returned {len(response.frames_jpeg)} frames for a {n_seg}-frame clip.",
                )
            for j, b in enumerate(response.frames_jpeg):
                f = _decode(b)
                if f.shape[1] != prep.resolution[0] or f.shape[0] != prep.resolution[1]:
                    raise VideoError("render_failed", WRONG_RESOLUTION)
                if i == 0 and j == 0 and style is None and k > 1 and STYLE_REFERENCE:
                    style = f  # no look: later segments match the shot's first frame
                jpegs.extend(encode_jpeg(x) for x in stitcher.push(i, j, f))
            prev = response.frames_jpeg
            gpu_seconds += response.gpu_seconds
            if i == 0:
                cold_start_s = response.cold_start_s
            worker_versions.update(response.model_versions)
            records.append(
                {
                    "frames": [first, last],
                    "gpu_seconds": round(response.gpu_seconds, 3),
                    "continued": i > 0,
                    "kept_frames": int(
                        response.extra.get("kept_frames", 0 if pack.keep_rgb is None else len(pack.keep_rgb))
                    ),
                    "style_reference": pack.style_rgb is not None,
                }
            )
        jpegs.extend(encode_jpeg(x) for x in stitcher.flush())
        prep.timings_ms["remote_wall"] = (time.perf_counter() - t0) * 1000.0

        def frames() -> Iterator[npt.NDArray[np.uint8]]:
            for b in jpegs:
                yield _decode(b)

        return finish(
            caps=self.caps,
            inputs=inputs,
            params=params,
            prep=prep,
            frames=frames(),
            out_dir=out_dir,
            model_versions={**versions, **worker_versions},
            gpu_type=response.gpu_type,
            gpu_seconds=gpu_seconds,
            cold_start_s=cold_start_s,
            progress_cb=progress_cb,
            segments=records if prep.segmented else None,
        )

    def render_still(
        self,
        inputs: ShotInputs,
        params: RenderParams,
        out_path: Path,
        progress_cb: ProgressCb | None = None,
        cancel_event: threading.Event | None = None,
    ) -> StillResult:
        """Q6 look draft: only the shot's first frame (one executor call with ``num_frames=1``)."""
        self.check_models(params)
        executor = self._executor or get_executor()
        prep = prepare_still(self.caps, inputs, params, include_fake_extras=executor.name == "local_fake")
        gpu_type = params.gpu_type or self.default_gpu
        versions = self.model_versions(params)
        request = ExecutorRequest(
            backend=self.name,
            model_key=self.model_key,
            gpu_type=gpu_type,
            timeout_s=min(self.timeout_s, 600),
            model_versions=versions,
            prompt=inputs.prompt,
            negative_prompt=inputs.negative_prompt,
            seed=params.seed,
            steps=prep.steps,
            guidance=prep.guidance,
            conditioning_scale=1.0 if params.conditioning_scale is None else params.conditioning_scale,
            control_profile=params.control_profile,
            control_schedule=control_schedule(params.control_profile, prep.steps, params.conditioning_scale),
            num_frames=1,
            fps=self.caps.fps,
            width=prep.resolution[0],
            height=prep.resolution[1],
            controls=list(params.controls),
            weather=inputs.weather,
            time_of_day=inputs.time_of_day,
            extra={
                **self.request_extra(params),
                "models": [m.model_dump() for m in self.models(params)],
                "still": True,
            },
        )
        response = run_with_infra_retry(
            executor, request, prep.pack_for(0).to_npz_bytes(), None, progress_cb, cancel_event
        )
        if not response.frames_jpeg:
            raise VideoError("render_failed", "The GPU worker returned no frame for the look draft.")
        rgb = _decode(response.frames_jpeg[0])
        if rgb.shape[1] != prep.resolution[0] or rgb.shape[0] != prep.resolution[1]:
            raise VideoError("render_failed", WRONG_RESOLUTION)
        return write_still(
            rgb,
            out_path,
            seed=params.seed,
            gpu_type=response.gpu_type,
            gpu_seconds=response.gpu_seconds,
            model_versions={**versions, **response.model_versions},
        )


def _decode(jpeg: bytes) -> npt.NDArray[np.uint8]:
    bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise VideoError("render_failed", "The GPU worker returned an undecodable frame.")
    return np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)


def _encode_png(rgb: npt.NDArray[np.uint8]) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise VideoError("render_failed", "PNG encoding of a kept frame failed.")
    return bytes(buf.tobytes())


def _read_rgb(path: Path, size: tuple[int, int]) -> npt.NDArray[np.uint8]:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise VideoError("unsupported_backend_params", "The reference image could not be read.")
    if (bgr.shape[1], bgr.shape[0]) != size:
        bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    return np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
