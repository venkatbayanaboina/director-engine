"""Where the diffusion model actually runs (ADR-009).

* ``LocalFakeExecutor`` ("fake", the default): runs the CPU fake renderer on the packed
  controls, so every real backend can be exercised end-to-end on the dev laptop with no GPU.
  Output is labelled GPU type ``cpu-fake`` and costs $0.
* ``ModalExecutor`` ("modal"): calls the Modal GPU app defined in ``backend/gpu/video_app.py``.
  ``modal`` is imported lazily; when the package or a token is missing it raises
  ``gpu_unavailable`` with instructions. **Not run yet**: needs a Modal account and an approved
  budget (OI-04).

Wire format (both executors): request = :class:`ExecutorRequest` (JSON) + the control pack
(``ControlPack.to_npz_bytes()``) + optional reference image PNG bytes. Response = frames as
JPEG bytes (q=95) + metadata. Frames are encoded to MP4 on the API side with the LGPL FFmpeg in
OpenCV (CMP-06), so the GPU image never needs an H.264 encoder.
"""

from __future__ import annotations

import importlib
import os
import threading
import time
from pathlib import Path
from typing import Any, Literal, Protocol

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from app.video.base import ProgressCb, VideoError

MODAL_APP_NAME = "director-engine-video"
MODAL_CLASS_NAME = "VideoWorker"
GPU_UNAVAILABLE_MESSAGE = (
    "Modal is not configured: create a Modal account/token and set DE_VIDEO_EXECUTOR=modal "
    "— see docs/phase-reports/P4.md"
)


class ExecutorRequest(BaseModel):
    backend: str
    model_key: str  # selects the pipeline inside the GPU worker: "wan_vace" | "ltx_depth" | "cosmos"
    gpu_type: str
    timeout_s: int = 900
    model_versions: dict[str, str]
    prompt: str
    negative_prompt: str = ""
    seed: int
    steps: int
    guidance: float
    conditioning_scale: float = 1.0
    num_frames: int
    fps: int
    width: int
    height: int
    controls: list[str] = Field(default_factory=lambda: ["depth"])
    weather: str = "clear"
    time_of_day: str = "day"
    extra: dict[str, Any] = Field(default_factory=dict)


class ExecutorResponse(BaseModel):
    frames_jpeg: list[bytes]
    fps: int
    width: int
    height: int
    gpu_type: str
    gpu_seconds: float
    cold_start_s: float = 0.0
    model_versions: dict[str, str] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)

    def decode_frames(self) -> list[npt.NDArray[np.uint8]]:
        out: list[npt.NDArray[np.uint8]] = []
        for b in self.frames_jpeg:
            bgr = cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise VideoError("render_failed", "The GPU worker returned an undecodable frame.")
            out.append(np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8))
        return out


def encode_jpeg(rgb: npt.NDArray[np.uint8], quality: int = 95) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise VideoError("render_failed", "JPEG encoding failed.")
    return bytes(buf.tobytes())


class Executor(Protocol):
    name: str

    def run(
        self,
        request: ExecutorRequest,
        controls_npz: bytes,
        reference_png: bytes | None = None,
        progress_cb: ProgressCb | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ExecutorResponse: ...


class LocalFakeExecutor:
    """Stand-in for the GPU: runs the deterministic fake renderer on the CPU."""

    name = "local_fake"

    def run(
        self,
        request: ExecutorRequest,
        controls_npz: bytes,
        reference_png: bytes | None = None,
        progress_cb: ProgressCb | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ExecutorResponse:
        from app.video.backends.fake import fake_render_frames
        from app.video.controls import ControlPack

        pack = ControlPack.from_npz_bytes(controls_npz)
        frames: list[bytes] = []
        for j, rgb in enumerate(fake_render_frames(pack, request.weather, request.time_of_day, request.seed)):
            if cancel_event is not None and cancel_event.is_set():
                raise VideoError("cancelled", "The render was cancelled.")
            frames.append(encode_jpeg(rgb))
            if progress_cb:
                progress_cb((j + 1) / pack.n_frames, "fake render")
        return ExecutorResponse(
            frames_jpeg=frames,
            fps=request.fps,
            width=pack.width,
            height=pack.height,
            gpu_type="cpu-fake",
            gpu_seconds=0.0,
            cold_start_s=0.0,
            model_versions={**request.model_versions, "executor": "local_fake (no model run)"},
            extra={"fake": True},
        )


def modal_token_configured() -> bool:
    """True if a Modal token is available (env vars or ~/.modal.toml). Never reads secret values."""
    if os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"):
        return True
    return (Path.home() / ".modal.toml").is_file()


class ModalExecutor:
    """Calls ``VideoWorker.render`` in the deployed Modal app (backend/gpu/video_app.py).

    Modal API assumed (modal ≥ 0.64, TODO-verify on first deploy): ``modal.Cls.from_name``,
    ``Cls.with_options(gpu=...)``, ``.render.spawn(...)`` → ``FunctionCall`` with ``get(timeout)``
    and ``cancel()``.
    """

    name = "modal"

    def __init__(self, poll_s: float = 2.0) -> None:
        self.poll_s = poll_s

    def _modal(self) -> Any:
        try:
            module = importlib.import_module("modal")
        except ImportError as exc:
            raise VideoError("gpu_unavailable", GPU_UNAVAILABLE_MESSAGE, retryable=False) from exc
        if not modal_token_configured():
            raise VideoError("gpu_unavailable", GPU_UNAVAILABLE_MESSAGE, retryable=False)
        return module

    def run(
        self,
        request: ExecutorRequest,
        controls_npz: bytes,
        reference_png: bytes | None = None,
        progress_cb: ProgressCb | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ExecutorResponse:
        modal = self._modal()
        try:
            cls = modal.Cls.from_name(MODAL_APP_NAME, MODAL_CLASS_NAME)
            worker = cls.with_options(gpu=request.gpu_type, timeout=request.timeout_s)()
            call = worker.render.spawn(request.model_dump(mode="json"), controls_npz, reference_png)
        except VideoError:
            raise
        except Exception as exc:  # network/auth/deploy errors are infrastructure errors
            raise VideoError(
                "gpu_unavailable",
                f"Could not start the Modal GPU job: {type(exc).__name__}. Check that the app "
                f"'{MODAL_APP_NAME}' is deployed (see backend/gpu/README.md).",
                retryable=True,
            ) from exc
        if progress_cb:
            progress_cb(0.05, "queued on GPU")
        started = time.monotonic()
        modal_exc = getattr(modal, "exception", None)
        timeout_types: tuple[type[BaseException], ...] = (
            TimeoutError,
            getattr(modal_exc, "TimeoutError", TimeoutError),
        )
        while True:
            if cancel_event is not None and cancel_event.is_set():
                _safe_cancel(call)
                raise VideoError("cancelled", "The render was cancelled; the GPU job was stopped.")
            if time.monotonic() - started > request.timeout_s + 60:
                _safe_cancel(call)
                raise VideoError("render_failed", "The GPU job timed out.", retryable=True)
            try:
                raw = call.get(timeout=self.poll_s)
                break
            except timeout_types:
                if progress_cb:
                    progress_cb(0.5, "rendering on GPU")
                continue
            except Exception as exc:
                raise VideoError(
                    "render_failed", f"The GPU worker failed: {type(exc).__name__}: {exc}"[:500]
                ) from exc
        if progress_cb:
            progress_cb(0.95, "downloading frames")
        return ExecutorResponse.model_validate(raw)


def _safe_cancel(call: Any) -> None:
    try:
        call.cancel()
    except Exception:  # best effort: the job may already have finished
        return


ExecutorName = Literal["fake", "modal"]


def get_executor(name: str | None = None) -> Executor:
    """Executor from ``name`` or env ``DE_VIDEO_EXECUTOR`` (default ``fake``)."""
    chosen = (name or os.environ.get("DE_VIDEO_EXECUTOR") or "fake").strip().lower()
    if chosen == "fake":
        return LocalFakeExecutor()
    if chosen == "modal":
        return ModalExecutor()
    raise VideoError("gpu_unavailable", f"Unknown DE_VIDEO_EXECUTOR {chosen!r} (use 'fake' or 'modal').")


def run_with_infra_retry(
    executor: Executor,
    request: ExecutorRequest,
    controls_npz: bytes,
    reference_png: bytes | None,
    progress_cb: ProgressCb | None,
    cancel_event: threading.Event | None,
    retries: int = 1,
) -> ExecutorResponse:
    """NFR-REL-01: infrastructure errors (``retryable=True``) are retried once automatically;
    model errors propagate unchanged."""
    attempt = 0
    while True:
        try:
            return executor.run(request, controls_npz, reference_png, progress_cb, cancel_event)
        except VideoError as exc:
            if not exc.retryable or attempt >= retries:
                raise
            attempt += 1
