"""Base class for backends whose model runs on a remote GPU (Modal) via an executor."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from pydantic import BaseModel

from app.video.backends.common import finish, prepare
from app.video.base import BackendCaps, ProgressCb, RenderParams, RenderResult, ShotInputs, VideoError
from app.video.executor import Executor, ExecutorRequest, get_executor, run_with_infra_retry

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
        request = ExecutorRequest(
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
            conditioning_scale=params.conditioning_scale,
            num_frames=prep.n_frames,
            fps=self.caps.fps,
            width=prep.resolution[0],
            height=prep.resolution[1],
            controls=list(params.controls),
            weather=inputs.weather,
            time_of_day=inputs.time_of_day,
            extra={**self.request_extra(params), "models": [m.model_dump() for m in self.models(params)]},
        )
        reference = inputs.reference_image.read_bytes() if inputs.reference_image else None
        t0 = time.perf_counter()
        response = run_with_infra_retry(
            executor, request, prep.pack.to_npz_bytes(), reference, progress_cb, cancel_event
        )
        prep.timings_ms["remote_wall"] = (time.perf_counter() - t0) * 1000.0
        frames = response.decode_frames()
        if any(f.shape[1] != prep.resolution[0] or f.shape[0] != prep.resolution[1] for f in frames):
            raise VideoError("render_failed", "The GPU worker returned frames at the wrong resolution.")
        return finish(
            caps=self.caps,
            inputs=inputs,
            params=params,
            prep=prep,
            frames=frames,
            out_dir=out_dir,
            model_versions={**versions, **response.model_versions},
            gpu_type=response.gpu_type,
            gpu_seconds=response.gpu_seconds,
            cold_start_s=response.cold_start_s,
            progress_cb=progress_cb,
        )
