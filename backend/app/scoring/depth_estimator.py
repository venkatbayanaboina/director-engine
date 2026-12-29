"""Monocular depth estimators for the Camera Lock Score (docs/08 §3.1 step 1).

Every estimator returns per-frame **relative inverse depth** (disparity-like: larger = nearer,
arbitrary scale and shift), float32, at the frame's resolution. The scorer aligns it to GT with
a per-frame least-squares scale + shift in inverse-depth space.

* ``GroundTruthProxyEstimator`` — tests only: GT inverse depth with a known scale/shift, optional
  Gaussian noise and frame shift (known-answer tests).
* ``PassThroughEstimator`` — for ``fake_local`` renders: reads the depth code the fake renderer
  stores in the blue channel.
* ``DepthAnythingV2SmallEstimator`` — real model, **GPU scoring worker only**
  (backend/gpu/scoring_app.py). Only the Apache-2.0 *Small* checkpoint is allowed; Base/Large/
  Giant are CC-BY-NC (docs/09 §2.1) and are refused by an allowlist.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import numpy.typing as npt

from app.media.passes import CameraJson
from app.scoring.errors import ScoringError
from app.scoring.gt import load_ground_truth

F32 = npt.NDArray[np.float32]
U8 = npt.NDArray[np.uint8]

# Model-id allowlist (docs/09: larger Depth Anything V2 variants are non-commercial).
ALLOWED_DEPTH_MODELS: dict[str, str] = {
    "depth-anything/Depth-Anything-V2-Small-hf": "Apache-2.0",
}
DEPTH_ANYTHING_REVISION = "main"  # TODO-verify: pin commit hash before production


class DepthEstimator(Protocol):
    name: str

    def estimate(self, frames: Sequence[U8]) -> list[F32]: ...


class GroundTruthProxyEstimator:
    """Known-answer test double built from a pass set (resampled to the render grid)."""

    name = "gt-proxy"

    def __init__(
        self,
        pass_dir: Path,
        *,
        camera: CameraJson | None = None,
        scale: float = 3.0,
        shift: float = 0.25,
        noise_std: float = 0.0,
        frame_shift: int = 0,
        seed: int = 0,
    ) -> None:
        self.pass_dir = Path(pass_dir)
        self.camera = camera
        self.scale = scale
        self.shift = shift
        self.noise_std = noise_std
        self.frame_shift = frame_shift
        self.seed = seed

    def estimate(self, frames: Sequence[U8]) -> list[F32]:
        h, w = frames[0].shape[:2]
        gt = load_ground_truth(self.pass_dir, len(frames), (w, h), self.camera)
        rng = np.random.default_rng(self.seed)
        out: list[F32] = []
        n = len(frames)
        for j in range(n):
            d = gt.depths[min(n - 1, max(0, j + self.frame_shift))]
            inv = np.where(np.isfinite(d), 1.0 / np.maximum(d, 1e-6), 0.0)
            x = self.scale * inv + self.shift
            if self.noise_std:
                x = x * (1.0 + rng.normal(0.0, self.noise_std, size=x.shape))
            out.append(x.astype(np.float32))
        return out


class PassThroughEstimator:
    """Reads the fake renderer's encoded depth channel: ``G − B`` is affine in inverse depth
    (see app/video/backends/fake.py). An edge-preserving bilateral filter removes 8-bit banding
    and codec noise while keeping silhouettes, much like the smooth output of a real model.
    """

    name = "fake-passthrough"

    def __init__(self, smooth: bool = True) -> None:
        self.smooth = smooth

    def estimate(self, frames: Sequence[U8]) -> list[F32]:
        out: list[F32] = []
        for f in frames:
            x = (f[..., 1].astype(np.float32) - f[..., 2].astype(np.float32)) / 255.0
            if self.smooth:
                x = np.asarray(cv2.bilateralFilter(x, 7, 4.0 / 255.0, 3.0), dtype=np.float32)
            out.append(x)
        return out


class DepthAnythingV2SmallEstimator:
    """Depth Anything V2 Small via transformers (GPU worker only; imports are lazy)."""

    name = "depth-anything-v2-small"

    def __init__(
        self, model_id: str = "depth-anything/Depth-Anything-V2-Small-hf", device: str = "cuda"
    ) -> None:
        if model_id not in ALLOWED_DEPTH_MODELS:
            raise ScoringError(
                "blocked_model",
                f"Depth model {model_id!r} is not on the allowlist. Only Depth-Anything-V2-Small "
                "(Apache-2.0) may be used; larger variants are non-commercial (docs/09 §2.1).",
            )
        self.model_id = model_id
        self.device = device
        self._pipe: Any = None

    def _load(self) -> Any:
        if self._pipe is None:
            try:
                transformers = importlib.import_module("transformers")
                importlib.import_module("torch")
            except ImportError as exc:
                raise ScoringError(
                    "gpu_unavailable",
                    "Depth Anything V2 Small runs only on the GPU scoring worker "
                    "(backend/gpu/scoring_app.py); torch/transformers are not installed here.",
                ) from exc
            self._pipe = transformers.pipeline(
                "depth-estimation", model=self.model_id, revision=DEPTH_ANYTHING_REVISION, device=self.device
            )
        return self._pipe

    def estimate(self, frames: Sequence[U8]) -> list[F32]:
        pipe = self._load()
        pil = importlib.import_module("PIL.Image")
        out: list[F32] = []
        for f in frames:
            res = pipe(pil.fromarray(f))
            pred = res["predicted_depth"]
            arr = np.asarray(pred.squeeze().float().cpu().numpy(), dtype=np.float32)
            if arr.shape != f.shape[:2]:
                arr = cv2.resize(arr, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_LINEAR)
            out.append(arr)  # DA-V2 outputs relative inverse depth (larger = nearer)
        return out
