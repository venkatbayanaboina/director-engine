"""First-frame anchor images (FR-VID-10, P6 task 6.6).

An `AnchorGenerator` turns frame 0 of a shot's pass set (clay + depth/edge controls) and the composed
prompt into a styled first frame; image-to-video backends then start from it (passed as
`ShotInputs.reference_image`). Models (docs/09 allow-list):

  qwen_image_controlnet  Qwen-Image + InstantX Qwen-Image ControlNet Union (Apache-2.0)
  flux2_klein            FLUX.2 [klein] 4B (Apache-2.0)
  sdxl_controlnet        SDXL base 1.0 + xinsir ControlNet Union SDXL (OpenRAIL++-M / Apache-2.0)

FLUX.1/2 [dev] and their ControlNets are non-commercial and refused (`blocked_model`).

`ModalAnchorGenerator` calls `AnchorWorker.generate` in `backend/gpu/image_app.py` (**never run**;
`gpu_unavailable` without a Modal token). `FakeAnchorGenerator` (CPU, $0) builds the anchor from the
clay frame 0 with a deterministic grade keyed by the prompt and seed — plumbing only, no model.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import threading
import time
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from pydantic import BaseModel

from app.video.base import VideoError

ANCHOR_MODELS: dict[str, dict[str, str]] = {
    "qwen_image_controlnet": {
        "base": "Qwen/Qwen-Image",
        "controlnet": "InstantX/Qwen-Image-ControlNet-Union",
        "license": "Apache-2.0",
    },
    "flux2_klein": {"base": "black-forest-labs/FLUX.2-klein-4B", "controlnet": "", "license": "Apache-2.0"},
    "sdxl_controlnet": {
        "base": "stabilityai/stable-diffusion-xl-base-1.0",
        "controlnet": "xinsir/controlnet-union-sdxl-1.0",
        "license": "OpenRAIL++-M / Apache-2.0",
    },
}
BLOCKED_ANCHOR_MODELS = frozenset(
    {
        "flux_dev",
        "flux1_dev",
        "flux.1-dev",
        "flux-dev",
        "flux1-dev",
        "flux2_dev",
        "flux.2-dev",
        "flux2-dev",
        "flux_kontext_dev",
        "kontext_dev",
        "flux_krea_dev",
        "black-forest-labs/flux.1-dev",
        "black-forest-labs/flux.2-dev",
    }
)
FAKE_ANCHOR_VERSION = "fake-anchor-1"
MODAL_APP_NAME = "director-engine-image"
MODAL_CLASS_NAME = "AnchorWorker"


class AnchorResult(BaseModel):
    path: Path
    model: str
    model_versions: dict[str, str]
    license: str
    seed: int
    gpu_type: str
    gpu_seconds: float
    simulated: bool

    def record(self, url: str | None = None) -> dict[str, Any]:
        d = self.model_dump(mode="json", exclude={"path"})
        d["image"] = url or self.path.name
        return d


def check_anchor_model(model: str) -> str:
    """Canonical model id; `blocked_model` for FLUX [dev] family, `unsupported_backend_params` otherwise."""
    key = model.strip().lower()
    if key in BLOCKED_ANCHOR_MODELS or ("flux" in key and "dev" in key):
        raise VideoError(
            "blocked_model",
            f"'{model}' is FLUX [dev] (non-commercial license) and is blocked (docs/09). Use one of: "
            f"{', '.join(ANCHOR_MODELS)}.",
            details=[{"path": "first_frame_anchor.model", "issue": "blocked"}],
        )
    if key not in ANCHOR_MODELS:
        raise VideoError(
            "unsupported_backend_params",
            f"Unknown first-frame anchor model '{model}'. Use one of: {', '.join(ANCHOR_MODELS)}.",
            details=[{"path": "first_frame_anchor.model", "issue": "unknown"}],
        )
    return key


class AnchorGenerator(Protocol):
    name: str

    def generate(
        self,
        pass_dir: Path,
        prompt: str,
        model: str,
        seed: int,
        out_path: Path,
        cancel: threading.Event | None,
    ) -> AnchorResult: ...


def _frame0(pass_dir: Path, kind: str) -> Path:
    p = pass_dir / kind / "frame_0001.png"
    if not p.is_file():
        raise VideoError(
            "unsupported_backend_params",
            f"The pass set has no {kind} frame 0; render the passes (with {kind}) first.",
            details=[{"path": "passes", "issue": f"{kind}_missing"}],
        )
    return p


class FakeAnchorGenerator:
    """Clay frame 0 with a deterministic color grade (plumbing stand-in, no model)."""

    name = "fake_anchor"

    def generate(
        self,
        pass_dir: Path,
        prompt: str,
        model: str,
        seed: int,
        out_path: Path,
        cancel: threading.Event | None,
    ) -> AnchorResult:
        model = check_anchor_model(model)
        clay = cv2.imread(str(_frame0(pass_dir, "clay")), cv2.IMREAD_COLOR)
        if clay is None:
            raise VideoError("render_failed", "Could not read clay frame 0 for the first-frame anchor.")
        h = hashlib.sha256(f"{model}|{seed}|{prompt}".encode()).digest()
        tint = np.array([0.85 + h[0] / 1275.0, 0.85 + h[1] / 1275.0, 0.85 + h[2] / 1275.0])  # BGR gains
        graded = np.clip(clay.astype(np.float32) * tint[None, None, :] + 8.0, 0, 255).astype(np.uint8)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out_path), graded):
            raise VideoError("render_failed", "Could not write the first-frame anchor image.")
        info = ANCHOR_MODELS[model]
        return AnchorResult(
            path=out_path,
            model=model,
            model_versions={"anchor": FAKE_ANCHOR_VERSION, "requested_base": info["base"]},
            license=info["license"] + " (simulated: no model was run)",
            seed=seed,
            gpu_type="cpu-fake",
            gpu_seconds=0.0,
            simulated=True,
        )


class ModalAnchorGenerator:
    """`AnchorWorker.generate.spawn(request, clay_png, depth_png)` on Modal -> {"png", "gpu_type",
    "gpu_seconds", "model_versions"}. NOT RUN (needs Modal + budget, OI-04)."""

    name = "modal_anchor"

    def __init__(self, timeout_s: float = 600.0, poll_s: float = 2.0) -> None:
        self.timeout_s = timeout_s
        self.poll_s = poll_s

    def generate(
        self,
        pass_dir: Path,
        prompt: str,
        model: str,
        seed: int,
        out_path: Path,
        cancel: threading.Event | None,
    ) -> AnchorResult:
        model = check_anchor_model(model)
        from app.video.executor import GPU_UNAVAILABLE_MESSAGE, modal_token_configured

        try:
            modal = importlib.import_module("modal")
        except ImportError as exc:
            raise VideoError("gpu_unavailable", GPU_UNAVAILABLE_MESSAGE) from exc
        if not modal_token_configured():
            raise VideoError("gpu_unavailable", GPU_UNAVAILABLE_MESSAGE)
        clay = _frame0(pass_dir, "clay").read_bytes()
        depth = _frame0(pass_dir, "depth").read_bytes()
        request = {"model": model, "prompt": prompt, "seed": seed, **ANCHOR_MODELS[model]}
        try:
            call = modal.Cls.from_name(MODAL_APP_NAME, MODAL_CLASS_NAME)().generate.spawn(
                request, clay, depth
            )
        except Exception as exc:
            raise VideoError(
                "gpu_unavailable",
                f"Could not start the anchor job on Modal ({type(exc).__name__}).",
                retryable=True,
            ) from exc
        started = time.monotonic()
        while True:
            if cancel is not None and cancel.is_set():
                with contextlib.suppress(Exception):
                    call.cancel()
                raise VideoError("cancelled", "The render was cancelled.")
            if time.monotonic() - started > self.timeout_s:
                raise VideoError("render_failed", "The anchor job timed out.", retryable=True)
            try:
                raw = call.get(timeout=self.poll_s)
                break
            except TimeoutError:
                continue
            except Exception as exc:
                raise VideoError("render_failed", f"The anchor worker failed: {type(exc).__name__}") from exc
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(bytes(raw["png"]))
        return AnchorResult(
            path=out_path,
            model=model,
            model_versions={k: str(v) for k, v in dict(raw.get("model_versions", {})).items()},
            license=ANCHOR_MODELS[model]["license"],
            seed=seed,
            gpu_type=str(raw.get("gpu_type", "L40S")),
            gpu_seconds=float(raw.get("gpu_seconds", 0.0)),
            simulated=False,
        )


def get_anchor_generator(executor: str, backend_remote: bool) -> AnchorGenerator:
    """Fake anchors with the fake executor or the local fake backend; Modal otherwise."""
    if executor.strip().lower() == "fake" or not backend_remote:
        return FakeAnchorGenerator()
    return ModalAnchorGenerator()
