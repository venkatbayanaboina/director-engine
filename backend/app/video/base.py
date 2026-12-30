"""Video backend interface (FR-VID-02, docs/04 §5 C8) and backend registry.

A backend turns a locked shot's pass set (depth/edge/clay + camera.json, authored grid) plus a
composed prompt into an MP4 on its native frame grid, and returns a reproducibility record
(FR-VID-09) with GPU usage and cost (NFR-OBS-02).

Real backends (Wan, LTX, Cosmos) are *remote executors*: their ``render()`` resamples and packs
the controls locally and runs the diffusion model on a Modal GPU function via
``app.video.executor``. The ``fake_local`` backend runs entirely on the laptop CPU.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.scene import MAX_SHOT_DURATION_S, MIN_SHOT_DURATION_S

Tier = Literal["draft", "standard", "high"]
Control = Literal["depth", "edge"]
ControlProfile = Literal["strict", "balanced", "loose"]  # see app/video/controls.py CONTROL_PROFILES
FrameRule = Literal["4n+1", "8n+1"]

ProgressCb = Callable[[float, str], None]
"""progress_cb(fraction in [0, 1], short stage message)."""

MIN_DURATION_S = MIN_SHOT_DURATION_S
MAX_DURATION_S = MAX_SHOT_DURATION_S  # shots over a backend's max_frames are chained segments


class VideoError(Exception):
    """Errors surfaced to the API (docs/06 §2).

    code: ``unsupported_backend_params`` (422) | ``gpu_unavailable`` (503) | ``blocked_model`` (422)
          | ``render_failed`` (502) | ``cancelled`` | ``unknown_backend`` (400)
    retryable: True only for infrastructure errors (NFR-REL-01: retried once automatically);
          model errors are reported, never retried silently.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: list[dict[str, Any]] | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or []
        self.retryable = retryable

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


class BackendCaps(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    display_name: str
    fps: int
    frame_rule: FrameRule
    max_frames: int
    min_frames: int = 17
    resolutions: dict[str, tuple[int, int]]  # tier -> (width, height)
    resolution_multiple: int = 16
    controls: tuple[Control, ...]
    tiers: tuple[Tier, ...]
    default_steps: dict[str, int]
    default_guidance: dict[str, float]
    supports_reference_image: bool = False  # first-frame anchor / image-to-video (FR-VID-10)
    supports_identity: bool = False  # per-object identity reference images (FR-VID-11)
    # Q5: a shot longer than max_frames renders as segments, each after the first starting from the
    # previous segment's last frame (app/video/segments.py). False = such shots are refused.
    supports_continuation: bool = False
    # image-to-video models that cannot start without a picked look / first-frame anchor
    requires_reference_image: bool = False
    remote: bool = True
    license_note: str

    @property
    def frame_step(self) -> int:
        return 4 if self.frame_rule == "4n+1" else 8


class ShotInputs(BaseModel):
    """Everything a backend needs for one shot (the pass set stays on the authored grid)."""

    pass_dir: Path
    camera_path: Path
    prompt: str
    template_version: str
    negative_prompt: str = ""
    reference_image: Path | None = None  # first-frame anchor (FR-VID-10)
    identity_refs: dict[str, list[Path]] = Field(default_factory=dict)  # object id -> images (FR-VID-11)
    input_hash: str | None = None
    weather: str = "clear"  # ADR-013: weather is prompt/preview conditioning only
    time_of_day: str = "day"
    lock_id: str | None = None
    shot_id: str | None = None


class RenderParams(BaseModel):
    tier: Tier = "standard"
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    controls: list[Control] = Field(default_factory=lambda: list[Control](["depth"]))
    steps: int | None = Field(default=None, ge=1, le=100)
    guidance: float | None = Field(default=None, ge=0.0, le=20.0)
    resolution: tuple[int, int] | None = None  # (width, height); None -> tier default
    # Q2: how hard the depth control holds. strict = 1.0 every step (old behaviour); balanced
    # (default) = 0.5 for the first 40 % of steps, then 0.2; loose = 0.35, then 0.1. The profile
    # also sets the depth softening (app/video/controls.py).
    control_profile: ControlProfile = "balanced"
    # Expert override of the profile's *start* strength (None = the profile's own value).
    conditioning_scale: float | None = Field(default=None, ge=0.0, le=2.0)
    gpu_type: str | None = None  # "H100" | "L40S"; None -> backend default


class GpuUsage(BaseModel):
    type: str
    seconds: float
    cost_estimate_usd: float
    cold_start_s: float = 0.0
    price_table_version: str = ""


class RenderResult(BaseModel):
    backend: str
    video_path: Path
    frames: int
    fps: int
    resolution: tuple[int, int]
    codec: str
    model_versions: dict[str, str]
    params: dict[str, Any]
    seed: int
    prompt: str
    template_version: str
    input_hash: str | None
    gpu: GpuUsage
    timings_ms: dict[str, float] = Field(default_factory=dict)
    control_frames: list[int] = Field(default_factory=list)  # authored frame index per output frame
    # Q5: one entry per rendered segment of a long shot ({"frames": [first, last], "gpu_seconds",
    # "continued": bool}); empty for a shot rendered in one piece.
    segments: list[dict[str, Any]] = Field(default_factory=list)

    def record(self) -> dict[str, Any]:
        """JSON-safe reproducibility record (FR-VID-09)."""
        return self.model_dump(mode="json")


@runtime_checkable
class VideoBackend(Protocol):
    name: str

    def capabilities(self) -> BackendCaps: ...

    def render(
        self,
        inputs: ShotInputs,
        params: RenderParams,
        out_dir: Path,
        progress_cb: ProgressCb | None = None,
        cancel_event: threading.Event | None = None,
    ) -> RenderResult: ...


# ---------------------------------------------------------------- registry
_BACKEND_FACTORIES: dict[str, Callable[[], VideoBackend]] = {}


def _register_builtin() -> None:
    if _BACKEND_FACTORIES:
        return
    # Imported lazily to avoid an import cycle (backends import this module).
    from app.settings import get_settings
    from app.video.backends.cosmos_transfer import CosmosTransferBackend
    from app.video.backends.fake import FakeLocalBackend
    from app.video.backends.ltx_098 import Ltx098DepthBackend
    from app.video.backends.wan_fun_camera import WanFunCameraBackend
    from app.video.backends.wan_vace import WanVaceBackend

    _BACKEND_FACTORIES.update(
        {
            "fake_local": FakeLocalBackend,
            "wan22_vace": lambda: WanVaceBackend(base=get_settings().wan_base),
            "wan22_fun_camera": lambda: WanFunCameraBackend(vace_base=get_settings().wan_base),
            "ltx098_depth": Ltx098DepthBackend,
            "cosmos_transfer25": CosmosTransferBackend,
        }
    )


def list_backends() -> list[BackendCaps]:
    _register_builtin()
    return [factory().capabilities() for factory in _BACKEND_FACTORIES.values()]


def get_backend(name: str) -> VideoBackend:
    _register_builtin()
    factory = _BACKEND_FACTORIES.get(name)
    if factory is None:
        raise VideoError(
            "unknown_backend",
            f"Unknown video backend {name!r}. Available: {', '.join(sorted(_BACKEND_FACTORIES))}.",
        )
    return factory()
