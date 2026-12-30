"""Wan 2.2 Fun A14B Control-Camera: the video follows only our camera path (research note
docs/research/camera-only-control.md).

Depth control (Wan VACE) carries the camera move *and* the shapes of our primitive 3D objects,
so strong control copies boxes and weak control drifts. This backend sends only the camera: per
frame intrinsics + pose (app/video/camera_pose.py) as Plücker rays, plus a start image and the
prompt. Frame 0 is the picked look (a Wan VACE still rendered with depth control, so the opening
layout follows the scene); after that only the camera is enforced, and the model draws
everything else freely. Object placement and motion after frame 0 are NOT enforced: use Wan VACE
for shots where they matter.

Runs in its own Modal class (``CameraWorker`` in backend/gpu/video_app.py, image with the
VideoX-Fun code pinned to commit dca3c6d). Not yet deployed or run (2026-12-30): every GPU run
needs the user's budget approval.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Literal

from app.media.passes import PassSet
from app.video.backends.common import StillResult
from app.video.backends.remote import ModelSpec, RemoteBackend
from app.video.base import BackendCaps, ProgressCb, RenderParams, RenderResult, ShotInputs, VideoError
from app.video.camera_pose import CAMERA_POSE_VERSION, pose_rows, scene_scale_from_depth
from app.video.controls import ControlPack
from app.video.executor import Executor
from app.video.resample import resample_cameras

VIDEOX_FUN_COMMIT = "dca3c6db1c70bf3fda48064534695d6a4c6d11f7"
WAN22_FUN_CAMERA = ModelSpec(
    role="base",
    repo_id="alibaba-pai/Wan2.2-Fun-A14B-Control-Camera",
    revision="da1f119dcf5626b2fa41219ce42ac175752f3892",  # 2025-12-11
    license="Apache-2.0 (model card); VideoX-Fun code Apache-2.0",
    license_status="conditional",
)
# Multiplier on top of the scene-depth normalisation. With 1.0 a 2.58 m dolly at 9.4 m median
# depth went out as 0.27 units and the model made ~1/5 of the move (camera-check-1); the model's
# own example paths move 1.5-3 units over 81 frames, so 10 puts our moves in that range.
TRANSLATION_SCALE = 10.0
BOUNDARY = 0.9  # high/low-noise expert switch, config/wan2.2/wan_civitai_i2v.yaml

CAMERA_CAPS = BackendCaps(
    name="wan22_fun_camera",
    display_name="Wan 2.2 Fun Camera A14B (camera only)",
    fps=16,
    frame_rule="4n+1",
    max_frames=81,  # trained at 81 frames, 16 fps
    min_frames=17,
    resolutions={"draft": (832, 480), "standard": (1280, 720), "high": (1280, 720)},
    resolution_multiple=16,
    controls=("depth",),  # the depth pack is still built (fake executor, scale); the model ignores it
    tiers=("draft", "standard", "high"),
    # no step-distill LoRA for this model: 20 is our floor for undistilled Wan video (2026-12-30
    # GPU check); the VideoX-Fun example uses 50 steps and guidance 6.0
    default_steps={"draft": 20, "standard": 30, "high": 50},
    default_guidance={"draft": 6.0, "standard": 6.0, "high": 6.0},
    supports_reference_image=True,
    requires_reference_image=True,
    supports_continuation=False,  # one start frame carries no motion (seg-1 lesson): shots ≤ 5 s
    remote=True,
    license_note=(
        "Wan2.2-Fun-A14B-Control-Camera weights Apache-2.0 (model card) and VideoX-Fun code "
        "Apache-2.0; revision pinned; approved by the user for a first test run (docs/09)."
    ),
)


class WanFunCameraBackend(RemoteBackend):
    name = "wan22_fun_camera"
    caps = CAMERA_CAPS
    model_key = "wan_fun_camera"
    default_gpu = "H100"
    timeout_s = 1800

    def __init__(
        self, executor: Executor | None = None, vace_base: Literal["wan22", "wan21"] = "wan22"
    ) -> None:
        super().__init__(executor)
        self.vace_base = vace_base

    def models(self, params: RenderParams) -> list[ModelSpec]:
        return [WAN22_FUN_CAMERA]

    def request_extra(self, params: RenderParams) -> dict[str, object]:
        return {
            "pipeline": "videox_fun.Wan2_2FunControlPipeline",
            "videox_fun_commit": VIDEOX_FUN_COMMIT,
            "boundary": BOUNDARY,
            "camera_pose_version": CAMERA_POSE_VERSION,
        }

    def pack_extras(self, pack: ControlPack, inputs: ShotInputs, i: int) -> None:
        cam = PassSet(inputs.pass_dir).camera
        # smooth (slerp) cameras: no depth frames to stay consistent with, and nearest-frame
        # picking from 24 fps to 16 fps would jitter the camera signal
        cams = resample_cameras(cam, pack.n_frames, pack.fps, (pack.width, pack.height), mode="linear")
        scale = scene_scale_from_depth(pack.depth_from_code(0))
        pack.camera_poses = pose_rows(cams, pack.width, pack.height, scale, TRANSLATION_SCALE)
        pack.meta["camera_pose"] = {
            "version": CAMERA_POSE_VERSION,
            "scene_scale_m": round(scale, 4),
            "translation_scale": TRANSLATION_SCALE,
        }
        pack.style_rgb = None  # VACE-only input

    def render(
        self,
        inputs: ShotInputs,
        params: RenderParams,
        out_dir: Path,
        progress_cb: ProgressCb | None = None,
        cancel_event: threading.Event | None = None,
    ) -> RenderResult:
        if inputs.reference_image is None:
            raise VideoError(
                "unsupported_backend_params",
                f"{self.caps.display_name} starts from a picked look: make look drafts for this shot "
                "and pick one first.",
                details=[{"path": "backend", "issue": "needs_reference_image"}],
            )
        return super().render(inputs, params, out_dir, progress_cb, cancel_event)

    def render_still(
        self,
        inputs: ShotInputs,
        params: RenderParams,
        out_path: Path,
        progress_cb: ProgressCb | None = None,
        cancel_event: threading.Event | None = None,
    ) -> StillResult:
        """Look drafts come from Wan VACE with depth control, so frame 0 follows the scene layout."""
        from app.video.backends.wan_vace import WanVaceBackend

        vace = WanVaceBackend(executor=self._executor, base=self.vace_base)
        return vace.render_still(inputs, params, out_path, progress_cb, cancel_event)
