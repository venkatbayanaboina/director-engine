"""Camera-only backend (Wan 2.2 Fun Control-Camera): pose conversion, backend wiring, API guard.

No GPU: the backend runs through the local fake executor; the worker's pose text is checked
against the API side's converter."""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.media.passes import CameraFrame
from app.video.backends.wan_fun_camera import CAMERA_CAPS, WanFunCameraBackend
from app.video.base import RenderParams, ShotInputs, VideoError, list_backends
from app.video.camera_pose import GL_TO_CV, pose_file_text, pose_rows, scene_scale_from_depth
from app.video.controls import ControlPack
from app.video.executor import (
    MODAL_CLASS_BY_MODEL,
    ExecutorRequest,
    ExecutorResponse,
    LocalFakeExecutor,
)
from app.video.resample import validate_duration
from tests.test_api_renders import short_scene_lock
from tests.test_api_scenes import API
from tests.test_video_helpers import write_synthetic_pass_set

RES = (128, 80)


def _cam(z: float, fx: float = 100.0) -> CameraFrame:
    c2w = np.eye(4)
    c2w[2, 3] = z
    return CameraFrame(frame=0, t=0.0, focal_length_mm=35.0, fx=fx, fy=fx, cx=64.0, cy=40.0, c2w=c2w.tolist())


def test_pose_rows_convert_gl_to_opencv_and_scale() -> None:
    # glTF camera at z=10 dollying forward (toward −Z) by 4 m; scene depth 2 m → 2 "scene depths"
    rows = pose_rows([_cam(10.0), _cam(6.0)], 128, 80, scene_scale=2.0)
    assert rows.shape == (2, 19) and list(rows[:, 0]) == [0, 1]
    assert rows[0, 1:5] == pytest.approx([100 / 128, 100 / 80, 0.5, 0.5])
    w2c = [np.vstack([r[7:].reshape(3, 4), [0, 0, 0, 1]]) for r in rows]
    # relative pose as VideoX-Fun computes it: w2c_0 · c2w_i; forward is +z in OpenCV
    rel = w2c[0] @ np.linalg.inv(w2c[1])
    assert rel[:3, 3] == pytest.approx([0.0, 0.0, 2.0])
    assert rel[:3, :3] == pytest.approx(np.eye(3))
    # frame 0's camera axes: OpenCV y down / z forward = glTF −y / −z
    assert np.linalg.inv(w2c[0])[:3, :3] == pytest.approx(GL_TO_CV[:3, :3])


def test_pose_text_matches_the_worker_format() -> None:
    from gpu import video_app  # needs the modal client (in .venv)

    rows = pose_rows([_cam(10.0), _cam(9.0, fx=120.0)], 128, 80)
    ours = pose_file_text(rows).splitlines()
    theirs = video_app.camera_pose_text(rows).splitlines()
    assert len(ours) == 3 and ours[0].startswith("#")  # header line: process_pose_file skips it
    assert ours[1:] == theirs[1:]
    vals = [float(v) for v in ours[2].split()]
    assert len(vals) == 19 and vals[0] == 1 and vals[5:7] == [0.0, 0.0]


def test_scene_scale() -> None:
    d = np.array([[1.0, 3.0], [np.inf, 5.0]], dtype=np.float32)
    assert scene_scale_from_depth(d) == 3.0
    assert scene_scale_from_depth(np.full((2, 2), np.inf, np.float32)) == 1.0


class Recording:
    name = "local_fake"

    def __init__(self) -> None:
        self.inner = LocalFakeExecutor()
        self.requests: list[ExecutorRequest] = []
        self.packs: list[ControlPack] = []

    def run(
        self,
        request: ExecutorRequest,
        controls_npz: bytes,
        reference_png: bytes | None = None,
        progress_cb: object = None,
        cancel_event: threading.Event | None = None,
    ) -> ExecutorResponse:
        self.requests.append(request)
        self.packs.append(ControlPack.from_npz_bytes(controls_npz))
        return self.inner.run(request, controls_npz, reference_png, progress_cb, cancel_event)  # type: ignore[arg-type]


def _inputs(pass_dir: Path, **kw: object) -> ShotInputs:
    return ShotInputs(
        pass_dir=pass_dir, camera_path=pass_dir / "camera.json", prompt="p", template_version="vp-1", **kw
    )


def test_backend_sends_camera_poses_and_needs_a_look(tmp_path: Path) -> None:
    pass_dir, _ = write_synthetic_pass_set(tmp_path / "p", duration_s=3.0, fps=12, width=128, height=72)
    ex = Recording()
    be = WanFunCameraBackend(executor=ex)
    params = RenderParams(tier="draft", seed=4, resolution=RES)
    with pytest.raises(VideoError) as e:
        be.render(_inputs(pass_dir), params, tmp_path / "x")
    assert e.value.details[0]["issue"] == "needs_reference_image" and not ex.requests
    look = tmp_path / "look.png"
    cv2.imwrite(str(look), np.full((RES[1], RES[0], 3), 90, np.uint8))
    res = be.render(_inputs(pass_dir, reference_image=look), params, tmp_path / "o")
    (req,), (pack,) = ex.requests, ex.packs
    assert req.model_key == "wan_fun_camera" and req.steps == 20 and req.guidance == 6.0
    assert req.extra["pipeline"] == "videox_fun.Wan2_2FunControlPipeline"
    assert pack.camera_poses is not None and pack.camera_poses.shape == (req.num_frames, 19)
    assert pack.keep_rgb is not None and pack.style_rgb is None  # start image yes, VACE reference no
    assert (
        pack.meta["camera_pose"]["version"] == "campose-1" and pack.meta["camera_pose"]["scene_scale_m"] > 0
    )
    assert pack.meta["camera_pose"]["translation_scale"] == 10.0
    assert res.frames == req.num_frames == 49
    assert MODAL_CLASS_BY_MODEL["wan_fun_camera"] == "CameraWorker"


def test_look_drafts_come_from_vace(tmp_path: Path) -> None:
    pass_dir, _ = write_synthetic_pass_set(tmp_path / "p", duration_s=2.0, fps=12, width=128, height=72)
    ex = Recording()
    still = WanFunCameraBackend(executor=ex, vace_base="wan21").render_still(
        _inputs(pass_dir), RenderParams(seed=1, resolution=RES), tmp_path / "d.png"
    )
    assert still.path.is_file() and ex.requests[0].model_key == "wan_vace"
    assert ex.requests[0].num_frames == 1


def test_caps_and_registry() -> None:
    assert "wan22_fun_camera" in {c.name for c in list_backends()}
    assert CAMERA_CAPS.requires_reference_image and not CAMERA_CAPS.supports_continuation
    with pytest.raises(VideoError):
        validate_duration(7.0, CAMERA_CAPS)  # no chaining: shots up to 5 s


def test_api_refuses_a_camera_render_without_a_look(client: TestClient) -> None:
    _, _, lock_id, shot_id = short_scene_lock(client)
    r = client.post(f"{API}/locks/{lock_id}/shots/{shot_id}/renders", json={"backend": "wan22_fun_camera"})
    assert r.status_code == 422, r.text
    assert "look" in r.json()["error"]["message"]
