"""Resample authored passes/cameras to a backend's native frame grid (FR-CAM-06, docs/05 §6).

Native frame count: ``n = k · round(duration · fps / k) + 1`` with k = 4 (``4n+1``) or 8 (``8n+1``).
Examples: Wan 2.2 A14B (16 fps, 4n+1) 5 s → 81; LTX-Video 0.9.8 (24 fps, 8n+1) 5 s → 121;
Wan 2.2 TI2V-5B (24 fps, 4n+1) 5 s → 121.

Time mapping: output frame j samples the authored shot at normalized time
``u = j / (n − 1)`` (authored frame position ``u · (N − 1)``). First and last camera poses are
kept exactly; when ``n − 1`` is not exactly ``duration · fps`` the output plays at most half a
grid step (k/2 frames) shorter/longer than authored, i.e. time is stretched by < 1 %–3 %.

Pass images use **nearest** sampling by default (blending depth maps across frames would create
ghost geometry); ``linear`` is offered for the clay preview. Cameras are interpolated: position
linear, rotation slerp, focal length linear in 1/f.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import numpy.typing as npt

from app.media.passes import CameraFrame, CameraJson
from app.video.base import MAX_DURATION_S, MIN_DURATION_S, BackendCaps, VideoError

Mode = Literal["nearest", "linear"]
_EPS = 1e-6


def native_frame_count(duration_s: float, fps: int, frame_rule: str) -> int:
    k = 4 if frame_rule == "4n+1" else 8
    if frame_rule not in ("4n+1", "8n+1"):
        raise ValueError(f"unknown frame rule {frame_rule!r}")
    return k * max(1, round(duration_s * fps / k)) + 1


def validate_duration(duration_s: float, caps: BackendCaps) -> int:
    """Return the native frame count or raise ``unsupported_backend_params``."""
    if not (MIN_DURATION_S - _EPS <= duration_s <= MAX_DURATION_S + _EPS):
        raise VideoError(
            "unsupported_backend_params",
            f"Shot duration {duration_s:.2f} s is outside the supported "
            f"{MIN_DURATION_S:g}–{MAX_DURATION_S:g} s range. "
            "Change the shot duration and lock the scene again.",
            details=[{"path": "shots[].duration_s", "issue": "out_of_range"}],
        )
    n = native_frame_count(duration_s, caps.fps, caps.frame_rule)
    if n > caps.max_frames and not caps.supports_continuation:
        max_s = (caps.max_frames - 1) / caps.fps
        raise VideoError(
            "unsupported_backend_params",
            f"{caps.display_name} renders at most {caps.max_frames} frames "
            f"({max_s:.2f} s at {caps.fps} fps); "
            f"this {duration_s:.2f} s shot needs {n}. Shorten the shot or choose another backend.",
            details=[
                {
                    "path": "shots[].duration_s",
                    "issue": "exceeds_backend_max_frames",
                    "max_frames": caps.max_frames,
                }
            ],
        )
    if n < caps.min_frames:
        raise VideoError(
            "unsupported_backend_params",
            f"{caps.display_name} needs at least {caps.min_frames} frames; this shot gives {n}.",
            details=[{"path": "shots[].duration_s", "issue": "below_backend_min_frames"}],
        )
    return n


def validate_resolution(resolution: tuple[int, int], caps: BackendCaps) -> tuple[int, int]:
    w, h = resolution
    m = caps.resolution_multiple
    if w <= 0 or h <= 0 or w % m or h % m:
        raise VideoError(
            "unsupported_backend_params",
            f"{caps.display_name} needs width and height divisible by {m} (got {w}x{h}).",
            details=[{"path": "resolution", "issue": "not_multiple", "multiple": m}],
        )
    if w * h > 1920 * 1088:
        raise VideoError(
            "unsupported_backend_params",
            f"Resolution {w}x{h} is above the 1080p limit.",
            details=[{"path": "resolution", "issue": "too_large"}],
        )
    return (w, h)


def source_positions(n_src: int, n_dst: int) -> npt.NDArray[np.float64]:
    """Fractional authored-frame position for each output frame (endpoints preserved)."""
    if n_src < 1 or n_dst < 1:
        raise ValueError("frame counts must be ≥ 1")
    if n_dst == 1 or n_src == 1:
        return np.zeros(n_dst, dtype=np.float64)
    return np.arange(n_dst, dtype=np.float64) * (n_src - 1) / (n_dst - 1)


def nearest_indices(n_src: int, n_dst: int) -> list[int]:
    pos = source_positions(n_src, n_dst)
    # round half up (np.rint rounds half to even, which would make the mapping uneven)
    return [min(n_src - 1, math.floor(p + 0.5)) for p in pos]


def linear_weights(n_src: int, n_dst: int) -> list[tuple[int, int, float]]:
    """(i0, i1, w) per output frame: value = (1 − w)·src[i0] + w·src[i1]."""
    out: list[tuple[int, int, float]] = []
    for p in source_positions(n_src, n_dst):
        i0 = min(math.floor(p), n_src - 1)
        i1 = min(i0 + 1, n_src - 1)
        out.append((i0, i1, float(p - i0)))
    return out


# ---------------------------------------------------------------- rotations
def _mat_to_quat(r: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Rotation matrix → unit quaternion (w, x, y, z)."""
    tr = r[0, 0] + r[1, 1] + r[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        q = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        q = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        q = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    qa = np.asarray(q, dtype=np.float64)
    return qa / np.linalg.norm(qa)


def _quat_to_mat(q: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def slerp_rotation(
    r0: npt.NDArray[np.float64], r1: npt.NDArray[np.float64], w: float
) -> npt.NDArray[np.float64]:
    q0, q1 = _mat_to_quat(r0), _mat_to_quat(r1)
    d = float(np.dot(q0, q1))
    if d < 0.0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + w * (q1 - q0)
    else:
        theta = math.acos(min(1.0, d))
        q = (math.sin((1 - w) * theta) * q0 + math.sin(w * theta) * q1) / math.sin(theta)
    return _quat_to_mat(q)


# ---------------------------------------------------------------- cameras
def resample_cameras(
    cam: CameraJson,
    n_dst: int,
    fps_dst: int,
    resolution: tuple[int, int] | None = None,
    mode: Mode = "nearest",
) -> list[CameraFrame]:
    """Camera frames on the native grid; intrinsics rescaled per axis to ``resolution``.

    ``nearest`` (default) keeps each output camera identical to the authored camera whose depth
    frame was picked by :func:`nearest_indices`, so controls, cameras and scoring ground truth
    stay mutually consistent. ``linear`` interpolates (slerp) for smooth previews.
    """
    w_dst, h_dst = resolution if resolution else (cam.width, cam.height)
    sx, sy = w_dst / cam.width, h_dst / cam.height
    c2w = cam.c2w_array()
    if mode == "nearest":
        weights = [(i, i, 0.0) for i in nearest_indices(cam.frame_count, n_dst)]
    else:
        weights = linear_weights(cam.frame_count, n_dst)
    out: list[CameraFrame] = []
    for j, (i0, i1, w) in enumerate(weights):
        a, b = cam.frames[i0], cam.frames[i1]
        if i0 == i1 or w == 0.0:
            m = c2w[i0].copy()  # exact copy: no quaternion round-trip error
        else:
            m = np.eye(4)
            m[:3, :3] = slerp_rotation(c2w[i0, :3, :3], c2w[i1, :3, :3], w)
            m[:3, 3] = (1 - w) * c2w[i0, :3, 3] + w * c2w[i1, :3, 3]
        focal = 1.0 / ((1 - w) / a.focal_length_mm + w / b.focal_length_mm)
        fx_src = focal * cam.width / cam.sensor_width_mm
        out.append(
            CameraFrame(
                frame=j,
                t=j / fps_dst,
                focal_length_mm=focal,
                fx=fx_src * sx,
                fy=fx_src * sy,
                cx=((1 - w) * a.cx + w * b.cx) * sx,
                cy=((1 - w) * a.cy + w * b.cy) * sy,
                c2w=m.tolist(),
            )
        )
    return out


def k_from_frame(f: CameraFrame) -> npt.NDArray[np.float64]:
    return np.array([[f.fx, 0.0, f.cx], [0.0, f.fy, f.cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def resample_camera_json(
    cam: CameraJson,
    n_dst: int,
    fps_dst: int,
    resolution: tuple[int, int] | None = None,
    mode: Mode = "nearest",
) -> CameraJson:
    w, h = resolution if resolution else (cam.width, cam.height)
    return cam.model_copy(
        update={
            "fps": fps_dst,
            "frame_count": n_dst,
            "width": w,
            "height": h,
            "frames": resample_cameras(cam, n_dst, fps_dst, resolution, mode),
        }
    )
