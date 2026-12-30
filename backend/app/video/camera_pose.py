"""Our shot camera → the per-frame pose rows a camera-controlled video model reads (campose-1).

Wan2.2-Fun-A14B-Control-Camera (VideoX-Fun ``process_pose_file``, commit dca3c6d, read
2026-12-30) takes a CameraCtrl / RealEstate10K-style text file: a header line (skipped), then one
line per frame ``index fx fy cx cy 0 0 <3×4 world-to-camera, row-major>`` with intrinsics
normalised by the image width/height and the OpenCV camera convention (x right, y down, looking
along +z). It makes the poses relative to frame 0 itself and turns them into Plücker rays.

Our cameras (``camera.json``) are glTF/Blender: right-handed, +Y up, the camera looks along −Z,
in metres. So per frame: ``c2w_cv = c2w_gl · diag(1, −1, −1, 1)``, translations divided by a
scene scale, then ``w2c = inv(c2w_cv)``.

Scale (TODO-verify on the first GPU run): the training poses come from monocular SLAM and have no
unit. We divide translations by the median scene depth at frame 0, so "moved one scene depth" is
1.0. ``translation_scale`` multiplies the result if the first run shows the camera moving too
little or too much.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from app.media.passes import CameraFrame

CAMERA_POSE_VERSION = "campose-1"
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])
POSE_COLUMNS = 19  # index, fx, fy, cx, cy, 0, 0, 12 × w2c


def scene_scale_from_depth(depth_m: npt.NDArray[np.floating], default: float = 1.0) -> float:
    """Median finite depth (metres) of a frame; ``default`` when the frame is all sky."""
    finite = depth_m[np.isfinite(depth_m) & (depth_m > 0)]
    return float(np.median(finite)) if finite.size else default


def pose_rows(
    cameras: Sequence[CameraFrame],
    width: int,
    height: int,
    scene_scale: float = 1.0,
    translation_scale: float = 1.0,
) -> npt.NDArray[np.float64]:
    """(F, 19) rows, one per output frame, for ``cameras`` given at ``width`` × ``height``."""
    if not cameras:
        raise ValueError("no camera frames")
    if width <= 0 or height <= 0 or scene_scale <= 0:
        raise ValueError("bad pose request")
    k = translation_scale / scene_scale
    rows = np.zeros((len(cameras), POSE_COLUMNS), dtype=np.float64)
    for i, c in enumerate(cameras):
        c2w = np.asarray(c.c2w, dtype=np.float64) @ GL_TO_CV
        c2w[:3, 3] *= k
        w2c = np.linalg.inv(c2w)
        rows[i, 0] = i
        rows[i, 1:5] = (c.fx / width, c.fy / height, c.cx / width, c.cy / height)
        rows[i, 7:] = w2c[:3, :].reshape(-1)
    return rows


def pose_file_text(rows: npt.NDArray[np.float64]) -> str:
    """The text file ``process_pose_file`` reads (its first line is skipped: a header)."""
    lines = [f"# {CAMERA_POSE_VERSION} director-engine"]
    for r in rows:
        lines.append(" ".join([str(int(r[0]))] + [f"{v:.9g}" for v in r[1:]]))
    return "\n".join(lines) + "\n"
