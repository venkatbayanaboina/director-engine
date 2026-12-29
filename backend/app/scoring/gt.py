"""Ground truth on the render's frame grid (docs/05 §6: the scorer compares against passes
resampled to the same grid, with the same nearest mapping the controls used)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from app.media.passes import CameraFrame, CameraJson, PassSet
from app.video.resample import k_from_frame, nearest_indices, resample_cameras


@dataclass
class GroundTruth:
    depths: list[npt.NDArray[np.float32]]
    cameras: list[CameraFrame]
    intrinsics: list[npt.NDArray[np.float64]]
    c2w: npt.NDArray[np.float64]
    near: float
    far: float
    src_indices: list[int]

    @property
    def scene_scale(self) -> float:
        """Median valid GT depth over the shot (meters); normalizes TransErr for static cameras."""
        vals = [
            d[np.isfinite(d) & (d < self.far * 0.999)] for d in self.depths[:: max(1, len(self.depths) // 8)]
        ]
        flat = np.concatenate([v[:: max(1, v.size // 5000)] for v in vals if v.size]) if vals else np.zeros(0)
        return float(np.median(flat)) if flat.size else 1.0


def load_ground_truth(
    pass_dir: Path,
    n_frames: int,
    resolution: tuple[int, int],
    camera: CameraJson | None = None,
) -> GroundTruth:
    ps = PassSet(pass_dir, camera)
    cam = ps.camera
    idx = nearest_indices(cam.frame_count, n_frames)
    w, h = resolution
    depths: list[npt.NDArray[np.float32]] = []
    cache: dict[int, npt.NDArray[np.float32]] = {}
    for i in idx:
        if i not in cache:
            cache.clear()
            d = ps.depth(i)
            if d.shape != (h, w):
                d = np.asarray(cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST), dtype=np.float32)
            cache[i] = d
        depths.append(cache[i])
    cams = resample_cameras(cam, n_frames, cam.fps, (w, h), mode="nearest")
    return GroundTruth(
        depths=depths,
        cameras=cams,
        intrinsics=[k_from_frame(c) for c in cams],
        c2w=np.asarray([c.c2w for c in cams], dtype=np.float64),
        near=cam.near,
        far=cam.far,
        src_indices=idx,
    )
