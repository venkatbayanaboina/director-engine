"""Ground truth on the render's frame grid (docs/05 §6: the scorer compares against passes
resampled to the same grid, with the same nearest mapping the controls used)."""

from __future__ import annotations

from dataclasses import dataclass, field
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
    # True where the pixel shows nothing that moves on its own (Shot.object_motion); None: nothing moves
    static_masks: list[npt.NDArray[np.bool_]] | None = None
    moving_objects: list[str] = field(default_factory=list)
    moving_fraction: float = 0.0  # mean share of pixels masked out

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
    masks, frac = _static_masks(ps, idx, (w, h))
    return GroundTruth(
        static_masks=masks,
        moving_objects=list(cam.moving_objects) if masks is not None else [],
        moving_fraction=frac,
        depths=depths,
        cameras=cams,
        intrinsics=[k_from_frame(c) for c in cams],
        c2w=np.asarray([c.c2w for c in cams], dtype=np.float64),
        near=cam.near,
        far=cam.far,
        src_indices=idx,
    )


MASK_DILATE_FRACTION = 0.01  # moving-object masks grow by 1% of the frame height (edges, motion blur)


def _static_masks(
    ps: PassSet, idx: list[int], resolution: tuple[int, int]
) -> tuple[list[npt.NDArray[np.bool_]] | None, float]:
    """Per scored frame: pixels NOT covered by a moving object (from the seg pass), dilated."""
    cam = ps.camera
    colors = [cam.segmentation[i] for i in cam.moving_objects if i in cam.segmentation]
    if not colors or not ps.has("seg"):
        return None, 0.0
    rgb = np.array([[int(c[k : k + 2], 16) for k in (1, 3, 5)] for c in colors], dtype=np.int16)
    w, h = resolution
    r = max(1, round(MASK_DILATE_FRACTION * h))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    out: list[npt.NDArray[np.bool_]] = []
    cache: dict[int, npt.NDArray[np.bool_]] = {}
    for i in idx:
        if i not in cache:
            seg = ps.seg(i).astype(np.int16)
            hit = (np.abs(seg[:, :, None, :] - rgb[None, None, :, :]).sum(-1) == 0).any(-1)
            u8 = hit.astype(np.uint8)
            if u8.shape != (h, w):
                u8 = cv2.resize(u8, (w, h), interpolation=cv2.INTER_NEAREST)
            cache[i] = ~(cv2.dilate(u8, kernel) > 0)
        out.append(cache[i])
    frac = float(np.mean([1.0 - m.mean() for m in out])) if out else 0.0
    return out, frac
