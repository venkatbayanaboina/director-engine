"""Per-frame depth metrics (docs/08 §3.1–3.2).

* Alignment: least-squares scale + shift **in inverse-depth space**, fitted on valid GT pixels:
  ``min_{a,b} Σ (a·x̂ + b − 1/D)²`` where x̂ is the estimator's relative inverse depth.
* AbsRel: mean of ``|D̂_aligned − D| / D`` over valid pixels (excludes sky and background at or
  beyond the far plane).
* EdgeF1: boundary F-measure with a tolerance of 3 px at 720p, scaled by ``height / 720``
  (min 1 px). Precision = predicted edge pixels within tolerance of a GT edge; recall = GT edge
  pixels within tolerance of a predicted edge. Two empty edge maps score 1.0.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from app.scoring.edges import BoolImage, FloatImage

EDGE_TOLERANCE_PX_AT_720P = 3.0
FAR_EXCLUDE_FRACTION = 0.999  # GT depth ≥ 0.999·far counts as background
MIN_VALID_PIXELS = 16
_MIN_INV = 1e-6


def valid_depth_mask(gt_depth: FloatImage, far: float) -> BoolImage:
    m: BoolImage = np.isfinite(gt_depth) & (gt_depth > 0) & (gt_depth < far * FAR_EXCLUDE_FRACTION)
    return m


@dataclass
class Alignment:
    scale: float
    shift: float
    aligned_depth: FloatImage
    ok: bool


def align_inverse_depth(est_inv: FloatImage, gt_depth: FloatImage, valid: BoolImage) -> Alignment:
    m = valid & np.isfinite(est_inv)
    if int(m.sum()) < MIN_VALID_PIXELS:
        return Alignment(0.0, 0.0, np.full(gt_depth.shape, np.nan, dtype=np.float32), False)
    x = est_inv[m].astype(np.float64)
    y = 1.0 / gt_depth[m].astype(np.float64)
    a_mat = np.stack([x, np.ones_like(x)], axis=1)
    (a, b), *_ = np.linalg.lstsq(a_mat, y, rcond=None)
    inv = a * est_inv.astype(np.float64) + b
    aligned = (1.0 / np.maximum(inv, _MIN_INV)).astype(np.float32)
    return Alignment(float(a), float(b), aligned, True)


def abs_rel(aligned: FloatImage, gt_depth: FloatImage, valid: BoolImage) -> float:
    m = valid & np.isfinite(aligned)
    if not m.any():
        return float("nan")
    return float(np.mean(np.abs(aligned[m] - gt_depth[m]) / gt_depth[m]))


def edge_tolerance_px(height: int) -> float:
    return max(1.0, EDGE_TOLERANCE_PX_AT_720P * height / 720.0)


def _dist_to(edges: BoolImage) -> npt.NDArray[np.float32]:
    """Distance (px) from every pixel to the nearest edge pixel."""
    src = np.where(edges, 0, 255).astype(np.uint8)
    out = np.asarray(cv2.distanceTransform(src, cv2.DIST_L2, cv2.DIST_MASK_PRECISE), dtype=np.float32)
    return out


def boundary_f1(pred: BoolImage, gt: BoolImage, tol_px: float) -> tuple[float, float, float]:
    """(precision, recall, F1) of edge maps with a distance tolerance."""
    n_pred, n_gt = int(pred.sum()), int(gt.sum())
    if n_pred == 0 and n_gt == 0:
        return (1.0, 1.0, 1.0)
    if n_pred == 0 or n_gt == 0:
        return (0.0, 0.0, 0.0)
    precision = float(np.mean(_dist_to(gt)[pred] <= tol_px))
    recall = float(np.mean(_dist_to(pred)[gt] <= tol_px))
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return (precision, recall, f1)
