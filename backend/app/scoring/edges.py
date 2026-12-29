"""Depth edge maps for EdgeF1 (docs/08 §3.1 step 3), versioned thresholds ``edges-1``.

Normalization (same for GT and the aligned estimate of a frame): **log depth** mapped to 0–255
over the GT frame's valid range [p1, p99]; non-finite (sky) and out-of-range values clamp to the
far end. Log depth makes a silhouette's edge strength depend on the depth *ratio* across it, so
near and far objects get comparable edges. Then a 3×3 Gaussian blur and Canny with fixed
thresholds. Changing any constant here requires bumping ``EDGE_VERSION``.
"""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

EDGE_VERSION = "edges-1"
CANNY_LOW = 25
CANNY_HIGH = 60
BLUR_KSIZE = 3
RANGE_PERCENTILES = (1.0, 99.0)

BoolImage = npt.NDArray[np.bool_]
FloatImage = npt.NDArray[np.float32]


def depth_range(gt_depth: FloatImage, valid: BoolImage) -> tuple[float, float]:
    """(lo, hi) metric range from the GT valid pixels of one frame."""
    vals = gt_depth[valid]
    if vals.size < 2:
        return (1.0, 2.0)
    lo, hi = np.percentile(vals, RANGE_PERCENTILES)
    lo = max(float(lo), 1e-4)
    hi = max(float(hi), lo * 1.01)
    return (lo, hi)


def normalize_depth(depth: FloatImage, lo: float, hi: float) -> npt.NDArray[np.uint8]:
    d = np.where(np.isfinite(depth) & (depth > 0), depth, hi)
    n = (np.log(np.clip(d, lo, hi)) - np.log(lo)) / (np.log(hi) - np.log(lo))
    out: npt.NDArray[np.uint8] = np.rint(np.clip(n, 0.0, 1.0) * 255.0).astype(np.uint8)
    return out


def depth_edges(depth: FloatImage, lo: float, hi: float) -> BoolImage:
    u8 = normalize_depth(depth, lo, hi)
    blurred = cv2.GaussianBlur(u8, (BLUR_KSIZE, BLUR_KSIZE), 0)
    edges: BoolImage = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH) > 0
    return edges
