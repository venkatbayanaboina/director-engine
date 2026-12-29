"""Small AABB / ray helpers for the validator (pure Python, deterministic)."""

from __future__ import annotations

from app.scene.mathutil import V3

AABB = tuple[V3, V3]


def shift(box: AABB, d: V3) -> AABB:
    lo, hi = box
    return (lo[0] + d[0], lo[1] + d[1], lo[2] + d[2]), (hi[0] + d[0], hi[1] + d[1], hi[2] + d[2])


def center(box: AABB) -> V3:
    lo, hi = box
    return ((lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0)


def overlap(a: AABB, b: AABB) -> V3:
    """Per-axis overlap length (negative = gap)."""
    return (
        min(a[1][0], b[1][0]) - max(a[0][0], b[0][0]),
        min(a[1][1], b[1][1]) - max(a[0][1], b[0][1]),
        min(a[1][2], b[1][2]) - max(a[0][2], b[0][2]),
    )


def penetrates(a: AABB, b: AABB, tol: float) -> bool:
    ox, oy, oz = overlap(a, b)
    return ox > tol and oy > tol and oz > tol


def contains_point(box: AABB, p: V3, eps: float = 1e-6) -> bool:
    lo, hi = box
    return all(lo[i] + eps < p[i] < hi[i] - eps for i in range(3))


def segment_hits(box: AABB, p0: V3, p1: V3, eps: float = 1e-9) -> bool:
    """True if the segment p0→p1 passes through the box interior (slab test, t ∈ [0, 1])."""
    t0, t1 = 0.0, 1.0
    lo, hi = box
    for i in range(3):
        d = p1[i] - p0[i]
        if abs(d) < 1e-12:
            if p0[i] <= lo[i] or p0[i] >= hi[i]:
                return False
            continue
        ta = (lo[i] - p0[i]) / d
        tb = (hi[i] - p0[i]) / d
        if ta > tb:
            ta, tb = tb, ta
        t0 = max(t0, ta)
        t1 = min(t1, tb)
        if t1 - t0 <= eps:
            return False
    return True


def volume(box: AABB) -> float:
    lo, hi = box
    return (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])
