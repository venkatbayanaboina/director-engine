"""Low-poly primitive builders for the procedural library (Y-up, meters, front = +Z).

A `Part` is a triangle soup (N, 3, 3) float64 plus an sRGB hex color. Every primitive is convex,
so triangles are oriented outward (CCW seen from outside) by comparing each face normal with the
vector from the primitive's own center. Transforms are rotations (R = Rz·Ry·Rx, degrees) and
translations only, which preserve orientation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]

DEFAULT_SEGMENTS: Final = 10


@dataclass(frozen=True)
class Part:
    tris: F64  # (N, 3, 3)
    color: str  # "#rrggbb"


def _orient_outward(tris: F64, center: F64) -> F64:
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    n = np.cross(e1, e2)
    c = tris.mean(axis=1) - center
    flip = np.einsum("ij,ij->i", n, c) < 0
    out = tris.copy()
    out[flip] = out[flip][:, [0, 2, 1]]
    # drop degenerate triangles (zero area, e.g. cone apex slivers)
    area = np.linalg.norm(np.cross(out[:, 1] - out[:, 0], out[:, 2] - out[:, 0]), axis=1)
    keep: F64 = out[area > 1e-12]
    return keep


def rotation(rot_deg: tuple[float, float, float]) -> F64:
    """R = Rz · Ry · Rx (same convention as the scene graph, docs/05 §2)."""
    rx, ry, rz = (math.radians(a) for a in rot_deg)
    cx, sx, cy, sy, cz, sz = (
        math.cos(rx),
        math.sin(rx),
        math.cos(ry),
        math.sin(ry),
        math.cos(rz),
        math.sin(rz),
    )
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    r: F64 = mz @ my @ mx
    return r


def _place(tris: F64, center: tuple[float, float, float], rot: tuple[float, float, float]) -> F64:
    out = tris
    if any(abs(a) > 0 for a in rot):
        out = out @ rotation(rot).T
    placed: F64 = out + np.asarray(center, dtype=np.float64)
    return placed


def box(
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    color: str,
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Part:
    hx, hy, hz = (s / 2.0 for s in size)
    v = np.array(
        [[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64
    )
    # vertex index = 4*ix + 2*iy + iz
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = np.array(
        [[v[a], v[b], v[c]] for q in quads for a, b, c in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))]
    )
    tris = _orient_outward(tris, np.zeros(3))
    return Part(_place(tris, center, rot), color)


def frustum(
    center: tuple[float, float, float],
    r_bottom: float,
    r_top: float,
    height: float,
    color: str,
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    segments: int = DEFAULT_SEGMENTS,
    scale_xz: tuple[float, float] = (1.0, 1.0),
) -> Part:
    """Capped frustum along local +Y, centered at its mid-height. r_top = 0 gives a cone."""
    h = height / 2.0
    ang = [2 * math.pi * i / segments for i in range(segments)]
    ring = [(math.cos(a) * scale_xz[0], math.sin(a) * scale_xz[1]) for a in ang]
    bot = np.array([[x * r_bottom, -h, z * r_bottom] for x, z in ring])
    top = np.array([[x * r_top, h, z * r_top] for x, z in ring])
    tris: list[F64] = []
    cb, ct = np.array([0.0, -h, 0.0]), np.array([0.0, h, 0.0])
    for i in range(segments):
        j = (i + 1) % segments
        tris.append(np.array([bot[i], bot[j], cb]))
        if r_top > 0:
            tris.append(np.array([top[i], ct, top[j]]))
            tris.append(np.array([bot[i], top[i], top[j]]))
            tris.append(np.array([bot[i], top[j], bot[j]]))
        else:
            tris.append(np.array([bot[i], ct, bot[j]]))
    arr = _orient_outward(np.array(tris), np.zeros(3))
    return Part(_place(arr, center, rot), color)


def cylinder(
    center: tuple[float, float, float],
    radius: float,
    height: float,
    color: str,
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    segments: int = DEFAULT_SEGMENTS,
) -> Part:
    return frustum(center, radius, radius, height, color, rot, segments)


def cone(
    center: tuple[float, float, float],
    radius: float,
    height: float,
    color: str,
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    segments: int = DEFAULT_SEGMENTS,
) -> Part:
    return frustum(center, radius, 0.0, height, color, rot, segments)


def sphere(
    center: tuple[float, float, float],
    radii: tuple[float, float, float],
    color: str,
    segments: int = 8,
    rings: int = 5,
) -> Part:
    """Low-poly UV ellipsoid."""
    pts: list[list[F64]] = []
    for r in range(rings + 1):
        phi = math.pi * r / rings
        row = []
        for s in range(segments):
            th = 2 * math.pi * s / segments
            row.append(
                np.array(
                    [
                        radii[0] * math.sin(phi) * math.cos(th),
                        radii[1] * math.cos(phi),
                        radii[2] * math.sin(phi) * math.sin(th),
                    ]
                )
            )
        pts.append(row)
    tris: list[F64] = []
    for r in range(rings):
        for s in range(segments):
            t = (s + 1) % segments
            a, b, c, d = pts[r][s], pts[r][t], pts[r + 1][s], pts[r + 1][t]
            if r != 0:
                tris.append(np.array([a, b, d]))
            if r != rings - 1:
                tris.append(np.array([a, d, c]))
    arr = _orient_outward(np.array(tris), np.zeros(3))
    return Part(_place(arr, center, (0.0, 0.0, 0.0)), color)


def merge_bounds(parts: list[Part]) -> tuple[F64, F64]:
    allv = np.concatenate([p.tris.reshape(-1, 3) for p in parts])
    lo: F64 = allv.min(axis=0)
    hi: F64 = allv.max(axis=0)
    return lo, hi


def center_parts(parts: list[Part]) -> tuple[list[Part], tuple[float, float, float]]:
    """Translate parts so the bounding-box center is the origin; return (parts, size)."""
    lo, hi = merge_bounds(parts)
    c = (lo + hi) / 2.0
    size = hi - lo
    return [Part(p.tris - c, p.color) for p in parts], (float(size[0]), float(size[1]), float(size[2]))
