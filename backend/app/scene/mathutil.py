"""Canonical transform math (docs/05 §2). Mirrored exactly in frontend/src/camera/math.ts.

Matrices are 4x4, row-major nested lists, column-vector convention: p_world = M @ p_local.
Pure Python floats (no numpy) so the TS port is line-for-line comparable.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

Mat4 = list[list[float]]
V3 = tuple[float, float, float]

SENSOR_WIDTH_MM = 36.0


def v3(a: Sequence[float]) -> V3:
    return (float(a[0]), float(a[1]), float(a[2]))


def add(a: V3, b: V3) -> V3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a: V3, b: V3) -> V3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def mul(a: V3, s: float) -> V3:
    return (a[0] * s, a[1] * s, a[2] * s)


def dot(a: V3, b: V3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: V3, b: V3) -> V3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def norm(a: V3) -> float:
    return math.sqrt(dot(a, a))


def normalize(a: V3) -> V3:
    n = norm(a)
    if n < 1e-12:
        raise ValueError("cannot normalize a zero vector")
    return (a[0] / n, a[1] / n, a[2] / n)


def lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


def lerp3(a: V3, b: V3, u: float) -> V3:
    return (lerp(a[0], b[0], u), lerp(a[1], b[1], u), lerp(a[2], b[2], u))


def identity() -> Mat4:
    return [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]


def matmul(a: Mat4, b: Mat4) -> Mat4:
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def transform_point(m: Mat4, p: V3) -> V3:
    x = m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3]
    y = m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3]
    z = m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3]
    return (x, y, z)


def rotation_matrix_deg(rot_deg: Sequence[float]) -> Mat4:
    """R = Rz · Ry · Rx (X applied first, about fixed parent axes)."""
    rx, ry, rz = (math.radians(float(a)) for a in rot_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = [[1.0, 0.0, 0.0, 0.0], [0.0, cx, -sx, 0.0], [0.0, sx, cx, 0.0], [0.0, 0.0, 0.0, 1.0]]
    my = [[cy, 0.0, sy, 0.0], [0.0, 1.0, 0.0, 0.0], [-sy, 0.0, cy, 0.0], [0.0, 0.0, 0.0, 1.0]]
    mz = [[cz, -sz, 0.0, 0.0], [sz, cz, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    return matmul(mz, matmul(my, mx))


def compose_trs(position: Sequence[float], rotation_deg: Sequence[float], scale: Sequence[float]) -> Mat4:
    """World (or parent-relative) matrix = T · (Rz·Ry·Rx) · S.

    The primitive's mesh is built at `dimensions` size, centered on its bounding-box center,
    so `scale` here is only the extra multiplier from the scene graph.
    """
    r = rotation_matrix_deg(rotation_deg)
    s = [float(x) for x in scale]
    return [
        [r[0][0] * s[0], r[0][1] * s[1], r[0][2] * s[2], float(position[0])],
        [r[1][0] * s[0], r[1][1] * s[1], r[1][2] * s[2], float(position[1])],
        [r[2][0] * s[0], r[2][1] * s[1], r[2][2] * s[2], float(position[2])],
        [0.0, 0.0, 0.0, 1.0],
    ]


def look_at_matrix(position: Sequence[float], look_at: Sequence[float], roll_deg: float = 0.0) -> Mat4:
    """Camera-to-world matrix. Camera looks along local −Z, local +Y is up (glTF).

    World up is +Y. When looking (almost) straight up/down, world up falls back to −Z.
    Roll rotates the camera about its viewing axis; positive roll turns the image
    counter-clockwise as seen by the viewer (right-handed about local +Z).
    """
    p = v3(position)
    fwd = normalize(sub(v3(look_at), p))
    up_w: V3 = (0.0, 1.0, 0.0)
    if norm(cross(fwd, up_w)) < 1e-6:
        up_w = (0.0, 0.0, -1.0)
    right = normalize(cross(fwd, up_w))
    up = cross(right, fwd)
    if roll_deg:
        a = math.radians(roll_deg)
        ca, sa = math.cos(a), math.sin(a)
        right, up = add(mul(right, ca), mul(up, sa)), add(mul(up, ca), mul(right, -sa))
    z = mul(fwd, -1.0)
    return [
        [right[0], up[0], z[0], p[0]],
        [right[1], up[1], z[1], p[1]],
        [right[2], up[2], z[2], p[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def invert_rigid(m: Mat4) -> Mat4:
    """Inverse of a rotation+translation matrix (camera-to-world -> world-to-camera)."""
    r_t = [[m[j][i] for j in range(3)] for i in range(3)]
    t = (m[0][3], m[1][3], m[2][3])
    ti = [-sum(r_t[i][k] * t[k] for k in range(3)) for i in range(3)]
    return [
        [r_t[0][0], r_t[0][1], r_t[0][2], ti[0]],
        [r_t[1][0], r_t[1][1], r_t[1][2], ti[1]],
        [r_t[2][0], r_t[2][1], r_t[2][2], ti[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


# ---------------------------------------------------------------- lens
def hfov_deg(focal_mm: float) -> float:
    return math.degrees(2.0 * math.atan(SENSOR_WIDTH_MM / (2.0 * focal_mm)))


def vfov_deg(focal_mm: float, aspect: float) -> float:
    """three.js PerspectiveCamera.fov (vertical), horizontal sensor fit, 36 mm wide."""
    return math.degrees(2.0 * math.atan((SENSOR_WIDTH_MM / aspect) / (2.0 * focal_mm)))


def intrinsics(focal_mm: float, width: int, height: int) -> dict[str, float]:
    """Pinhole intrinsics in pixels. Square pixels, principal point at the image center."""
    fx = focal_mm * width / SENSOR_WIDTH_MM
    return {"fx": fx, "fy": fx, "cx": width / 2.0, "cy": height / 2.0}


def project(
    c2w: Mat4, focal_mm: float, width: int, height: int, point: Sequence[float]
) -> tuple[float, float, float]:
    """World point -> (u, v, depth). u right, v down, origin at the top-left pixel corner.

    depth is the distance along the viewing axis (positive in front of the camera).
    """
    w2c = invert_rigid(c2w)
    xc, yc, zc = transform_point(w2c, v3(point))
    depth = -zc
    k = intrinsics(focal_mm, width, height)
    if depth <= 1e-9:
        return (math.nan, math.nan, depth)
    u = k["cx"] + k["fx"] * xc / depth
    v = k["cy"] - k["fy"] * yc / depth
    return (u, v, depth)
