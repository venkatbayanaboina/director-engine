"""Scatter groups (schema 1.1 `SceneObject.scatter`): deterministic instance placement.

Mirrored line for line in frontend/src/scene/scatter.ts (the viewer draws the same instances as the
Blender passes). Both use mulberry32 on 32-bit unsigned integers and draw exactly seven numbers per
instance, in this order: three for the position, one for the scale, three for the rotation. A
grounded group still draws all seven (the unused ones are discarded) so the stream stays aligned.

Instance transforms are in the object's local frame: world = object_world_matrix · instance · mesh.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from app.scene import mathutil as mu
from app.schemas.scene import SceneObject

SCATTER_VERSION = "sct-1"
_MASK = 0xFFFFFFFF


def _imul(a: int, b: int) -> int:
    return (a * b) & _MASK


def mulberry32(seed: int) -> Callable[[], float]:
    """Uniform floats in [0, 1); identical to the usual JS mulberry32."""
    state = seed & _MASK

    def nxt() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & _MASK
        t = state
        t = _imul(t ^ (t >> 15), t | 1)
        t = ((t + _imul(t ^ (t >> 7), t | 61)) & _MASK) ^ t
        return ((t ^ (t >> 14)) & _MASK) / 4294967296.0

    return nxt


def _grounded(obj: SceneObject) -> bool:
    return obj.support == "grounded"


def _instance_half(obj: SceneObject) -> mu.V3:
    """Half extent of one instance at its largest scale, rotation jitter included."""
    assert obj.scatter is not None
    sc = obj.scatter
    smax = 1.0 + sc.scale_jitter
    dx, dy, dz = obj.dimensions
    if sc.rotation_jitter_deg <= 0.0:
        return (dx * smax / 2.0, dy * smax / 2.0, dz * smax / 2.0)
    if _grounded(obj):  # yaw only
        r = math.hypot(dx, dz) * smax / 2.0
        return (r, dy * smax / 2.0, r)
    r = math.sqrt(dx * dx + dy * dy + dz * dz) * smax / 2.0
    return (r, r, r)


def local_extent(obj: SceneObject) -> list[float]:
    """Full local size of the object's bounding box: `dimensions`, or the whole group for a scatter."""
    if obj.scatter is None:
        return list(obj.dimensions)
    h = _instance_half(obj)
    rs = obj.scatter.region_size
    if _grounded(obj):
        return [rs[0] + 2 * h[0], 2 * h[1], rs[2] + 2 * h[2]]
    return [rs[a] + 2 * h[a] for a in range(3)]


def instance_count(obj: SceneObject) -> int:
    return 1 if obj.scatter is None else obj.scatter.count


def instance_matrices(obj: SceneObject) -> list[mu.Mat4]:
    """Per-instance local matrices (T · R · S), in instance order."""
    if obj.scatter is None:
        return [mu.compose_trs([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])]
    sc = obj.scatter
    rnd = mulberry32(sc.seed)
    rx, ry, rz = sc.region_size
    grounded = _grounded(obj)
    h = obj.dimensions[1]
    hmax = h * (1.0 + sc.scale_jitter)
    inner = sc.inner_ratio
    out: list[mu.Mat4] = []
    for _ in range(sc.count):
        u1, u2, u3 = rnd(), rnd(), rnd()
        if sc.region == "box":
            off = [(u1 - 0.5) * rx, (u2 - 0.5) * ry, (u3 - 0.5) * rz]
        elif sc.region == "ring":
            a = 2.0 * math.pi * u1
            r = math.sqrt(inner * inner + (1.0 - inner * inner) * u2)
            off = [math.cos(a) * r * rx / 2.0, (u3 - 0.5) * ry, math.sin(a) * r * rz / 2.0]
        else:  # shell
            cz = 2.0 * u1 - 1.0
            phi = 2.0 * math.pi * u2
            sxy = math.sqrt(max(0.0, 1.0 - cz * cz))
            i3 = inner * inner * inner
            r = (i3 + (1.0 - i3) * u3) ** (1.0 / 3.0)
            off = [sxy * math.cos(phi) * r * rx / 2.0, cz * r * ry / 2.0, sxy * math.sin(phi) * r * rz / 2.0]
        s = 1.0 + sc.scale_jitter * (2.0 * rnd() - 1.0)
        j = sc.rotation_jitter_deg
        rot = [j * (2.0 * rnd() - 1.0), j * (2.0 * rnd() - 1.0), j * (2.0 * rnd() - 1.0)]
        if grounded:  # every instance stands on the group's floor; yaw only
            off[1] = -hmax / 2.0 + h * s / 2.0
            rot = [0.0, rot[1], 0.0]
        out.append(mu.compose_trs(off, rot, [s, s, s]))
    return out
