"""Moving objects (schema 1.1, `Shot.object_motion`). Mirrored in frontend/src/scene/motion.ts.

A track gives an object's LOCAL transform (the same space as its own `position`, i.e. relative to its
parent) at shot times. Sampling follows the camera rule (docs/05 §4.4): within [k, k+1],
u = (t − t_k)/(t_{k+1} − t_k), s = ease(u) with the interp of key k; position, rotation_deg (as plain
numbers, so 0 → 360 is one full turn) and scale are lerped with s. Before the first key and after the
last the object holds that key. A key without rotation_deg / scale uses the object's own.

Children (`parent_id`) move with their parent; lights `attached_to` a moving object keep their offset
to it. Like the camera, motion is pre-sampled per frame (ADR-012): Blender and the viewer only consume
the samples.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from app.scene import mathutil as mu
from app.scene.scatter import local_extent
from app.schemas.scene import Light, ObjectKeyframe, ObjectTrack, SceneGraph, SceneObject, Shot

MOTION_VERSION = "mot-1"


def _ease(u: float, interp: str) -> float:
    return u if interp == "linear" else u * u * (3.0 - 2.0 * u)


def _key_trs(obj: SceneObject, k: ObjectKeyframe) -> tuple[mu.V3, mu.V3, mu.V3]:
    rot = k.rotation_deg if k.rotation_deg is not None else obj.rotation_deg
    scl = k.scale if k.scale is not None else obj.scale
    return mu.v3(k.position), mu.v3(rot), mu.v3(scl)


def sample_track(obj: SceneObject, track: ObjectTrack, t: float) -> tuple[mu.V3, mu.V3, mu.V3]:
    """(position, rotation_deg, scale) of the object, in its parent's space, at shot time t."""
    keys = track.keyframes
    if t <= keys[0].t or len(keys) == 1:
        return _key_trs(obj, keys[0])
    if t >= keys[-1].t:
        return _key_trs(obj, keys[-1])
    idx = 0
    for i in range(len(keys) - 1):
        if keys[i].t <= t <= keys[i + 1].t:
            idx = i
            break
    a, b = keys[idx], keys[idx + 1]
    span = b.t - a.t
    u = 0.0 if span <= 1e-12 else (t - a.t) / span
    s = _ease(u, a.interp)
    pa, ra, sa = _key_trs(obj, a)
    pb, rb, sb = _key_trs(obj, b)
    return mu.lerp3(pa, pb, s), mu.lerp3(ra, rb, s), mu.lerp3(sa, sb, s)


def local_matrix(obj: SceneObject, shot: Shot | None, t: float) -> mu.Mat4:
    track = shot.track(obj.id) if shot is not None else None
    if track is None:
        return mu.compose_trs(obj.position, obj.rotation_deg, obj.scale)
    p, r, s = sample_track(obj, track, t)
    return mu.compose_trs(p, r, s)


def world_matrix_at(scene: SceneGraph, shot: Shot | None, obj: SceneObject, t: float) -> mu.Mat4:
    """World matrix at shot time t (the rest pose when shot is None or nothing moves)."""
    m = local_matrix(obj, shot, t)
    if obj.parent_id:
        parent = scene.object(obj.parent_id)
        if parent is not None:
            return mu.matmul(world_matrix_at(scene, shot, parent, t), m)
    return m


def moving_ids(scene: SceneGraph, shot: Shot) -> set[str]:
    """Objects that move in the shot: tracked ones and every descendant of one."""
    tracked = {tr.object_id for tr in shot.object_motion}
    if not tracked:
        return set()
    parents = {o.id: o.parent_id for o in scene.objects}
    out: set[str] = set()
    for oid in parents:
        cur: str | None = oid
        hops = 0
        while cur is not None and hops <= len(parents):
            if cur in tracked:
                out.add(oid)
                break
            cur = parents.get(cur)
            hops += 1
    return out


def invert_affine(m: mu.Mat4) -> mu.Mat4:
    """Inverse of an affine 4x4 (any invertible 3x3 part)."""
    a, b, c = m[0][0], m[0][1], m[0][2]
    d, e, f = m[1][0], m[1][1], m[1][2]
    g, h, i = m[2][0], m[2][1], m[2][2]
    co = [
        [e * i - f * h, -(b * i - c * h), b * f - c * e],
        [-(d * i - f * g), a * i - c * g, -(a * f - c * d)],
        [d * h - e * g, -(a * h - b * g), a * e - b * d],
    ]
    det = a * co[0][0] + b * co[1][0] + c * co[2][0]
    if abs(det) < 1e-18:
        raise ValueError("matrix is not invertible")
    r = [[co[row][col] / det for col in range(3)] for row in range(3)]
    tx, ty, tz = m[0][3], m[1][3], m[2][3]
    out = [
        [r[row][0], r[row][1], r[row][2], -(r[row][0] * tx + r[row][1] * ty + r[row][2] * tz)]
        for row in range(3)
    ]
    out.append([0.0, 0.0, 0.0, 1.0])
    return out


def light_at(
    scene: SceneGraph, shot: Shot, light: Light, t: float
) -> tuple[list[float] | None, list[float] | None]:
    """(position, direction) of a light at time t: an attached light keeps its offset to its moving object."""
    if not light.attached_to or light.attached_to not in moving_ids(scene, shot):
        return light.position, light.direction
    obj = scene.object(light.attached_to)
    assert obj is not None
    delta = mu.matmul(
        world_matrix_at(scene, shot, obj, t), invert_affine(world_matrix_at(scene, None, obj, 0.0))
    )
    pos = list(mu.transform_point(delta, mu.v3(light.position))) if light.position is not None else None
    direction: list[float] | None = None
    if light.direction is not None:
        dv = mu.v3(light.direction)
        moved = (
            delta[0][0] * dv[0] + delta[0][1] * dv[1] + delta[0][2] * dv[2],
            delta[1][0] * dv[0] + delta[1][1] * dv[1] + delta[1][2] * dv[2],
            delta[2][0] * dv[0] + delta[2][1] * dv[1] + delta[2][2] * dv[2],
        )
        direction = list(mu.normalize(moved))
    return pos, direction


def path_points(scene: SceneGraph, shot: Shot, obj: SceneObject, times: Sequence[float]) -> list[mu.V3]:
    """World positions of the object's origin at the given times."""
    return [mu.transform_point(world_matrix_at(scene, shot, obj, t), (0.0, 0.0, 0.0)) for t in times]


def world_aabb_at(scene: SceneGraph, shot: Shot | None, obj: SceneObject, t: float) -> tuple[mu.V3, mu.V3]:
    """World AABB of the object's bounding box (a scatter group's whole region) at shot time t."""
    m = world_matrix_at(scene, shot, obj, t)
    hx, hy, hz = (d / 2.0 for d in local_extent(obj))
    pts = [
        mu.transform_point(m, (sx * hx, sy * hy, sz * hz))
        for sx in (-1, 1)
        for sy in (-1, 1)
        for sz in (-1, 1)
    ]
    return (
        (min(p[0] for p in pts), min(p[1] for p in pts), min(p[2] for p in pts)),
        (max(p[0] for p in pts), max(p[1] for p in pts), max(p[2] for p in pts)),
    )


def sample_times(shot: Shot, step_s: float) -> list[float]:
    """0, step, 2·step, ... and duration_s."""
    n = max(1, math.ceil(shot.duration_s / step_s - 1e-9))
    return [min(shot.duration_s, i * step_s) for i in range(n)] + [shot.duration_s]
