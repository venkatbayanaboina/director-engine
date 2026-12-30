"""Frustum visibility of scene objects per shot (FR-VID-12, docs/05 §8, P6 task 6.2).

An object is *visible in a shot* when it is not hidden (`visible: false`) and its world AABB intersects
the view frustum of ANY sampled frame. Frames are sampled every `FRAME_STEP`-th frame plus the last one.
The frustum uses the pass worker's camera (sensor-fit horizontal, 36 mm sensor, aspect of the pass /
render resolution), near = 0.1 m and far = `FAR_M`. The pass worker's far plane (camera.json rule)
always encloses all scene-layer geometry (capped at 40 km), so the far plane never culls anything
closer; `FAR_M` is that cap. Backdrop objects (planets) have no far limit: the pass worker always
fits them behind the scene (app/scene/backdrop.py).

The test is conservative (an AABB is culled only when all 8 corners lie outside the same frustum
plane) and the frustum is widened by `ANGLE_MARGIN` so motion between sampled frames is covered.
Lights are not culled: every light can change the lit result anywhere (documented choice; shadows cast
by objects outside the frustum are a known limitation — such objects can darken the clay pass).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from app.scene import camera as cam
from app.scene import mathutil as mu
from app.schemas.scene import SceneGraph, Shot

VISIBILITY_VERSION = "vis-2"  # vis-2: backdrops never far-culled
FRAME_STEP = 4
NEAR_M = 0.1
FAR_M = 40000.0
ANGLE_MARGIN = 1.05  # tan(half-fov) widened by 5 %


def _frames(shot: Shot, fps: int) -> list[cam.FrameSample]:
    samples = cam.sample_shot(shot, fps)
    picked = samples[::FRAME_STEP]
    if picked[-1]["frame"] != samples[-1]["frame"]:
        picked.append(samples[-1])
    return picked


def _corners(lo: mu.V3, hi: mu.V3) -> list[mu.V3]:
    return [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]


def aabb_in_frustum(
    lo: mu.V3,
    hi: mu.V3,
    c2w: mu.Mat4,
    focal_mm: float,
    aspect: float,
    near: float = NEAR_M,
    far: float = FAR_M,
) -> bool:
    """Conservative AABB-vs-frustum test (camera looks down −Z, +Y up, horizontal sensor fit)."""
    w2c = mu.invert_rigid(c2w)
    tx = mu.SENSOR_WIDTH_MM / (2.0 * focal_mm) * ANGLE_MARGIN
    ty = tx / aspect
    pts = [mu.transform_point(w2c, p) for p in _corners(lo, hi)]
    # per plane, the value for each corner (inside when >= 0); culled when all corners are outside one
    return not any(all(_plane(k, p, tx, ty, near, far) < 0.0 for p in pts) for k in range(6))


def _plane(k: int, p: mu.V3, tx: float, ty: float, near: float, far: float) -> float:
    d = -p[2]  # depth along the view axis
    if k == 0:
        return d - near
    if k == 1:
        return far - d
    if k == 2:
        return tx * d - p[0]
    if k == 3:
        return tx * d + p[0]
    if k == 4:
        return ty * d - p[1]
    return ty * d + p[1]


def visible_object_ids(scene: SceneGraph, shot_id: str, resolution: Sequence[int] | None = None) -> list[str]:
    """Ids (sorted) of the non-hidden objects whose AABB enters the shot's frustum in any sampled frame."""
    shot = scene.shot(shot_id)
    if shot is None:
        raise KeyError(f"unknown shot '{shot_id}'")
    w, h = resolution if resolution is not None else scene.render.resolution
    aspect = float(w) / float(h)
    frames = [(cam.camera_matrix(s), float(s["focal_length_mm"])) for s in _frames(shot, scene.render.fps)]
    out: list[str] = []
    for obj in sorted(scene.objects, key=lambda o: o.id):
        if not obj.visible:
            continue
        lo, hi = cam.object_world_aabb(scene, obj)
        far = math.inf if obj.layer == "backdrop" else FAR_M
        if any(aabb_in_frustum(lo, hi, c2w, f, aspect, far=far) for c2w, f in frames):
            out.append(obj.id)
    return out


def shots_seeing(scene: SceneGraph, object_id: str) -> list[str]:
    """Shot ids (timeline order) in which the object is visible."""
    return [
        s.id
        for s in sorted(scene.shots, key=lambda s: (s.order, s.id))
        if object_id in visible_object_ids(scene, s.id)
    ]
