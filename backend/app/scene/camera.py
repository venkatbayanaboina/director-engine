"""Camera module (C6): presets -> keyframes, per-frame sampling, object world transforms.

Mirrored in frontend/src/camera/*.ts and golden-tested (ADR-012: Blender and the browser both
consume the per-frame samples produced here / by the identical TS code).

Sampling rule (docs/05 §4.4): frame i is sampled at t = i / fps, i = 0 .. round(duration*fps).
Within a segment [k, k+1], u = (t - t_k) / (t_{k+1} - t_k) and s = ease(u) where ease is
the identity for `linear` and smoothstep 3u² − 2u³ for `ease_in_out` (taken from keyframe k).
position and look_at are lerped with s; focal length is lerped in 1/f with s; roll is lerped with s.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TypedDict

from app.scene import mathutil as mu
from app.scene import motion
from app.scene.scatter import local_extent
from app.schemas.scene import CameraKeyframe, Preset, SceneGraph, SceneObject, Shot

CAMERA_MODULE_VERSION = "cam-2"  # motion framing (mot-1) leaves the cam-2 vectors unchanged
MIN_CAMERA_CLEARANCE = 0.3  # meters above the floor
FRAME_FILL = 0.6  # fraction of the frame the subject spans at the nominal distance
PATH_STEP_S = 0.5  # moving focus target: path sampling for preset framing
FRAME_AREA = 0.15  # minimum fraction of the frame area a thin subject covers at the nominal distance


class FrameSample(TypedDict):
    frame: int
    t: float
    position: list[float]
    look_at: list[float]
    focal_length_mm: float
    roll_deg: float


def frame_count(duration_s: float, fps: int) -> int:
    return round(duration_s * fps) + 1


def ease(u: float, interp: str) -> float:
    if interp == "linear":
        return u
    return u * u * (3.0 - 2.0 * u)


def sample_at(keyframes: list[CameraKeyframe], t: float) -> tuple[mu.V3, mu.V3, float, float]:
    """Camera (position, look_at, focal_mm, roll_deg) at time t (clamped to the shot)."""
    if t <= keyframes[0].t:
        k = keyframes[0]
        return mu.v3(k.position), mu.v3(k.look_at), k.focal_length_mm, k.roll_deg
    if t >= keyframes[-1].t:
        k = keyframes[-1]
        return mu.v3(k.position), mu.v3(k.look_at), k.focal_length_mm, k.roll_deg
    idx = 0
    for i in range(len(keyframes) - 1):
        if keyframes[i].t <= t <= keyframes[i + 1].t:
            idx = i
            break
    a, b = keyframes[idx], keyframes[idx + 1]
    span = b.t - a.t
    u = 0.0 if span <= 1e-12 else (t - a.t) / span
    s = ease(u, a.interp)
    pos = mu.lerp3(mu.v3(a.position), mu.v3(b.position), s)
    look = mu.lerp3(mu.v3(a.look_at), mu.v3(b.look_at), s)
    focal = 1.0 / mu.lerp(1.0 / a.focal_length_mm, 1.0 / b.focal_length_mm, s)
    roll = mu.lerp(a.roll_deg, b.roll_deg, s)
    return pos, look, focal, roll


def sample_shot(shot: Shot, fps: int) -> list[FrameSample]:
    out: list[FrameSample] = []
    for i in range(frame_count(shot.duration_s, fps)):
        t = min(i / fps, shot.duration_s)
        pos, look, focal, roll = sample_at(shot.keyframes, t)
        out.append(
            FrameSample(
                frame=i, t=t, position=list(pos), look_at=list(look), focal_length_mm=focal, roll_deg=roll
            )
        )
    return out


def camera_matrix(sample: Mapping[str, object]) -> mu.Mat4:
    pos = sample["position"]
    look = sample["look_at"]
    roll = sample["roll_deg"]
    assert isinstance(pos, list) and isinstance(look, list) and isinstance(roll, float | int)
    return mu.look_at_matrix(pos, look, float(roll))


# ---------------------------------------------------------------- object transforms
def object_world_matrix(scene: SceneGraph, obj: SceneObject) -> mu.Mat4:
    local = mu.compose_trs(obj.position, obj.rotation_deg, obj.scale)
    if obj.parent_id:
        parent = scene.object(obj.parent_id)
        if parent is not None:
            return mu.matmul(object_world_matrix(scene, parent), local)
    return local


def object_world_aabb(scene: SceneGraph, obj: SceneObject) -> tuple[mu.V3, mu.V3]:
    """World AABB of the object's (rotated, scaled) bounding box; a scatter group's whole region."""
    m = object_world_matrix(scene, obj)
    hx, hy, hz = (d / 2.0 for d in local_extent(obj))
    xs, ys, zs = [], [], []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                p = mu.transform_point(m, (sx * hx, sy * hy, sz * hz))
                xs.append(p[0])
                ys.append(p[1])
                zs.append(p[2])
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def object_world_center(scene: SceneGraph, obj: SceneObject) -> mu.V3:
    return mu.transform_point(object_world_matrix(scene, obj), (0.0, 0.0, 0.0))


# ---------------------------------------------------------------- presets
def _p(params: Mapping[str, float] | None, key: str, default: float) -> float:
    if params and key in params:
        return float(params[key])
    return default


def _kf(t: float, pos: mu.V3, look: mu.V3, focal: float, interp: str = "ease_in_out") -> CameraKeyframe:
    r = [round(c, 4) for c in pos]
    return CameraKeyframe(
        t=round(t, 6),
        position=r,
        look_at=[round(c, 4) for c in look],
        focal_length_mm=round(focal, 4),
        interp=interp,
    )


def _max_framing_distance(obj: SceneObject, dims: tuple[float, float, float]) -> float:
    """Nominal framing distance cap: 120 m, more for big subjects, none for a backdrop (a planet)."""
    if obj.layer == "backdrop":
        return math.inf
    return max(120.0, 2.0 * max(dims))


def preset_keyframes(
    scene: SceneGraph,
    preset: Preset,
    focus_target: str,
    duration_s: float,
    params: Mapping[str, float] | None = None,
    *,
    motion_shot: Shot | None = None,
) -> list[CameraKeyframe]:
    """Deterministic keyframes for a preset framed around the focus target.

    Params (all optional): distance, height, degrees, azimuth_deg, focal_length_mm, rise.
    When the focus target moves in `motion_shot`, the preset frames its whole path (the union of its
    AABBs sampled every PATH_STEP_S).
    """
    obj = scene.object(focus_target)
    if obj is None:
        raise ValueError(f"focus target '{focus_target}' does not exist")
    if motion_shot is not None and focus_target in motion.moving_ids(scene, motion_shot):
        boxes = [
            motion.world_aabb_at(scene, motion_shot, obj, t)
            for t in motion.sample_times(motion_shot, PATH_STEP_S)
        ]
        lo = (min(bx[0][0] for bx in boxes), min(bx[0][1] for bx in boxes), min(bx[0][2] for bx in boxes))
        hi = (max(bx[1][0] for bx in boxes), max(bx[1][1] for bx in boxes), max(bx[1][2] for bx in boxes))
    else:
        lo, hi = object_world_aabb(scene, obj)
    c = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2)
    dims = (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
    floor = scene.environment.floor_y
    w, h = scene.render.resolution
    focal = _p(params, "focal_length_mm", 35.0)
    az = math.radians(_p(params, "azimuth_deg", 0.0))
    # Framing: the subject's extent perpendicular to the view fills FRAME_FILL of the frame
    # height or width (whichever needs more distance), measured at its near face.
    tan_v = math.tan(math.radians(mu.vfov_deg(focal, w / h)) / 2.0)
    tan_h = math.tan(math.radians(mu.hfov_deg(focal)) / 2.0)
    width_perp = abs(dims[0] * math.cos(az)) + abs(dims[2] * math.sin(az))
    depth_along = abs(dims[0] * math.sin(az)) + abs(dims[2] * math.cos(az))
    fit = max(dims[1] / (2.0 * FRAME_FILL * tan_v), width_perp / (2.0 * FRAME_FILL * tan_h))
    # ...but thin subjects (lamp posts, people) are brought closer until they cover FRAME_AREA of the
    # frame, as long as at least 75% of their extent stays in view (docs/08 framing rule).
    by_area = math.sqrt(dims[1] * width_perp / (4.0 * tan_v * tan_h * FRAME_AREA))
    near_face = max(min(fit, by_area), 0.45 * fit)
    default_dist = min(max(near_face, 0.5) + depth_along / 2.0, _max_framing_distance(obj, dims))
    dist = _p(params, "distance", default_dist)
    eye_default = max(c[1] + 0.15 * dims[1] + 0.12 * dist, floor + 0.5)
    eye = _p(params, "height", eye_default)
    eye = max(eye, floor + MIN_CAMERA_CLEARANCE)
    back: mu.V3 = (math.sin(az), 0.0, math.cos(az))  # from target toward camera
    right: mu.V3 = (math.cos(az), 0.0, -math.sin(az))
    look = c

    def at(d: float, side: float = 0.0, y: float | None = None) -> mu.V3:
        p = mu.add(mu.add(c, mu.mul(back, d)), mu.mul(right, side))
        return (p[0], eye if y is None else max(y, floor + MIN_CAMERA_CLEARANCE), p[2])

    T = duration_s
    if preset in ("static", "custom"):
        p0 = at(dist)
        return [_kf(0, p0, look, focal), _kf(T, p0, look, focal)]
    if preset == "dolly_in":
        return [_kf(0, at(dist * 1.3), look, focal), _kf(T, at(dist * 0.8), look, focal)]
    if preset == "dolly_out":
        return [_kf(0, at(dist * 0.8), look, focal), _kf(T, at(dist * 1.3), look, focal)]
    if preset == "orbit":
        degrees = _p(params, "degrees", 90.0)
        n = max(2, math.ceil(abs(degrees) / 10.0))
        kfs = []
        for i in range(n + 1):
            a = az + math.radians(-degrees / 2 + degrees * i / n)
            p = (c[0] + math.sin(a) * dist, eye, c[2] + math.cos(a) * dist)
            kfs.append(_kf(T * i / n, p, look, focal, "linear"))
        return kfs
    if preset == "pan":
        degrees = _p(params, "degrees", 30.0)
        p0 = at(dist)
        kfs = []
        for i, frac in enumerate((-0.5, 0.5)):
            a = math.radians(degrees * frac)
            d = mu.sub(c, p0)
            # rotate the view direction about +Y
            rd = (d[0] * math.cos(a) + d[2] * math.sin(a), d[1], -d[0] * math.sin(a) + d[2] * math.cos(a))
            kfs.append(_kf(T * i, p0, mu.add(p0, rd), focal))
        return kfs
    if preset == "tilt":
        degrees = _p(params, "degrees", 20.0)
        p0 = at(dist)
        span = math.tan(math.radians(degrees / 2)) * mu.norm(mu.sub(c, p0))
        return [
            _kf(0, p0, (c[0], c[1] - span, c[2]), focal),
            _kf(T, p0, (c[0], c[1] + span, c[2]), focal),
        ]
    if preset == "truck":
        side = _p(params, "distance_side", max(2.0, dist * 0.6))
        return [
            _kf(0, at(dist, -side / 2), mu.add(look, mu.mul(right, -side / 2)), focal),
            _kf(T, at(dist, side / 2), mu.add(look, mu.mul(right, side / 2)), focal),
        ]
    if preset == "crane":
        rise = _p(params, "rise", max(2.0, dims[1]))
        return [_kf(0, at(dist, 0, eye), look, focal), _kf(T, at(dist, 0, eye + rise), look, focal)]
    if preset == "flythrough":
        return [
            _kf(0, at(dist * 1.6, -dist * 0.6), look, focal, "linear"),
            _kf(T / 2, at(dist * 1.0, dist * 0.2), look, focal, "linear"),
            _kf(T, at(dist * 0.7, dist * 0.9), look, focal, "linear"),
        ]
    raise ValueError(f"unknown preset '{preset}'")
