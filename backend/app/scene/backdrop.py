"""Backdrop layer placement for the pass worker (schema 1.1 `layer: "backdrop"`, docs/05 §3).

Backdrops (a planet, the moon, a skyline 20 km away) are kept at their true size and position in the
scene graph, which can be thousands of kilometres away. The passes cannot use that directly: a far
plane that reaches a planet leaves the 16-bit linear depth pass with metres per code value for the
scene itself. So, per shot, every backdrop is moved in along its line of sight from C (the centroid of
the shot's camera keyframes) and scaled by the same factor f, a homothety about C:

    M' = T(C) · S(f) · T(−C) · M

Seen from C it covers exactly the same pixels; from the camera's other positions in the shot it is
off by the (small) parallax of the move. Its nearest point (bounding sphere) lands at a distance in
[BACKDROP_NEAR, BACKDROP_NEAR + BACKDROP_SPAN] × the scene far distance F, ordered like the true
near distances (log-spaced), so backdrops never cut into the scene and keep their order. A camera
inside a backdrop's bounding sphere leaves it untouched (warning). The far plane then grows to cover
the backdrops, at most FAR_FACTOR_MAX × F (the hidden back of a huge planet may be clipped).
"""

from __future__ import annotations

import math

from app.scene import camera as cam
from app.scene import mathutil as mu
from app.schemas.scene import SceneGraph, Shot

BACKDROP_VERSION = "bdp-1"
BACKDROP_NEAR = 1.2
BACKDROP_SPAN = 0.6
FAR_FACTOR_MAX = 4.0


def _centroid(shot: Shot) -> mu.V3:
    n = len(shot.keyframes)
    return (
        sum(k.position[0] for k in shot.keyframes) / n,
        sum(k.position[1] for k in shot.keyframes) / n,
        sum(k.position[2] for k in shot.keyframes) / n,
    )


def homothety(c: mu.V3, f: float) -> mu.Mat4:
    return [
        [f, 0.0, 0.0, c[0] * (1.0 - f)],
        [0.0, f, 0.0, c[1] * (1.0 - f)],
        [0.0, 0.0, f, c[2] * (1.0 - f)],
        [0.0, 0.0, 0.0, 1.0],
    ]


def backdrop_transforms(
    scene: SceneGraph, shot: Shot, scene_far: float, warnings: list[str] | None = None
) -> dict[str, mu.Mat4]:
    """{backdrop object id: homothety to left-multiply its world matrix} for one shot."""
    c = _centroid(shot)
    items: list[tuple[float, str]] = []
    for obj in sorted(scene.objects, key=lambda o: o.id):
        if obj.layer != "backdrop" or not obj.visible:
            continue
        lo, hi = cam.object_world_aabb(scene, obj)
        center = mu.mul(mu.add(mu.v3(lo), mu.v3(hi)), 0.5)
        r = 0.5 * mu.norm(mu.sub(mu.v3(hi), mu.v3(lo)))
        near = mu.norm(mu.sub(center, c)) - r
        if near <= 1e-6 * max(r, 1.0):
            if warnings is not None:
                warnings.append(f"backdrop '{obj.id}': the camera is inside it; drawn at its true size")
            continue
        items.append((near, obj.id))
    if not items:
        return {}
    logs = [math.log(n) for n, _ in items]
    lo_l, hi_l = min(logs), max(logs)
    out: dict[str, mu.Mat4] = {}
    for (near, oid), ln in zip(items, logs, strict=True):
        u = 0.0 if hi_l - lo_l < 1e-12 else (ln - lo_l) / (hi_l - lo_l)
        target = scene_far * (BACKDROP_NEAR + BACKDROP_SPAN * u)
        out[oid] = homothety(c, target / near)
    return out


def far_with_backdrops(scene_far: float, points: list[mu.V3], c2ws: list[mu.Mat4]) -> float:
    """Far plane covering the (moved) backdrop points, capped at FAR_FACTOR_MAX × the scene far."""
    far = scene_far
    for c2w in c2ws:
        w2c = mu.invert_rigid(c2w)
        for p in points:
            far = max(far, -mu.transform_point(w2c, p)[2])
    return float(min(math.ceil(far * 1.05 + 0.5), FAR_FACTOR_MAX * scene_far))
