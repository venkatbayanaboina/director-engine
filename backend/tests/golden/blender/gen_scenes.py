"""Generate the 5 FR-PAS-08 reference scenes (run from backend/: `python tests/golden/blender/gen_scenes.py`).

Each scene is a set of small sphere markers (ground off, so every marker is an isolated blob against
the sky in the depth pass) whose world centers exercise rotation, parenting, non-uniform scale and
shear, seen by a moving camera (dolly, orbit, crane to straight-down, pan + zoom, flythrough).
Marker positions are drawn with a fixed seed and rejected unless they stay in frame, in front of the
camera and >= 24 px apart on every golden frame (frames 0, mid, last).
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.scene import camera as cam
from app.scene import mathutil as mu
from app.schemas.scene import SceneGraph

OUT = Path(__file__).resolve().parent
W, H, FPS, DURATION = 1280, 720, 24, 2.0
GOLDEN_FRAMES = (0, 24, 48)
MARKER_PX = 12.0


def kf(
    t: float, pos: list[float], look: list[float], f: float, roll: float = 0.0, interp: str = "ease_in_out"
):
    return {
        "t": t,
        "position": pos,
        "look_at": look,
        "focal_length_mm": f,
        "roll_deg": roll,
        "interp": interp,
    }


def base(scene_id: str, title: str, keyframes: list[dict[str, Any]], preset: str) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "scene_id": scene_id,
        "title": title,
        "environment": {"ground": {"kind": "none"}},
        "render": {"fps": FPS, "resolution": [W, H]},
        "objects": [],
        "lights": [],
        "shots": [
            {
                "id": "shot_1",
                "order": 1,
                "duration_s": DURATION,
                "preset": preset,
                "focus_target": "anchor",
                "keyframes": keyframes,
            }
        ],
    }


def parent(oid: str, pos: list[float], rot: list[float], scale: list[float], parent_id: str | None = None):
    o: dict[str, Any] = {
        "id": oid,
        "name": oid,
        "category": "misc.other",
        "asset": {"kind": "primitive", "shape": "box"},
        "position": pos,
        "rotation_deg": rot,
        "dimensions": [0.5, 0.5, 0.5],
        "scale": scale,
        "visible": False,
        "support": "flying",
    }
    if parent_id:
        o["parent_id"] = parent_id
    return o


def add_markers(d: dict[str, Any], rng: random.Random, n: int, parent_id: str | None, box: list[list[float]]):
    """Place n markers with local positions uniformly in `box` ([[x0,x1],[y0,y1],[z0,z1]])."""
    tries = 0
    placed = 0
    while placed < n:
        tries += 1
        if tries > 20000:
            raise RuntimeError(f"{d['scene_id']}: could not place markers")
        local = [round(rng.uniform(a, b), 3) for a, b in box]
        mid = f"m{len(d['objects']):02d}"
        obj = {
            "id": mid,
            "name": "marker",
            "category": "misc.other",
            "asset": {"kind": "primitive", "shape": "sphere"},
            "position": local,
            "rotation_deg": [round(rng.uniform(-40, 40), 1) for _ in range(3)],
            "dimensions": [0.1, 0.1, 0.1],
            "support": "flying",
        }
        if parent_id:
            obj["parent_id"] = parent_id
        trial = {k: v for k, v in d.items() if k != "_uv"}
        trial["objects"] = [*d["objects"], obj]
        scene = SceneGraph.model_validate(trial)
        o = scene.object(mid)
        assert o is not None
        m = cam.object_world_matrix(scene, o)
        world_scale = abs(_det3(m)) ** (1.0 / 3.0)
        samples = cam.sample_shot(scene.shots[0], FPS)
        center = cam.object_world_center(scene, o)
        depths = []
        uvs = []
        ok = True
        for fi in GOLDEN_FRAMES:
            s = samples[fi]
            u, v, z = mu.project(cam.camera_matrix(s), s["focal_length_mm"], W, H, center)
            if not (z > 1.0 and 40 < u < W - 40 and 40 < v < H - 40):
                ok = False
                break
            depths.append((z, s["focal_length_mm"] * W / 36.0))
            uvs.append((fi, u, v))
        if not ok:
            continue
        # world diameter so the marker is ~MARKER_PX at the median frame
        z_mid, fx_mid = depths[1]
        diam_world = MARKER_PX * z_mid / fx_mid
        size = round(min(max(diam_world / world_scale, 0.01), 5.0), 4)
        if any(not (5.0 < size * world_scale * fx / z < 40.0) for z, fx in depths):
            continue
        # separation from markers already placed
        clash = False
        for other in d.get("_uv", []):
            for (fa, ua, va), (fb, ub, vb) in zip(uvs, other, strict=True):
                assert fa == fb
                if math.hypot(ua - ub, va - vb) < 30.0:
                    clash = True
        if clash:
            continue
        obj["dimensions"] = [size, size, size]
        d["objects"].append(obj)
        d.setdefault("_uv", []).append(uvs)
        placed += 1


def _det3(m: mu.Mat4) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def finish(d: dict[str, Any]) -> dict[str, Any]:
    d.pop("_uv", None)
    SceneGraph.model_validate(d)
    return d


def scenes() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    anchor = parent("anchor", [0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])

    # 1 — dolly in, 18 mm (wide), markers spread over the whole frame, no parent
    d = base(
        "g1_dolly_18mm",
        "dolly in 18 mm",
        [kf(0, [0, 1.5, 9], [0, 1.2, 0], 18), kf(2, [0, 1.4, 5], [0, 1.2, 0], 18)],
        "dolly_in",
    )
    d["objects"].append(anchor)
    add_markers(d, random.Random(1), 18, None, [[-6, 6], [-2.5, 4.5], [-6, 1.5]])
    out[d["scene_id"]] = finish(d)

    # 2 — orbit (linear keyframes) at 35 mm with roll; markers under a rotated [10, 20, 30] scaled parent
    keys = []
    for i in range(5):
        a = math.radians(-45 + 22.5 * i)
        keys.append(
            kf(
                0.5 * i,
                [round(7 * math.sin(a), 4), 2.0, round(7 * math.cos(a), 4)],
                [0, 1, 0],
                35,
                12.0,
                "linear",
            )
        )
    d = base("g2_orbit_35mm_roll", "orbit 35 mm, roll 12", keys, "orbit")
    d["objects"].append(anchor)
    d["objects"].append(parent("rig", [0.3, 1.0, -0.2], [10, 20, 30], [1.5, 0.7, 1.2]))
    add_markers(d, random.Random(2), 14, "rig", [[-1.6, 1.6], [-1.8, 1.8], [-1.4, 1.4]])
    out[d["scene_id"]] = finish(d)

    # 3 — crane up to a straight-down view (look_at fallback up = −Z), 50 mm; parent yawed 45°
    d = base(
        "g3_crane_lookdown_50mm",
        "crane to top-down 50 mm",
        [kf(0, [0, 3.0, 6.0], [0, 0.3, 0], 50), kf(2, [0, 9.0, 0.0], [0, 0.3, 0], 50)],
        "crane",
    )
    d["objects"].append(anchor)
    d["objects"].append(parent("tray", [0.0, 0.3, 0.0], [0, 45, 0], [1.0, 1.0, 1.0]))
    add_markers(d, random.Random(3), 12, "tray", [[-1.3, 1.3], [-0.3, 0.8], [-1.3, 1.3]])
    out[d["scene_id"]] = finish(d)

    # 4 — pan with zoom 50 -> 85 mm (1/f interpolation), roll -20; uniform-scaled rotated parent
    d = base(
        "g4_pan_zoom_85mm",
        "pan + zoom to 85 mm, roll -20",
        [kf(0, [0, 1.7, 10], [-1.0, 1.4, 0], 50, -20.0), kf(2, [0, 1.7, 10], [1.0, 1.6, 0], 85, -20.0)],
        "pan",
    )
    d["objects"].append(anchor)
    d["objects"].append(parent("panel", [0.0, 1.5, 0.0], [0, -30, 15], [2.0, 2.0, 2.0]))
    add_markers(d, random.Random(4), 12, "panel", [[-0.8, 0.8], [-0.4, 0.4], [-0.6, 0.6]])
    out[d["scene_id"]] = finish(d)

    # 5 — flythrough (3 keyframes, ease_in_out), 24 -> 35 mm; nested parents with shear
    d = base(
        "g5_flythrough_nested",
        "flythrough, nested parents with shear",
        [
            kf(0, [-4, 2.5, 8], [0, 1, 0], 24, 5.0),
            kf(1, [0, 1.8, 6], [0.2, 1.1, -0.5], 28, 0.0),
            kf(2, [3, 1.2, 5], [0, 1, -1], 35, -8.0),
        ],
        "flythrough",
    )
    d["objects"].append(anchor)
    d["objects"].append(parent("outer", [0.0, 1.0, -1.0], [0, 35, 0], [2.0, 0.6, 1.0]))
    d["objects"].append(parent("inner", [0.2, 0.3, 0.1], [25, 0, 40], [0.8, 1.2, 0.9], "outer"))
    add_markers(d, random.Random(5), 14, "inner", [[-1.2, 1.2], [-1.4, 1.4], [-1.2, 1.2]])
    out[d["scene_id"]] = finish(d)
    return out


if __name__ == "__main__":
    for name, doc in scenes().items():
        (OUT / f"{name}.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        print(name, len(doc["objects"]), "objects")
