"""Generate shared camera/transform golden vectors (task 1.2, FR-PAS-08 groundwork).

The Python camera module is the reference; frontend/src/camera tests load the same file and must
match within 1e-6. Usage: .venv/bin/python scripts/gen_golden_vectors.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.scene import camera as cam  # noqa: E402
from app.scene import mathutil as mu  # noqa: E402
from app.schemas.scene import Preset, SceneGraph, Shot  # noqa: E402

OUT = ROOT / "backend" / "tests" / "golden" / "camera_vectors.json"


def base_scene() -> SceneGraph:
    return SceneGraph.model_validate(
        {
            "objects": [
                {
                    "id": "car_1",
                    "name": "car",
                    "category": "vehicle.car",
                    "asset": {"kind": "primitive", "shape": "box"},
                    "position": [0.8, 0.7, -2],
                    "rotation_deg": [0, 10, 0],
                    "dimensions": [1.9, 1.4, 4.6],
                },
                {
                    "id": "tower",
                    "name": "tower",
                    "category": "structure.building",
                    "asset": {"kind": "primitive", "shape": "box"},
                    "position": [10, 7.5, -20],
                    "rotation_deg": [5, 30, -12],
                    "dimensions": [6, 15, 6],
                    "scale": [1, 1.2, 0.8],
                },
            ],
            "shots": [
                {
                    "id": "shot_1",
                    "order": 1,
                    "duration_s": 5,
                    "preset": "dolly_in",
                    "focus_target": "car_1",
                    "keyframes": [
                        {"t": 0, "position": [0, 1.6, 12], "look_at": [0.8, 0.9, -2], "focal_length_mm": 35},
                        {"t": 5, "position": [0, 1.4, 4], "look_at": [0.8, 0.9, -2], "focal_length_mm": 50},
                    ],
                }
            ],
        }
    )


def main() -> None:
    scene = base_scene()
    rotations = [[0, 0, 0], [90, 0, 0], [0, 90, 0], [0, 0, 90], [10, 20, 30], [-45, 135, 60], [5, 30, -12]]
    trs: list[dict[str, Any]] = [
        {"position": [1, 2, 3], "rotation_deg": r, "scale": [1, 2, 0.5]} for r in rotations
    ]
    look_ats: list[dict[str, Any]] = [
        {"position": [0, 1.6, 12], "look_at": [0.8, 0.9, -2], "roll_deg": 0},
        {"position": [5, 5, 5], "look_at": [0, 0, 0], "roll_deg": 15},
        {"position": [0, 10, 0], "look_at": [0, 0, 0], "roll_deg": 0},  # straight down (fallback up)
        {"position": [-3, 2, -4], "look_at": [2, 1, 6], "roll_deg": -30},
    ]
    lens: list[dict[str, Any]] = [
        {"focal_mm": f, "aspect": a} for f in (10, 18, 24, 35, 50, 85, 300) for a in (16 / 9, 4 / 3, 1.0)
    ]
    points: list[list[float]] = [[0.8, 0.7, -2], [0, 0, 0], [3, 1, -5], [-2, 2.5, 1]]

    shots = []
    presets: list[tuple[Preset, dict[str, float] | None]] = [
        ("static", None),
        ("orbit", {"degrees": 90}),
        ("dolly_in", None),
        ("dolly_out", None),
        ("pan", {"degrees": 30}),
        ("tilt", None),
        ("truck", None),
        ("crane", None),
        ("flythrough", None),
    ]
    for preset, params in presets:
        kfs = cam.preset_keyframes(scene, preset, "car_1", 5.0, params)
        shot = Shot(id="shot_x", order=1, duration_s=5.0, preset=preset, focus_target="car_1", keyframes=kfs)
        shots.append(
            {
                "preset": preset,
                "params": params,
                "keyframes": [k.model_dump() for k in kfs],
                "samples": cam.sample_shot(shot, 24)[::6],
            }
        )
    explicit = scene.shots[0]
    vectors = {
        "version": cam.CAMERA_MODULE_VERSION,
        "tolerance": 1e-6,
        "rotation": [{"rotation_deg": r, "matrix": mu.rotation_matrix_deg(r)} for r in rotations],
        "compose_trs": [
            dict(t, matrix=mu.compose_trs(t["position"], t["rotation_deg"], t["scale"])) for t in trs
        ],
        "look_at": [
            dict(la, matrix=mu.look_at_matrix(la["position"], la["look_at"], la["roll_deg"]))
            for la in look_ats
        ],
        "lens": [
            dict(x, vfov_deg=mu.vfov_deg(x["focal_mm"], x["aspect"]), hfov_deg=mu.hfov_deg(x["focal_mm"]))
            for x in lens
        ],
        "projection": [
            {
                "position": la["position"],
                "look_at": la["look_at"],
                "roll_deg": la["roll_deg"],
                "focal_mm": 35,
                "width": 1280,
                "height": 720,
                "point": p,
                "uvd": list(
                    mu.project(
                        mu.look_at_matrix(la["position"], la["look_at"], la["roll_deg"]), 35, 1280, 720, p
                    )
                ),
            }
            for la in look_ats[:2] + look_ats[3:]
            for p in points
        ],
        "explicit_shot": {"shot": explicit.model_dump(), "fps": 24, "samples": cam.sample_shot(explicit, 24)},
        "presets": {"scene": scene.model_dump(), "duration_s": 5.0, "fps": 24, "shots": shots},
        "world_aabb": [
            {"id": o.id, "aabb": [list(a) for a in cam.object_world_aabb(scene, o)]} for o in scene.objects
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(vectors, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
