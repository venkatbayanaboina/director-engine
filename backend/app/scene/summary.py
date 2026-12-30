"""Compact scene summary for chat edits (architecture §4.2).

Holds what an LLM needs to address nodes by ID and reason about space: ids, names, categories,
transforms, dimensions, locks, lights and the shots in timeline order (order, preset, duration, focus,
keyframes, object motion). Numbers
are rounded to 3 decimals to keep the prompt small.
"""

from __future__ import annotations

import json
from typing import Any

from app.schemas.scene import SceneGraph


def _r(v: list[float] | tuple[float, ...]) -> list[float]:
    return [round(float(c), 3) for c in v]


def scene_summary(scene: SceneGraph) -> dict[str, Any]:
    objects: list[dict[str, Any]] = []
    for o in scene.objects:
        d: dict[str, Any] = {
            "id": o.id,
            "name": o.name,
            "category": o.category,
            "asset": o.asset.model_dump(),
            "position": _r(o.position),
            "rotation_deg": _r(o.rotation_deg),
            "dimensions": _r(o.dimensions),
            "support": o.support,
            "locked": o.locked,
            "solid": o.solid,
        }
        if o.scale != [1.0, 1.0, 1.0]:
            d["scale"] = _r(o.scale)
        if o.color:
            d["color"] = o.color
        if o.material_hint:
            d["material_hint"] = o.material_hint
        if o.emissive:
            d["emissive"] = True
        if o.layer != "scene":
            d["layer"] = o.layer
        if o.scatter is not None:
            d["scatter"] = o.scatter.model_dump(mode="json")
        if o.supported_by:
            d["supported_by"] = o.supported_by
        if o.parent_id:
            d["parent_id"] = o.parent_id
        if not o.visible:
            d["visible"] = False
        objects.append(d)
    lights: list[dict[str, Any]] = []
    for lt in scene.lights:
        ld: dict[str, Any] = {
            "id": lt.id,
            "type": lt.type,
            "color": lt.color,
            "intensity": round(lt.intensity, 3),
        }
        if lt.position is not None:
            ld["position"] = _r(lt.position)
        if lt.direction is not None:
            ld["direction"] = _r(lt.direction)
        if lt.attached_to:
            ld["attached_to"] = lt.attached_to
        lights.append(ld)
    shots: list[dict[str, Any]] = []
    for s in sorted(scene.shots, key=lambda s: (s.order, s.id)):  # timeline order (FR-CAM-05)
        entry: dict[str, Any] = {
            "id": s.id,
            "name": s.name,
            "order": s.order,
            "preset": s.preset,
            "duration_s": round(s.duration_s, 4),
            "focus_target": s.focus_target,
            "preset_params": s.preset_params,
            "keyframes": [
                {
                    "t": round(k.t, 4),
                    "position": _r(k.position),
                    "look_at": _r(k.look_at),
                    "focal_length_mm": round(k.focal_length_mm, 3),
                    "roll_deg": round(k.roll_deg, 3),
                    "interp": k.interp,
                }
                for k in s.keyframes
            ],
        }
        if s.object_motion:
            entry["object_motion"] = [
                {
                    "object_id": tr.object_id,
                    "keyframes": [
                        {
                            k: v
                            for k, v in {
                                "t": round(kf.t, 4),
                                "position": _r(kf.position),
                                "rotation_deg": _r(kf.rotation_deg) if kf.rotation_deg is not None else None,
                                "scale": _r(kf.scale) if kf.scale is not None else None,
                                "interp": kf.interp,
                            }.items()
                            if v is not None
                        }
                        for kf in tr.keyframes
                    ],
                }
                for tr in s.object_motion
            ]
        shots.append(entry)
    env = scene.environment
    return {
        "title": scene.title,
        "style": {k: v for k, v in scene.style.model_dump().items() if v},
        "environment": {
            "floor_y": env.floor_y,
            "time_of_day": env.time_of_day,
            "weather": env.weather,
            "bounds": _r(env.bounds),
            "sky": env.sky.model_dump(),
        },
        "objects": objects,
        "lights": lights,
        "shots": shots,
    }


def scene_summary_json(scene: SceneGraph) -> str:
    return json.dumps(scene_summary(scene), separators=(",", ":"), ensure_ascii=False)
