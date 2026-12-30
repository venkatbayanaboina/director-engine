"""FR-VID-06: prompt template vp-1(.1)."""

from __future__ import annotations

from typing import Any

import pytest

from app.schemas.scene import SceneGraph
from app.video.prompt import TEMPLATE_VERSION, compose_prompt


def _scene(**env: Any) -> SceneGraph:
    def box(i: str, name: str, x: float, material: str = "") -> dict[str, Any]:
        return {
            "id": i,
            "name": name,
            "category": "prop.streetlamp" if "lamp" in name else "vehicle.car",
            "asset": {"kind": "primitive", "shape": "box"},
            "position": [x, 0.75, 0.0],
            "dimensions": [1.0, 1.5, 1.0],
            "material_hint": material,
        }

    return SceneGraph.model_validate(
        {
            "title": "alley",
            "style": {"look": "cinematic photoreal", "mood": "moody"},
            "environment": {"time_of_day": "night", "weather": "rain", **env},
            "objects": [
                box("lamp_a", "streetlamp", -3.0),
                box("car_1", "red sedan", 0.0, "glossy paint"),
                box("lamp_b", "streetlamp", 3.0),
            ],
            "shots": [
                {
                    "id": "shot_1",
                    "order": 0,
                    "duration_s": 5.0,
                    "preset": "orbit",
                    "focus_target": "car_1",
                    "shot_prompt": "neon   reflections\non the\tground",
                    "keyframes": [
                        {"t": 0.0, "position": [6, 2, 6], "look_at": [0, 0.75, 0]},
                        {"t": 5.0, "position": [-6, 2, 6], "look_at": [0, 0.75, 0]},
                    ],
                }
            ],
        }
    )


def test_prompt_contents_and_version() -> None:
    prompt, version = compose_prompt(_scene(), "shot_1")
    assert version == TEMPLATE_VERSION == "vp-1.1"
    assert prompt.startswith("Cinematic photoreal, moody.")
    assert "At night, dark sky" in prompt and "rain falling" in prompt
    # focus target first, identical objects grouped
    assert "Scene: a red sedan (glossy paint), two streetlamps." in prompt
    assert "Camera: smooth orbit around the subject." in prompt
    assert "Neon reflections on the ground." in prompt  # whitespace/control chars collapsed


def test_prompt_is_deterministic_and_override() -> None:
    a = compose_prompt(_scene(), "shot_1")
    b = compose_prompt(_scene(), "shot_1")
    assert a == b
    p, _ = compose_prompt(_scene(), "shot_1", override="dust in the air")
    assert "Dust in the air." in p and "neon" not in p
    fog, _ = compose_prompt(_scene(weather="fog", time_of_day="golden_hour"), "shot_1")
    assert "golden hour" in fog and "fog" in fog


def test_prompt_unknown_shot() -> None:
    with pytest.raises(ValueError):
        compose_prompt(_scene(), "shot_9")
