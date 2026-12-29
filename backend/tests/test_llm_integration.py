"""Mock provider end to end with the REAL validator and patch engine (skipped while they are stubs)."""

from __future__ import annotations

from typing import Any

import pytest

from app.llm.errors import LLMOutputInvalid
from app.llm.providers.mock import MockProvider
from app.scene.editor import chat_edit
from app.scene.patch_engine import apply_patch
from app.scene.planner import generate_scene
from app.schemas.scene import SceneGraph
from app.validate.validator import check_spatial, validate_scene

PROMPTS = [
    "a rainy neon alley at night with a car and two streetlamps",
    "three red cars parked in a street at noon",
    "a pair of benches and a fountain in a park, orbit around the fountain",
    "a cozy kitchen with a table and four chairs, a bottle on the table",
    "a detective standing next to a taxi in the fog, pull back",
    "a snowy forest at dawn with a deer",
    "an office with a desk, a chair and a computer on the desk, tracking shot",
    "a beach at sunset with two palm trees and a boat",
    "5 crates and 2 barrels in a warehouse, static shot",
    "a bus and a truck on a road at dusk, crane up",
    "a dog and a cat in a living room",
    "a dragon flying over a castle, drone shot",
    "two knights and a horse in a misty field",
    "a bedroom at night with a bed and a lamp",
    "a city street at night with buildings, a bus and people",
]

EDITS = [
    "move the car left by 2 m",
    "make the car red",
    "rotate the car 90 degrees",
    "make the car bigger",
    "add a bench next to the car",
    "add two trash cans behind the car",
    "remove the dumpster",
    "delete the car",
    "duplicate the car",
    "make it foggy",
    "make it day",
    "orbit around the car",
    "make the shot slower",
    "faster",
    "zoom in",
    "zoom out",
    "focus on the left streetlamp",
    "lock the car",
    "make the lights brighter",
    "move the car left and make it blue",
    "add a lamp on the dumpster",
    "put the car next to the dumpster",
]


def _real_ready() -> bool:
    scene = SceneGraph.model_validate(
        {
            "objects": [
                {
                    "id": "box_1",
                    "name": "box",
                    "category": "prop.box",
                    "asset": {"kind": "primitive", "shape": "box"},
                    "position": [0, 0.25, 0],
                    "dimensions": [0.5, 0.5, 0.5],
                }
            ],
            "shots": [
                {
                    "id": "shot_1",
                    "order": 1,
                    "duration_s": 5,
                    "preset": "static",
                    "focus_target": "box_1",
                    "keyframes": [
                        {"t": 0, "position": [0, 1.6, 5], "look_at": [0, 0.25, 0]},
                        {"t": 5, "position": [0, 1.6, 5], "look_at": [0, 0.25, 0]},
                    ],
                }
            ],
        }
    )
    try:
        validate_scene(scene)
        apply_patch(scene, [])
    except NotImplementedError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _real_ready(), reason="validator / patch engine not implemented yet")
MOCK = MockProvider()


@pytest.mark.parametrize("prompt", PROMPTS)
def test_generate_with_real_validator(prompt: str) -> None:
    logs: list[dict[str, Any]] = []
    r = generate_scene(prompt, provider=MOCK, scene_id="scn_test", log=logs.append)
    assert r.report.ok and r.attempts == 1
    assert check_spatial(r.scene) == [], (prompt, check_spatial(r.scene))
    assert logs[-1]["ok"] is True


@pytest.fixture(scope="module")
def alley() -> SceneGraph:
    return generate_scene(
        "a rainy neon alley at night with a red car and two streetlamps", provider=MOCK
    ).scene


@pytest.mark.parametrize("instruction", EDITS)
def test_edit_applies_and_validates(alley: SceneGraph, instruction: str) -> None:
    r = chat_edit(alley, instruction, provider=MOCK)
    new = apply_patch(alley, r.ops)
    fixed, report = validate_scene(new, previous=alley)
    assert fixed is not None and report.ok, (instruction, report.errors)
    untouched = {o.id for o in alley.objects} - {getattr(op, "id", None) for op in r.ops}
    for oid in untouched:  # nodes the edit did not address stay identical (before validator fixes)
        before, after = alley.object(oid), new.object(oid)
        if before is not None and after is not None and before.supported_by is None:
            assert before == after, (instruction, oid)


def test_locked_object_edit_fails_cleanly(alley: SceneGraph) -> None:
    locked = apply_patch(alley, chat_edit(alley, "lock the car", provider=MOCK).ops)
    with pytest.raises(LLMOutputInvalid, match="unlock"):
        chat_edit(locked, "move the car left", provider=MOCK)
    unlocked = apply_patch(locked, chat_edit(locked, "unlock the car", provider=MOCK).ops)
    assert not unlocked.object("car_1").locked  # type: ignore[union-attr]
