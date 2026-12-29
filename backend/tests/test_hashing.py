"""Canonical JSON and hashes (docs/05 §8)."""

from __future__ import annotations

import math
import re

import pytest

from app.scene.hashing import canonical_json, node_hash, scene_hash, shot_input_hash
from app.schemas.scene import SceneGraph


def scene() -> SceneGraph:
    box = {"name": "b", "category": "prop.box", "asset": {"kind": "primitive", "shape": "box"},
           "dimensions": [1, 1, 1]}  # fmt: skip
    return SceneGraph.model_validate(
        {
            "title": "t",
            "objects": [
                {"id": "box_a", "position": [0, 0.5, 0], **box},
                {"id": "box_b", "position": [3, 0.5, 0], **box},
                {"id": "box_hidden", "position": [-3, 0.5, 0], "visible": False, **box},
            ],
            "lights": [
                {"id": "sun", "type": "sun", "intensity": 1, "direction": [0, -1, 0]},
                {"id": "bulb", "type": "point", "intensity": 2, "position": [0, 3, 0]},
            ],
            "shots": [
                {"id": "shot_1", "order": 1, "duration_s": 5, "preset": "static", "focus_target": "box_a",
                 "keyframes": [{"t": 0, "position": [0, 1, 5], "look_at": [0, 0.5, 0]},
                               {"t": 5, "position": [0, 1, 5], "look_at": [0, 0.5, 0]}]},
                {"id": "shot_2", "order": 2, "duration_s": 5, "preset": "static", "focus_target": "box_b",
                 "keyframes": [{"t": 0, "position": [3, 1, 5], "look_at": [3, 0.5, 0]},
                               {"t": 5, "position": [3, 1, 5], "look_at": [3, 0.5, 0]}]},
            ],
        }
    )  # fmt: skip


def test_canonical_json_format() -> None:
    assert (
        canonical_json({"b": 1.23456, "a": [1.0, -0.00001, True, None, "é"]})
        == '{"a":[1,0,true,null,"é"],"b":1.2346}'
    )
    assert canonical_json({"x": 2.5}) == '{"x":2.5}'
    assert canonical_json((1, 2)) == "[1,2]"


def test_canonical_json_rejects_bad_values() -> None:
    with pytest.raises(ValueError):
        canonical_json({"x": math.nan})
    with pytest.raises(TypeError):
        canonical_json({1: 2})
    with pytest.raises(TypeError):
        canonical_json({"x": {1, 2}})


def test_node_hash_format_and_float_noise() -> None:
    h = node_hash({"position": [1.0, 2.0, 3.0]})
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", h)
    assert h == node_hash({"position": [1.00001, 2, 2.99999]})
    assert h != node_hash({"position": [1.001, 2, 3]})


def test_model_and_dict_hash_equal() -> None:
    sc = scene()
    assert node_hash(sc.objects[0]) == node_hash(sc.objects[0].model_dump(mode="json"))


def test_scene_hash_tracks_geometry_not_title() -> None:
    sc = scene()
    h = scene_hash(sc)
    assert h == scene_hash(scene())
    assert scene_hash(sc.model_copy(update={"title": "other"})) == h
    moved = scene()
    moved.objects[0].position = [0, 0.6, 0]
    assert scene_hash(moved) != h
    env = scene()
    env.environment.weather = "fog"
    assert scene_hash(env) != h


def test_shot_input_hash() -> None:
    sc = scene()
    settings = {"width": 1280, "passes": ["depth", "normal"]}
    h = shot_input_hash(sc, "shot_1", settings, "blend-1")
    assert h == shot_input_hash(scene(), "shot_1", dict(settings), "blend-1")
    assert h != shot_input_hash(sc, "shot_2", settings, "blend-1")
    assert h != shot_input_hash(sc, "shot_1", {**settings, "width": 640}, "blend-1")
    assert h != shot_input_hash(sc, "shot_1", settings, "blend-2")
    # hidden objects do not count; visible objects and lights do; list order does not matter
    hidden = scene()
    hidden.objects[2].position = [-9, 0.5, 0]
    assert shot_input_hash(hidden, "shot_1", settings, "blend-1") == h
    moved = scene()
    moved.objects[1].position = [4, 0.5, 0]
    assert shot_input_hash(moved, "shot_1", settings, "blend-1") != h
    shuffled = scene()
    shuffled.objects.reverse()
    shuffled.lights.reverse()
    assert shot_input_hash(shuffled, "shot_1", settings, "blend-1") == h
    other_shot = scene()
    other_shot.shots[1].shot_prompt = "rain"
    assert shot_input_hash(other_shot, "shot_1", settings, "blend-1") == h
    with pytest.raises(KeyError):
        shot_input_hash(sc, "nope", settings, "blend-1")
