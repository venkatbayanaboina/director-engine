"""Patch engine tests (docs/05 §9, FR-EDT-04/07/08, FR-VAL-08)."""

# ruff: noqa: E501

from __future__ import annotations

from typing import Any

import pytest
from pydantic import TypeAdapter

from app.scene import camera as cam
from app.scene.patch_engine import PatchError, apply_patch, error_path
from app.schemas.patch import PatchOp
from app.schemas.scene import SceneGraph

_OPS = TypeAdapter(list[PatchOp])


def ops(*raw: dict[str, Any]) -> list[PatchOp]:
    return _OPS.validate_python(list(raw))


def base() -> SceneGraph:
    return SceneGraph.model_validate(
        {
            "objects": [
                {"id": "car_1", "name": "car", "category": "vehicle.car",
                 "asset": {"kind": "primitive", "shape": "box"},
                 "position": [0.8, 0.725, -2], "dimensions": [1.8, 1.45, 4.5]},
                {"id": "table", "name": "table", "category": "furniture.table",
                 "asset": {"kind": "primitive", "shape": "box"},
                 "position": [5, 0.375, 0], "rotation_deg": [0, 30, 0], "dimensions": [1.6, 0.75, 0.9]},
                {"id": "lamp", "name": "lamp", "category": "light_fixture.lamp",
                 "asset": {"kind": "primitive", "shape": "cylinder"},
                 "position": [0, 0.5, 0], "dimensions": [0.3, 0.5, 0.3],
                 "parent_id": "table", "support": "on_object", "supported_by": "table"},
                {"id": "statue", "name": "statue", "category": "misc.other",
                 "asset": {"kind": "primitive", "shape": "box"},
                 "position": [-5, 1, 0], "dimensions": [1, 2, 1], "locked": True},
            ],
            "lights": [
                {"id": "sun", "type": "sun", "intensity": 1, "direction": [0.3, -1, 0.2]},
                {"id": "bulb", "type": "point", "intensity": 3, "position": [5, 1.2, 0], "attached_to": "table"},
            ],
            "shots": [
                {"id": "shot_1", "order": 1, "duration_s": 5, "preset": "dolly_in", "focus_target": "car_1",
                 "keyframes": [
                     {"t": 0, "position": [0, 1.6, 12], "look_at": [0.8, 0.9, -2]},
                     {"t": 5, "position": [0, 1.4, 4], "look_at": [0.8, 0.9, -2]}]},
                {"id": "shot_2", "order": 2, "duration_s": 4, "preset": "custom", "focus_target": "table",
                 "keyframes": [
                     {"t": 0, "position": [10, 2, 10], "look_at": [5, 0.4, 0]},
                     {"t": 1, "position": [9, 2, 9], "look_at": [5, 0.4, 0]},
                     {"t": 4, "position": [8, 2, 8], "look_at": [5, 0.4, 0]}]},
            ],
        }
    )  # fmt: skip


def expect_error(scene: SceneGraph, raw: list[dict[str, Any]], code: str = "invalid_patch") -> PatchError:
    with pytest.raises(PatchError) as info:
        apply_patch(scene, ops(*raw))
    assert info.value.code == code
    assert info.value.details
    return info.value


# ---------------------------------------------------------------- add
def test_add_object() -> None:
    sc = base()
    new = apply_patch(sc, ops({"op": "add", "target": "object", "value": {
        "id": "trash_can_1", "name": "trash can", "category": "prop.barrel",
        "asset": {"kind": "primitive", "shape": "cylinder"}, "position": [3, 0.45, 1], "dimensions": [0.6, 0.9, 0.6]}}))  # fmt: skip
    assert new.object("trash_can_1") is not None
    assert sc.object("trash_can_1") is None  # input untouched
    assert len(new.objects) == 5


def test_add_duplicate_id_across_node_types_rejected() -> None:
    sc = base()
    err = expect_error(
        sc,
        [
            {
                "op": "add",
                "target": "light",
                "value": {"id": "car_1", "type": "point", "intensity": 1, "position": [0, 2, 0]},
            }
        ],
    )
    assert "already exists" in err.message


def test_add_invalid_value_has_paths() -> None:
    err = expect_error(base(), [{"op": "add", "target": "object", "value": {"id": "box_9", "name": "b"}}])
    paths = {d["path"] for d in err.details}
    assert "value.position" in paths and "value.dimensions" in paths
    assert all(d["op_index"] == 0 for d in err.details)


def test_add_shot_without_keyframes_generates_preset() -> None:
    sc = base()
    new = apply_patch(sc, ops({"op": "add", "target": "shot", "value": {
        "id": "shot_3", "duration_s": 6, "preset": "orbit", "focus_target": "table", "preset_params": {"degrees": 60}}}))  # fmt: skip
    s = new.shot("shot_3")
    assert s is not None and s.order == 3
    expected = cam.preset_keyframes(new, "orbit", "table", 6, {"degrees": 60})
    assert [k.model_dump() for k in s.keyframes] == [k.model_dump() for k in expected]


def test_add_light_with_missing_attachment_rejected() -> None:
    expect_error(base(), [{"op": "add", "target": "light", "value": {
        "id": "bulb_2", "type": "point", "intensity": 1, "position": [0, 2, 0], "attached_to": "nope"}}])  # fmt: skip


# ---------------------------------------------------------------- update
def test_update_object_shallow_merge() -> None:
    new = apply_patch(
        base(),
        ops(
            {
                "op": "update",
                "target": "object",
                "id": "car_1",
                "set": {"position": [-0.5, 0.725, -2], "color": "#112233"},
            }
        ),
    )
    car = new.object("car_1")
    assert car is not None
    assert car.position == [-0.5, 0.725, -2] and car.color == "#112233" and car.dimensions == [1.8, 1.45, 4.5]


def test_update_unknown_field_rejected() -> None:
    err = expect_error(base(), [{"op": "update", "target": "object", "id": "car_1", "set": {"speed": 3}}])
    assert "speed" in err.message


def test_update_id_change_rejected_same_id_allowed() -> None:
    expect_error(base(), [{"op": "update", "target": "object", "id": "car_1", "set": {"id": "car_2"}}])
    new = apply_patch(
        base(),
        ops({"op": "update", "target": "object", "id": "car_1", "set": {"id": "car_1", "name": "sedan"}}),
    )
    assert new.object("car_1").name == "sedan"  # type: ignore[union-attr]


def test_update_missing_node_and_invalid_value() -> None:
    expect_error(base(), [{"op": "update", "target": "light", "id": "nope", "set": {"intensity": 2}}])
    err = expect_error(base(), [{"op": "update", "target": "light", "id": "sun", "set": {"intensity": -2}}])
    assert err.details[0]["path"] == "value.intensity"


def test_update_shot_regenerates_keyframes_on_preset_change() -> None:
    new = apply_patch(
        base(),
        ops(
            {"op": "update", "target": "shot", "id": "shot_1", "set": {"preset": "orbit", "duration_s": 3.5}}
        ),
    )
    s = new.shot("shot_1")
    assert s is not None and s.keyframes[-1].t == 3.5
    expected = cam.preset_keyframes(new, "orbit", "car_1", 3.5, None)
    assert [k.model_dump() for k in s.keyframes] == [k.model_dump() for k in expected]


def test_update_shot_duration_regenerates_and_explicit_keyframes_win() -> None:
    new = apply_patch(
        base(), ops({"op": "update", "target": "shot", "id": "shot_1", "set": {"duration_s": 3.5}})
    )
    assert new.shot("shot_1").keyframes[-1].t == 3.5  # type: ignore[union-attr]
    kfs = [
        {"t": 0, "position": [1, 2, 3], "look_at": [0, 0, 0]},
        {"t": 3, "position": [1, 2, 4], "look_at": [0, 0, 0]},
    ]
    new = apply_patch(
        base(),
        ops(
            {
                "op": "update",
                "target": "shot",
                "id": "shot_1",
                "set": {"duration_s": 3, "focus_target": "table", "keyframes": kfs},
            }
        ),
    )
    s = new.shot("shot_1")
    assert s is not None and s.keyframes[0].position == [1, 2, 3] and s.focus_target == "table"


def test_update_custom_shot_duration_scales_keyframe_times() -> None:
    new = apply_patch(
        base(), ops({"op": "update", "target": "shot", "id": "shot_2", "set": {"duration_s": 8}})
    )
    s = new.shot("shot_2")
    assert s is not None
    assert [k.t for k in s.keyframes] == [0, 2, 8]
    assert s.keyframes[1].position == [9, 2, 9]


def test_update_custom_shot_target_keeps_keyframes() -> None:
    new = apply_patch(
        base(), ops({"op": "update", "target": "shot", "id": "shot_2", "set": {"focus_target": "car_1"}})
    )
    assert new.shot("shot_2").keyframes == base().shot("shot_2").keyframes  # type: ignore[union-attr]


def test_update_shot_same_values_do_not_regenerate() -> None:
    new = apply_patch(
        base(),
        ops(
            {
                "op": "update",
                "target": "shot",
                "id": "shot_1",
                "set": {"preset": "dolly_in", "shot_prompt": "rain"},
            }
        ),
    )
    assert new.shot("shot_1").keyframes == base().shot("shot_1").keyframes  # type: ignore[union-attr]


def test_regeneration_frames_final_object_position() -> None:
    new = apply_patch(base(), ops(
        {"op": "apply_preset", "shot_id": "shot_1", "preset": "static"},
        {"op": "update", "target": "object", "id": "car_1", "set": {"position": [20, 0.725, 0]}},
    ))  # fmt: skip
    assert new.shot("shot_1").keyframes[0].look_at[0] == 20  # type: ignore[union-attr]


# ---------------------------------------------------------------- remove
def test_remove_object_cascades() -> None:
    new = apply_patch(
        base(),
        ops(
            {"op": "remove", "target": "object", "id": "table"},
            {"op": "update", "target": "shot", "id": "shot_2", "set": {"focus_target": "car_1"}},
        ),
    )
    assert new.object("table") is None
    assert new.light("bulb") is None and new.light("sun") is not None
    lamp = new.object("lamp")
    assert lamp is not None
    assert lamp.parent_id is None and lamp.support == "grounded" and lamp.supported_by is None
    # world position kept: table at (5, .375, 0) rotated 30° yaw, lamp local (0, .5, 0)
    assert lamp.position == pytest.approx([5, 0.875, 0])
    assert lamp.rotation_deg == [0, 30, 0]


def test_remove_focus_target_requires_retarget() -> None:
    err = expect_error(base(), [{"op": "remove", "target": "object", "id": "table"}])
    assert "shot_2" in err.message


def test_remove_light_and_shot() -> None:
    new = apply_patch(
        base(),
        ops(
            {"op": "remove", "target": "light", "id": "sun"},
            {"op": "remove", "target": "shot", "id": "shot_2"},
        ),
    )
    assert new.light("sun") is None and new.shot("shot_2") is None


def test_cannot_remove_last_shot_or_object() -> None:
    expect_error(
        base(),
        [
            {"op": "remove", "target": "shot", "id": "shot_1"},
            {"op": "remove", "target": "shot", "id": "shot_2"},
        ],
    )
    sc = SceneGraph.model_validate({
        "objects": [{"id": "box_1", "name": "b", "category": "prop.box", "asset": {"kind": "primitive", "shape": "box"},
                     "position": [0, 0.5, 0], "dimensions": [1, 1, 1]}],
        "shots": [{"id": "shot_1", "order": 1, "duration_s": 5, "preset": "static", "focus_target": "box_1",
                   "keyframes": [{"t": 0, "position": [0, 1, 5], "look_at": [0, 0.5, 0]},
                                 {"t": 5, "position": [0, 1, 5], "look_at": [0, 0.5, 0]}]}]})  # fmt: skip
    err = expect_error(sc, [{"op": "remove", "target": "shot", "id": "shot_1"}])
    assert "at least one shot" in err.message
    sc2 = sc.model_copy(deep=True)
    err = expect_error(sc2, [{"op": "remove", "target": "object", "id": "box_1"}])
    assert "at least one object" in err.message


def test_remove_missing_node_rejected() -> None:
    expect_error(base(), [{"op": "remove", "target": "light", "id": "nope"}])


def test_remove_child_of_child_keeps_relative_to_grandparent() -> None:
    sc = base()
    sc.objects.append(
        sc.objects[2].model_copy(
            update={
                "id": "shade",
                "parent_id": "lamp",
                "position": [0, 0.3, 0],
                "support": "grounded",
                "supported_by": None,
            }
        )
    )
    sc = SceneGraph.model_validate(sc.model_dump())
    new = apply_patch(sc, ops({"op": "remove", "target": "object", "id": "lamp"}))
    shade = new.object("shade")
    assert shade is not None and shade.parent_id == "table" and shade.position == pytest.approx([0, 0.8, 0])


# ---------------------------------------------------------------- environment / preset
def test_set_environment_merges_nested() -> None:
    new = apply_patch(
        base(), ops({"op": "set_environment", "set": {"weather": "fog", "ground": {"color": "#222222"}}})
    )
    assert new.environment.weather == "fog"
    assert new.environment.ground.color == "#222222" and new.environment.ground.size == [50, 50]


def test_set_environment_invalid() -> None:
    err = expect_error(base(), [{"op": "set_environment", "set": {"weather": "lava"}}])
    assert err.details[0]["path"] == "set.weather"


def test_apply_preset_deterministic() -> None:
    raw = {"op": "apply_preset", "shot_id": "shot_2", "preset": "orbit", "preset_params": {"degrees": 60}}
    a = apply_patch(base(), ops(raw))
    b = apply_patch(base(), ops(raw))
    assert a.model_dump_json() == b.model_dump_json()
    s = a.shot("shot_2")
    assert s is not None and s.preset == "orbit" and s.preset_params == {"degrees": 60}
    assert len(s.keyframes) == 7
    expect_error(base(), [{"op": "apply_preset", "shot_id": "nope", "preset": "orbit"}])


# ---------------------------------------------------------------- locked + atomicity
@pytest.mark.parametrize("field", ["position", "rotation_deg", "dimensions", "scale"])
def test_locked_object_transform_rejected(field: str) -> None:
    value = [1.0, 1.0, 1.0]
    err = expect_error(
        base(), [{"op": "update", "target": "object", "id": "statue", "set": {field: value}}], "object_locked"
    )
    assert err.details[0]["id"] == "statue"


def test_locked_object_remove_rejected_but_unlock_allowed() -> None:
    expect_error(base(), [{"op": "remove", "target": "object", "id": "statue"}], "object_locked")
    expect_error(
        base(),
        [
            {
                "op": "update",
                "target": "object",
                "id": "statue",
                "set": {"locked": False, "position": [0, 1, 0]},
            }
        ],
        "object_locked",
    )
    new = apply_patch(base(), ops(
        {"op": "update", "target": "object", "id": "statue", "set": {"locked": False}},
        {"op": "update", "target": "object", "id": "statue", "set": {"position": [0, 1, 3]}},
    ))  # fmt: skip
    statue = new.object("statue")
    assert statue is not None and not statue.locked and statue.position == [0, 1, 3]
    recolor = apply_patch(
        base(), ops({"op": "update", "target": "object", "id": "statue", "set": {"color": "#ffffff"}})
    )
    assert recolor.object("statue").color == "#ffffff"  # type: ignore[union-attr]


def test_patch_is_atomic() -> None:
    sc = base()
    before = sc.model_dump_json()
    expect_error(sc, [
        {"op": "update", "target": "object", "id": "car_1", "set": {"position": [9, 9, 9]}},
        {"op": "remove", "target": "light", "id": "sun"},
        {"op": "update", "target": "object", "id": "ghost", "set": {"name": "x"}},
    ])  # fmt: skip
    assert sc.model_dump_json() == before


def test_final_validation_failure_reported() -> None:
    # parent cycle only detectable on the whole scene
    err = expect_error(
        base(), [{"op": "update", "target": "object", "id": "table", "set": {"parent_id": "lamp"}}]
    )
    assert err.message == "patched scene is invalid"


def test_error_path_format() -> None:
    assert error_path(("shots", 0, "duration_s")) == "shots[0].duration_s"
    assert error_path(()) == "$"
    assert error_path(("objects", 3, "position", 1)) == "objects[3].position[1]"
