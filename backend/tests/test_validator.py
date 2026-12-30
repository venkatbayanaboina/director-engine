"""Validator tests (FR-VAL-01…08, docs/05 §10): V1–V9, locked objects, determinism, performance."""

from __future__ import annotations

import copy
import json
import random
import time
from typing import Any

import pytest

from app.scene import camera as cam
from app.schemas.scene import SceneGraph
from app.validate import geometry as g
from app.validate.validator import VALIDATOR_VERSION, check_spatial, ground_height_at, validate_scene


# ---------------------------------------------------------------- builders
def obj(
    oid: str,
    pos: list[float],
    dims: list[float],
    category: str = "prop.box",
    shape: str = "box",
    **kw: Any,
) -> dict[str, Any]:
    return {
        "id": oid,
        "name": oid,
        "category": category,
        "asset": {"kind": "primitive", "shape": shape},
        "position": pos,
        "dimensions": dims,
        **kw,
    }


def shot(
    target: str,
    cam_pos: list[float] | None = None,
    look: list[float] | None = None,
    sid: str = "shot_1",
    end_pos: list[float] | None = None,
    **kw: Any,
) -> dict[str, Any]:
    p0 = cam_pos or [40.0, 30.0, 40.0]
    la = look or [0.0, 0.5, 0.0]
    return {
        "id": sid,
        "order": 1,
        "duration_s": 5,
        "preset": "custom",
        "focus_target": target,
        "keyframes": [
            {"t": 0, "position": p0, "look_at": la, "focal_length_mm": 35},
            {"t": 5, "position": end_pos or p0, "look_at": la, "focal_length_mm": 35},
        ],
        **kw,
    }


def scene(
    objects: list[dict[str, Any]], shots: list[dict[str, Any]] | None = None, **kw: Any
) -> dict[str, Any]:
    return {"objects": objects, "shots": shots or [shot(objects[0]["id"])], **kw}


def run(data: dict[str, Any] | SceneGraph, **kw: Any) -> tuple[SceneGraph, Any]:
    out, rep = validate_scene(data, **kw)
    assert out is not None, rep.errors
    return out, rep


def aabb(sc: SceneGraph, oid: str) -> g.AABB:
    o = sc.object(oid)
    assert o is not None
    return cam.object_world_aabb(sc, o)


def rules(rep: Any) -> list[str]:
    return [f.rule for f in rep.fixes]


def test_version_constant() -> None:
    assert VALIDATOR_VERSION == "val-4"


# ---------------------------------------------------------------- V1 / V9
def test_v1_field_level_errors_with_paths() -> None:
    data = scene([obj("box_1", [0, 0.5, 0], [1, 1, 1])])
    data["shots"][0]["duration_s"] = 90
    data["objects"][0]["position"] = [0, "up", 0]
    out, rep = validate_scene(data)
    assert out is None
    paths = {e.path: e.rule for e in rep.errors}
    assert paths["shots[0].duration_s"] == "V9"
    assert paths["objects[0].position[1]"] == "V1"
    assert not rep.ok


def test_v1_unknown_field_missing_field_and_bad_reference() -> None:
    data = scene([obj("box_1", [0, 0.5, 0], [1, 1, 1], sparkle=True)])
    del data["objects"][0]["name"]
    out, rep = validate_scene(data)
    assert out is None
    paths = {e.path for e in rep.errors}
    assert {"objects[0].sparkle", "objects[0].name"} <= paths

    bad_ref = scene([obj("box_1", [0, 0.5, 0], [1, 1, 1])], [shot("ghost")])
    out, rep = validate_scene(bad_ref)
    assert out is None
    assert rep.errors[0].path == "$"
    assert "ghost" in rep.errors[0].message


def test_v9_too_many_objects() -> None:
    objs = [obj(f"box_{i}", [i * 2.0, 0.5, 0], [1, 1, 1]) for i in range(501)]
    out, rep = validate_scene(scene(objs))
    assert out is None
    assert any(e.rule == "V9" and e.path == "objects" for e in rep.errors)


def test_v1_unsupported_schema_version() -> None:
    data = scene([obj("box_1", [0, 0.5, 0], [1, 1, 1])], schema_version="2.0")
    out, rep = validate_scene(data)
    assert out is None
    assert rep.errors[0].path == "schema_version"


def test_accepts_model_and_dict_equally() -> None:
    data = scene([obj("box_1", [0, 3, 0], [1, 1, 1])])
    out_dict, _ = run(data)
    out_model, _ = run(SceneGraph.model_validate(data))
    assert out_dict.model_dump_json() == out_model.model_dump_json()


# ---------------------------------------------------------------- normalize
def test_normalize_unknown_category_and_default_color() -> None:
    out, rep = run(scene([obj("thing", [0, 0.5, 0], [1, 1, 1], category="spaceship.big")]))
    o = out.object("thing")
    assert o is not None
    assert o.category == "misc.other"
    assert "orig_category:spaceship.big" in o.tags
    assert o.color == "#9e9e9e"
    assert any(w.rule == "normalize" for w in rep.warnings)
    fields = {(f.rule, f.field) for f in rep.fixes}
    assert ("normalize", "category") in fields and ("normalize", "color") in fields


def test_normalize_maps_unknown_category_to_closest_known() -> None:
    """Gemini (2026-12-29) wrote 'animal.bird' for a seagull; it became a grey misc.other + warning."""
    out, rep = run(
        scene(
            [
                obj("gull_1", [0, 0.15, 0], [0.5, 0.3, 0.5], category="animal.bird"),
                obj("tree_1", [3, 3, 0], [2, 6, 2], category="outdoor.tree"),
                obj("sea_1", [0, 0.05, 0], [40, 0.1, 40], category="environment.ocean"),
            ]
        )
    )
    cats = {o.id: o.category for o in out.objects}
    assert cats == {"gull_1": "character.animal", "tree_1": "nature.tree", "sea_1": "nature.water"}
    gull = out.object("gull_1")
    assert gull is not None and "orig_category:animal.bird" in gull.tags
    assert not [w for w in rep.warnings if w.rule == "normalize"]


def test_existing_color_kept() -> None:
    out, rep = run(scene([obj("car_1", [0, 0.725, 0], [1.8, 1.45, 4.5], "vehicle.car", color="#ff0000")]))
    car = out.object("car_1")
    assert car is not None and car.color == "#ff0000"
    assert rep.fixes == []
    assert rep.summary() == "no fixes needed"


# ---------------------------------------------------------------- V2 ground
@pytest.mark.parametrize("y", [5.0, -2.0, 0.7])
def test_v2_floating_and_sunken_objects_snap(y: float) -> None:
    out, rep = run(scene([obj("crate", [1, y, 2], [1, 1.0, 1])]))
    lo, _ = aabb(out, "crate")
    assert abs(lo[1]) <= 0.001
    assert rules(rep) == ["normalize", "V2"]
    assert "snapped to ground" in rep.summary()


def test_v2_within_tolerance_not_moved() -> None:
    _, rep = run(scene([obj("crate", [1, 0.5005, 2], [1, 1, 1])]))
    assert "V2" not in rules(rep)


def test_v2_respects_floor_y_and_rotation() -> None:
    data = scene(
        [obj("plank", [0, 9, 0], [2, 0.2, 1], rotation_deg=[0, 0, 90])], environment={"floor_y": 1.5}
    )
    out, _ = run(data)
    lo, hi = aabb(out, "plank")
    assert abs(lo[1] - 1.5) <= 0.001
    assert abs((hi[1] - lo[1]) - 2.0) < 1e-6  # rotated: the 2 m side is vertical


def test_v2_skips_hanging_flying_and_children() -> None:
    objs = [
        obj("lamp", [0, 3, 0], [0.3, 0.3, 0.3], "light_fixture.lamp", support="hanging"),
        obj("bird", [5, 8, 0], [0.3, 0.3, 0.3], "character.animal", support="flying"),
        obj("cart", [10, 0.5, 0], [1, 1, 1]),
        obj("flag", [0, 2, 0], [0.2, 0.5, 0.2], parent_id="cart"),
    ]
    out, rep = run(scene(objs))
    assert out.object("lamp").position == [0, 3, 0]  # type: ignore[union-attr]
    assert out.object("bird").position == [5, 8, 0]  # type: ignore[union-attr]
    assert out.object("flag").position == [0, 2, 0]  # type: ignore[union-attr]
    assert "V2" not in rules(rep)


# ---------------------------------------------------------------- V3 support
def test_v3_on_object_placed_on_top() -> None:
    objs = [
        obj("table", [0, 0.375, 0], [1.6, 0.75, 0.9], "furniture.table"),
        obj(
            "lamp",
            [0.2, 2.0, 0.1],
            [0.3, 0.5, 0.3],
            "light_fixture.lamp",
            support="on_object",
            supported_by="table",
        ),
    ]
    out, rep = run(scene(objs))
    lo, _ = aabb(out, "lamp")
    assert abs(lo[1] - 0.75) <= 0.001
    lamp = out.object("lamp")
    assert lamp is not None and lamp.position[0] == 0.2 and lamp.position[2] == 0.1  # footprint kept
    assert "V3" in rules(rep)


def test_v3_no_footprint_overlap_moves_to_center() -> None:
    objs = [
        obj("table", [3, 0.375, -1], [1.6, 0.75, 0.9], "furniture.table"),
        obj(
            "lamp",
            [10, 0.25, 10],
            [0.3, 0.5, 0.3],
            "light_fixture.lamp",
            support="on_object",
            supported_by="table",
        ),
    ]
    out, _ = run(scene(objs))
    lamp = out.object("lamp")
    assert lamp is not None
    assert lamp.position == [3, 1.0, -1]


def test_v3_chain_supporters_first_and_room_shell_floor() -> None:
    objs = [
        obj("book", [0, 9, 0], [0.2, 0.05, 0.3], support="on_object", supported_by="desk"),
        obj("desk", [0, 4, 0], [1.4, 0.75, 0.7], "furniture.desk", support="on_object", supported_by="room"),
        obj(
            "room",
            [0, 1.5, 0],
            [8, 3, 6],
            "structure.room",
            "room_shell",
            shape_params={"floor_thickness": 0.2},
        ),
    ]
    out, _ = run(scene(objs, [shot("room")]))
    assert abs(aabb(out, "desk")[0][1] - 0.2) <= 0.001  # on the slab top
    assert abs(aabb(out, "book")[0][1] - 0.95) <= 0.001


def test_v3_support_cycle_warns() -> None:
    objs = [
        obj("a_box", [0, 3, 0], [1, 1, 1], support="on_object", supported_by="b_box"),
        obj("b_box", [5, 3, 0], [1, 1, 1], support="on_object", supported_by="a_box"),
    ]
    _, rep = run(scene(objs))
    assert {w.id for w in rep.warnings if w.rule == "V3"} == {"a_box", "b_box"}


# ---------------------------------------------------------------- V4 overlap
def test_v4_overlap_pushed_along_min_horizontal_axis_larger_stays() -> None:
    objs = [
        obj("big", [0, 1, 0], [4, 2, 4]),
        obj("small", [1.8, 0.5, 0.5], [1, 1, 1]),
    ]
    out, rep = run(scene(objs))
    big = out.object("big")
    assert big is not None and big.position == [0, 1, 0]
    small_lo, _ = aabb(out, "small")
    assert small_lo[0] >= 2.0 - 1e-9  # pushed +X (min penetration 0.7 on X vs 1.5+ on Z)
    assert out.object("small").position[2] == 0.5  # type: ignore[union-attr]
    assert "V4" in rules(rep)
    assert not g.penetrates(aabb(out, "big"), aabb(out, "small"), 0.01)


def test_v4_locked_smaller_object_stays() -> None:
    objs = [
        obj("big", [0.5, 1, 0], [4, 2, 4]),
        obj("small", [2.5, 0.5, 0], [1, 1, 1], locked=True),
    ]
    out, _ = run(scene(objs))
    assert out.object("small").position == [2.5, 0.5, 0]  # type: ignore[union-attr]
    assert not g.penetrates(aabb(out, "big"), aabb(out, "small"), 0.01)


def test_v4_equal_volume_lexicographic_id_stays() -> None:
    objs = [obj("box_b", [0.5, 0.5, 0], [1, 1, 1]), obj("box_a", [0, 0.5, 0], [1, 1, 1])]
    out, _ = run(scene(objs))
    assert out.object("box_a").position == [0, 0.5, 0]  # type: ignore[union-attr]
    assert out.object("box_b").position[0] > 0.99  # type: ignore[union-attr]


def test_v4_small_penetration_tolerated() -> None:
    objs = [obj("box_a", [0, 0.5, 0], [1, 1, 1]), obj("box_b", [0.995, 0.5, 0], [1, 1, 1])]
    _, rep = run(scene(objs))
    assert "V4" not in rules(rep)


def test_v4_ignores_containers_supports_nonsolid_hidden() -> None:
    objs = [
        obj("room", [0, 1.5, 0], [8, 3, 6], "structure.room", "room_shell"),
        obj("terrain", [0, 0.5, 0], [40, 1, 40], "nature.terrain"),
        obj("sofa", [0, 0.425, 0], [2.2, 0.85, 0.95], "furniture.sofa"),
        obj("beam", [0.2, 0.5, 0], [0.3, 1, 0.3], solid=False),
        obj("ghost", [-0.2, 0.5, 0], [0.3, 1, 0.3], visible=False),
        obj("cushion", [0, 1.0, 0], [0.5, 0.3, 0.5], support="on_object", supported_by="sofa"),
    ]
    out, rep = run(scene(objs, [shot("sofa")]))
    assert "V4" not in rules(rep)
    assert out.object("sofa").position == [0, 0.525, 0]  # type: ignore[union-attr]  # on the room's slab


def test_v4_both_locked_residual_warning() -> None:
    objs = [
        obj("box_a", [0, 0.5, 0], [1, 1, 1], locked=True),
        obj("box_b", [0.3, 0.5, 0], [1, 1, 1], locked=True),
    ]
    out, rep = run(scene(objs))
    assert out.object("box_b").position == [0.3, 0.5, 0]  # type: ignore[union-attr]
    assert any(w.rule == "V4" for w in rep.warnings)


def test_v4_dependants_move_with_supporter() -> None:
    objs = [
        obj("wall", [0, 1.5, 0], [10, 3, 0.2], "structure.wall"),
        obj("table", [0, 0.375, 0.3], [1.6, 0.75, 0.9], "furniture.table"),
        obj("vase", [0, 0.9, 0.3], [0.2, 0.3, 0.2], support="on_object", supported_by="table"),
    ]
    out, rep = run(scene(objs, [shot("table")]))
    table, vase = out.object("table"), out.object("vase")
    assert table is not None and vase is not None
    assert table.position[2] > 0.5
    assert vase.position[2] == table.position[2]
    assert any(f.id == "vase" and f.rule == "V4" for f in rep.fixes)


def test_v4_many_overlaps_resolved() -> None:
    objs = [obj(f"crate_{i:02d}", [0.3 * i, 0.5, 0.1 * i], [1, 1, 1]) for i in range(8)]
    out, _ = run(scene(objs))
    assert [i for i in check_spatial(out) if i.rule == "V4"] == []


# ---------------------------------------------------------------- V5 bounds
def test_v5_out_of_bounds_clamped_with_warning() -> None:
    data = scene([obj("crate", [150, 0.5, -300], [1, 1, 1])])
    out, rep = run(data)
    lo, hi = aabb(out, "crate")
    assert hi[0] <= 100 + 1e-9 and lo[2] >= -100 - 1e-9
    assert any(w.rule == "V5" for w in rep.warnings)
    assert "V5" in rules(rep)


def test_v5_object_larger_than_bounds_is_centered() -> None:
    data = scene(
        [obj("wall_1", [5, 1, 0], [30, 2, 0.3], "structure.wall")], environment={"bounds": [10, 10, 10]}
    )
    out, _ = run(data)
    assert out.object("wall_1").position[0] == 0  # type: ignore[union-attr]


def test_v5_locked_out_of_bounds_only_warns() -> None:
    out, rep = run(scene([obj("crate", [150, 0.5, 0], [1, 1, 1], locked=True)]))
    assert out.object("crate").position == [150, 0.5, 0]  # type: ignore[union-attr]
    assert any(w.rule == "V5" and "locked" in w.message for w in rep.warnings)


# ---------------------------------------------------------------- locked + previous
def test_locked_object_restored_from_previous_and_never_moved() -> None:
    prev_data = scene(
        [obj("statue", [2, 0.5, 2], [1, 1, 1], locked=True), obj("crate", [8, 0.5, 0], [1, 1, 1])]
    )
    prev, _ = run(prev_data)
    cur = copy.deepcopy(prev_data)
    cur["objects"][0]["position"] = [3, 7, 3]
    cur["objects"][0]["rotation_deg"] = [0, 45, 0]
    out, rep = run(cur, previous=prev)
    statue = out.object("statue")
    assert statue is not None
    assert statue.position == [2, 0.5, 2] and statue.rotation_deg == [0, 0, 0]
    assert {f.field for f in rep.fixes if f.rule == "locked"} == {"position", "rotation_deg"}


def test_locked_floating_object_not_snapped() -> None:
    out, rep = run(scene([obj("crate", [0, 4, 0], [1, 1, 1], locked=True)]))
    assert out.object("crate").position == [0, 4, 0]  # type: ignore[union-attr]
    assert any(w.rule == "V2" for w in rep.warnings)


def test_locked_dependant_not_moved_warns() -> None:
    objs = [
        obj("table", [0, 0.375, 0], [1.6, 0.75, 0.9], "furniture.table"),
        obj("lamp", [0, 3, 0], [0.3, 0.5, 0.3], support="on_object", supported_by="table", locked=True),
    ]
    out, rep = run(scene(objs))
    assert out.object("lamp").position == [0, 3, 0]  # type: ignore[union-attr]
    assert any(w.rule == "V3" for w in rep.warnings)


# ---------------------------------------------------------------- V6 line of sight
def _los_clear(sc: SceneGraph, shot_id: str) -> bool:
    s = sc.shot(shot_id)
    assert s is not None
    c = g.center(aabb(sc, s.focus_target))
    for kf in s.keyframes:
        p = (kf.position[0], kf.position[1], kf.position[2])
        for o in sc.objects:
            if o.id != s.focus_target and g.segment_hits(aabb(sc, o.id), p, c):
                return False
    return True


def test_v6_occluded_camera_is_raised() -> None:
    objs = [
        obj("car_1", [0, 0.725, 0], [1.8, 1.45, 4.5], "vehicle.car"),
        obj("wall", [0, 1.5, 6], [8, 3, 0.3], "structure.wall"),
    ]
    data = scene(objs, [shot("car_1", [0, 1.6, 12], [0, 0.7, 0])])
    before = SceneGraph.model_validate(data)
    assert not _los_clear(before, "shot_1")
    out, rep = run(data)
    assert _los_clear(out, "shot_1")
    fixes = [f for f in rep.fixes if f.rule == "V6"]
    assert len(fixes) == 2 and fixes[0].field == "keyframes[0].position"
    assert fixes[0].after[1] > 1.6 and fixes[0].after[0] == 0  # raised, not offset


def test_v6_lateral_offset_when_raising_fails() -> None:
    objs = [
        obj("car_1", [0, 0.725, 0], [1.8, 1.45, 4.5], "vehicle.car"),
        obj("pillar", [0, 10, 6], [1.5, 20, 0.5], "structure.column"),
    ]
    out, rep = run(scene(objs, [shot("car_1", [0, 1.6, 12], [0, 0.7, 0])]))
    assert _los_clear(out, "shot_1")
    after = next(f.after for f in rep.fixes if f.rule == "V6")
    assert after[1] == 1.6 and after[0] != 0


def test_v6_unfixable_occlusion_warns() -> None:
    objs = [
        obj("car_1", [0, 0.725, 0], [1.8, 1.45, 4.5], "vehicle.car"),
        obj("huge_wall", [0, 15, 6], [60, 30, 0.5], "structure.wall"),
    ]
    _, rep = run(scene(objs, [shot("car_1", [0, 1.6, 12], [0, 0.7, 0])]))
    assert any(w.rule == "V6" for w in rep.warnings)


# ---------------------------------------------------------------- V7 camera sanity
def test_v7_camera_inside_object_pushed_out() -> None:
    objs = [
        obj("car_1", [0, 0.725, 0], [1.8, 1.45, 4.5], "vehicle.car"),
        obj("kiosk", [0, 1.5, 10], [4, 3, 4], "structure.building"),
    ]
    out, rep = run(scene(objs, [shot("car_1", [0, 1.0, 10.5], [0, 0.7, 0])]))
    f = next(f for f in rep.fixes if f.rule == "V7")
    assert f.after == [0, 1.0, 12.3]  # nearest face (+Z, 1.5 m away; top is 2 m) + 0.3 m
    assert [i for i in check_spatial(out) if i.rule == "V7"] == []


def test_v7_sampled_frames_inside_object_get_keyframe() -> None:
    objs = [
        obj("car_1", [0, 0.725, 0], [1.8, 1.45, 4.5], "vehicle.car"),
        obj("kiosk", [0, 1.5, 12], [3, 3, 3], "structure.building"),
    ]
    data = scene(objs, [shot("car_1", [-10, 1.6, 12], [0, 0.7, 0], end_pos=[10, 1.6, 12])])
    assert any(i.rule == "V7" for i in check_spatial(SceneGraph.model_validate(data)))
    out, rep = run(data)
    s = out.shot("shot_1")
    assert s is not None and len(s.keyframes) > 2
    assert any(f.rule == "V7" and f.field == "keyframes" for f in rep.fixes)
    samples = cam.sample_shot(s, out.render.fps)[::6]
    kiosk = aabb(out, "kiosk")
    assert not any(g.contains_point(kiosk, tuple(x["position"])) for x in samples)  # type: ignore[arg-type]
    # the inserted keyframe (pushed over the kiosk) is re-checked for line of sight
    assert _los_clear(out, "shot_1")


def test_containers_do_not_block_camera() -> None:
    objs = [
        obj("room", [0, 1.5, 0], [8, 3, 6], "structure.room", "room_shell"),
        obj("chair", [0, 0.45, 0], [0.5, 0.9, 0.5], "furniture.chair"),
    ]
    _, rep = run(scene(objs, [shot("chair", [0, 1.6, 2.5], [0, 0.45, 0])]))
    assert not [f for f in rep.fixes if f.rule in ("V6", "V7")]


# ---------------------------------------------------------------- V8 plausibility
def test_v8_implausible_dimensions_warn_only() -> None:
    out, rep = run(scene([obj("car_1", [0, 5, 0], [10, 10, 10], "vehicle.car")]))
    assert any(w.rule == "V8" and w.id == "car_1" for w in rep.warnings)
    assert out.object("car_1").dimensions == [10, 10, 10]  # type: ignore[union-attr]


def test_v8_swapped_length_axis_accepted() -> None:
    _, rep = run(scene([obj("car_1", [0, 0.725, 0], [4.5, 1.45, 1.8], "vehicle.car")]))
    assert not [w for w in rep.warnings if w.rule == "V8"]


# ---------------------------------------------------------------- output, determinism, check_spatial
def _messy_scene(seed: int, n: int, supports: bool = True) -> dict[str, Any]:
    rng = random.Random(seed)
    cats = ["prop.box", "furniture.table", "furniture.chair", "prop.barrel", "vehicle.car", "nature.rock"]
    objs = []
    for i in range(n):
        w, h, d = rng.uniform(0.3, 2.5), rng.uniform(0.3, 2.5), rng.uniform(0.3, 2.5)
        o = obj(
            f"obj_{i:03d}",
            [rng.uniform(-40, 40), rng.uniform(-1, 4), rng.uniform(-40, 40)],
            [w, h, d],
            rng.choice(cats),
            rng.choice(["box", "cylinder", "sphere"]),
            rotation_deg=[0, rng.uniform(-180, 180), 0],
        )
        if supports and i > 5 and rng.random() < 0.15:
            o["support"] = "on_object"
            o["supported_by"] = f"obj_{rng.randrange(0, i):03d}"
        objs.append(o)
    return scene(objs, [shot("obj_000", [0, 2.0, 60], [0, 1, 0], end_pos=[10, 3, 45])])


def test_deterministic_byte_identical() -> None:
    data = _messy_scene(7, 60)
    out1, rep1 = run(copy.deepcopy(data))
    out2, rep2 = run(copy.deepcopy(data))
    assert out1.model_dump_json() == out2.model_dump_json()
    assert rep1.model_dump_json() == rep2.model_dump_json()


def test_output_rounded_to_4_decimals_and_idempotent() -> None:
    out, _ = run(_messy_scene(3, 40))
    dumped = json.loads(out.model_dump_json())
    for o in dumped["objects"]:
        for v in o["position"] + o["rotation_deg"] + o["dimensions"]:
            assert round(v, 4) == v
    again, rep = run(out)
    assert again.model_dump_json() == out.model_dump_json()
    assert [f for f in rep.fixes if f.rule != "normalize"] == []


@pytest.mark.parametrize("seed", range(6))
def test_validated_random_scenes_are_spatially_valid(seed: int) -> None:
    out, _ = run(_messy_scene(seed, 50, supports=False))
    issues = check_spatial(out)
    assert issues == [], issues


@pytest.mark.parametrize("seed", range(6))
def test_residual_problems_are_always_reported(seed: int) -> None:
    # random on_object stacks can be unsatisfiable (two big objects on one small table)
    out, rep = run(_messy_scene(seed, 50))
    warned = {(w.rule, w.id) for w in rep.warnings}
    for issue in check_spatial(out):
        assert (issue.rule, issue.id) in warned, issue


def test_check_spatial_reports_problems_without_fixing() -> None:
    objs = [
        obj("crate", [0, 3, 0], [1, 1, 1]),
        obj("crate_2", [0.2, 3, 0], [1, 1, 1], support="flying"),
        obj("far", [500, 0.5, 0], [1, 1, 1]),
        obj("table", [10, 0.375, 0], [1.6, 0.75, 0.9], "furniture.table"),
        obj("lamp", [10, 2, 0], [0.3, 0.5, 0.3], support="on_object", supported_by="table"),
        obj("kiosk", [-10, 1.5, 0], [3, 3, 3], "structure.building"),
    ]
    sc = SceneGraph.model_validate(scene(objs, [shot("crate", [-10, 1.5, 0], [0, 3, 0])]))
    before = sc.model_dump_json()
    found = {(i.rule, i.id) for i in check_spatial(sc)}
    assert sc.model_dump_json() == before
    assert {("V2", "crate"), ("V4", "crate"), ("V5", "far"), ("V3", "lamp"), ("V7", "shot_1")} <= found


@pytest.mark.slow
def test_performance_200_objects() -> None:
    data = _messy_scene(11, 200)
    validate_scene(copy.deepcopy(data))  # warm-up
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        out, _ = validate_scene(copy.deepcopy(data))
        times.append(time.perf_counter() - t0)
        assert out is not None
    best = min(times)
    print(f"validator 200 objects: best {best * 1000:.1f} ms")
    assert best < 0.5  # NFR-PERF-04 target is 100 ms; generous bound for slow CI machines


# ---------------------------------------------------------------- room_shell slab as ground
def _room(rid: str = "room", pos: list[float] | None = None, **kw: Any) -> dict[str, Any]:
    return obj(rid, pos or [0, 1.5, 0], [8, 3, 6], "structure.room", "room_shell", **kw)


def test_v2_objects_inside_room_stand_on_slab() -> None:
    objs = [
        _room(shape_params={"floor_thickness": 0.15}),
        obj("chair", [1, 0.45, 1], [0.5, 0.9, 0.5], "furniture.chair"),
        obj("bench", [20, 3, 0], [1.5, 0.5, 0.5]),  # outside the room: floor
        obj("bin", [3.85, 2, 0], [0.4, 0.6, 0.4]),  # centre over the wall band (x > 4 - 0.2): floor
    ]
    out, _ = run(scene(objs, [shot("chair")]))
    assert aabb(out, "chair")[0][1] == pytest.approx(0.15, abs=1e-4)
    assert aabb(out, "bench")[0][1] == pytest.approx(0.0, abs=1e-4)
    assert aabb(out, "bin")[0][1] == pytest.approx(0.0, abs=1e-4)
    assert check_spatial(out) == []
    for o in out.objects:
        assert ground_height_at(out, o) == pytest.approx(0.15 if o.id == "chair" else 0.0)


def test_v2_room_processed_first_and_scaled_room() -> None:
    # the room (id sorts after the chair) is floating and scaled; one pass places both correctly
    objs = [
        _room("zz_room", [0, 6, 0], scale=[1, 2, 1]),
        obj("chair", [0, 0.45, 0], [0.5, 0.9, 0.5], "furniture.chair"),
    ]
    out, _ = run(scene(objs, [shot("chair")]))
    assert aabb(out, "zz_room")[0][1] == pytest.approx(0.0, abs=1e-4)
    assert aabb(out, "chair")[0][1] == pytest.approx(0.2, abs=1e-4)  # 0.1 slab x scale 2


def test_ground_height_rules() -> None:
    objs = [
        _room(),
        obj("upper_room", [0, 11.5, 0], [4, 3, 4], "structure.room", "room_shell", support="flying"),
        _room("hidden_room", [30, 1.5, 0], visible=False),
        obj("rug", [0, 0.05, 0], [2, 0.01, 2], "structure.floor", "plane"),
        obj("chair", [0, 0.55, 0], [0.5, 0.9, 0.5], "furniture.chair"),
        obj("crate", [30, 0.5, 0], [1, 1, 1]),
        obj("lamp", [0, 0.5, 0], [0.2, 0.2, 0.2], parent_id="room"),
    ]
    sc = SceneGraph.model_validate(scene(objs, [shot("chair")]))
    by = {o.id: o for o in sc.objects}
    assert ground_height_at(sc, by["chair"]) == pytest.approx(10.1)  # highest matching slab
    assert ground_height_at(sc, by["rug"]) == 0.0  # containers stand on the floor
    assert ground_height_at(sc, by["crate"]) == 0.0  # hidden rooms do not count
    assert ground_height_at(sc, by["room"]) == 0.0
    # the parent room does not count for its own child (only the flying upper room does)
    assert ground_height_at(sc, by["lamp"]) == pytest.approx(10.1)


def test_check_spatial_flags_object_sunk_into_slab() -> None:
    objs = [_room(), obj("chair", [0, 0.45, 0], [0.5, 0.9, 0.5], "furniture.chair")]
    sc = SceneGraph.model_validate(scene(objs, [shot("chair")]))
    assert [(i.rule, i.id) for i in check_spatial(sc)] == [("V2", "chair")]
    out, _ = run(scene(objs, [shot("chair")]))
    assert check_spatial(out) == []
    again, _ = run(copy.deepcopy(scene(objs, [shot("chair")])))
    assert again.model_dump_json() == out.model_dump_json()


# ---------------------------------------------------------------- V3 support inference
def test_v3_infers_support_for_object_placed_on_top() -> None:
    """Gemini output (2026-12-29): a lighthouse placed above a cliff without `supported_by` used to be
    dropped to the floor and pushed out of the cliff, hiding the shot's subject."""
    data = scene(
        [
            obj("cliff_1", [-3, 5, -5], [8, 10, 8], category="nature.rock"),
            obj("lighthouse_1", [-3, 12, -5], [1.5, 6, 1.5], category="prop.streetlamp", shape="cylinder"),
            obj("boat_1", [2, 0.5, -2], [2, 1.2, 4], category="vehicle.boat"),
        ],
        [shot("lighthouse_1")],
    )
    out, rep = run(data)
    lh = out.object("lighthouse_1")
    assert lh is not None and lh.support == "on_object" and lh.supported_by == "cliff_1"
    cliff_lo, cliff_hi = aabb(out, "cliff_1")
    lh_lo, lh_hi = aabb(out, "lighthouse_1")
    assert cliff_lo[1] == pytest.approx(0.0)  # the cliff itself still lands on the ground
    assert lh_lo[1] == pytest.approx(cliff_hi[1])  # the lighthouse sits on top of it
    assert lh_lo[0] > cliff_lo[0] and lh_hi[0] < cliff_hi[0]  # not pushed out sideways
    assert any(f.rule == "V3" and f.field == "supported_by" and f.id == "lighthouse_1" for f in rep.fixes)
    boat = out.object("boat_1")
    assert boat is not None and boat.support == "grounded" and aabb(out, "boat_1")[0][1] == pytest.approx(0.0)


def test_v3_inference_needs_something_beneath_and_respects_locks() -> None:
    # floating with nothing below -> still snapped to the ground
    out, _ = run(scene([obj("crate_1", [10, 4, 10], [1, 1, 1]), obj("table_1", [0, 0, 0], [2, 1, 1])]))
    crate = out.object("crate_1")
    assert (
        crate is not None and crate.support == "grounded" and aabb(out, "crate_1")[0][1] == pytest.approx(0.0)
    )
    # a cup a bit above a table -> placed on the table; a stack resolves bottom-up
    out, _ = run(
        scene(
            [
                obj("table_1", [0, 0, 0], [2, 0.8, 1], category="furniture.table"),
                obj("book_1", [0, 1.0, 0], [0.3, 0.05, 0.2]),
                obj("cup_1", [0.05, 1.3, 0], [0.1, 0.12, 0.1], category="prop.bottle"),
            ]
        )
    )
    book, cup = out.object("book_1"), out.object("cup_1")
    assert book is not None and book.supported_by == "table_1"
    assert cup is not None and cup.supported_by == "book_1"
    assert aabb(out, "cup_1")[0][1] == pytest.approx(aabb(out, "book_1")[1][1])
    # locked objects are never re-parented
    out, _ = run(
        scene(
            [obj("table_1", [0, 0, 0], [2, 0.8, 1]), obj("vase_1", [0, 1.5, 0], [0.2, 0.4, 0.2], locked=True)]
        )
    )
    vase = out.object("vase_1")
    assert vase is not None and vase.support == "grounded"
    # far above a supporter (e.g. a bird over a lighthouse) is not "resting on" it
    out, _ = run(scene([obj("tower_1", [0, 5, 0], [2, 10, 2]), obj("bird_1", [0, 14, 0], [0.5, 0.3, 0.5])]))
    bird = out.object("bird_1")
    assert bird is not None and bird.supported_by is None
