"""Q3 big scenes: backdrop layer, scatter groups, raised limits (schema 1.1)."""

from __future__ import annotations

import math
from typing import Any

import pytest
from pydantic import ValidationError

from app.assets.gltf_export import export_scene_glb
from app.blender.runner import build_payload
from app.scene import camera as cam
from app.scene import mathutil as mu
from app.scene.backdrop import BACKDROP_NEAR, BACKDROP_SPAN, FAR_FACTOR_MAX, backdrop_transforms
from app.scene.scatter import instance_matrices, local_extent, mulberry32
from app.scene.visibility import visible_object_ids
from app.schemas.scene import MAX_INSTANCES, MAX_OBJECTS, MAX_SHOTS, SceneGraph
from app.validate.validator import check_spatial, validate_scene

# mulberry32 reference values (the JS implementation in frontend/src/scene/scatter.ts gives the same)
MULBERRY_1 = [0.6270739405881613, 0.002735721180215478, 0.5274470399599522]
MULBERRY_123456789 = [0.2577907438389957, 0.9707721115555614, 0.7853280142880976]


def _obj(oid: str, **over: Any) -> dict[str, Any]:
    o: dict[str, Any] = {
        "id": oid,
        "name": oid.replace("_", " "),
        "category": "misc.other",
        "asset": {"kind": "primitive", "shape": "box"},
        "position": [0.0, 0.5, 0.0],
        "dimensions": [1.0, 1.0, 1.0],
    }
    o.update(over)
    return o


def _scene(objects: list[dict[str, Any]], **over: Any) -> SceneGraph:
    data: dict[str, Any] = {
        "objects": objects,
        "shots": [
            {
                "id": "shot_1",
                "order": 1,
                "duration_s": 4,
                "preset": "static",
                "focus_target": objects[0]["id"],
                "keyframes": [
                    {"t": 0, "position": [0, 1.6, 10], "look_at": [0, 1, 0]},
                    {"t": 4, "position": [0, 1.6, 9], "look_at": [0, 1, 0]},
                ],
            }
        ],
    }
    data.update(over)
    return SceneGraph.model_validate(data)


SHIP = _obj("ship_1", support="flying", position=[0.0, 1.0, 0.0], dimensions=[4.0, 2.0, 8.0])
PLANET = _obj(
    "planet_1",
    asset={"kind": "primitive", "shape": "sphere"},
    layer="backdrop",
    support="flying",
    position=[0.0, 0.0, -4e8],
    dimensions=[1.4e8, 1.4e8, 1.4e8],
)
MOON = _obj(
    "moon_1", layer="backdrop", support="flying", position=[5e6, 2e6, -4e7], dimensions=[3e6, 3e6, 3e6]
)


# ---------------------------------------------------------------- schema
def test_raised_limits_and_instance_cap() -> None:
    assert (MAX_OBJECTS, MAX_SHOTS) == (500, 48)
    big = _scene(
        [SHIP, PLANET], environment={"bounds": [10000, 10000, 10000], "ground": {"size": [20000, 20000]}}
    )
    assert big.objects[1].dimensions[0] == 1.4e8
    grp = {"count": 5000, "region_size": [100, 0, 100]}
    many = [
        _obj(f"rocks_{i}", scatter=grp, position=[0, 0.5, 20.0 * i]) for i in range(MAX_INSTANCES // 5000)
    ]
    _scene(many)  # exactly at the cap
    with pytest.raises(ValidationError, match="too many scatter instances"):
        _scene([*many, _obj("rocks_x", scatter={"count": 1, "region_size": [1, 0, 1]})])


# ---------------------------------------------------------------- scatter
def test_mulberry32_reference_values() -> None:
    r = mulberry32(1)
    assert [r() for _ in range(3)] == MULBERRY_1
    r = mulberry32(123456789)
    assert [r() for _ in range(3)] == MULBERRY_123456789


@pytest.mark.parametrize("region", ["box", "ring", "shell"])
@pytest.mark.parametrize("support", ["flying", "grounded"])
def test_scatter_is_deterministic_and_inside_its_extent(region: str, support: str) -> None:
    sc = {
        "count": 300,
        "region": region,
        "region_size": [40.0, 10.0, 30.0],
        "inner_ratio": 0.5,
        "seed": 9,
        "scale_jitter": 0.4,
        "rotation_jitter_deg": 45.0,
    }
    obj = _scene([_obj("rocks_1", support=support, dimensions=[2.0, 1.5, 1.0], scatter=sc)]).objects[0]
    mats = instance_matrices(obj)
    assert len(mats) == 300
    assert mats == instance_matrices(obj)  # same seed, same instances
    ext = local_extent(obj)
    half = [e / 2.0 + 1e-9 for e in ext]
    bottoms = []
    for m in mats:
        hx, hy, hz = (d / 2.0 for d in obj.dimensions)
        corners = [
            mu.transform_point(m, (sx * hx, sy * hy, sz * hz))
            for sx in (-1, 1)
            for sy in (-1, 1)
            for sz in (-1, 1)
        ]
        for p in corners:
            assert all(abs(p[a]) <= half[a] for a in range(3)), (p, half)
        bottoms.append(min(p[1] for p in corners))
    if support == "grounded":  # every instance stands on the group's floor
        assert ext[1] == pytest.approx(1.5 * 1.4)
        assert all(b == pytest.approx(-ext[1] / 2.0) for b in bottoms)
    other = obj.model_copy(update={"scatter": obj.scatter.model_copy(update={"seed": 10})})  # type: ignore[union-attr]
    assert instance_matrices(other) != mats


def test_grounded_group_is_snapped_and_never_blocks() -> None:
    forest = _obj(
        "forest_1",
        category="nature.tree",
        dimensions=[3.0, 8.0, 3.0],
        position=[0.0, 7.0, 0.0],
        scatter={
            "count": 200,
            "region_size": [60.0, 0.0, 60.0],
            "scale_jitter": 0.3,
            "rotation_jitter_deg": 180,
        },
    )
    hut = _obj("hut_1", category="structure.building", position=[0.0, 1.5, 0.0], dimensions=[4.0, 3.0, 4.0])
    out, rep = validate_scene(_scene([hut, forest]))
    assert out is not None, rep.errors
    lo, _ = cam.object_world_aabb(out, out.objects[1])
    assert lo[1] == pytest.approx(0.0, abs=1e-3)  # V2 grounds the group's box
    assert (
        out.objects[0].position[0] == 0.0 and out.objects[0].position[2] == 0.0
    )  # the hut is not pushed out
    assert not [w for w in rep.warnings if w.rule == "V4"]
    assert check_spatial(out) == []


# ---------------------------------------------------------------- validator layers
def test_validator_leaves_backdrops_alone_and_moves_huge_objects() -> None:
    mountain = _obj(
        "range_1",
        category="nature.terrain",
        position=[0.0, 1500.0, -30000.0],
        dimensions=[40000.0, 3000.0, 5000.0],
    )
    sc = _scene([SHIP, PLANET, mountain])
    out, rep = validate_scene(sc)
    assert out is not None, rep.errors
    planet = out.object("planet_1")
    assert planet is not None and planet.position == [0.0, 0.0, -4e8]  # not clamped into the bounds
    rng = out.object("range_1")
    assert rng is not None and rng.layer == "backdrop"
    assert any(f.rule == "layer" and f.id == "range_1" for f in rep.fixes)
    assert not [w for w in rep.warnings if w.id in ("planet_1", "range_1")]
    assert check_spatial(out) == []


def test_nothing_rests_on_a_backdrop() -> None:
    base = _obj("rock_1", layer="backdrop", position=[0.0, 5000.0, -1e6], dimensions=[1e5, 1e4, 1e5])
    flag = _obj("flag_1", support="on_object", supported_by="rock_1", position=[0.0, 0.5, 0.0])
    out, rep = validate_scene(_scene([flag, base]))
    assert out is not None, rep.errors
    f = out.object("flag_1")
    assert f is not None and f.support == "flying" and f.supported_by is None
    assert f.position == [0.0, 0.5, 0.0]


# ---------------------------------------------------------------- backdrop placement
def _project(c: mu.V3, look: mu.V3, p: mu.V3) -> tuple[float, float]:
    w2c = mu.invert_rigid(mu.look_at_matrix(list(c), list(look), 0.0))
    q = mu.transform_point(w2c, p)
    return q[0] / -q[2], q[1] / -q[2]


def test_backdrop_keeps_its_size_in_frame_and_its_order() -> None:
    sc = _scene([SHIP, PLANET, MOON])
    shot = sc.shots[0]
    far = 50.0
    moved = backdrop_transforms(sc, shot, far)
    assert set(moved) == {"planet_1", "moon_1"}
    c = (0.0, 1.6, 9.5)  # keyframe centroid
    nears = {}
    for oid in ("planet_1", "moon_1"):
        obj = sc.object(oid)
        assert obj is not None
        m = cam.object_world_matrix(sc, obj)
        h = moved[oid]
        for local in [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (-0.5, 0.2, 0.5)]:
            p = mu.transform_point(m, local)
            q = mu.transform_point(h, p)
            a, b = _project(c, (0.0, 1.0, 0.0), p), _project(c, (0.0, 1.0, 0.0), q)
            assert a == pytest.approx(b, rel=1e-9, abs=1e-12)
        lo, hi = cam.object_world_aabb(sc, obj)
        lo2, hi2 = mu.transform_point(h, lo), mu.transform_point(h, hi)
        r = 0.5 * mu.norm(mu.sub(hi2, lo2))
        center = mu.mul(mu.add(lo2, hi2), 0.5)
        nears[oid] = mu.norm(mu.sub(center, c)) - r
    # the nearer backdrop (the moon) lands at the front of the backdrop band, the planet at its back
    assert nears["moon_1"] == pytest.approx(BACKDROP_NEAR * far)
    assert nears["planet_1"] == pytest.approx((BACKDROP_NEAR + BACKDROP_SPAN) * far)


def test_payload_far_plane_follows_the_scene_layer() -> None:
    sc = _scene([SHIP, PLANET], environment={"ground": {"kind": "none"}})
    payload, doc, warnings = build_payload(sc, "shot_1", resolution=(160, 90), frame_step=24)
    assert warnings == []
    plain, _, _ = build_payload(
        _scene([SHIP], environment={"ground": {"kind": "none"}}),
        "shot_1",
        resolution=(160, 90),
        frame_step=24,
    )
    assert plain["far"] < payload["far"] <= FAR_FACTOR_MAX * plain["far"]
    assert payload["far"] < 1000.0  # not 4e8 m: linear depth keeps millimetre precision
    assert doc["far"] == payload["far"]
    assert "planet_1" in visible_object_ids(sc, "shot_1")


def test_scatter_payload_and_glb_export_merge_instances() -> None:
    sc = _scene(
        [
            _obj(
                "crowd_1",
                category="character.person",
                dimensions=[0.5, 1.75, 0.3],
                scatter={"count": 40, "region_size": [10, 0, 10], "seed": 3},
            )
        ]
    )
    payload, _, _ = build_payload(sc, "shot_1", resolution=(160, 90), frame_step=24)
    crowd = next(o for o in payload["objects"] if o["id"] == "crowd_1")
    assert len(crowd["vertices"]) == 40 * 24 or len(crowd["vertices"]) % 40 == 0
    assert max(max(t) for t in crowd["triangles"]) == len(crowd["vertices"]) - 1
    glb = export_scene_glb(sc, None, [])
    assert glb[:4] == b"glTF"


def test_backdrop_focus_target_frames_from_far_away() -> None:
    sc = _scene([PLANET, SHIP])
    kfs = cam.preset_keyframes(sc, "static", "planet_1", 4.0)
    d = mu.norm(mu.sub(mu.v3(kfs[0].position), (0.0, 0.0, -4e8)))
    assert d > 1.4e8 / 2  # outside the planet, not at the old 120 m cap
    assert math.isfinite(d)
