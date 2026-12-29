"""Binary glTF export (FR-PRJ-03, FR-AST-04): parse our own output and check the structure."""

# ruff: noqa: E501

from __future__ import annotations

import json
import math
import struct
from typing import Any

import pytest

from app.assets.gltf_export import column_major, export_scene_glb, srgb_to_linear
from app.scene import mathutil as mu
from app.schemas.scene import SceneGraph

ATTR = [
    {"asset": "car_low_poly", "author": "someone", "license": "CC0-1.0", "url": "https://example.org/car"}
]


def scene() -> SceneGraph:
    prim = {"kind": "primitive"}
    return SceneGraph.model_validate(
        {
            "scene_id": "scn_test",
            "render": {"fps": 24, "resolution": [1280, 720]},
            "objects": [
                {"id": "car_1", "name": "car", "category": "vehicle.car", "asset": {**prim, "shape": "box"},
                 "position": [0.8, 0.7, -2], "rotation_deg": [0, 10, 0], "dimensions": [1.9, 1.4, 4.6],
                 "color": "#1d2a3a"},
                {"id": "table", "name": "table", "category": "furniture.table", "asset": {**prim, "shape": "cylinder"},
                 "position": [3, 0.375, 0], "dimensions": [1.2, 0.75, 1.2]},
                {"id": "lamp", "name": "lamp", "category": "light_fixture.lamp", "asset": {**prim, "shape": "sphere"},
                 "position": [0, 0.6, 0], "dimensions": [0.3, 0.3, 0.3], "parent_id": "table"},
                {"id": "room", "name": "room", "category": "structure.room", "asset": {**prim, "shape": "room_shell"},
                 "position": [0, 1.5, 0], "dimensions": [10, 3, 10]},
                {"id": "statue", "name": "statue", "category": "misc.other",
                 "asset": {"kind": "library", "asset_id": "lib_statue_01"},
                 "position": [-3, 1, 0], "dimensions": [1, 2, 1], "scale": [1, 1.5, 1]},
                {"id": "ghost", "name": "ghost", "category": "misc.other", "asset": {**prim, "shape": "cone"},
                 "position": [-5, 1, 0], "dimensions": [1, 2, 1], "visible": False},
            ],
            "shots": [
                {"id": "shot_1", "order": 2, "duration_s": 5, "preset": "custom", "focus_target": "car_1",
                 "keyframes": [{"t": 0, "position": [0, 1.6, 12], "look_at": [0.8, 0.9, -2], "focal_length_mm": 35},
                               {"t": 5, "position": [0, 1.4, 4], "look_at": [0.8, 0.9, -2], "focal_length_mm": 50}]},
                {"id": "shot_0", "order": 1, "duration_s": 5, "preset": "custom", "focus_target": "table",
                 "keyframes": [{"t": 0, "position": [5, 2, 5], "look_at": [3, 0.4, 0], "focal_length_mm": 24,
                                "roll_deg": 5},
                               {"t": 5, "position": [5, 2, 6], "look_at": [3, 0.4, 0]}]},
            ],
        }
    )  # fmt: skip


def parse_glb(data: bytes) -> tuple[dict[str, Any], bytes]:
    magic, version, length = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and version == 2 and length == len(data)
    json_len, json_type = struct.unpack_from("<II", data, 12)
    assert json_type == 0x4E4F534A and json_len % 4 == 0
    doc = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    off = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", data, off)
    assert bin_type == 0x004E4942 and bin_len % 4 == 0
    assert off + 8 + bin_len == len(data)
    return doc, data[off + 8 : off + 8 + bin_len]


def read_floats(doc: dict[str, Any], binary: bytes, accessor: int) -> list[float]:
    acc = doc["accessors"][accessor]
    view = doc["bufferViews"][acc["bufferView"]]
    n = acc["count"] * 3
    return list(struct.unpack_from(f"<{n}f", binary, view["byteOffset"]))


def test_glb_structure_and_accessors() -> None:
    doc, binary = parse_glb(export_scene_glb(scene(), "shot_1", ATTR))
    assert doc["asset"]["version"] == "2.0"
    assert doc["asset"]["extras"]["attributions"] == ATTR
    assert doc["asset"]["extras"]["scene_hash"].startswith("sha256:")
    assert doc["buffers"][0]["byteLength"] == len(binary)
    for view in doc["bufferViews"]:
        assert view["byteOffset"] % 4 == 0
        assert view["byteOffset"] + view["byteLength"] <= len(binary)
    for mesh in doc["meshes"]:
        prim = mesh["primitives"][0]
        pos = doc["accessors"][prim["attributes"]["POSITION"]]
        assert "min" in pos and "max" in pos and pos["type"] == "VEC3" and pos["componentType"] == 5126
        idx = doc["accessors"][prim["indices"]]
        assert idx["componentType"] == 5125 and idx["count"] == pos["count"] and idx["count"] % 3 == 0
        vals = read_floats(doc, binary, prim["attributes"]["POSITION"])
        for a in range(3):
            assert min(vals[a::3]) == pytest.approx(pos["min"][a], abs=1e-6)
            assert max(vals[a::3]) == pytest.approx(pos["max"][a], abs=1e-6)
        normals = read_floats(doc, binary, prim["attributes"]["NORMAL"])
        for i in range(0, len(normals), 3):
            assert math.isclose(math.hypot(*normals[i : i + 3]), 1.0, abs_tol=1e-5)


def test_nodes_matrices_materials_and_extras() -> None:
    sc = scene()
    doc, _ = parse_glb(export_scene_glb(sc, "shot_1", ATTR))
    by_id = {n["extras"]["id"]: n for n in doc["nodes"] if "id" in n.get("extras", {})}
    car = by_id["car_1"]
    o = sc.object("car_1")
    assert o is not None
    assert car["matrix"] == pytest.approx(column_major(mu.compose_trs(o.position, o.rotation_deg, o.scale)))
    assert car["matrix"][12:15] == pytest.approx([0.8, 0.7, -2])  # translation in the last column
    assert car["extras"]["category"] == "vehicle.car"
    mesh = doc["meshes"][car["mesh"]]
    pos = doc["accessors"][mesh["primitives"][0]["attributes"]["POSITION"]]
    assert pos["min"] == pytest.approx([-0.95, -0.7, -2.3]) and pos["max"] == pytest.approx([0.95, 0.7, 2.3])
    mat = doc["materials"][mesh["primitives"][0]["material"]]
    assert mat["pbrMetallicRoughness"]["baseColorFactor"] == srgb_to_linear("#1d2a3a")
    # hierarchy: lamp is a child of table, not a root
    roots = doc["scenes"][doc["scene"]]["nodes"]
    lamp_idx = doc["nodes"].index(by_id["lamp"])
    assert lamp_idx in by_id["table"]["children"] and lamp_idx not in roots
    # library asset exported as a box placeholder; hidden object has no mesh
    assert by_id["statue"]["extras"]["asset_ref"] == {"kind": "library", "asset_id": "lib_statue_01"}
    assert "mesh" not in by_id["ghost"] and by_id["ghost"]["extras"]["visible"] is False
    assert by_id["ground"]["translation"] == [0, 0, 0]


def test_camera_from_first_keyframe() -> None:
    doc, _ = parse_glb(export_scene_glb(scene(), "shot_1", ATTR))
    cam = doc["cameras"][0]["perspective"]
    assert cam["aspectRatio"] == pytest.approx(1280 / 720)
    assert cam["yfov"] == pytest.approx(math.radians(mu.vfov_deg(35, 1280 / 720)))
    node = next(n for n in doc["nodes"] if "camera" in n)
    expected = mu.look_at_matrix([0, 1.6, 12], [0.8, 0.9, -2], 0)
    assert node["matrix"] == pytest.approx(column_major(expected))
    assert node["extras"]["shot_id"] == "shot_1"


def test_default_shot_is_first_by_order_and_unknown_shot_fails() -> None:
    doc, _ = parse_glb(export_scene_glb(scene(), None, []))
    node = next(n for n in doc["nodes"] if "camera" in n)
    assert node["extras"]["shot_id"] == "shot_0" and node["extras"]["focal_length_mm"] == 24
    with pytest.raises(ValueError):
        export_scene_glb(scene(), "nope", [])


def test_no_ground_and_deterministic() -> None:
    sc = scene()
    sc.environment.ground.kind = "none"
    a = export_scene_glb(sc, "shot_1", ATTR)
    assert a == export_scene_glb(sc, "shot_1", ATTR)
    doc, _ = parse_glb(a)
    assert not any(n["extras"].get("id") == "ground" for n in doc["nodes"])


def test_srgb_to_linear() -> None:
    assert srgb_to_linear("#000000") == [0, 0, 0, 1]
    assert srgb_to_linear("#ffffff") == [1, 1, 1, 1]
    assert srgb_to_linear("#808080")[0] == pytest.approx(0.2158605, abs=1e-6)
