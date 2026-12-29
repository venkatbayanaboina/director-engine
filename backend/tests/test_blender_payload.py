"""Fast tests (no Blender): payload conversion, light units, camera.json, edge pass, process handling."""

from __future__ import annotations

import json
import math
import re
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from app.blender import passes as pp
from app.blender import runner
from app.scene import camera as cam
from app.scene import mathutil as mu
from app.schemas.scene import Light, SceneGraph

ALLEY: dict[str, Any] = {
    "scene_id": "scn_demo",
    "environment": {
        "ground": {"kind": "plane", "size": [40, 40], "color": "#2b2b2e"},
        "time_of_day": "night",
    },
    "objects": [
        {
            "id": "wall_left",
            "name": "wall",
            "category": "structure.wall",
            "asset": {"kind": "primitive", "shape": "box"},
            "position": [-4, 3, 0],
            "dimensions": [0.4, 6, 30],
            "color": "#5a3b33",
        },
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
            "id": "ghost",
            "name": "hidden",
            "category": "misc.other",
            "asset": {"kind": "primitive", "shape": "sphere"},
            "position": [0, 1, 0],
            "dimensions": [1, 1, 1],
            "visible": False,
        },
        {
            "id": "statue",
            "name": "statue",
            "category": "misc.other",
            "asset": {"kind": "library", "asset_id": "lib_statue"},
            "position": [2, 1, -6],
            "dimensions": [1, 2, 1],
        },
    ],
    "lights": [
        {"id": "moon", "type": "sun", "color": "#8fa3ff", "intensity": 0.2, "direction": [0.3, -1, 0.2]},
        {"id": "bulb", "type": "point", "intensity": 3.0, "position": [-3.2, 4.4, 4]},
        {"id": "neon", "type": "area", "intensity": 4.0, "position": [-3.7, 3.2, -4], "size": [1.5, 0.5]},
        {"id": "spot", "type": "spot", "intensity": 2.0, "position": [0, 5, 0], "direction": [0, -1, 0]},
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


@pytest.fixture
def alley() -> SceneGraph:
    return SceneGraph.model_validate(ALLEY)


def _apply(m: mu.Mat4, p: tuple[float, float, float]) -> tuple[float, float, float]:
    return mu.transform_point(m, p)


def _dir(m: mu.Mat4, d: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple(sum(m[i][k] * d[k] for k in range(3)) for i in range(3))  # type: ignore[return-value]


# ---------------------------------------------------------------- coordinate conversion
def test_axis_conversion_is_a_proper_rotation() -> None:
    assert _apply(runner.C_TO_BLENDER, (1.0, 2.0, 3.0)) == (1.0, -3.0, 2.0)
    r = np.array(runner.C_TO_BLENDER)[:3, :3]
    assert np.allclose(r @ r.T, np.eye(3)) and math.isclose(np.linalg.det(r), 1.0)
    # canonical +Y up -> Blender +Z up; canonical +Z (toward viewer) -> Blender −Y
    assert _dir(runner.C_TO_BLENDER, (0.0, 1.0, 0.0)) == (0.0, 0.0, 1.0)
    assert np.allclose(mu.matmul(runner.C_FROM_BLENDER, runner.C_TO_BLENDER), mu.identity())


def test_camera_needs_no_local_rotation() -> None:
    """Both conventions: camera looks down local −Z, +Y up. C·c2w keeps the local frame."""
    c2w = mu.look_at_matrix([1, 2, 3], [4, 0, -2], 10.0)
    b = runner.to_blender(c2w)
    fwd_canon = mu.normalize(mu.sub((4.0, 0.0, -2.0), (1.0, 2.0, 3.0)))
    fwd_b = _dir(b, (0.0, 0.0, -1.0))
    assert np.allclose(fwd_b, _dir(runner.C_TO_BLENDER, fwd_canon))
    assert np.allclose(_apply(b, (0.0, 0.0, 0.0)), (1.0, -3.0, 2.0))
    assert np.allclose(runner.from_blender(b), c2w)


def test_object_matrices_and_visibility(alley: SceneGraph) -> None:
    payload, _, warnings = runner.build_payload(alley, "shot_1")
    ids = [o["id"] for o in payload["objects"]]
    assert ids == ["wall_left", "car_1", "statue", "de_ground"]  # hidden object skipped, ground appended
    car = alley.object("car_1")
    assert car is not None
    expect = mu.matmul(runner.C_TO_BLENDER, cam.object_world_matrix(alley, car))
    assert payload["objects"][1]["matrix_world"] == expect
    assert any("statue" in w and "bounding box" in w for w in warnings)
    ground = payload["objects"][-1]
    assert np.allclose(np.array(ground["vertices"])[:, 1], 0.0)  # local plane at y = 0, moved to floor_y


def test_frames_are_presampled(alley: SceneGraph) -> None:
    payload, doc, _ = runner.build_payload(alley, "shot_1")
    shot = alley.shot("shot_1")
    assert shot is not None
    samples = cam.sample_shot(shot, 24)
    assert len(payload["frames"]) == len(doc["frames"]) == 121 == doc["frame_count"]
    for s, fp, fd in zip(samples, payload["frames"], doc["frames"], strict=True):
        c2w = cam.camera_matrix(s)
        assert fd["c2w"] == c2w and fp["matrix_world"] == runner.to_blender(c2w)
        assert fp["blender_frame"] == s["frame"] + 1 and fp["focal_length_mm"] == s["focal_length_mm"]
        k = mu.intrinsics(s["focal_length_mm"], 1280, 720)
        assert (fd["fx"], fd["fy"], fd["cx"], fd["cy"]) == (k["fx"], k["fy"], k["cx"], k["cy"])
    assert doc["frames"][-1]["focal_length_mm"] == pytest.approx(50.0)


def test_frame_step_and_resolution(alley: SceneGraph) -> None:
    payload, doc, _ = runner.build_payload(alley, "shot_1", resolution=(320, 180), frame_step=40)
    assert [f["frame"] for f in doc["frames"]] == [0, 40, 80, 120]
    assert (payload["frame_start"], payload["frame_end"], payload["frame_step"]) == (1, 121, 40)
    assert (doc["width"], doc["height"]) == (320, 180)
    assert doc["frames"][0]["cx"] == 160.0


def test_camera_json_contract(alley: SceneGraph) -> None:
    _, doc, _ = runner.build_payload(alley, "shot_1")
    for key in (
        "version",
        "scene_hash",
        "shot_id",
        "fps",
        "frame_count",
        "width",
        "height",
        "sensor_width_mm",
        "near",
        "far",
        "depth_encoding",
        "coordinate_system",
        "frames",
    ):
        assert key in doc
    assert doc["version"] == "camjson-1" and doc["depth_encoding"] == "linear16"
    assert doc["scene_hash"].startswith("sha256:")
    assert set(doc["frames"][0]) == {"frame", "t", "focal_length_mm", "fx", "fy", "cx", "cy", "c2w"}
    json.dumps(doc)


def test_far_plane_covers_all_geometry(alley: SceneGraph) -> None:
    payload, doc, _ = runner.build_payload(alley, "shot_1")
    far = doc["far"]
    assert payload["far"] == far and payload["clip_end"] > far
    for fr in doc["frames"]:
        w2c = mu.invert_rigid(fr["c2w"])
        for o in payload["objects"]:
            m = runner.from_blender(o["matrix_world"])
            for v in o["vertices"]:
                assert -mu.transform_point(w2c, mu.transform_point(m, mu.v3(v)))[2] < far


def test_passes_selection(alley: SceneGraph) -> None:
    payload, _, _ = runner.build_payload(alley, "shot_1", passes=("edge",))
    assert payload["passes"] == ["depth", "normal"]
    payload, _, _ = runner.build_payload(alley, "shot_1", passes=("clay",))
    assert payload["passes"] == ["clay"]
    with pytest.raises(ValueError, match="unknown passes"):
        runner.build_payload(alley, "shot_1", passes=("albedo",))
    with pytest.raises(ValueError, match="does not exist"):
        runner.build_payload(alley, "shot_9")
    with pytest.raises(ValueError, match="frame_step"):
        runner.build_payload(alley, "shot_1", frame_step=0)


# ---------------------------------------------------------------- lights (OI-07)
def test_light_unit_table() -> None:
    sun = Light(id="s1", type="sun", intensity=2.0, direction=[0, -1, 0])
    point = Light(id="p1", type="point", intensity=3.0, position=[0, 1, 0])
    spot = Light(id="p2", type="spot", intensity=3.0, position=[0, 1, 0], direction=[0, -1, 0])
    area = Light(id="a1", type="area", intensity=4.0, position=[0, 1, 0], size=[1.5, 0.5])
    assert runner.light_energy(sun) == 2.0
    assert runner.light_energy(point) == pytest.approx(4 * math.pi * 3.0)
    assert runner.light_energy(spot) == pytest.approx(4 * math.pi * 3.0)
    assert runner.light_energy(area) == pytest.approx(math.pi * 4.0 * 0.75)


def test_light_orientation(alley: SceneGraph) -> None:
    payload, _, _ = runner.build_payload(alley, "shot_1")
    by_id = {lt["id"]: lt for lt in payload["lights"]}
    # Blender lights shine along local −Z; the sun travels along the canonical direction
    d = mu.normalize((0.3, -1.0, 0.2))
    assert np.allclose(_dir(by_id["moon"]["matrix_world"], (0.0, 0.0, -1.0)), _dir(runner.C_TO_BLENDER, d))
    # area light without a direction faces down (−Y canonical = −Z Blender)
    assert np.allclose(_dir(by_id["neon"]["matrix_world"], (0.0, 0.0, -1.0)), (0.0, 0.0, -1.0))
    assert np.allclose(_apply(by_id["bulb"]["matrix_world"], (0.0, 0.0, 0.0)), (-3.2, -4.0, 4.4))
    lin = runner.srgb_hex_to_linear("#8fa3ff")
    assert by_id["moon"]["color_linear"] == lin and lin[2] == 1.0


def test_default_sun_when_no_lights(alley: SceneGraph) -> None:
    bare = alley.model_copy(update={"lights": []})
    payload, _, _ = runner.build_payload(bare, "shot_1")
    assert [lt["id"] for lt in payload["lights"]] == ["de_default_sun"]
    assert payload["lights"][0]["energy"] == runner.DEFAULT_SUN_INTENSITY


def test_srgb_to_linear() -> None:
    assert runner.srgb_hex_to_linear("#000000") == [0.0, 0.0, 0.0]
    assert runner.srgb_hex_to_linear("#ffffff") == pytest.approx([1.0, 1.0, 1.0])
    assert runner.srgb_hex_to_linear("#808080")[0] == pytest.approx(0.2158605, abs=1e-6)


# ---------------------------------------------------------------- versions / process handling
def test_compiler_versions_match() -> None:
    text = runner.COMPILE_SCRIPT.read_text(encoding="utf-8")
    assert re.search(rf'^COMPILER_VERSION = "{runner.COMPILER_VERSION}"$', text, re.M)
    assert re.search(rf'^PAYLOAD_VERSION = "{runner.PAYLOAD_VERSION}"$', text, re.M)
    assert "import app" not in text and "from app" not in text  # C-04: no service code inside Blender


def test_find_blender_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DE_BLENDER_BIN", str(tmp_path / "nope"))
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(runner, "MAC_BLENDER", str(tmp_path / "missing"))
    with pytest.raises(runner.BlenderNotFoundError, match="DE_BLENDER_BIN"):
        runner.find_blender()


def test_find_blender_explicit(tmp_path: Path) -> None:
    exe = tmp_path / "blender"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    assert runner.find_blender(str(exe)) == str(exe)


def test_run_blender_cancel_and_timeout(tmp_path: Path) -> None:
    script = tmp_path / "slow.sh"
    script.write_text("#!/bin/sh\necho DE_PROGRESS 0.1 depth\nsleep 30\n")
    script.chmod(0o755)
    seen: list[str] = []
    cancel = threading.Event()

    def on_line(line: str) -> None:
        seen.append(line)
        cancel.set()

    with pytest.raises(runner.PassesCancelledError):
        runner._run_blender([str(script)], timeout_s=20, cancel=cancel, on_line=on_line)
    assert seen == ["DE_PROGRESS 0.1 depth"]
    with pytest.raises(runner.BlenderFailedError, match="timed out"):
        runner._run_blender([str(script)], timeout_s=0.5, cancel=None, on_line=lambda _l: None)


def test_failed_blender_cleans_up(alley: SceneGraph, tmp_path: Path) -> None:
    fake = tmp_path / "fake_blender"
    fake.write_text("#!/bin/sh\necho 'DE_ERROR RuntimeError: boom'\nexit 2\n")
    fake.chmod(0o755)
    out = tmp_path / "passes" / "shot_1"
    with pytest.raises(runner.BlenderFailedError, match="boom"):
        runner.render_passes(alley, "shot_1", out, blender_bin=str(fake))
    assert not out.exists() and list((tmp_path / "passes").iterdir()) == []


def test_camera_check_detects_mismatch(alley: SceneGraph) -> None:
    payload, doc, _ = runner.build_payload(alley, "shot_1", frame_step=60)
    meta = {
        "camera": [
            {
                "blender_frame": f["blender_frame"],
                "matrix_world": f["matrix_world"],
                "lens": f["focal_length_mm"],
                "sensor_width": 36.0,
                "sensor_fit": "HORIZONTAL",
            }
            for f in payload["frames"]
        ]
    }
    assert runner._check_camera(meta, doc) < 1e-12
    meta["camera"][1]["matrix_world"][0][3] += 1e-3
    with pytest.raises(runner.CameraMismatchError):
        runner._check_camera(meta, doc)


# ---------------------------------------------------------------- depth / normal codecs, edge pass
def test_depth_codec_roundtrip() -> None:
    near, far = 0.1, 60.0
    d = np.array([[0.1, 1.0, 5.25], [59.9, np.inf, 30.0]])
    code = pp.encode_depth(d, near, far)
    assert code[1, 1] == 65535 and code.max(initial=0, where=np.isfinite(d)) <= 65534
    dec, sky = pp.decode_depth(code, near, far)
    assert sky.tolist() == [[False, False, False], [False, True, False]]
    lsb = (far - near) / 65535
    assert np.all(np.abs(dec[~sky] - d[~sky]) <= lsb / 2 + 1e-6)


def _synthetic_frame(w: int = 160, h: int = 120) -> tuple[Any, Any, Any]:
    """Ground plane seen at an angle + a box in front, analytic depth/normals (camera at y=1.5)."""
    fx = 35 * w / 36.0
    cx, cy = w / 2, h / 2
    us, vs = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    rx, ry = (us - cx) / fx, -(vs - cy) / fx  # ray direction (rx, ry, −1)
    depth = np.full((h, w), np.inf)
    normal = np.zeros((h, w, 3))
    t_ground = np.where(ry < -1e-6, 1.5 / -np.where(ry < -1e-6, ry, -1), np.inf)  # plane y = −1.5 (camera)
    ground = np.isfinite(t_ground) & (t_ground < 80)
    depth[ground] = t_ground[ground]
    normal[ground] = (0, 1, 0)
    # box front face at depth 4, x in [−0.5, 0.5], y in [−1.5, −0.5] (camera space)
    t_box = 4.0
    x, y = rx * t_box, ry * t_box
    box = (np.abs(x) <= 0.5) & (y >= -1.5) & (y <= -0.5)
    depth[box] = t_box
    normal[box] = (0, 0, 1)
    rgb = np.where(np.isfinite(depth)[..., None], np.rint((normal * 0.5 + 0.5) * 255), 0).astype(np.uint8)
    return depth, rgb, box


def test_edge_map_on_synthetic_scene() -> None:
    near, far = 0.1, 90.0
    depth, rgb, box = _synthetic_frame()
    edges = pp.edge_map(pp.encode_depth(depth, near, far), rgb, near, far) > 0
    # no edges inside smooth surfaces (ground at grazing angles included)
    inner = box.copy()
    inner[1:-1, 1:-1] = box[:-2, 1:-1] & box[2:, 1:-1] & box[1:-1, :-2] & box[1:-1, 2:] & box[1:-1, 1:-1]
    assert not edges[inner].any()
    ground_only = np.isfinite(depth) & ~box
    far_from_box = ground_only.copy()
    ys, xs = np.nonzero(box)
    far_from_box[ys.min() - 3 : ys.max() + 4, xs.min() - 3 : xs.max() + 4] = False
    rows_horizon = np.isfinite(depth).any(axis=1).argmax()
    far_from_box[: rows_horizon + 2] = False
    assert edges[far_from_box].mean() < 0.002
    # every box silhouette pixel (box pixel with a non-box 4-neighbour) has an edge within 1 px
    pad = np.pad(box, 1)
    border = box & ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
    near_edge = cv2.dilate(edges.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    assert near_edge[border].all()
    assert edges[border].mean() > 0.7


def test_edge_map_normal_crease() -> None:
    h, w = 40, 40
    code = np.full((h, w), 20000, dtype=np.uint16)  # constant depth: no depth edges
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :20] = (np.array([0.7071, 0.0, 0.7071]) * 0.5 + 0.5) * 255
    rgb[:, 20:] = (np.array([-0.7071, 0.0, 0.7071]) * 0.5 + 0.5) * 255
    edges = pp.edge_map(code, rgb, 0.1, 50.0)
    assert set(np.nonzero(edges.any(axis=0))[0].tolist()) == {19}
    assert edges.dtype == np.uint8 and set(np.unique(edges).tolist()) == {0, 255}


def test_frame_name() -> None:
    assert pp.frame_name(0) == "frame_0001.png" and pp.frame_name(120) == "frame_0121.png"
