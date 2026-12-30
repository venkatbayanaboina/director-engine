"""Q4 moving objects: `Shot.object_motion` sampling, validator rules M1-M3, Blender payload, preset
framing, patch engine, planner repair and Camera Lock masking (schema 1.1, motion mot-1)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError

from app.blender.runner import build_payload
from app.media.encode import read_video
from app.media.passes import read_camera_json, write_rgb_png
from app.scene import camera as cam
from app.scene import mathutil as mu
from app.scene import motion as mot
from app.scene.patch_engine import apply_patch
from app.scene.planner import _clean_motion
from app.schemas.patch import PatchOp
from app.schemas.scene import SceneGraph
from app.scoring.camera_lock import score_render
from app.scoring.depth_estimator import PassThroughEstimator
from app.scoring.gt import load_ground_truth
from app.scoring.pose import OpenCVPoseEstimator
from app.validate.validator import validate_scene
from app.video.base import RenderParams, ShotInputs, get_backend
from app.video.resample import nearest_indices
from tests.test_video_helpers import write_synthetic_pass_set

_OPS = TypeAdapter(list[PatchOp])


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


def _data(objects: list[dict[str, Any]], motion: list[dict[str, Any]], **shot_over: Any) -> dict[str, Any]:
    shot: dict[str, Any] = {
        "id": "shot_1",
        "order": 1,
        "duration_s": 4,
        "preset": "custom",
        "focus_target": objects[0]["id"],
        "keyframes": [
            {"t": 0, "position": [0, 2, 14], "look_at": [0, 1, 0]},
            {"t": 4, "position": [0, 2, 14], "look_at": [0, 1, 0]},
        ],
        "object_motion": motion,
    }
    shot.update(shot_over)
    return {"objects": objects, "shots": [shot]}


CAR = _obj("car_1", category="vehicle.car", position=[-4.0, 0.7, 0.0], dimensions=[4.0, 1.4, 1.8])
DRIVE = {
    "object_id": "car_1",
    "keyframes": [
        {"t": 0, "position": [-4.0, 0.7, 0.0]},
        {"t": 4, "position": [4.0, 0.7, 0.0], "rotation_deg": [0, 90, 0], "interp": "linear"},
    ],
}


def _scene(objects: list[dict[str, Any]], motion: list[dict[str, Any]], **shot_over: Any) -> SceneGraph:
    return SceneGraph.model_validate(_data(objects, motion, **shot_over))


# ---------------------------------------------------------------- schema
@pytest.mark.parametrize(
    ("motion", "needle"),
    [
        (
            [
                {
                    "object_id": "car_1",
                    "keyframes": [{"t": 2, "position": [0, 0, 0]}, {"t": 1, "position": [0, 0, 0]}],
                }
            ],
            "sorted",
        ),
        ([{"object_id": "car_1", "keyframes": [{"t": 5, "position": [0, 0, 0]}]}], "past duration_s"),
        ([DRIVE, DRIVE], "more than one track"),
        ([{"object_id": "ghost_1", "keyframes": [{"t": 0, "position": [0, 0, 0]}]}], "does not exist"),
        ([{"object_id": "car_1", "keyframes": []}], "at least 1"),
    ],
)
def test_bad_tracks_are_rejected(motion: list[dict[str, Any]], needle: str) -> None:
    with pytest.raises(ValidationError, match=needle):
        _scene([CAR], motion)


def test_scenes_without_motion_still_load_and_default_to_no_tracks() -> None:
    data = _data([CAR], [])
    del data["shots"][0]["object_motion"]
    data["schema_version"] = "1.0"
    sc = SceneGraph.model_validate(data)
    assert sc.shots[0].object_motion == [] and mot.moving_ids(sc, sc.shots[0]) == set()


# ---------------------------------------------------------------- sampling
def test_track_sampling_holds_eases_and_spins() -> None:
    sc = _scene(
        [CAR],
        [
            {
                "object_id": "car_1",
                "keyframes": [
                    {"t": 1, "position": [0, 0.7, 0], "rotation_deg": [0, 0, 0]},
                    {"t": 3, "position": [10, 0.7, 0], "rotation_deg": [0, 360, 0]},
                ],
            }
        ],
    )
    car, shot = sc.objects[0], sc.shots[0]
    tr = shot.object_motion[0]
    assert mot.sample_track(car, tr, 0.0)[0] == (0.0, 0.7, 0.0)  # holds the first key before it
    assert mot.sample_track(car, tr, 4.0)[0] == (10.0, 0.7, 0.0)  # and the last one after it
    p, r, s = mot.sample_track(car, tr, 2.0)
    assert p[0] == pytest.approx(5.0) and r[1] == pytest.approx(180.0) and s == (1.0, 1.0, 1.0)
    # ease_in_out (smoothstep) at u = 0.25 -> 0.15625
    assert mot.sample_track(car, tr, 1.5)[0][0] == pytest.approx(10 * 0.15625)
    # a key without rotation_deg keeps the object's own rotation
    sc2 = _scene([{**CAR, "rotation_deg": [0, 30, 0]}], [DRIVE])
    assert mot.sample_track(sc2.objects[0], sc2.shots[0].object_motion[0], 0.0)[1] == (0.0, 30.0, 0.0)


def test_children_and_attached_lights_move_with_their_object() -> None:
    glow = _obj(
        "glow_1", parent_id="car_1", position=[0.0, 1.0, 0.0], dimensions=[0.3, 0.3, 0.3], support="flying"
    )
    data = _data([CAR, glow], [DRIVE])
    data["lights"] = [
        {
            "id": "head_1",
            "type": "spot",
            "intensity": 50,
            "position": [-2.0, 0.7, 0.0],
            "direction": [-1, 0, 0],
            "attached_to": "car_1",
        },
        {"id": "sun_1", "type": "sun", "intensity": 2, "direction": [0, -1, 0]},
    ]
    sc = SceneGraph.model_validate(data)
    shot = sc.shots[0]
    assert mot.moving_ids(sc, shot) == {"car_1", "glow_1"}
    end = mot.world_matrix_at(sc, shot, sc.objects[1], 4.0)
    assert mu.transform_point(end, (0, 0, 0)) == pytest.approx((4.0, 1.7, 0.0), abs=1e-9)
    pos, direction = mot.light_at(sc, shot, sc.lights[0], 4.0)
    # the light sits 2 m along +X of the car; yaw +90 turns +X into -Z and -X into +Z
    assert pos == pytest.approx([4.0, 0.7, -2.0], abs=1e-9)
    assert direction == pytest.approx([0.0, 0.0, 1.0], abs=1e-9)
    assert mot.light_at(sc, shot, sc.lights[1], 4.0) == (None, [0, -1, 0])


def test_invert_affine_handles_scale() -> None:
    m = mu.compose_trs([1, 2, 3], [10, 20, 30], [2, 0.5, 3])
    eye = mu.matmul(m, mot.invert_affine(m))
    for i in range(4):
        for j in range(4):
            assert eye[i][j] == pytest.approx(1.0 if i == j else 0.0, abs=1e-12)


# ---------------------------------------------------------------- validator
def test_m1_grounded_tracks_stay_on_the_ground_and_in_bounds() -> None:
    track = {
        "object_id": "car_1",
        "keyframes": [
            {"t": 0, "position": [-4, 3, 0]},
            {"t": 4, "position": [500, 3, 0], "interp": "linear"},
        ],
    }
    out, rep = validate_scene(_data([CAR], [track]) | {"environment": {"bounds": [50, 20, 50]}})
    assert out is not None and not rep.errors
    keys = out.shots[0].object_motion[0].keyframes
    assert keys[0].position[1] == keys[1].position[1] == out.objects[0].position[1] == pytest.approx(0.7)
    assert keys[1].position[0] == pytest.approx(48.0)  # car half-length 2 m inside the 50 m bound
    assert {f.message for f in rep.fixes if f.rule == "M1"} == {
        "kept on the ground while it moves",
        "motion clamped into the scene bounds",
    }


def test_m2_warns_when_a_moving_object_runs_into_another() -> None:
    tree = _obj("tree_1", category="nature.tree", position=[0.0, 2.0, 0.0], dimensions=[0.6, 4.0, 0.6])
    out, rep = validate_scene(_data([CAR, tree], [DRIVE]))
    assert out is not None
    msgs = [w.message for w in rep.warnings if w.rule == "M2"]
    assert len(msgs) == 1 and "'car_1' runs into 'tree_1'" in msgs[0]
    # the rest pose did not collide, so V4 left both where they were
    assert out.objects[0].position == [-4.0, 0.7, 0.0] and out.objects[1].position[0] == 0.0
    # a path that goes around the tree is quiet
    around = {
        "object_id": "car_1",
        "keyframes": [{"t": 0, "position": [-4, 0.7, 3]}, {"t": 4, "position": [4, 0.7, 3]}],
    }
    _, rep2 = validate_scene(_data([CAR, tree], [around]))
    assert not [w for w in rep2.warnings if w.rule == "M2"]


def test_moving_objects_do_not_block_the_camera_at_their_rest_pose() -> None:
    # the car rests where the camera stands, but drives away before the shot starts
    parked = {**CAR, "position": [0.0, 0.7, 14.0]}
    away = {
        "object_id": "car_1",
        "keyframes": [{"t": 0, "position": [-20, 0.7, 0]}, {"t": 4, "position": [-12, 0.7, 0]}],
    }
    box = _obj("box_1", position=[0.0, 0.5, 0.0])
    data = _data([box, parked], [away])
    out, rep = validate_scene(data)
    assert out is not None
    assert out.shots[0].keyframes[0].position == [0.0, 2.0, 14.0]  # not pushed out of the parked car
    assert not [f for f in rep.fixes if f.rule == "V7"]
    # ...but a camera that ends up inside the moving car gets an M3 warning
    through = {
        "object_id": "car_1",
        "keyframes": [{"t": 0, "position": [-6, 0.7, 14]}, {"t": 4, "position": [6, 2, 14]}],
    }
    _, rep3 = validate_scene(_data([box, {**parked, "support": "flying"}], [through]))
    assert [w for w in rep3.warnings if w.rule == "M3"]


# ---------------------------------------------------------------- payload / framing
def test_payload_keys_moving_objects_lights_and_adds_seg() -> None:
    glow = _obj(
        "glow_1", parent_id="car_1", position=[0.0, 1.0, 0.0], dimensions=[0.3, 0.3, 0.3], support="flying"
    )
    wall = _obj("wall_1", position=[0.0, 1.5, -5.0], dimensions=[20.0, 3.0, 0.3])
    data = _data([wall, CAR, glow], [DRIVE])
    data["lights"] = [
        {"id": "head_1", "type": "point", "intensity": 20, "position": [-2, 0.7, 0], "attached_to": "car_1"}
    ]
    sc = SceneGraph.model_validate(data)
    payload, doc, warnings = build_payload(sc, "shot_1", frame_step=8)
    objs = {o["id"]: o for o in payload["objects"]}
    n = len(payload["frames"])
    assert "frame_matrices" not in objs["wall_1"]
    for oid in ("car_1", "glow_1"):
        fm = objs[oid]["frame_matrices"]
        assert len(fm) == n and fm[0] == objs[oid]["matrix_world"]
    # Blender Z-up: canonical x stays x; the car ends at x = +4
    assert objs["car_1"]["frame_matrices"][-1][0][3] == pytest.approx(4.0)
    assert payload["lights"][0]["frame_matrices"][-1][0][3] == pytest.approx(4.0)
    assert "seg" in payload["passes"]
    assert doc["moving_objects"] == ["car_1", "glow_1"] and doc["motion_version"] == mot.MOTION_VERSION
    assert not warnings
    # a far path is inside the far plane
    far_track = {
        "object_id": "car_1",
        "keyframes": [{"t": 0, "position": [0, 0.7, 0]}, {"t": 4, "position": [0, 0.7, -300]}],
    }
    sc2 = _scene([wall, CAR], [far_track])
    _, doc2, _ = build_payload(sc2, "shot_1", frame_step=8)
    assert doc2["far"] > 314.0


def test_preset_frames_the_whole_path_of_a_moving_focus_target() -> None:
    track = {
        "object_id": "car_1",
        "keyframes": [{"t": 0, "position": [-10, 0.7, 0]}, {"t": 4, "position": [10, 0.7, 0]}],
    }
    sc = _scene([{**CAR, "position": [-10.0, 0.7, 0.0]}], [track], preset="static")
    shot = sc.shots[0]
    still = cam.preset_keyframes(sc, "static", "car_1", 4.0)
    moving = cam.preset_keyframes(sc, "static", "car_1", 4.0, motion_shot=shot)
    assert still[0].look_at[0] == pytest.approx(-10.0)
    assert moving[0].look_at[0] == pytest.approx(0.0)  # centre of the path
    d_still = math.dist(still[0].position, still[0].look_at)
    d_moving = math.dist(moving[0].position, moving[0].look_at)
    assert d_moving > 2.5 * d_still  # far enough to see 24 m of travel


# ---------------------------------------------------------------- edits / planner
def test_patch_duration_scales_tracks_and_remove_drops_them() -> None:
    sc = _scene([CAR, _obj("box_1", position=[0, 0.5, -6])], [DRIVE])
    longer = apply_patch(
        sc,
        _OPS.validate_python([{"op": "update", "target": "shot", "id": "shot_1", "set": {"duration_s": 8}}]),
    )
    assert [k.t for k in longer.shots[0].object_motion[0].keyframes] == [0.0, 8.0]
    shorter = apply_patch(
        sc,
        _OPS.validate_python([{"op": "update", "target": "shot", "id": "shot_1", "set": {"duration_s": 2}}]),
    )
    assert shorter.shots[0].object_motion[0].keyframes[-1].t == 2.0
    retarget = {"op": "update", "target": "shot", "id": "shot_1", "set": {"focus_target": "box_1"}}
    gone = apply_patch(
        sc, _OPS.validate_python([retarget, {"op": "remove", "target": "object", "id": "car_1"}])
    )
    assert gone.shots[0].object_motion == []


def test_planner_repairs_llm_tracks() -> None:
    raw = [
        {
            "object_id": "car_1",
            "keyframes": [{"t": 9, "position": [1, 0, 0]}, {"t": -1, "position": [0, 0, 0]}, "x"],
        },
        {"object_id": "car_1", "keyframes": [{"t": 0, "position": [0, 0, 0]}]},  # duplicate
        {"object_id": "ghost", "keyframes": [{"t": 0, "position": [0, 0, 0]}]},  # unknown
        {"object_id": "box_1", "keyframes": []},  # empty
        "nonsense",
    ]
    out = _clean_motion(raw, ["car_1", "box_1"], 5.0)
    assert out == [
        {
            "object_id": "car_1",
            "keyframes": [{"t": 0.0, "position": [0, 0, 0]}, {"t": 5.0, "position": [1, 0, 0]}],
        }
    ]
    assert _clean_motion(None, ["car_1"], 5.0) == []


def test_mock_planner_moves_a_driving_car_down_the_street() -> None:
    from app.llm.providers.mock_scene import build_scene

    out, rep = validate_scene(build_scene("a red car driving down a city street at night"))
    assert out is not None and not rep.errors
    shot = out.shots[0]
    assert [tr.object_id for tr in shot.object_motion] == [shot.focus_target]
    a, b = (k.position for k in shot.object_motion[0].keyframes)
    assert a[1] == b[1] and math.dist(a, b) > 10.0
    assert not [w for w in rep.warnings if w.rule in ("M2", "M3")]
    still, _ = validate_scene(build_scene("a red car parked on a city street at night"))
    assert still is not None and still.shots[0].object_motion == []


# ---------------------------------------------------------------- Camera Lock masking
W, H = 384, 216


@pytest.fixture(scope="module")
def masked_shot(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[np.ndarray]]:
    """Synthetic pass set + fake render, with a 'mover' rectangle sliding across the frame in seg."""
    root = tmp_path_factory.mktemp("motion_cls")
    pass_dir, _ = write_synthetic_pass_set(root, duration_s=2.0, width=W, height=H)
    inputs = ShotInputs(
        pass_dir=pass_dir, camera_path=pass_dir / "camera.json", prompt="p", template_version="vp-1"
    )
    res = get_backend("fake_local").render(inputs, RenderParams(seed=3, resolution=(W, H)), root / "render")
    frames = read_video(res.video_path)
    cam_doc = json.loads((pass_dir / "camera.json").read_text())
    n = int(cam_doc["frame_count"])
    rng = np.random.default_rng(0)
    for i in range(n):
        seg = np.zeros((H, W, 3), dtype=np.uint8)
        x0 = 20 + i * 4
        seg[60:160, x0 : x0 + 90] = (200, 40, 40)
        write_rgb_png(pass_dir / "seg" / f"frame_{i + 1:04d}.png", seg)
    # the "moving object" in the video disagrees with the static GT: noise where it is
    for j, f in zip(nearest_indices(n, len(frames)), frames, strict=True):
        x0 = 20 + j * 4
        f[60:160, x0 : x0 + 90] = rng.integers(0, 255, size=(100, 90, 3), dtype=np.uint8)
    cam_doc["segmentation"] = {"mover_1": "#c82828"}
    (pass_dir / "camera.json").write_text(json.dumps(cam_doc))
    return pass_dir, frames


def test_camera_lock_masks_moving_objects(masked_shot: tuple[Path, list[np.ndarray]]) -> None:
    pass_dir, frames = masked_shot
    plain = score_render(frames, pass_dir, None, PassThroughEstimator(), OpenCVPoseEstimator())
    assert plain.masked_objects == [] and plain.masked_fraction == 0.0
    doc = json.loads((pass_dir / "camera.json").read_text())
    doc["moving_objects"] = ["mover_1"]
    camera = read_camera_json(pass_dir / "camera.json").model_validate(doc)
    gt = load_ground_truth(pass_dir, len(frames), (W, H), camera)
    assert gt.static_masks is not None and len(gt.static_masks) == len(frames)
    assert not gt.static_masks[0][100, 60] and gt.static_masks[0][10, 10]
    masked = score_render(frames, pass_dir, camera, PassThroughEstimator(), OpenCVPoseEstimator())
    print("CLS plain/masked", plain.camera_lock_score, masked.camera_lock_score)
    assert masked.masked_objects == ["mover_1"] and 0.08 < masked.masked_fraction < 0.25
    assert masked.edge_f1 > plain.edge_f1
    assert plain.camera_lock_score < 40.0 < 75.0 <= masked.camera_lock_score


def test_frontend_motion_golden_is_current() -> None:
    """frontend/src/scene/motion.golden.json (used by motion.test.ts) equals this module's output."""
    path = Path(__file__).resolve().parents[2] / "frontend" / "src" / "scene" / "motion.golden.json"
    g = json.loads(path.read_text(encoding="utf-8"))
    assert g["version"] == mot.MOTION_VERSION
    sc = SceneGraph.model_validate(g["scene"])
    shot = sc.shots[0]
    for t, want in zip(g["times"], g["glow"], strict=True):
        got = mot.world_matrix_at(sc, shot, sc.objects[1], t)
        assert np.allclose(got, want, rtol=0, atol=1e-12)
    for t, (pos, direction) in zip(g["times"], g["light"], strict=True):
        got_pos, got_dir = mot.light_at(sc, shot, sc.lights[0], t)
        assert np.allclose([got_pos, got_dir], [pos, direction], rtol=0, atol=1e-12)
    kfs = cam.preset_keyframes(sc, "static", "car_1", 4.0, motion_shot=shot)
    assert [k.model_dump() for k in kfs] == g["preset"]
