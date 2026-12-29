"""Camera / transform modules against the shared golden vectors (read-only use of the lead's modules)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from app.scene import camera as cam
from app.scene import mathutil as mu
from app.schemas.scene import SceneGraph, Shot

GOLDEN = json.loads((Path(__file__).parent / "golden" / "camera_vectors.json").read_text())
TOL = GOLDEN["tolerance"]


def close(a: Any, b: Any) -> None:
    if isinstance(a, list | tuple):
        assert isinstance(b, list | tuple) and len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            close(x, y)
    elif isinstance(a, dict):
        assert set(a) == set(b)
        for k in a:
            close(a[k], b[k])
    elif isinstance(a, float | int) and not isinstance(a, bool):
        if math.isnan(a) or math.isnan(b):
            assert math.isnan(a) and math.isnan(b)
        else:
            assert abs(a - b) <= TOL, (a, b)
    else:
        assert a == b


def test_version() -> None:
    assert GOLDEN["version"] == cam.CAMERA_MODULE_VERSION


@pytest.mark.parametrize("case", GOLDEN["rotation"])
def test_rotation(case: dict[str, Any]) -> None:
    close(mu.rotation_matrix_deg(case["rotation_deg"]), case["matrix"])


@pytest.mark.parametrize("case", GOLDEN["compose_trs"])
def test_compose_trs(case: dict[str, Any]) -> None:
    close(mu.compose_trs(case["position"], case["rotation_deg"], case["scale"]), case["matrix"])


@pytest.mark.parametrize("case", GOLDEN["look_at"])
def test_look_at(case: dict[str, Any]) -> None:
    m = mu.look_at_matrix(case["position"], case["look_at"], case["roll_deg"])
    close(m, case["matrix"])
    # orthonormal rotation, camera at position, looking down −Z
    r = [[m[i][j] for i in range(3)] for j in range(3)]  # columns
    for i in range(3):
        for j in range(3):
            assert abs(mu.dot(tuple(r[i]), tuple(r[j])) - (1.0 if i == j else 0.0)) < 1e-9  # type: ignore[arg-type]
    fwd = mu.normalize(mu.sub(mu.v3(case["look_at"]), mu.v3(case["position"])))
    close(list(mu.mul(fwd, -1.0)), r[2])
    inv = mu.matmul(mu.invert_rigid(m), m)
    close(inv, mu.identity())


@pytest.mark.parametrize("case", GOLDEN["lens"])
def test_lens(case: dict[str, Any]) -> None:
    close(mu.vfov_deg(case["focal_mm"], case["aspect"]), case["vfov_deg"])
    close(mu.hfov_deg(case["focal_mm"]), case["hfov_deg"])


@pytest.mark.parametrize("case", GOLDEN["projection"])
def test_projection(case: dict[str, Any]) -> None:
    c2w = mu.look_at_matrix(case["position"], case["look_at"], case["roll_deg"])
    uvd = mu.project(c2w, case["focal_mm"], case["width"], case["height"], case["point"])
    close(list(uvd), case["uvd"])


def test_look_at_target_projects_to_center() -> None:
    c2w = mu.look_at_matrix([0, 1.6, 12], [0.8, 0.9, -2], 0)
    u, v, d = mu.project(c2w, 35, 1280, 720, [0.8, 0.9, -2])
    assert abs(u - 640) < 1e-6 and abs(v - 360) < 1e-6 and d > 0
    k = mu.intrinsics(35, 1280, 720)
    assert k["fx"] == k["fy"] == pytest.approx(35 * 1280 / 36)


def test_explicit_shot_samples() -> None:
    case = GOLDEN["explicit_shot"]
    shot = Shot.model_validate(case["shot"])
    samples = cam.sample_shot(shot, case["fps"])
    close([dict(s) for s in samples], case["samples"])
    assert len(samples) == cam.frame_count(shot.duration_s, case["fps"]) == 121


def test_presets_keyframes_and_samples() -> None:
    p = GOLDEN["presets"]
    sc = SceneGraph.model_validate(p["scene"])
    for case in p["shots"]:
        kfs = cam.preset_keyframes(sc, case["preset"], "car_1", p["duration_s"], case["params"])
        close([k.model_dump() for k in kfs], case["keyframes"])
        shot = Shot(id="shot_x", order=1, duration_s=p["duration_s"], preset=case["preset"],
                    focus_target="car_1", keyframes=kfs)  # fmt: skip
        close([dict(s) for s in cam.sample_shot(shot, p["fps"])[::6]], case["samples"])


def test_world_aabb() -> None:
    sc = SceneGraph.model_validate(GOLDEN["presets"]["scene"])
    for case in GOLDEN["world_aabb"]:
        o = sc.object(case["id"])
        assert o is not None
        close([list(v) for v in cam.object_world_aabb(sc, o)], case["aabb"])


PRESETS = [
    "static",
    "orbit",
    "dolly_in",
    "dolly_out",
    "pan",
    "tilt",
    "truck",
    "crane",
    "flythrough",
    "custom",
]


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("floor_y", [0.0, -2.0, 3.0])
def test_preset_paths_stay_above_floor(preset: str, floor_y: float) -> None:
    data = json.loads(json.dumps(GOLDEN["presets"]["scene"]))
    data["environment"]["floor_y"] = floor_y
    sc = SceneGraph.model_validate(data)
    for target in ("car_1", "tower"):
        for params in (None, {"height": floor_y - 5.0}):
            kfs = cam.preset_keyframes(sc, preset, target, 4.0, params)  # type: ignore[arg-type]
            shot = Shot(
                id="shot_x",
                order=1,
                duration_s=4.0,
                preset=preset,
                focus_target=target,
                keyframes=kfs,
            )
            samples = cam.sample_shot(shot, 24)
            assert len(samples) == cam.frame_count(4.0, 24) == 97
            assert [s["frame"] for s in samples] == list(range(97))
            assert samples[-1]["t"] == 4.0
            for s in samples:
                assert s["position"][1] >= floor_y + cam.MIN_CAMERA_CLEARANCE - 1e-6


def test_preset_unknown_target_and_preset() -> None:
    sc = SceneGraph.model_validate(GOLDEN["presets"]["scene"])
    with pytest.raises(ValueError):
        cam.preset_keyframes(sc, "orbit", "nope", 5.0)
    with pytest.raises(ValueError):
        cam.preset_keyframes(sc, "zoom", "car_1", 5.0)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("duration", "fps", "expected"), [(5.0, 24, 121), (2.0, 16, 33), (3.3, 30, 100), (10, 8, 81)]
)
def test_frame_count(duration: float, fps: int, expected: int) -> None:
    assert cam.frame_count(duration, fps) == expected


def test_sampling_easing_and_focal() -> None:
    shot = Shot.model_validate(GOLDEN["explicit_shot"]["shot"])
    pos, _look, focal, _roll = cam.sample_at(shot.keyframes, 2.5)
    # ease_in_out at u = 0.5 is 0.5; focal lerped in 1/f
    assert pos[2] == pytest.approx(8.0)
    assert focal == pytest.approx(1 / (0.5 / 35 + 0.5 / 50))
    assert cam.ease(0.25, "linear") == 0.25 and cam.ease(0.25, "ease_in_out") == pytest.approx(0.15625)
    m = cam.camera_matrix(cam.sample_shot(shot, 24)[0])
    close(m, mu.look_at_matrix([0, 1.6, 12], [0.8, 0.9, -2], 0))


def test_object_world_matrix_with_parent() -> None:
    data = json.loads(json.dumps(GOLDEN["presets"]["scene"]))
    data["objects"].append({"id": "badge", "name": "badge", "category": "misc.other",
                            "asset": {"kind": "primitive", "shape": "box"}, "position": [0, 1, 0],
                            "dimensions": [0.2, 0.2, 0.2], "parent_id": "car_1"})  # fmt: skip
    sc = SceneGraph.model_validate(data)
    badge, car = sc.object("badge"), sc.object("car_1")
    assert badge is not None and car is not None
    expected = mu.transform_point(mu.compose_trs(car.position, car.rotation_deg, car.scale), (0, 1, 0))
    close(list(cam.object_world_center(sc, badge)), list(expected))
