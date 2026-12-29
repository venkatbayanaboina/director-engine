"""Camera export (FR-PRJ-06): Nuke .chan (ZXY), USD .usda, FBX ASCII and JSON are parsed back and
compared numerically with `sample_shot` / `camera_matrix`."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pytest
from fastapi.testclient import TestClient

from app.platform import camera_export as ce
from app.scene import mathutil as mu
from app.scene.camera import camera_matrix, sample_shot
from app.schemas.scene import SceneGraph
from tests.test_api_scenes import API, generate, make_project


def test_euler_round_trips() -> None:
    rng = np.random.default_rng(3)
    for _ in range(200):
        rx, ry, rz = rng.uniform(-89, 89), rng.uniform(-179, 179), rng.uniform(-179, 179)
        r = ce.matrix_from_euler_zxy(rx, ry, rz)
        assert np.allclose(ce.euler_zxy_from_matrix(r), (rx, ry, rz), atol=1e-6)
        # XYZ: the middle angle (ry) is the one limited to [-90, 90]
        r2 = ce.matrix_from_euler_xyz(rz, rx, ry)
        assert np.allclose(ce.euler_xyz_from_matrix(r2), (rz, rx, ry), atol=1e-6)
        assert np.allclose(r2, np.asarray(mu.rotation_matrix_deg([rz, rx, ry]))[:3, :3], atol=1e-9)
    # gimbal lock (camera looking straight down) still reproduces the matrix
    down = ce.rot3(mu.look_at_matrix([0, 5, 0], [0, 0, 0]))
    assert np.allclose(ce.matrix_from_euler_zxy(*ce.euler_zxy_from_matrix(down)), down, atol=1e-9)
    assert ce.unwrap(170.0, -175.0) == pytest.approx(185.0)


@pytest.fixture
def scene_and_shot(client: TestClient) -> tuple[str, SceneGraph, str]:
    pid = make_project(client)
    g = generate(client, pid, "a red car on a street next to a streetlamp")
    scene = SceneGraph.model_validate(g["scene"])
    return g["scene_id"], scene, scene.shots[0].id


@dataclass(frozen=True)
class Expected:
    c2w: npt.NDArray[np.float64]
    focal: float


def _expected(scene: SceneGraph, shot_id: str) -> list[Expected]:
    shot = scene.shot(shot_id)
    assert shot is not None
    return [
        Expected(np.asarray(camera_matrix(s), dtype=np.float64), float(s["focal_length_mm"]))
        for s in sample_shot(shot, scene.render.fps)
    ]


def test_chan_export(client: TestClient, scene_and_shot: tuple[str, SceneGraph, str]) -> None:
    sid, scene, shot = scene_and_shot
    r = client.get(f"{API}/scenes/{sid}/shots/{shot}/camera", params={"format": "chan"})
    assert r.status_code == 200 and ".chan" in r.headers["content-disposition"]
    rows = [list(map(float, line.split())) for line in r.text.strip().splitlines()]
    exp = _expected(scene, shot)
    assert len(rows) == len(exp) and rows[0][0] == 1.0 and rows[-1][0] == len(exp)
    aspect = scene.render.resolution[0] / scene.render.resolution[1]
    for row, e in zip(rows, exp, strict=True):
        c2w = e.c2w
        assert len(row) == 8
        assert np.allclose(row[1:4], c2w[:3, 3], atol=1e-5)
        assert np.allclose(ce.matrix_from_euler_zxy(*row[4:7]), c2w[:3, :3], atol=1e-5)
        assert row[7] == pytest.approx(mu.vfov_deg(e.focal, aspect), abs=1e-5)
    r = client.get(f"{API}/scenes/{sid}/shots/{shot}/camera", params={"format": "chan", "chan_last": "focal"})
    assert float(r.text.splitlines()[0].split()[7]) == pytest.approx(exp[0].focal, abs=1e-5)
    assert client.get(f"{API}/scenes/{sid}/shots/nope/camera").status_code == 404
    assert client.get(f"{API}/scenes/{sid}/shots/{shot}/camera", params={"version": 99}).status_code == 404
    assert client.get(f"{API}/scenes/{sid}/shots/{shot}/camera", params={"format": "obj"}).status_code == 400


def test_usda_export(client: TestClient, scene_and_shot: tuple[str, SceneGraph, str]) -> None:
    sid, scene, shot = scene_and_shot
    text = client.get(f"{API}/scenes/{sid}/shots/{shot}/camera", params={"format": "usda"}).text
    assert text.startswith("#usda 1.0") and 'upAxis = "Y"' in text and "metersPerUnit = 1" in text
    assert f"timeCodesPerSecond = {scene.render.fps}" in text and "def Camera" in text
    assert re.search(r"float horizontalAperture = 0\.36\b", text)
    exp = _expected(scene, shot)
    focal_block = text.split("float focalLength.timeSamples = {")[1].split("}")[0]
    focals = {int(k): float(v) for k, v in re.findall(r"(\d+): ([-\d.e]+)", focal_block)}
    xform_block = text.split("matrix4d xformOp:transform.timeSamples = {")[1].split("\n        }")[0]
    mats = {}
    for line in xform_block.strip().splitlines():
        frame, rest = line.strip().split(":", 1)
        nums = [float(x) for x in re.findall(r"[-\d.e]+", rest)]
        mats[int(frame)] = np.asarray(nums).reshape(4, 4)
    assert sorted(mats) == list(range(1, len(exp) + 1))
    for i, e in enumerate(exp, start=1):
        assert np.allclose(mats[i].T, e.c2w, atol=1e-5)  # USD row-vector = transpose
        assert focals[i] * 100.0 == pytest.approx(e.focal, abs=1e-4)


def _array(pattern: str, body: str) -> list[str]:
    m = re.search(pattern, body)
    assert m is not None, pattern
    return m.group(1).split(",")


def _fbx_arrays(text: str) -> tuple[dict[int, tuple[list[int], list[float]]], list[tuple[int, int, str]]]:
    curves = {}
    for m in re.finditer(r'AnimationCurve: (\d+), "AnimCurve::", "" \{(.*?)\n\t\}', text, re.S):
        body = m.group(2)
        times = [int(x) for x in _array(r"KeyTime: \*\d+ \{\s*a: ([^}]*)\}", body)]
        vals = [float(x) for x in _array(r"KeyValueFloat: \*\d+ \{\s*a: ([^}]*)\}", body)]
        curves[int(m.group(1))] = (times, vals)
    conns = [(int(a), int(b), c) for a, b, c in re.findall(r'C: "OP",(\d+),(\d+), "([^"]+)"', text)]
    return curves, conns


def test_fbx_ascii_export(client: TestClient, scene_and_shot: tuple[str, SceneGraph, str]) -> None:
    sid, scene, shot = scene_and_shot
    r = client.get(f"{API}/scenes/{sid}/shots/{shot}/camera", params={"format": "fbx_ascii"})
    text = r.text
    assert text.startswith("; FBX 7.4.0 project file") and "FBXVersion: 7400" in text
    assert (
        'P: "UpAxis", "int", "Integer", "",1' in text
        and 'P: "UnitScaleFactor", "double", "Number", "",100' in text
    )
    curves, conns = _fbx_arrays(text)
    node_of = {}  # curve node id -> property
    for a, _b, prop in conns:
        if prop in ("Lcl Translation", "Lcl Rotation", "FocalLength"):
            node_of[a] = prop
    series: dict[tuple[str, str], list[float]] = {}
    times: list[int] = []
    for a, b, prop in conns:
        if a in curves:
            series[(node_of[b], prop)] = curves[a][1]
            times = curves[a][0]
    exp = _expected(scene, shot)
    fps = scene.render.fps
    assert len(times) == len(exp) and times[0] == round(ce.FBX_TICKS_PER_SECOND / fps)
    for i, e in enumerate(exp):
        c2w = e.c2w
        t = [series[("Lcl Translation", f"d|{a}")][i] for a in "XYZ"]
        rot = [series[("Lcl Rotation", f"d|{a}")][i] for a in "XYZ"]
        assert np.allclose(t, c2w[:3, 3], atol=1e-5)
        r_fbx = np.asarray(ce.matrix_from_euler_xyz(*rot))
        forward = -c2w[:3, 2]
        assert np.allclose(r_fbx @ [1, 0, 0], forward, atol=1e-5)  # FBX camera looks down +X
        assert np.allclose(r_fbx @ [0, 1, 0], c2w[:3, 1], atol=1e-5)
        assert series[("FocalLength", "d|FocalLength")][i] == pytest.approx(e.focal, abs=1e-4)


def test_json_export(client: TestClient, scene_and_shot: tuple[str, SceneGraph, str]) -> None:
    sid, scene, shot = scene_and_shot
    d = client.get(f"{API}/scenes/{sid}/shots/{shot}/camera", params={"format": "json", "version": 1}).json()
    exp = _expected(scene, shot)
    assert d["version"] == 1 and d["fps"] == scene.render.fps and len(d["frames"]) == len(exp)
    assert np.allclose(d["frames"][-1]["c2w"], exp[-1].c2w, atol=1e-9)
    assert d["frames"][0]["hfov_deg"] == pytest.approx(math.degrees(2 * math.atan(18 / exp[0].focal)))
