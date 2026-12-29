"""Blender pass-worker tests that launch Blender (`-m blender`): FR-PAS-01..06, determinism, cancel."""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import pytest

from app.blender import passes as pp
from app.blender import runner
from app.scene import camera as cam
from app.scene import mathutil as mu
from app.schemas.scene import SceneGraph

pytestmark = pytest.mark.blender

W, H = 640, 360


def _have_blender() -> bool:
    try:
        runner.find_blender()
    except runner.BlenderNotFoundError:
        return False
    return True


requires_blender = pytest.mark.skipif(not _have_blender(), reason="Blender is not installed")


# ---------------------------------------------------------------- shared helpers (also used by golden test)
def box(oid: str, pos: list[float], dims: list[float], **kw: Any) -> dict[str, Any]:
    o: dict[str, Any] = {
        "id": oid,
        "name": oid,
        "category": "misc.other",
        "asset": {"kind": "primitive", "shape": kw.pop("shape", "box")},
        "position": pos,
        "dimensions": dims,
        "support": "flying",
    }
    o.update(kw)
    return o


def scene_doc(objects: list[dict[str, Any]], keyframes: list[dict[str, Any]], **env: Any) -> dict[str, Any]:
    return {
        "scene_id": "scn_test",
        "environment": {"ground": {"kind": env.get("ground", "none")}},
        "render": {"fps": 24, "resolution": [W, H]},
        "objects": objects,
        "lights": [],
        "shots": [
            {
                "id": "shot_1",
                "order": 1,
                "duration_s": 2,
                "preset": "custom",
                "focus_target": objects[0]["id"],
                "keyframes": keyframes,
            }
        ],
    }


def static_keys(pos: list[float], look: list[float], focal: float = 35.0, roll: float = 0.0) -> list[Any]:
    k = {"position": pos, "look_at": look, "focal_length_mm": focal, "roll_deg": roll}
    return [dict(k, t=0.0), dict(k, t=2.0)]


def blobs(depth_code: npt.NDArray[np.uint16]) -> list[tuple[float, float, int]]:
    """(u, v, area) of every connected non-sky blob; u, v in pixel-corner coordinates."""
    mask = (depth_code != pp.DEPTH_SKY).astype(np.uint8)
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [(float(cents[i][0]) + 0.5, float(cents[i][1]) + 0.5, int(stats[i][4])) for i in range(1, n)]


def match_markers(
    found: list[tuple[float, float, int]], expected: dict[str, tuple[float, float]]
) -> dict[str, float]:
    """Pixel error per expected marker (nearest blob; each blob used once)."""
    errors: dict[str, float] = {}
    used: set[int] = set()
    for mid, (u, v) in expected.items():
        dists = [(float(np.hypot(b[0] - u, b[1] - v)), i) for i, b in enumerate(found) if i not in used]
        assert dists, f"marker {mid} not found"
        d, i = min(dists)
        used.add(i)
        errors[mid] = d
    assert len(used) == len(found), f"{len(found) - len(used)} unexpected blob(s)"
    return errors


def _imread(path: Path) -> npt.NDArray[Any]:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert img is not None, path
    return np.asarray(img)


def load_camera(out: Path) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads((out / "camera.json").read_text(encoding="utf-8"))
    return doc


def project_with_camera_json(fr: dict[str, Any], p: tuple[float, float, float]) -> tuple[float, float, float]:
    c2w = np.array(fr["c2w"], dtype=np.float64)
    xc = np.linalg.inv(c2w) @ np.array([*p, 1.0])
    z = -xc[2]
    return fr["cx"] + fr["fx"] * xc[0] / z, fr["cy"] - fr["fy"] * xc[1] / z, z


# ---------------------------------------------------------------- scenes
DEPTH_SCENE = scene_doc(
    [
        box("near_box", [0.0, 1.0, -5.0], [1.0, 1.0, 1.0]),  # front face at depth 4.5, on axis
        box("far_box", [-2.5, 1.0, -9.5], [1.0, 1.0, 1.0]),  # front face at depth 9, off axis
        box("turned", [1.0, 1.5, -3.5], [0.8, 0.8, 0.8], rotation_deg=[0, 30, 0]),
        box("low", [0.0, 0.0, -3.5], [0.6, 0.4, 0.6]),  # top face seen from above
        box("ball", [-1.4, 0.2, -4.0], [0.7, 0.7, 0.7], shape="sphere"),
    ],
    static_keys([0.0, 1.0, 0.0], [0.0, 1.0, -10.0]),
)


def _marker_scene() -> dict[str, Any]:
    objs = [
        box("rig", [0.2, 1.1, -4.0], [1.2, 0.6, 0.3], rotation_deg=[10, 20, 30]),
    ]
    local = [
        [1.4, 0, 0],
        [-1.4, 0, 0],
        [0, 1.2, 0],
        [0, -1.2, 0],
        [1.2, -0.5, 1.0],
        [1.1, 0.9, -0.8],
        [-1.0, -0.9, 0.9],
    ]
    for i, p in enumerate(local):
        objs.append(box(f"m{i}", p, [0.07, 0.07, 0.07], shape="sphere", parent_id="rig"))
    keys = [
        {
            "t": 0.0,
            "position": [-1.5, 2.2, 1.5],
            "look_at": [0.2, 1.0, -4],
            "focal_length_mm": 28,
            "roll_deg": 8,
        },
        {
            "t": 2.0,
            "position": [1.5, 1.6, 2.5],
            "look_at": [0.2, 1.2, -4],
            "focal_length_mm": 30,
            "roll_deg": -5,
        },
    ]
    return scene_doc(objs, keys)


MARKER_SCENE = _marker_scene()


@pytest.fixture(scope="module")
def depth_render(tmp_path_factory: pytest.TempPathFactory) -> tuple[SceneGraph, Path, runner.PassSetResult]:
    if not _have_blender():
        pytest.skip("Blender is not installed")
    scene = SceneGraph.model_validate(DEPTH_SCENE)
    out = tmp_path_factory.mktemp("depth") / "passes" / "shot_1"
    res = runner.render_passes(scene, "shot_1", out, frame_step=48)
    return scene, out, res


@pytest.fixture(scope="module")
def marker_render(tmp_path_factory: pytest.TempPathFactory) -> tuple[SceneGraph, Path, runner.PassSetResult]:
    if not _have_blender():
        pytest.skip("Blender is not installed")
    scene = SceneGraph.model_validate(MARKER_SCENE)
    out = tmp_path_factory.mktemp("markers") / "shot_1"
    res = runner.render_passes(scene, "shot_1", out, frame_step=16)
    return scene, out, res


# ---------------------------------------------------------------- FR-PAS-02 depth accuracy
def _ray_plane_depth(
    fr: dict[str, Any], u: float, v: float, m: mu.Mat4, n_local: mu.V3, half: float
) -> float:
    """Depth along the view axis where the pixel ray hits the box face with local normal n_local."""
    c2w = np.array(fr["c2w"])
    d_cam = np.array([(u - fr["cx"]) / fr["fx"], -(v - fr["cy"]) / fr["fy"], -1.0])
    origin = c2w[:3, 3]
    d_world = c2w[:3, :3] @ d_cam
    mm = np.array(m)
    n_w = mm[:3, :3] @ np.array(n_local)
    p_w = mm[:3, :3] @ (np.array(n_local) * half) + mm[:3, 3]
    t = float(n_w @ (p_w - origin) / (n_w @ d_world))
    return t  # d_cam has z = −1, so t is the view-axis depth


@requires_blender
def test_depth_accuracy(depth_render: tuple[SceneGraph, Path, runner.PassSetResult]) -> None:
    scene, out, res = depth_render
    doc = load_camera(out)
    assert res.frame_count == 2 and doc["frame_count"] == 2
    code = pp.read_depth_png(out / "depth" / "frame_0001.png")
    assert code.shape == (H, W)
    depth, sky = pp.decode_depth(code, doc["near"], doc["far"])
    fr = doc["frames"][0]
    checked = 0
    for oid, n_local in (
        ("near_box", (0, 0, 1)),
        ("far_box", (0, 0, 1)),
        ("turned", (0, 0, 1)),
        ("low", (0, 1, 0)),
    ):
        obj = scene.object(oid)
        assert obj is not None
        m = cam.object_world_matrix(scene, obj)
        half = obj.dimensions[0 if n_local[0] else 1 if n_local[1] else 2] / 2
        center = mu.transform_point(m, tuple(c * half for c in n_local))  # type: ignore[arg-type]
        u0, v0, _ = mu.project(fr["c2w"], fr["focal_length_mm"], W, H, center)
        for du in (-3, 0, 3):
            for dv in (-3, 0, 3):
                px, py = int(u0) + du, int(v0) + dv
                want = _ray_plane_depth(fr, px + 0.5, py + 0.5, m, n_local, half)
                got = float(depth[py, px])
                assert abs(got - want) / want <= 0.01, (oid, px, py, got, want)
                assert abs(got - want) <= 2 * (doc["far"] - doc["near"]) / 65535 + 1e-4
                checked += 1
    assert checked == 36
    assert near_value(depth, fr, (0.0, 1.0, -4.5)) == pytest.approx(4.5, abs=2e-3)
    assert near_value(depth, fr, (-2.5, 1.0, -9.0)) == pytest.approx(
        9.0, abs=2e-3
    )  # planar, not radial (9.34)
    assert sky[0, 0] and sky[0, W - 1] and code[0, 0] == 65535
    assert code[~sky].max() <= 65534


def near_value(depth: npt.NDArray[np.float32], fr: dict[str, Any], p: tuple[float, float, float]) -> float:
    u, v, _ = mu.project(fr["c2w"], fr["focal_length_mm"], W, H, p)
    return float(depth[int(v), int(u)])


# ---------------------------------------------------------------- FR-PAS-03 normals
@requires_blender
def test_normals_camera_space(depth_render: tuple[SceneGraph, Path, runner.PassSetResult]) -> None:
    scene, out, _ = depth_render
    doc = load_camera(out)
    fr = doc["frames"][0]
    rgb = pp.read_rgb_png(out / "normal" / "frame_0001.png")
    w2c = np.array(mu.invert_rigid(fr["c2w"]))[:3, :3]
    cases = [("near_box", (0, 0, 1)), ("turned", (0, 0, 1)), ("turned", (-1, 0, 0)), ("low", (0, 1, 0))]
    for oid, n_local in cases:
        obj = scene.object(oid)
        assert obj is not None
        m = np.array(cam.object_world_matrix(scene, obj))
        half = np.array(obj.dimensions) / 2
        face_center = m[:3, :3] @ (np.array(n_local) * half) + m[:3, 3]
        p = face_center
        u, v, _ = mu.project(fr["c2w"], fr["focal_length_mm"], W, H, tuple(p))
        n_world = m[:3, :3] @ np.array(n_local, dtype=float)
        n_cam = w2c @ (n_world / np.linalg.norm(n_world))
        want = (n_cam * 0.5 + 0.5) * 255
        got = rgb[int(v), int(u)].astype(float)
        assert np.all(np.abs(got - want) <= 1.5), (oid, n_local, got, want)
    # the face pointing straight at the camera is (128, 128, 255)
    u, v, _ = mu.project(fr["c2w"], fr["focal_length_mm"], W, H, (0.0, 1.0, -4.5))
    assert np.all(np.abs(rgb[int(v), int(u)].astype(int) - [128, 128, 255]) <= 1)
    assert rgb[0, 0].tolist() == [0, 0, 0]  # sky
    # all non-sky normals are unit length and face the camera (+Z component >= 0 near the axis)
    _n, valid = pp.decode_normals(rgb)
    lengths = np.linalg.norm((rgb[valid].astype(float) / 255 * 2 - 1), axis=1)
    assert np.all(np.abs(lengths - 1) < 0.02)


# ---------------------------------------------------------------- FR-PAS-04 edges, FR-PAS-05 clay
@requires_blender
def test_edges_cover_silhouettes(depth_render: tuple[SceneGraph, Path, runner.PassSetResult]) -> None:
    _, out, _ = depth_render
    code = pp.read_depth_png(out / "depth" / "frame_0001.png")
    edges = _imread(out / "edge" / "frame_0001.png")
    assert edges.dtype == np.uint8 and edges.shape == (H, W)
    assert set(np.unique(edges).tolist()) <= {0, 255}
    geo = code != pp.DEPTH_SKY
    pad = np.pad(geo, 1, constant_values=True)  # the image border is not a silhouette
    silhouette = geo & ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
    near = cv2.dilate((edges > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    assert silhouette.sum() > 500
    assert near[silhouette].all()
    assert (edges[silhouette] > 0).mean() > 0.95


@requires_blender
def test_clay_pass(depth_render: tuple[SceneGraph, Path, runner.PassSetResult]) -> None:
    _, out, _ = depth_render
    clay = pp.read_rgb_png(out / "clay" / "frame_0001.png")
    code = pp.read_depth_png(out / "depth" / "frame_0001.png")
    assert clay.shape == (H, W, 3)
    geo = code != pp.DEPTH_SKY
    assert clay[geo].std() > 5  # lit geometry, not flat
    assert (
        np.abs(clay[geo].astype(int)[:, 0] - clay[geo].astype(int)[:, 2]).max() <= 2
    )  # uniform grey material


# ---------------------------------------------------------------- FR-PAS-06 reprojection, rotation
def _marker_errors(scene: SceneGraph, out: Path, use_camera_json: bool) -> list[float]:
    doc = load_camera(out)
    errs: list[float] = []
    for fr in doc["frames"]:
        code = pp.read_depth_png(out / "depth" / pp.frame_name(fr["frame"]))
        expected: dict[str, tuple[float, float]] = {}
        for o in scene.objects:
            if not o.id.startswith("m"):
                continue
            c = cam.object_world_center(scene, o)
            if use_camera_json:
                u, v, _ = project_with_camera_json(fr, c)
            else:
                u, v, _ = mu.project(fr["c2w"], fr["focal_length_mm"], doc["width"], doc["height"], c)
            expected[o.id] = (u, v)
        found = [b for b in blobs(code) if b[2] < 2000]  # the rig box itself is the big blob
        errs.extend(match_markers(found, expected).values())
    return errs


@requires_blender
def test_reprojection_within_1px(marker_render: tuple[SceneGraph, Path, runner.PassSetResult]) -> None:
    scene, out, res = marker_render
    assert res.camera_max_abs_error < runner.CAMERA_TOLERANCE
    errs = _marker_errors(scene, out, use_camera_json=True)
    assert len(errs) == 7 * res.frame_count
    assert max(errs) <= 1.0, errs


@requires_blender
def test_rotation_convention(marker_render: tuple[SceneGraph, Path, runner.PassSetResult]) -> None:
    """A box rotated [10, 20, 30] covers exactly the silhouette of its canonical-matrix corners."""
    scene, out, _ = marker_render
    doc = load_camera(out)
    rig = scene.object("rig")
    assert rig is not None
    m = cam.object_world_matrix(scene, rig)
    hx, hy, hz = (d / 2 for d in rig.dimensions)
    for fr in doc["frames"]:
        pts = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    p = mu.transform_point(m, (sx * hx, sy * hy, sz * hz))
                    u, v, _ = mu.project(fr["c2w"], fr["focal_length_mm"], W, H, p)
                    pts.append((u - 0.5, v - 0.5))  # to pixel-index coordinates
        hull = cv2.convexHull(np.array(pts, dtype=np.float32))
        predicted = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(predicted, np.rint(hull * 16).astype(np.int32), 1, lineType=cv2.LINE_8, shift=4)
        code = pp.read_depth_png(out / "depth" / pp.frame_name(fr["frame"]))
        rendered = (code != pp.DEPTH_SKY).astype(np.uint8)
        _n, labels, stats, _ = cv2.connectedComponentsWithStats(rendered, connectivity=8)
        big = 1 + int(np.argmax(stats[1:, 4]))
        rendered = (labels == big).astype(np.uint8)
        band = cv2.dilate(predicted, np.ones((3, 3), np.uint8)) - cv2.erode(
            predicted, np.ones((3, 3), np.uint8)
        )
        diff = (rendered ^ predicted).astype(bool)
        assert not (diff & ~band.astype(bool)).any(), (
            "rendered box differs from canonical silhouette by > 1 px"
        )
        inter = (rendered & predicted).sum()
        assert inter / (rendered | predicted).sum() > 0.97


# ---------------------------------------------------------------- FR-PAS-01 determinism
@requires_blender
def test_determinism(tmp_path: Path) -> None:
    scene = SceneGraph.model_validate(MARKER_SCENE)
    outs = []
    for i in range(2):
        out = tmp_path / f"run{i}"
        runner.render_passes(scene, "shot_1", out, resolution=(320, 180), frame_step=24)
        outs.append(out)
    files = sorted(p.relative_to(outs[0]) for p in outs[0].rglob("*.png"))
    assert len(files) == 4 * 3
    worst = 0
    for rel in files:
        a = _imread(outs[0] / rel).astype(np.int64)
        b = _imread(outs[1] / rel).astype(np.int64)
        worst = max(worst, int(np.abs(a - b).max()))
    assert worst <= 1, f"max difference {worst} LSB"
    assert (outs[0] / "camera.json").read_bytes() == (outs[1] / "camera.json").read_bytes()


# ---------------------------------------------------------------- process handling
@requires_blender
def test_cancel_stops_blender(tmp_path: Path) -> None:
    scene = SceneGraph.model_validate(MARKER_SCENE)
    cancel = threading.Event()
    seen: list[str] = []

    def progress(frac: float, msg: str) -> None:
        seen.append(msg)
        if msg.startswith("render"):
            cancel.set()

    out = tmp_path / "shot_1"
    with pytest.raises(runner.PassesCancelledError):
        runner.render_passes(scene, "shot_1", out, resolution=(320, 180), progress=progress, cancel=cancel)
    assert not out.exists() and list(tmp_path.iterdir()) == []


@requires_blender
def test_replaces_existing_output_and_subset(tmp_path: Path) -> None:
    scene = SceneGraph.model_validate(MARKER_SCENE)
    out = tmp_path / "shot_1"
    (out / "depth").mkdir(parents=True)
    (out / "depth" / "stale.png").write_bytes(b"x")
    res = runner.render_passes(scene, "shot_1", out, passes=("edge",), resolution=(160, 90), frame_step=48)
    assert sorted(p.name for p in out.iterdir()) == ["camera.json", "edge"]
    assert res.passes == ["edge"] and len(list((out / "edge").iterdir())) == 2
    shutil.rmtree(out)
