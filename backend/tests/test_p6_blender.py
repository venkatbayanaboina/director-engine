"""P6 Blender tests (`-m blender`): library .glb meshes are compiled with the browser's fit rule, and the
segmentation pass (FR-PAS-09) is flat, exact and unique per object."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.assets import library
from app.blender import passes as pp
from app.blender import runner
from app.scene import camera as cam
from app.schemas.scene import SceneGraph
from tests.test_blender_render import (
    _have_blender,
    box,
    load_camera,
    project_with_camera_json,
    scene_doc,
    static_keys,
)

pytestmark = pytest.mark.blender

CAR = "lib_car_sedan"


def _scene() -> dict[str, Any]:
    car = {
        "id": "car",
        "name": "sedan",
        "category": "vehicle.car",
        "asset": {"kind": "library", "asset_id": CAR},
        "position": [-0.6, 0.75, -6.0],
        "rotation_deg": [0, 35, 0],
        "dimensions": [2.0, 1.5, 4.6],  # differs from the native size: exercises per-axis fitting
        "support": "flying",
    }
    return scene_doc(
        [
            car,
            box("crate", [2.2, 0.5, -5.0], [1.0, 1.0, 1.0]),
            box("ball", [-2.6, 0.6, -4.5], [0.8, 0.8, 0.8], shape="sphere"),
        ],
        static_keys([0.0, 2.0, 2.0], [0.0, 0.7, -5.5], focal=30.0),
    )


@pytest.fixture(scope="module")
def seg_render(tmp_path_factory: pytest.TempPathFactory) -> tuple[SceneGraph, Path, runner.PassSetResult]:
    if not _have_blender():
        pytest.skip("Blender is not installed")
    scene = SceneGraph.model_validate(_scene())
    out = tmp_path_factory.mktemp("seg") / "shot_1"
    res = runner.render_passes(scene, "shot_1", out, passes=["depth", "seg"], frame_step=48)
    return scene, out, res


def _bbox(mask: np.ndarray[Any, Any]) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _projected_bbox(fr: dict[str, Any], pts: np.ndarray[Any, Any]) -> tuple[float, float, float, float]:
    uv = np.array([project_with_camera_json(fr, tuple(p))[:2] for p in pts])
    return float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max())


def _world_points(scene: SceneGraph, oid: str, local: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    obj = scene.object(oid)
    assert obj is not None
    m = np.array(cam.object_world_matrix(scene, obj))
    out: np.ndarray[Any, Any] = (m[:3, :3] @ local.T).T + m[:3, 3]
    return out


def test_seg_pass_exact_unique_colors(seg_render: tuple[SceneGraph, Path, runner.PassSetResult]) -> None:
    _, out, res = seg_render
    assert "seg" in res.passes and res.compiler_version == "bpy-2"
    doc = load_camera(out)
    palette = doc["segmentation"]
    assert set(palette) == {"car", "crate", "ball"} and len(set(palette.values())) == 3
    for fr in doc["frames"]:
        seg = pp.read_seg_png(out / "seg" / pp.frame_name(int(fr["frame"])))
        colors = {tuple(c) for c in seg.reshape(-1, 3).tolist()}
        allowed = {tuple(int(c[i : i + 2], 16) for i in (1, 3, 5)) for c in palette.values()} | {(0, 0, 0)}
        assert colors <= allowed, colors - allowed  # flat emission, no anti-aliasing
        assert colors == allowed  # every object is on screen


def test_seg_masks_match_projected_geometry(
    seg_render: tuple[SceneGraph, Path, runner.PassSetResult],
) -> None:
    scene, out, _ = seg_render
    doc = load_camera(out)
    palette = doc["segmentation"]
    car_obj = scene.object("car")
    assert car_obj is not None
    car_verts, _ = runner.asset_mesh(library.glb_path(CAR), car_obj.dimensions)
    corners = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
    local = {
        "car": np.asarray(car_verts, dtype=np.float64),  # the library mesh, fitted like the browser
        "crate": corners * 1.0,
    }
    for fr in doc["frames"]:
        seg = pp.read_seg_png(out / "seg" / pp.frame_name(int(fr["frame"])))
        for oid, pts in local.items():
            rgb = [int(palette[oid][i : i + 2], 16) for i in (1, 3, 5)]
            mask = np.all(seg == rgb, axis=-1)
            got = _bbox(mask)
            want = _projected_bbox(fr, _world_points(scene, oid, pts))
            err = max(abs(a - b) for a, b in zip(got, want, strict=True))
            assert err <= 2.0, (oid, got, want)
    # the car's fitted mesh spans exactly the object's dimensions
    v = np.asarray(car_verts)
    assert np.allclose(v.max(axis=0) - v.min(axis=0), car_obj.dimensions, atol=1e-4)
