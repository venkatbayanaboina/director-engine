"""FR-PAS-08 golden alignment: browser/canonical camera vs Blender render on 5 reference scenes.

For every marker and golden frame, the canonical projection (`mathutil.project`, which the
frontend TS port reproduces exactly through the shared golden vectors) is compared with the
marker's centroid measured in the Blender depth pass at 1280×720. Limit: 2 px.
Set DE_WRITE_GOLDEN_RESULTS=1 to refresh tests/golden/blender/alignment_results.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from app.blender import passes as pp
from app.blender import runner
from app.scene import camera as cam
from app.scene import mathutil as mu
from app.schemas.scene import SceneGraph
from tests.test_blender_render import blobs, match_markers, requires_blender

GOLDEN = Path(__file__).parent / "golden" / "blender"
SCENES = sorted(GOLDEN.glob("g*.json"))
LIMIT_PX = 2.0
RESULTS: dict[str, dict[str, float]] = {}


def test_five_reference_scenes() -> None:
    assert len(SCENES) == 5
    focals: set[float] = set()
    for path in SCENES:
        scene = SceneGraph.model_validate(json.loads(path.read_text(encoding="utf-8")))
        assert scene.render.resolution == [1280, 720]
        focals.update(k.focal_length_mm for k in scene.shots[0].keyframes)
    assert min(focals) <= 18 and max(focals) >= 85
    assert sum(p.stat().st_size for p in GOLDEN.rglob("*")) < 2_000_000


@pytest.mark.blender
@requires_blender
@pytest.mark.parametrize("path", SCENES, ids=[p.stem for p in SCENES])
def test_golden_alignment(path: Path, tmp_path: Path) -> None:
    scene = SceneGraph.model_validate(json.loads(path.read_text(encoding="utf-8")))
    out = tmp_path / "shot_1"
    res = runner.render_passes(scene, "shot_1", out, passes=("depth",), frame_step=24)
    assert res.camera_max_abs_error < runner.CAMERA_TOLERANCE
    if path.stem == "g5_flythrough_nested":  # non-uniform parent scale x child rotation = shear
        assert any("shear" in w for w in res.warnings), res.warnings
    doc = json.loads((out / "camera.json").read_text(encoding="utf-8"))
    assert [f["frame"] for f in doc["frames"]] == [0, 24, 48]
    errors: list[float] = []
    for fr in doc["frames"]:
        code = pp.read_depth_png(out / "depth" / pp.frame_name(fr["frame"]))
        expected = {}
        for o in scene.objects:
            if o.visible and o.id.startswith("m"):
                c = cam.object_world_center(scene, o)
                u, v, _ = mu.project(fr["c2w"], fr["focal_length_mm"], 1280, 720, c)
                expected[o.id] = (u, v)
        errors.extend(match_markers(blobs(code), expected).values())
    worst = max(errors)
    RESULTS[path.stem] = {
        "max_px": round(worst, 4),
        "mean_px": round(sum(errors) / len(errors), 4),
        "samples": len(errors),
        "camera_max_abs_error": res.camera_max_abs_error,
    }
    if os.environ.get("DE_WRITE_GOLDEN_RESULTS") == "1":
        target = GOLDEN / "alignment_results.json"
        prior = json.loads(target.read_text(encoding="utf-8")) if target.is_file() else {}
        prior.setdefault("scenes", {}).update({path.stem: RESULTS[path.stem]})
        prior.update(
            {
                "requirement": "FR-PAS-08",
                "limit_px": LIMIT_PX,
                "resolution": [1280, 720],
                "frames": [0, 24, 48],
                "blender_version": res.blender_version,
                "compiler_version": res.compiler_version,
            }
        )
        target.write_text(json.dumps(prior, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    assert worst <= LIMIT_PX, f"{path.stem}: max reprojection error {worst:.3f} px"
