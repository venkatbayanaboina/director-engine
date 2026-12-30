"""Q6 fix (f0-1): look drafts leave out objects the first frame does not show; Q5 fix: Wan videos
without the Lightning LoRA get at least 20 steps."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.media.passes import PassSet, frame_filename, write_rgb_png
from app.schemas.scene import SceneGraph
from app.video.backends.wan_vace import MIN_UNDISTILLED_VIDEO_STEPS, WanVaceBackend
from app.video.base import RenderParams
from app.video.first_frame import draft_negative_prompt, first_frame_view
from tests.test_motion import _data, _obj
from tests.test_video_helpers import write_synthetic_pass_set

COLORS = {"car_1": "#cf6367", "car_2": "#2c2cc2", "building_1": "#917bb5", "lamp_1": "#d9b528"}


def _scene() -> SceneGraph:
    objs = [
        _obj("car_1", name="red car", category="vehicle.car", position=[-4.0, 0.7, 0.0]),
        _obj("car_2", name="blue car", category="vehicle.car", position=[4.0, 0.7, 0.0]),
        _obj("building_1", name="building", category="structure.building", position=[0.0, 0.5, -8.0]),
        _obj("lamp_1", name="streetlamp", category="prop.streetlamp", position=[2.0, 0.5, -3.0]),
    ]
    return SceneGraph.model_validate(_data(objs, []))


def _pass_set(tmp_path: Path, *, car1_from: int, car2_in_view: bool) -> Path:
    """Seg pass: building always in view; car_1 from frame ``car1_from``; car_2 at frame 0 or
    never; lamp_1 never in view."""
    pass_dir, _ = write_synthetic_pass_set(tmp_path, duration_s=2.0, fps=12, width=64, height=36)
    cam = json.loads((pass_dir / "camera.json").read_text())
    cam["segmentation"] = COLORS
    (pass_dir / "camera.json").write_text(json.dumps(cam))
    (pass_dir / "seg").mkdir(exist_ok=True)
    rgb = {k: [int(v[i : i + 2], 16) for i in (1, 3, 5)] for k, v in COLORS.items()}
    for i in range(cam["frame_count"]):
        seg = np.zeros((36, 64, 3), np.uint8)
        seg[:12] = rgb["building_1"]
        if i >= car1_from:
            seg[20:30, 5:20] = rgb["car_1"]
        if car2_in_view:
            seg[20:30, 40:55] = rgb["car_2"]
        write_rgb_png(pass_dir / "seg" / frame_filename(i), seg)
    return pass_dir


def test_first_frame_lists_what_enters_later(tmp_path: Path) -> None:
    view = first_frame_view(PassSet(_pass_set(tmp_path, car1_from=10, car2_in_view=False)), _scene())
    assert view is not None and view["version"] == "f0-1"
    assert [o["id"] for o in view["visible"]] == ["building_1"]
    hidden = {o["id"]: o["enters_later"] for o in view["not_in_view"]}
    assert hidden == {"car_1": True, "car_2": False, "lamp_1": False}
    assert view["negative_terms"] == ["red car", "car", "blue car", "streetlamp"]
    neg = draft_negative_prompt("blurry", view)
    assert neg == "blurry, red car, car, blue car, streetlamp"


def test_visible_category_is_not_negated(tmp_path: Path) -> None:
    # car_2 is in view: "car" must not go in the negative prompt, only the hidden car's own name
    view = first_frame_view(PassSet(_pass_set(tmp_path, car1_from=10, car2_in_view=True)), _scene())
    assert view is not None
    assert {o["id"] for o in view["visible"]} == {"building_1", "car_2"}
    assert "car" not in view["negative_terms"] and "red car" in view["negative_terms"]


def test_no_seg_pass_means_no_check(tmp_path: Path) -> None:
    pass_dir, _ = write_synthetic_pass_set(tmp_path, duration_s=2.0, fps=12, width=64, height=36)
    assert first_frame_view(PassSet(pass_dir), _scene()) is None
    assert draft_negative_prompt("blurry", None) == "blurry"


def test_wan_video_step_floor_without_lightning() -> None:
    be = WanVaceBackend(base="wan21")
    assert MIN_UNDISTILLED_VIDEO_STEPS == 20
    assert be.video_params(RenderParams(tier="draft", steps=10)).steps == 20  # no LoRA, too few
    assert be.video_params(RenderParams(tier="draft", steps=30)).steps == 30
    assert be.video_params(RenderParams(tier="draft")).steps is None  # 4-step Lightning default
    assert be.video_params(RenderParams(tier="draft", steps=6)).steps == 6  # Lightning path
    assert be.video_params(RenderParams(tier="high")).steps is None  # high default is 20
