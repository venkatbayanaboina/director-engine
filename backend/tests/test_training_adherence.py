"""P7 adherence LoRA: pair building (payload/looks, real Blender render when installed), Wan dry run, ΔCLS."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402
from pydantic import ValidationError  # noqa: E402
from training.adherence_lora.make_pairs import (  # noqa: E402
    frame_step_for,
    looks_for,
    make_pair,
    material_family,
)
from training.adherence_lora.train_wan_lora import (  # noqa: E402
    WanLoraConfig,
    delta_cls,
    dry_run,
    flow_matching_target,
    load_pairs,
    shifted_timestep,
)
from training.procedural import ProcScene, Rejected, generate  # noqa: E402

from app.blender import runner  # noqa: E402


def _scene(start: int = 0) -> ProcScene:
    s = start
    while True:
        try:
            return generate(s)
        except Rejected:
            s += 1


def test_material_family() -> None:
    assert material_family("vehicle.car", "glossy paint") == "paint"
    assert material_family("furniture.table", "") == "wood"
    assert material_family("furniture.sofa", "grey fabric") == "fabric"
    assert material_family("prop.misc", "") == "default"


def test_looks_cover_every_payload_object() -> None:
    sc = _scene()
    shot = sc.scene.shots[0].id
    step = frame_step_for(sc.scene, shot, 9)
    payload, _cam, _w = runner.build_payload(
        sc.scene, shot, passes=("clay",), resolution=(64, 36), frame_step=step
    )
    assert 8 <= len(payload["frames"]) <= 10
    looks = looks_for(sc.scene, payload)
    assert set(looks["objects"]) == {o["id"] for o in payload["objects"]}
    assert all(len(v["color_linear"]) == 3 for v in looks["objects"].values())
    assert len(looks["sky"]["top_linear"]) == 3


def test_delta_cls_and_flow_math() -> None:
    base = {"a": 60.0, "b": 72.0, "c": 80.0, "d": 65.0}
    lora = {"a": 66.0, "b": 75.0, "c": 83.0, "d": 70.0, "extra": 99.0}
    r = delta_cls(base, lora, n_boot=2000)
    assert r["n"] == 4 and r["delta_mean"] == pytest.approx(4.25)
    assert r["ci95"][0] > 0 and r["ship"] is True
    worse = delta_cls(base, {k: v - 5 for k, v in base.items()}, n_boot=500)
    assert worse["ship"] is False
    xt, v = flow_matching_target(2.0, 1.0, 0.25)
    assert xt == pytest.approx(1.75) and v == pytest.approx(-1.0)
    assert shifted_timestep(0.5, 1.0) == pytest.approx(0.5) and shifted_timestep(0.5, 5.0) > 0.5


def _fake_pair(root: Path, pid: str, frames: list[str]) -> None:
    d = root / pid
    for sub in ("target", "passes/depth", "passes/edge"):
        (d / sub).mkdir(parents=True)
        for f in frames:
            (d / sub / f).write_bytes(b"png")
    pair = {"id": pid, "prompt": "x", "frames": frames, "passes": ["depth", "edge"]}
    (d / "pair.json").write_text(json.dumps(pair), encoding="utf-8")


def test_wan_dry_run(tmp_path: Path) -> None:
    _fake_pair(tmp_path, "pair_000001", ["frame_0001.png", "frame_0016.png"])
    _fake_pair(tmp_path, "pair_000002", ["frame_0001.png"])
    cfg = WanLoraConfig(pairs_dir=str(tmp_path), output_dir=str(tmp_path / "out"))
    plan = dry_run(cfg)
    assert plan["status"] == "NOT YET RUN" and plan["pairs"] == 2 and plan["frames"] == 3
    assert plan["cost_estimate"]["usd_high"] > plan["cost_estimate"]["usd_low"] > 0
    (tmp_path / "pair_000002" / "passes" / "depth" / "frame_0001.png").unlink()
    with pytest.raises(FileNotFoundError):
        load_pairs(tmp_path)
    with pytest.raises(ValidationError):
        WanLoraConfig(pairs_dir="x", output_dir="y", base_model="Lightricks/LTX-2")


requires_blender = pytest.mark.skipif(
    shutil.which("blender") is None and not Path("/Applications/Blender.app/Contents/MacOS/Blender").exists(),
    reason="Blender is not installed",
)


@pytest.mark.blender
@requires_blender
def test_make_pair_real_blender(tmp_path: Path) -> None:
    sc = _scene()
    pair = make_pair(sc, tmp_path, resolution=(96, 54), frames=3)
    d = tmp_path / pair["id"]
    assert len(pair["frames"]) == 3
    for name in pair["frames"]:
        assert (d / "target" / name).stat().st_size > 0
        for p in pair["passes"]:
            assert (d / "passes" / p / name).is_file()
    assert pair["camera_max_abs_error"] < 1e-4
    assert load_pairs(tmp_path)[0]["id"] == pair["id"]
