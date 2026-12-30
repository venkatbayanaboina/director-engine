"""Q7 benchmark harness: the prompt set, the runner script (fake executor, mock LLM) and the GPU guard."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from app.blender import runner as blender_runner
from app.scene.planner import PRESETS

BACKEND = Path(__file__).resolve().parents[1]
SCRIPT = BACKEND / "scripts" / "run_benchmark.py"
EXPECTED_IDS = {
    "city_day",
    "room_interior",
    "forest_golden",
    "space_planet",
    "product_closeup",
    "night_rain",
    "crowd_scatter",
    "moving_vehicle",
}


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_benchmark", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_benchmark"] = mod
    spec.loader.exec_module(mod)
    return mod


bench = _load_script()


def _have_blender() -> bool:
    try:
        blender_runner.find_blender()
    except blender_runner.BlenderNotFoundError:
        return False
    return True


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str) -> tuple[int, Path]:
    monkeypatch.setenv("DE_VIDEO_EXECUTOR", "fake")  # restored after the test (the script sets it)
    root = tmp_path / "benchmarks"
    code = bench.main(
        ["--llm", "mock", "--executor", "fake", "--round", "t", "--workspace", str(root), *extra]
    )
    return code, root / "t"


def _check_round(round_dir: Path, pid: str, *, baseline: bool) -> dict[str, Any]:
    rec: dict[str, Any] = json.loads((round_dir / pid / "result.json").read_text(encoding="utf-8"))
    assert rec["ok"], rec["error"]
    out = round_dir / pid
    for name in ("scene.json", "prompt.txt", "passes_preview.mp4", "pipeline.mp4", "validation.json"):
        assert (out / name).is_file(), name
    assert json.loads((out / "scene.json").read_text())["shots"][0]["id"] == rec["shot_id"]
    assert len(rec["pipeline"]["frames"]) == 3
    assert all((out / f).is_file() for f in rec["pipeline"]["frames"])
    assert rec["pass_thumbs"] and all((out / p).is_file() for p in rec["pass_thumbs"].values())
    cl = rec["pipeline"]["camera_lock"]
    assert cl is not None and 0.0 <= cl["score"] <= 100.0
    if baseline:
        assert rec["baseline"] is not None and (out / "baseline.mp4").is_file()
        assert rec["baseline"]["prompt"] == rec["plain_prompt"]
    else:
        assert rec["baseline"] is None and rec["baseline_note"]
    sheet = (round_dir / "index.html").read_text(encoding="utf-8")
    assert f'id="{pid}"' in sheet and "localStorage" in sheet
    assert f"{pid}/frames/pipeline_middle.jpg" in sheet and "Camera Lock" in sheet
    summary = json.loads((round_dir / "summary.json").read_text())
    assert [r["id"] for r in summary["results"]] == [pid]
    return rec


# ---------------------------------------------------------------- prompt set
def test_prompts_json_is_valid() -> None:
    data = bench.load_prompts()
    items = data["prompts"]
    assert {p["id"] for p in items} == EXPECTED_IDS and len(items) == 8
    assert data["duration_s"] == 5.0
    for p in items:
        assert p["title"].strip() and p["prompt"].strip()
        assert p["camera"] in PRESETS
        # the baseline prompt is a richer, self-contained description of the same shot
        assert p["plain_prompt"] != p["prompt"] and len(p["plain_prompt"]) >= 200
        assert len(p["prompt"]) <= 1000 and len(p["plain_prompt"]) <= 1000


def test_load_prompts_rejects_bad_sets(tmp_path: Path) -> None:
    bad = tmp_path / "p.json"
    bad.write_text(json.dumps({"prompts": [{"id": "a", "title": "A", "prompt": "x"}, {"id": "a"}]}))
    with pytest.raises(ValueError) as exc:
        bench.load_prompts(bad)
    msg = str(exc.value)
    assert "plain_prompt" in msg and "duplicate id 'a'" in msg
    data = bench.load_prompts()
    assert [p["id"] for p in bench.select_prompts(data, ["night_rain,city_day"])] == [
        "city_day",
        "night_rain",
    ]
    with pytest.raises(ValueError, match="unknown prompt id"):
        bench.select_prompts(data, ["nope"])


# ---------------------------------------------------------------- GPU guard
def test_gpu_without_yes_refuses_and_renders_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("must not render")

    monkeypatch.setattr(bench.Bench, "run", boom)
    root = tmp_path / "benchmarks"
    code = bench.main(["--gpu", "--round", "g", "--workspace", str(root)])
    assert code == 2
    out = capsys.readouterr()
    assert "$18.72" in out.out  # 8 prompts x (pipeline + baseline) x $1.17 at 720p
    assert "--yes" in out.err
    assert not root.exists()
    code = bench.main(["--gpu", "--tier", "draft", "--only", "city_day", "--workspace", str(root)])
    assert code == 2 and "$1.00" in capsys.readouterr().out and not root.exists()


def test_cost_estimate() -> None:
    assert bench.estimate_gpu_cost(8, "standard", True) == 18.72
    assert bench.estimate_gpu_cost(8, "draft", False) == 4.0


# ---------------------------------------------------------------- baseline backend
def test_no_control_backend_sets_conditioning_scale_zero() -> None:
    from app.video.base import RenderParams, ShotInputs

    seen: dict[str, Any] = {}

    class Inner:
        name = "inner"

        def capabilities(self) -> str:
            return "caps"

        def render(
            self, inputs: Any, params: RenderParams, out_dir: Path, cb: Any, cancel: threading.Event | None
        ) -> str:
            seen["scale"] = params.conditioning_scale
            seen["prompt"] = inputs.prompt
            return "result"

    factory = bench.benchmark_backend_factory(
        lambda name: Inner() if name == "wan22_vace" else None, {"city_day": "plain text"}
    )
    name = bench.baseline_backend_name("wan22_vace", "city_day")
    plain = factory(name)
    assert plain.name == name == "wan22_vace+plain:city_day" and plain.capabilities() == "caps"
    inputs = ShotInputs(
        pass_dir=Path("."), camera_path=Path("c.json"), prompt="pipeline", template_version="t"
    )
    assert plain.render(inputs, RenderParams(conditioning_scale=1.0), Path("."), None, None) == "result"
    assert seen == {"scale": 0.0, "prompt": "plain text"}
    assert isinstance(factory("wan22_vace"), Inner)


# ---------------------------------------------------------------- end to end
def test_end_to_end_one_prompt_fake_passes_with_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fast path (ray-cast passes instead of Blender) that also exercises the baseline render."""
    code, round_dir = _run(
        tmp_path, monkeypatch, "--only", "city_day", "--fake-blender", "--baseline", "--duration", "2"
    )
    assert code == 0
    _check_round(round_dir, "city_day", baseline=True)


@pytest.mark.slow
@pytest.mark.blender
@pytest.mark.skipif(not _have_blender(), reason="Blender is not installed")
def test_end_to_end_one_prompt_with_blender(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code, round_dir = _run(tmp_path, monkeypatch, "--only", "product_closeup", "--duration", "2")
    assert code == 0
    rec = _check_round(round_dir, "product_closeup", baseline=False)
    assert rec["passes"]["frame_count"] == 49 and rec["llm"] == "mock"
