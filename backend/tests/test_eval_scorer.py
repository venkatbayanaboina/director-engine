"""Unit tests for eval/scorer.py metric functions, on hand-made scenes (no LLM pipeline)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from app.schemas.report import Fix, ValidationReport
from app.schemas.scene import SceneGraph

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sc = _load("de_eval_scorer", ROOT / "eval" / "scorer.py")


def obj(
    oid: str, cat: str, pos: list[float], dims: list[float], name: str | None = None, **kw: Any
) -> dict[str, Any]:
    return {
        "id": oid,
        "name": name or oid,
        "category": cat,
        "asset": {"kind": "primitive", "shape": "box"},
        "position": pos,
        "dimensions": dims,
        **kw,
    }


def scene(
    objects: list[dict[str, Any]],
    cam_pos: list[float],
    look: list[float],
    *,
    focus: str,
    focal: float = 35.0,
    end_pos: list[float] | None = None,
    **env: Any,
) -> SceneGraph:
    return SceneGraph.model_validate(
        {
            "objects": objects,
            "environment": env or {},
            "shots": [
                {
                    "id": "shot_1",
                    "order": 1,
                    "duration_s": 5,
                    "preset": "static",
                    "focus_target": focus,
                    "keyframes": [
                        {"t": 0, "position": cam_pos, "look_at": look, "focal_length_mm": focal},
                        {"t": 5, "position": end_pos or cam_pos, "look_at": look, "focal_length_mm": focal},
                    ],
                }
            ],
        }
    )


CAR = obj("car_1", "vehicle.car", [0, 0.7, 0], [1.8, 1.4, 4.5], "red sedan")


# ---------------------------------------------------------------- utilities
def test_percentile_linear() -> None:
    assert sc.percentile([], 50) is None
    assert sc.percentile([5.0], 95) == 5.0
    assert sc.percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert sc.percentile(list(range(1, 101)), 95) == pytest.approx(95.05)
    assert sc.percentile([10, 0], 0) == 0


@pytest.mark.parametrize(
    ("hex_", "family"),
    [
        ("#d11f2a", "red"),
        ("#1f6f3f", "green"),
        ("#2a62b5", "blue"),
        ("#f2c12e", "yellow"),
        ("#e8641c", "orange"),
        ("#ffffff", "white"),
        ("#101010", "black"),
        ("#808080", "gray"),
        ("#6e4b2f", "brown"),
        ("#7d3ca6", "purple"),
        ("#ff2fd6", "pink"),
    ],
)
def test_color_family(hex_: str, family: str) -> None:
    assert sc.color_family(hex_) == family


def test_tokens_and_head_noun() -> None:
    assert sc.head_noun("two street lamps") == "streetlamp"
    assert sc.head_noun("teacher's desk") == "desk"
    assert sc.tokens("Wooden Crates") == ["wooden", "crate"]


# ---------------------------------------------------------------- recall judge
def test_recall_counts_and_synonyms() -> None:
    s = scene(
        [
            CAR,
            obj("taxi_1", "vehicle.car", [5, 0.7, 0], [1.8, 1.4, 4.5], "yellow taxi"),
            obj("lamp_1", "light_fixture.lamp", [3, 2, 3], [0.3, 4, 0.3], "street lamp"),
            obj("guy_1", "character.person", [-3, 0.9, 0], [0.5, 1.8, 0.3], "pedestrian"),
        ],
        [0, 1.6, 12],
        [0, 0.7, 0],
        focus="car_1",
    )
    required = [
        {"name": "car", "category": "vehicle.car", "count": 3},  # only 2 cars
        {"name": "streetlamp", "category": "prop.streetlamp", "count": 1},  # matched by name synonym
        {"name": "man", "category": "character.person", "count": 1},
        {"name": "dog", "category": "character.animal", "count": 1},  # missing
    ]
    res = sc.HeuristicJudge().judge("p", required, s)
    assert res.judge == "judge-heuristic-1"
    assert (res.required, res.matched) == (6, 4)
    assert res.details[1]["matched"] == ["lamp_1"]
    assert res.recall == pytest.approx(4 / 6)


def test_recall_object_used_once() -> None:
    s = scene([CAR], [0, 1.6, 12], [0, 0.7, 0], focus="car_1")
    req = [
        {"name": "sedan", "category": "vehicle.car", "count": 1},
        {"name": "car", "category": "vehicle.car", "count": 1},
    ]
    assert sc.HeuristicJudge().judge("p", req, s).matched == 1


def test_llm_judge_hook_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        sc.LLMJudge(None).judge("p", [], scene([CAR], [0, 1.6, 12], [0, 0.7, 0], focus="car_1"))


# ---------------------------------------------------------------- framing
def test_framing_pass_front_view() -> None:
    s = scene([CAR], [0, 1.6, 9], [0, 0.7, 0], focus="car_1")
    fr = sc.framing_check(s)
    assert fr.ok, fr.first_failure()
    k = fr.shots["shot_1"][0]
    assert k.inside_frac == pytest.approx(1.0) and k.area_frac > 0.05


def test_framing_too_small_when_far() -> None:
    fr = sc.framing_check(scene([CAR], [0, 1.6, 60], [0, 0.7, 0], focus="car_1"))
    assert not fr.ok and "of the frame" in fr.first_failure()


def test_framing_target_mostly_outside_frame() -> None:
    fr = sc.framing_check(scene([CAR], [0, 1.6, 9], [6, 0.7, 0], focus="car_1"))
    assert not fr.ok and "inside the frame" in fr.first_failure()


def test_framing_target_behind_camera() -> None:
    fr = sc.framing_check(scene([CAR], [0, 1.6, 9], [0, 1.6, 20], focus="car_1"))
    assert not fr.ok and "behind the camera" in fr.first_failure()


def test_framing_occluded_center_ray_and_exclusions() -> None:
    wall = obj("wall_1", "structure.wall", [0, 1.5, 4], [6, 3, 0.2])
    fr = sc.framing_check(scene([CAR, wall], [0, 1.6, 9], [0, 0.7, 0], focus="car_1"))
    assert not fr.ok and "occluded by 'wall_1'" in fr.first_failure()
    ghost = {**wall, "solid": False}
    assert sc.framing_check(scene([CAR, ghost], [0, 1.6, 9], [0, 0.7, 0], focus="car_1")).ok
    room = obj("room_1", "structure.room", [0, 1.5, 0], [20, 3, 30])
    room["asset"] = {"kind": "primitive", "shape": "room_shell"}
    assert sc.framing_check(scene([CAR, room], [0, 1.6, 9], [0, 0.7, 0], focus="car_1")).ok


def test_framing_checks_every_keyframe() -> None:
    s = scene([CAR], [0, 1.6, 9], [0, 0.7, 0], focus="car_1", end_pos=[0, 1.6, 80])
    fr = sc.framing_check(s)
    assert fr.shots["shot_1"][0].ok and not fr.shots["shot_1"][1].ok and not fr.ok


def test_segment_hits_aabb() -> None:
    assert sc.segment_hits_aabb((0, 0, -5), (0, 0, 5), (-1, -1, -1), (1, 1, 1))
    assert not sc.segment_hits_aabb((0, 0, -5), (0, 0, -2), (-1, -1, -1), (1, 1, 1))
    assert not sc.segment_hits_aabb((3, 0, -5), (3, 0, 5), (-1, -1, -1), (1, 1, 1))


def test_env_expectations() -> None:
    s = scene([CAR], [0, 1.6, 9], [0, 0.7, 0], focus="car_1", time_of_day="night", weather="rain")
    assert sc.env_expectations({"time_of_day": "night", "weather": ["rain", "snow"], "preset": "static"}, s)[
        :2
    ] == (3, 3)
    sat, tot, fails = sc.env_expectations({"weather": "fog"}, s)
    assert (sat, tot) == (0, 1) and "weather" in fails[0]


# ---------------------------------------------------------------- EV-2 checks
LAMP = obj("lamp_1", "prop.streetlamp", [4, 2.25, -3], [0.25, 4.5, 0.25], "streetlamp")


def base() -> SceneGraph:
    return scene([CAR, LAMP], [0, 1.6, 9], [0, 0.7, 0], focus="car_1")


def edited(**changes: Any) -> SceneGraph:
    d = base().model_dump(mode="json")
    for oid, fields in changes.items():
        for o in d["objects"]:
            if o["id"] == oid:
                o.update(fields)
    return SceneGraph.model_validate(d)


MOVE_LEFT = {
    "ops_kinds": ["update"],
    "targets": [{"ref": "car", "category": "vehicle.car"}],
    "checks": [
        {"type": "delta", "id_ref": "car", "field": "position", "axis": 0, "sign": -1, "min_abs": 1.0}
    ],
}


def test_edit_move_correct() -> None:
    ev = sc.evaluate_edit(MOVE_LEFT, base(), edited(car_1={"position": [-2, 0.7, 0]}), ValidationReport())
    assert ev.ok and ev.refs["car"] == ["car_1"]


def test_edit_wrong_direction_fails() -> None:
    ev = sc.evaluate_edit(MOVE_LEFT, base(), edited(car_1={"position": [2, 0.7, 0]}), ValidationReport())
    assert not ev.ok and not ev.checks[0].ok


def test_edit_side_effect_fails_unless_validator_fix() -> None:
    after = edited(car_1={"position": [-2, 0.7, 0]}, lamp_1={"position": [5, 2.25, -3]})
    ev = sc.evaluate_edit(MOVE_LEFT, base(), after, ValidationReport())
    assert ev.checks_ok and not ev.ok and "lamp_1" in ev.violations[0]
    report = ValidationReport(fixes=[Fix(rule="V4", id="lamp_1", field="position")])
    assert sc.evaluate_edit(MOVE_LEFT, base(), after, report).ok


def test_edit_add_count_and_near() -> None:
    d = base().model_dump(mode="json")
    d["objects"].append(obj("barrel_1", "prop.barrel", [1.5, 0.45, 1], [0.6, 0.9, 0.6], "barrel"))
    after = SceneGraph.model_validate(d)
    expect = {
        "ops_kinds": ["add"],
        "targets": [
            {"ref": "barrel", "category": "prop.barrel", "new": True},
            {"ref": "car", "category": "vehicle.car", "role": "anchor"},
        ],
        "checks": [
            {"type": "count_delta", "category": "prop.barrel", "name": "barrel", "delta": 1},
            {"type": "near", "id_ref": "barrel", "to_ref": "car", "max_dist": 4.0},
        ],
    }
    ev = sc.evaluate_edit(expect, base(), after, ValidationReport())
    assert ev.ok, (ev.checks, ev.violations)


def test_edit_remove_absent() -> None:
    d = base().model_dump(mode="json")
    d["objects"] = [o for o in d["objects"] if o["id"] != "lamp_1"]
    after = SceneGraph.model_validate(d)
    expect = {
        "targets": [{"ref": "lamp", "category": "prop.streetlamp"}],
        "checks": [
            {"type": "absent", "id_ref": "lamp"},
            {"type": "count_delta", "category": "prop.streetlamp", "delta": -1},
        ],
    }
    assert sc.evaluate_edit(expect, base(), after, ValidationReport()).ok


def test_edit_env_and_shot_checks() -> None:
    d = base().model_dump(mode="json")
    d["environment"]["weather"] = "fog"
    after = SceneGraph.model_validate(d)
    expect = {
        "ops_kinds": ["set_environment"],
        "targets": [],
        "checks": [{"type": "env", "field": "weather", "value": "fog"}],
    }
    assert sc.evaluate_edit(expect, base(), after, ValidationReport()).ok
    # an environment change is a violation for an object edit
    assert not sc.evaluate_edit(MOVE_LEFT, base(), after, ValidationReport()).ok
    d2 = base().model_dump(mode="json")
    d2["shots"][0]["duration_s"] = 3.0
    d2["shots"][0]["keyframes"][-1]["t"] = 3.0
    d2["shots"][0]["focus_target"] = "lamp_1"
    after2 = SceneGraph.model_validate(d2)
    expect2 = {
        "targets": [{"ref": "lamp", "category": "prop.streetlamp", "role": "anchor"}],
        "checks": [
            {"type": "duration_change", "sign": -1},
            {"type": "shot", "field": "duration_s", "value": 3.0},
            {"type": "shot_focus", "id_ref": "lamp"},
        ],
    }
    assert sc.evaluate_edit(expect2, base(), after2, ValidationReport()).ok


def test_edit_zoom_color_size_field_support() -> None:
    d = base().model_dump(mode="json")
    for k in d["shots"][0]["keyframes"]:
        k["focal_length_mm"] = 50.0
    d["objects"][0].update(color="#cc1111", scale=[2, 2, 2], locked=True)
    after = SceneGraph.model_validate(d)
    refs = {"car": ["car_1"]}
    q: dict[str, str] = {}
    for check in (
        {"type": "zoom", "sign": 1},
        {"type": "focal_change", "sign": 1},
        {"type": "focal", "value": 50, "tol": 1},
        {"type": "color", "id_ref": "car", "hue": "red"},
        {"type": "size", "id_ref": "car", "sign": 1, "min_ratio": 1.9},
        {"type": "size", "id_ref": "car", "sign": 1, "min_ratio": 1.9, "axis": 1},
        {"type": "field", "id_ref": "car", "field": "locked", "value": True},
    ):
        assert sc.evaluate_check(check, base(), after, refs, q).ok, check
    assert not sc.evaluate_check({"type": "zoom", "sign": -1}, base(), after, refs, q).ok
    bottle = obj(
        "bottle_1", "prop.bottle", [0, 1.55, 0], [0.08, 0.3, 0.08], support="on_object", supported_by="car_1"
    )
    d3 = base().model_dump(mode="json")
    d3["objects"].append(bottle)
    after3 = SceneGraph.model_validate(d3)
    res = sc.evaluate_check(
        {"type": "support", "id_ref": "b", "on_ref": "car"},
        base(),
        after3,
        {"b": ["bottle_1"], "car": ["car_1"]},
        q,
    )
    assert res.ok


def test_resolve_ref_name_fallback_and_new() -> None:
    s = scene(
        [obj("van_1", "vehicle.car", [0, 1, 0], [2, 2, 5], "delivery van"), LAMP],
        [0, 1.6, 12],
        [0, 1, 0],
        focus="van_1",
    )
    assert sc.resolve_ref({"ref": "van", "category": "vehicle.truck"}, s) == ["van_1"]
    assert (
        sc.resolve_ref(
            {"ref": "lamp_new", "category": "prop.streetlamp", "new": True}, s, {"van_1", "lamp_1"}
        )
        == []
    )
    assert sc.resolve_ref({"ref": "lamp_new", "category": "prop.streetlamp", "new": True}, s, {"van_1"}) == [
        "lamp_1"
    ]


# ---------------------------------------------------------------- aggregation + reports
def test_aggregate_ev1_and_report_with_previous(tmp_path: Path) -> None:
    items = [
        {
            "id": "a",
            "json_valid": True,
            "spatial_valid": True,
            "prefix_spatial_valid": False,
            "recall_required": 2,
            "recall_matched": 2,
            "framing_ok": True,
            "env_satisfied": 1,
            "env_total": 1,
            "attempts": 1,
            "latency_ms": {"llm": 1000.0, "total": 1200.0},
        },
        {"id": "b", "json_valid": False, "recall_required_total": 2, "latency_ms": {"scorer_total": 50.0}},
    ]
    m = sc.aggregate_ev1(items)
    assert m["json_validity"] == 50.0 and m["object_recall"] == 50.0 and m["framing_pass_rate"] == 50.0
    assert m["ttfb_p50_s"] == pytest.approx(1.2)
    r1 = sc.build_report("ev1", "mock", items, m, None)
    r1["created_at"] = "2026-01-01T00:00:00"
    md1, js1 = sc.write_report(r1, tmp_path / "2026-01-01_ev1_mock.md")
    assert "No previous report" in md1.read_text()
    assert json.loads(js1.read_text())["dataset_version"] == sc.dataset_version()
    r2 = sc.build_report("ev1", "mock", items[:1], sc.aggregate_ev1(items[:1]), 1)
    md2, _ = sc.write_report(r2, tmp_path / "2026-01-02_ev1_mock.md")
    text = md2.read_text()
    assert "Previous run: 2026-01-01T00:00:00" in text and "| JSON validity | 100.00 %" in text
    assert "| 50.00 | 50.00 |" in text  # previous value and delta
    for header in ("Git commit", "Dataset", "Prompt version", "Metrics vs targets"):
        assert header in text


def test_aggregate_ev2() -> None:
    items = [
        {
            "id": "a",
            "ok": True,
            "patch_applied": True,
            "checks_ok": True,
            "untouched_ok": True,
            "ops_kind_match": True,
            "latency_ms": {"edit_total": 800.0},
        },
        {"id": "b", "ok": False, "stage": "apply_patch", "ops_kind_match": False},
    ]
    m = sc.aggregate_ev2(items)
    assert (
        m["edit_accuracy"] == 50.0
        and m["edit_patch_applied"] == 50.0
        and m["failures_by_stage"] == {"apply_patch": 1}
    )
    assert m["edit_latency_p95_s"] == pytest.approx(0.8)
    assert sc.meets("edit_accuracy", 50.0) == "FAIL" and sc.meets("edit_latency_p95_s", 0.8) == "PASS"


# ---------------------------------------------------------------- datasets
def test_datasets_are_consistent() -> None:
    from app.schemas.categories import is_known

    assert (ROOT / "eval" / "VERSION").read_text().strip() == "ev-1.0"
    ev1 = sc.load_jsonl(ROOT / "eval" / "ev1_prompts.jsonl")
    ev2 = sc.load_jsonl(ROOT / "eval" / "ev2_edits.jsonl")
    ev3 = sc.load_jsonl(ROOT / "eval" / "ev3_bakeoff.jsonl")
    assert (len(ev1), len(ev2), len(ev3)) == (100, 100, 20)
    assert len({r["id"] for r in ev1}) == 100 and len({r["id"] for r in ev2}) == 100
    assert sum(len(r["prompt"]) >= 300 for r in ev1) >= 5
    assert any("adversarial" in r["tags"] for r in ev1)
    for r in ev1:
        assert r["required_objects"] and all(
            is_known(o["category"]) and o["count"] >= 1 for o in r["required_objects"]
        )
    ids = {r["id"] for r in ev1}
    s = base()
    for r in ev2:
        assert r["ev1_id"] in ids
        refs = {t["ref"] for t in r["expect"]["targets"]}
        for c in r["expect"]["checks"]:
            assert all(c[k] in refs for k in ("id_ref", "to_ref", "on_ref") if k in c), r["id"]
            res = sc.evaluate_check(c, s, s, {ref: [] for ref in refs}, {})
            assert "unknown check type" not in res.detail, r["id"]
    presets = {"static", "orbit", "dolly_in", "dolly_out", "pan", "tilt", "truck", "crane", "flythrough"}
    assert all(r["camera_preset"] in presets and 2 <= r["duration_s"] <= 10 for r in ev3)
