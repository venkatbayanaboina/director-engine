"""P6: multi-shot scenes (FR-CAM-05) — planner/mock, chat edits, patch ops, per-shot passes and renders."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.llm.providers.mock_shots import plan_shots
from app.scene.patch_engine import PatchError, apply_patch
from app.schemas.patch import RemoveOp, UpdateOp
from app.schemas.scene import MAX_SHOTS, SceneGraph
from tests.test_api_renders import wait_job
from tests.test_api_scenes import API, generate, make_project

THREE = (
    "a detective next to a car in a rainy alley. "
    "three shots: wide establishing, close-up on the detective, orbit the car"
)


def _chat(client: TestClient, sid: str, version: int, text: str) -> Any:
    return client.post(f"{API}/scenes/{sid}/chat-edit", json={"base_version": version, "instruction": text})


def _obj(scene: dict[str, Any], word: str) -> dict[str, Any]:
    return next(o for o in scene["objects"] if word in o["name"].lower() or word in o["category"])


def test_plan_shots_parsing() -> None:
    plans, total = plan_shots("a car on a street")
    assert plans == [] and total is None
    plans, total = plan_shots(THREE)
    assert [p.preset for p in plans] == ["static", "static", "orbit"]
    assert plans[0].focal == 24.0 and plans[1].focal == 70.0 and plans[1].focus_key == "person"
    plans, total = plan_shots("a 30 second sequence of 6 shots of a car in the desert")
    assert len(plans) == 6 and total == 30.0
    plans, _ = plan_shots("60 shots of a car")
    assert len(plans) == MAX_SHOTS == 48  # capped at MAX_SHOTS


def test_three_shot_prompt(client: TestClient) -> None:
    pid = make_project(client)
    g = generate(client, pid, THREE)
    shots = g["scene"]["shots"]
    assert [s["id"] for s in shots] == ["shot_1", "shot_2", "shot_3"]
    assert [s["order"] for s in shots] == [1, 2, 3]
    det, car = _obj(g["scene"], "detective"), _obj(g["scene"], "car")
    assert shots[0]["preset"] == "static" and shots[0]["keyframes"][0]["focal_length_mm"] == 24.0
    assert shots[1]["focus_target"] == det["id"] and shots[1]["keyframes"][0]["focal_length_mm"] == 70.0
    assert shots[2]["preset"] == "orbit" and shots[2]["focus_target"] == car["id"]
    assert all(s["name"].startswith(f"Shot {i}") for i, s in enumerate(shots, 1))


def test_sequence_prompt_splits_duration_and_default_is_one_shot(client: TestClient) -> None:
    pid = make_project(client)
    g = generate(client, pid, "a 30 second sequence of 6 shots of a red car on a desert road")
    shots = g["scene"]["shots"]
    assert len(shots) == 6 and sum(s["duration_s"] for s in shots) == pytest.approx(30.0)
    g1 = generate(client, pid, "a red car on a desert road")
    assert len(g1["scene"]["shots"]) == 1


def test_chat_edits_add_delete_retime_shots(client: TestClient) -> None:
    pid = make_project(client)
    g = generate(client, pid, THREE)
    sid = g["scene_id"]
    car = _obj(g["scene"], "car")
    r = _chat(client, sid, 1, "add a close-up shot of the car")
    assert r.status_code == 200, r.text
    shots = r.json()["scene"]["shots"]
    new = shots[-1]
    assert len(shots) == 4 and new["focus_target"] == car["id"] and new["order"] == 4
    assert new["keyframes"][0]["focal_length_mm"] == 70.0
    r = _chat(client, sid, 2, "delete shot 2")
    assert r.status_code == 200, r.text
    assert [s["id"] for s in r.json()["scene"]["shots"]] == ["shot_1", "shot_3", new["id"]]
    r = _chat(client, sid, 3, "make shot 1 3 seconds")
    assert r.status_code == 200, r.text
    s1 = next(s for s in r.json()["scene"]["shots"] if s["id"] == "shot_1")
    assert s1["duration_s"] == 3.0 and s1["keyframes"][-1]["t"] == 3.0
    r = _chat(client, sid, 4, "move shot 3 to the start")
    assert r.status_code == 200, r.text
    ordered = sorted(r.json()["scene"]["shots"], key=lambda s: s["order"])
    assert ordered[0]["id"] == "shot_3"


def test_cannot_delete_last_shot(client: TestClient) -> None:
    pid = make_project(client)
    g = generate(client, pid, "a red car on a street")
    r = _chat(client, g["scene_id"], 1, "delete shot 1")
    assert r.status_code == 422, r.text
    scene = SceneGraph.model_validate(g["scene"])
    with pytest.raises(PatchError):
        apply_patch(scene, [RemoveOp(target="shot", id=scene.shots[0].id)])


def test_patch_add_reorder_remove_shots(client: TestClient) -> None:
    pid = make_project(client)
    g = generate(client, pid, THREE)
    sid, scene = g["scene_id"], g["scene"]
    car = _obj(scene, "car")
    add = {
        "op": "add",
        "target": "shot",
        "value": {"id": "shot_9", "duration_s": 3, "preset": "dolly_in", "focus_target": car["id"]},
    }
    r = client.post(f"{API}/scenes/{sid}/patch", json={"base_version": 1, "ops": [add]})
    assert r.status_code == 200, r.text
    shots = r.json()["scene"]["shots"]
    assert shots[-1]["id"] == "shot_9" and shots[-1]["order"] == 4 and len(shots[-1]["keyframes"]) >= 2
    ops = [
        {"op": "update", "target": "shot", "id": "shot_9", "set": {"order": 0}},
        {"op": "remove", "target": "shot", "id": "shot_2"},
    ]
    r = client.post(f"{API}/scenes/{sid}/patch", json={"base_version": 2, "ops": ops})
    assert r.status_code == 200, r.text
    ordered = sorted(r.json()["scene"]["shots"], key=lambda s: s["order"])
    assert [s["id"] for s in ordered] == ["shot_9", "shot_1", "shot_3"]
    # reordering does not change a shot's input hash (name/order do not affect what is rendered)
    from app.scene.hashing import shot_input_hash

    a = SceneGraph.model_validate(scene)
    b = apply_patch(a, [UpdateOp(target="shot", id="shot_1", set={"order": 7, "name": "renamed"})])
    assert shot_input_hash(a, "shot_1", {}, "x") == shot_input_hash(b, "shot_1", {}, "x")


def test_per_shot_passes_and_renders(client: TestClient) -> None:
    pid = make_project(client)
    g = generate(client, pid, THREE)
    sid = g["scene_id"]
    ops = [
        {"op": "update", "target": "shot", "id": s["id"], "set": {"duration_s": 2.0}}
        for s in g["scene"]["shots"]
    ]
    assert client.post(f"{API}/scenes/{sid}/patch", json={"base_version": 1, "ops": ops}).status_code == 200
    lock_id = client.post(f"{API}/scenes/{sid}/locks", json={}).json()["lock_id"]
    for shot_id in ("shot_1", "shot_3"):
        r = client.post(f"{API}/locks/{lock_id}/shots/{shot_id}/passes", json={"preview_mp4": False})
        assert r.status_code == 202, r.text
        job = wait_job(client, r.json()["job_id"])
        assert job["status"] == "succeeded" and job["result"]["shot_id"] == shot_id
    r = client.post(f"{API}/locks/{lock_id}/shots/shot_2/renders", json={"seed": 3, "side_by_side": False})
    assert r.status_code == 202, r.text
    job = wait_job(client, r.json()["job_id"])
    assert job["status"] == "succeeded", job
    render = client.get(f"{API}/renders/{job['result']['render_id']}").json()
    assert render["shot_id"] == "shot_2" and render["camera_lock"]["passed"] is True


def test_ev5_identity_suite_plans_multi_shot_character_scenes() -> None:
    import json
    from pathlib import Path

    from app.llm.providers.mock_scene import build_scene
    from app.validate.validator import validate_scene

    rows = [
        json.loads(ln)
        for ln in (Path(__file__).parents[2] / "eval" / "ev5_identity.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 20 and len({r["id"] for r in rows}) == 20
    for r in rows:
        fixed, _ = validate_scene(SceneGraph.model_validate(build_scene(r["prompt"], scene_id="scn_ev5")))
        assert fixed is not None, r["id"]
        assert len(fixed.shots) == r["shots"] >= 3, r["id"]
        chars = [o for o in fixed.objects if o.category.startswith(r["character_hint"]["category_prefix"])]
        assert chars, r["id"]
