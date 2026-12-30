"""API tests: projects and scenes (P1/P2 flows, docs/06 §3–§4)."""

from __future__ import annotations

import json
from typing import Any

from fastapi.testclient import TestClient

from app.scene.hashing import canonical_json

API = "/api/v1"
PROMPT = "a rainy neon alley at night with a red car and two streetlamps"


def make_project(client: TestClient, name: str = "Test project") -> str:
    r = client.post(f"{API}/projects", json={"name": name})
    assert r.status_code == 201, r.text
    return str(r.json()["id"])


def generate(client: TestClient, project_id: str, prompt: str = PROMPT) -> dict[str, Any]:
    r = client.post(f"{API}/projects/{project_id}/scenes:generate", json={"prompt": prompt})
    assert r.status_code == 201, r.text
    body: dict[str, Any] = r.json()
    return body


def first_object(scene: dict[str, Any], *, movable: bool = True) -> dict[str, Any]:
    for o in scene["objects"]:
        if o["asset"].get("shape") != "room_shell" and (not movable or not o.get("locked")):
            return dict(o)
    raise AssertionError("no object")


def test_project_crud(client: TestClient) -> None:
    pid = make_project(client, "  Alpha  ")
    r = client.get(f"{API}/projects")
    assert r.status_code == 200
    body = r.json()
    assert body["next_cursor"] is None
    assert [p["id"] for p in body["items"]] == [pid]
    assert body["items"][0]["name"] == "Alpha"
    r = client.patch(f"{API}/projects/{pid}", json={"name": "Beta"})
    assert r.status_code == 200 and r.json()["name"] == "Beta"
    g = generate(client, pid)
    r = client.get(f"{API}/projects/{pid}")
    scenes = r.json()["scenes"]
    assert scenes[0]["scene_id"] == g["scene_id"]
    assert {"scene_id", "title", "current_version", "updated_at"} <= set(scenes[0])
    project_dir = client.app.state.ctx.store.ws.project_dir(pid)  # type: ignore[attr-defined]
    assert project_dir.is_dir()
    assert client.delete(f"{API}/projects/{pid}").status_code == 204
    assert client.get(f"{API}/projects/{pid}").status_code == 404
    assert not project_dir.exists()
    assert client.get(f"{API}/scenes/{g['scene_id']}").status_code == 404


def test_project_pagination(client: TestClient) -> None:
    ids = [make_project(client, f"p{i}") for i in range(5)]
    r = client.get(f"{API}/projects", params={"limit": 2})
    page1 = r.json()
    assert len(page1["items"]) == 2 and page1["next_cursor"]
    r = client.get(f"{API}/projects", params={"limit": 10, "cursor": page1["next_cursor"]})
    seen = [p["id"] for p in page1["items"]] + [p["id"] for p in r.json()["items"]]
    assert sorted(seen) == sorted(ids) and seen == sorted(ids, reverse=True)


def test_p1_flow_generate_get_export_import_roundtrip(client: TestClient) -> None:
    pid = make_project(client)
    g = generate(client, pid)
    assert g["scene_id"].startswith("scn_") and g["version"] == 1
    assert {"fixes", "warnings", "errors"} <= set(g["validation_report"])
    assert {"llm", "validate", "total"} <= set(g["timings_ms"])
    scene = g["scene"]
    assert scene["scene_id"] == g["scene_id"] and len(scene["shots"]) == 1 and scene["objects"]

    r = client.get(f"{API}/scenes/{g['scene_id']}")
    assert r.status_code == 200 and r.json()["scene"] == scene and r.json()["version"] == 1
    r = client.get(f"{API}/scenes/{g['scene_id']}", params={"version": 1})
    assert r.json()["scene"] == scene
    assert client.get(f"{API}/scenes/{g['scene_id']}", params={"version": 9}).status_code == 404

    r = client.get(f"{API}/scenes/{g['scene_id']}/export", params={"format": "json"})
    assert r.status_code == 200
    assert r.headers["content-disposition"].startswith("attachment;")
    assert f"{g['scene_id']}_v1.json" in r.headers["content-disposition"]
    exported = json.loads(r.content)
    assert exported == scene

    r = client.post(f"{API}/projects/{pid}/scenes:import", json=exported)
    assert r.status_code == 201, r.text
    imp = r.json()
    assert imp["scene_id"] != g["scene_id"] and imp["version"] == 1
    a = {**exported, "scene_id": "x"}
    b = {**imp["scene"], "scene_id": "x"}
    assert canonical_json(a) == canonical_json(b)  # identical apart from the new scene id (FR-PRJ-02)
    r2 = client.get(f"{API}/scenes/{imp['scene_id']}/export")
    assert {**json.loads(r2.content), "scene_id": "x"} == a

    # the version file is written to the workspace layout
    ws = client.app.state.ctx.store.ws  # type: ignore[attr-defined]
    assert ws.version_path(pid, g["scene_id"], 1).is_file()

    # GLB export
    r = client.get(f"{API}/scenes/{g['scene_id']}/export", params={"format": "glb"})
    assert r.status_code == 200 and r.content[:4] == b"glTF"
    assert r.headers["content-type"] == "model/gltf-binary"
    assert ".glb" in r.headers["content-disposition"]

    # LLM calls are logged per project (FR-SCN-06)
    calls = client.get(f"{API}/projects/{pid}/llm-calls").json()["items"]
    assert calls and calls[0]["purpose"] == "generate_scene" and calls[0]["model"]
    assert calls[0]["validation_ok"] is True

    # delete scene
    assert client.delete(f"{API}/scenes/{g['scene_id']}").status_code == 204
    assert client.get(f"{API}/scenes/{g['scene_id']}").status_code == 404
    assert not ws.scene_dir(pid, g["scene_id"]).exists()


def test_import_invalid_scene_is_rejected(client: TestClient) -> None:
    pid = make_project(client)
    r = client.post(f"{API}/projects/{pid}/scenes:import", json={"objects": [], "shots": []})
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["code"] == "validation_failed" and err["details"] and err["request_id"].startswith("req_")


def test_validate_unsaved_scene(client: TestClient) -> None:
    pid = make_project(client)
    g = generate(client, pid)
    scene = g["scene"]
    obj = first_object(scene)
    obj["position"] = [obj["position"][0], obj["position"][1] + 3.0, obj["position"][2]]
    scene["objects"] = [obj if o["id"] == obj["id"] else o for o in scene["objects"]]
    r = client.post(f"{API}/scenes/{g['scene_id']}/validate", json={"scene": scene})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True and body["scene"] is not None
    assert any(f["id"] == obj["id"] for f in body["validation_report"]["fixes"])
    # nothing was stored
    assert client.get(f"{API}/scenes/{g['scene_id']}").json()["version"] == 1
    bad = {**scene, "shots": [{**scene["shots"][0], "duration_s": 75}]}
    r = client.post(f"{API}/scenes/{g['scene_id']}/validate", json={"scene": bad})
    body = r.json()
    assert body["ok"] is False and body["scene"] is None
    assert any(e["path"] == "shots[0].duration_s" for e in body["validation_report"]["errors"])


def test_patch_conflict_invalid_and_locked(client: TestClient) -> None:
    pid = make_project(client)
    g = generate(client, pid)
    sid = g["scene_id"]
    obj = first_object(g["scene"])
    pos = obj["position"]
    op = {
        "op": "update",
        "target": "object",
        "id": obj["id"],
        "set": {"position": [pos[0] - 0.5, pos[1], pos[2]]},
    }
    r = client.post(f"{API}/scenes/{sid}/patch", json={"base_version": 1, "ops": [op]})
    assert r.status_code == 200, r.text
    assert r.json()["version"] == 2 and "validation_report" in r.json()

    # stale base version -> 409 version_conflict with the latest version
    r = client.post(f"{API}/scenes/{sid}/patch", json={"base_version": 1, "ops": [op]})
    assert r.status_code == 409
    err = r.json()["error"]
    assert err["code"] == "version_conflict" and err["details"][0]["latest_version"] == 2
    assert "version 2" in err["message"]

    # malformed op -> 400 invalid_patch with details
    r = client.post(f"{API}/scenes/{sid}/patch", json={"base_version": 2, "ops": [{"op": "explode"}]})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_patch"
    assert r.json()["error"]["details"]
    # unknown id -> 400 invalid_patch from the patch engine
    bad = {"op": "update", "target": "object", "id": "no_such_obj", "set": {"color": "#ff0000"}}
    r = client.post(f"{API}/scenes/{sid}/patch", json={"base_version": 2, "ops": [bad]})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_patch"

    # lock the object, then moving it -> 409 object_locked
    lock_op = {"op": "update", "target": "object", "id": obj["id"], "set": {"locked": True}}
    r = client.post(f"{API}/scenes/{sid}/patch", json={"base_version": 2, "ops": [lock_op]})
    assert r.status_code == 200 and r.json()["version"] == 3
    r = client.post(f"{API}/scenes/{sid}/patch", json={"base_version": 3, "ops": [op]})
    assert r.status_code == 409 and r.json()["error"]["code"] == "object_locked"
    assert client.get(f"{API}/scenes/{sid}").json()["version"] == 3


def test_patch_update_then_preset_in_one_patch(client: TestClient) -> None:
    pid = make_project(client)
    g = generate(client, pid)
    shot = g["scene"]["shots"][0]
    ops = [
        {"op": "update", "target": "shot", "id": shot["id"], "set": {"duration_s": 3.0}},
        {"op": "apply_preset", "shot_id": shot["id"], "preset": "orbit"},
    ]
    r = client.post(f"{API}/scenes/{g['scene_id']}/patch", json={"base_version": 1, "ops": ops})
    assert r.status_code == 200, r.text
    s = r.json()["scene"]["shots"][0]
    assert s["preset"] == "orbit" and s["duration_s"] == 3.0 and s["keyframes"][-1]["t"] == 3.0


def test_shot_preset_endpoint(client: TestClient) -> None:
    pid = make_project(client)
    g = generate(client, pid)
    shot_id = g["scene"]["shots"][0]["id"]
    r = client.post(f"{API}/scenes/{g['scene_id']}/shots/{shot_id}/preset", json={"preset": "orbit"})
    assert r.status_code == 200, r.text
    assert r.json()["version"] == 2 and r.json()["scene"]["shots"][0]["preset"] == "orbit"
    r = client.post(f"{API}/scenes/{g['scene_id']}/shots/nope_shot/preset", json={"preset": "orbit"})
    assert r.status_code == 404
    r = client.post(f"{API}/scenes/{g['scene_id']}/shots/{shot_id}/preset", json={"preset": "zoomzoom"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "validation_failed"


def test_chat_edit(client: TestClient) -> None:
    pid = make_project(client)
    g = generate(client, pid, "a red car parked on a street")
    sid = g["scene_id"]
    r = client.post(
        f"{API}/scenes/{sid}/chat-edit", json={"base_version": 1, "instruction": "move the car left by 2 m"}
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["version"] == 2 and body["ops"] and isinstance(body["assistant_message"], str)
    assert body["scene"] != g["scene"]
    versions = client.get(f"{API}/scenes/{sid}/versions").json()["items"]
    assert [v["source"] for v in versions] == ["generate", "chat"]
    assert versions[1]["parent_version"] == 1
    calls = client.get(f"{API}/projects/{pid}/llm-calls").json()["items"]
    assert any(c["purpose"] == "chat_edit" for c in calls)
    # stale base -> 409 before the LLM is called
    r = client.post(
        f"{API}/scenes/{sid}/chat-edit", json={"base_version": 1, "instruction": "move the car left"}
    )
    assert r.status_code == 409 and r.json()["error"]["code"] == "version_conflict"
    # an instruction the model cannot map -> 422 llm_output_invalid
    r = client.post(f"{API}/scenes/{sid}/chat-edit", json={"base_version": 2, "instruction": "xyzzy plugh"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "llm_output_invalid"


def test_revert_and_undo_across_100_versions(client: TestClient) -> None:
    pid = make_project(client)
    g = generate(client, pid)
    sid = g["scene_id"]
    obj = first_object(g["scene"])
    snapshots = {1: g["scene"]}
    version = 1
    for i in range(100):
        color = f"#{(i * 2) % 256:02x}{(i * 7) % 256:02x}40"
        op = {"op": "update", "target": "object", "id": obj["id"], "set": {"color": color}}
        r = client.post(f"{API}/scenes/{sid}/patch", json={"base_version": version, "ops": [op]})
        assert r.status_code == 200, r.text
        version = r.json()["version"]
        snapshots[version] = r.json()["scene"]
    assert version == 101
    vers = client.get(f"{API}/scenes/{sid}/versions").json()["items"]
    assert [v["version"] for v in vers] == list(range(1, 102))
    # undo back through history: every version is retrievable exactly
    for v in (100, 57, 2, 1):
        assert client.get(f"{API}/scenes/{sid}", params={"version": v}).json()["scene"] == snapshots[v]
    r = client.post(f"{API}/scenes/{sid}/revert", json={"to_version": 1})
    assert r.status_code == 200, r.text
    assert r.json()["version"] == 102 and r.json()["scene"] == snapshots[1]
    r = client.post(f"{API}/scenes/{sid}/revert", json={"to_version": 57, "base_version": 102})
    assert r.json()["version"] == 103 and r.json()["scene"] == snapshots[57]
    last = client.get(f"{API}/scenes/{sid}/versions").json()["items"][-1]
    assert last["source"] == "revert" and last["parent_version"] == 102
    r = client.post(f"{API}/scenes/{sid}/revert", json={"to_version": 57, "base_version": 1})
    assert r.status_code == 409
    paged = client.get(f"{API}/scenes/{sid}/versions", params={"limit": 50}).json()
    assert len(paged["items"]) == 50 and paged["next_cursor"] == "50"
