"""API tests: locks, passes jobs (+ cache), renders with the fake backend, scoring, backends, assets."""

from __future__ import annotations

import time
from typing import Any

from fastapi.testclient import TestClient

from tests.test_api_scenes import API, generate, make_project


def wait_job(client: TestClient, job_id: str, timeout: float = 120.0) -> dict[str, Any]:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        job: dict[str, Any] = client.get(f"{API}/jobs/{job_id}").json()
        if job["status"] in ("succeeded", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish")


def short_scene_lock(client: TestClient, duration: float = 2.0) -> tuple[str, str, str, str]:
    """(project_id, scene_id, lock_id, shot_id) for a generated scene with a short shot."""
    pid = make_project(client)
    g = generate(client, pid, "a red car parked on a street next to a streetlamp")
    shot_id = g["scene"]["shots"][0]["id"]
    op = {"op": "update", "target": "shot", "id": shot_id, "set": {"duration_s": duration}}
    r = client.post(f"{API}/scenes/{g['scene_id']}/patch", json={"base_version": 1, "ops": [op]})
    assert r.status_code == 200, r.text
    r = client.post(f"{API}/scenes/{g['scene_id']}/locks", json={"version": 2})
    assert r.status_code == 201, r.text
    return pid, g["scene_id"], r.json()["lock_id"], shot_id


def test_locks_are_immutable_snapshots(client: TestClient) -> None:
    _, sid, lock_id, shot_id = short_scene_lock(client)
    lock = client.get(f"{API}/locks/{lock_id}").json()
    assert lock["lock_id"] == lock_id and lock["version"] == 2 and lock["scene_hash"].startswith("sha256:")
    assert lock["scene"]["shots"][0]["duration_s"] == 2.0
    for method in ("PUT", "PATCH", "DELETE"):
        r = client.request(method, f"{API}/locks/{lock_id}", json={"version": 1})
        assert r.status_code == 409 and r.json()["error"]["code"] == "lock_immutable"
    # editing the scene afterwards does not affect the lock (FR-VID-01)
    op = {"op": "update", "target": "shot", "id": shot_id, "set": {"duration_s": 4.0}}
    assert client.post(f"{API}/scenes/{sid}/patch", json={"base_version": 2, "ops": [op]}).status_code == 200
    assert client.get(f"{API}/locks/{lock_id}").json()["scene"] == lock["scene"]
    # default lock = latest version; list newest first
    r = client.post(f"{API}/scenes/{sid}/locks", json={})
    assert r.status_code == 201 and r.json()["version"] == 3
    items = client.get(f"{API}/scenes/{sid}/locks").json()["items"]
    assert [i["lock_id"] for i in items] == [r.json()["lock_id"], lock_id]
    assert client.get(f"{API}/locks/lck_nope").status_code == 404


def test_passes_job_lifecycle_and_cache_hit(client: TestClient) -> None:
    pid, _, lock_id, shot_id = short_scene_lock(client)
    body = {"passes": ["depth", "normal", "edge", "clay"], "resolution": [1280, 720], "preview_mp4": True}
    r = client.post(f"{API}/locks/{lock_id}/shots/{shot_id}/passes", json=body)
    assert r.status_code == 202, r.text
    job = wait_job(client, r.json()["job_id"])
    assert job["status"] == "succeeded", job
    assert job["type"] == "passes" and job["progress"] == 100.0 and job["finished_at"]
    res = job["result"]
    assert res["cached"] is False and res["frame_count"] == 49 and res["fps"] == 24
    urls = res["urls"]
    assert set(urls) >= {"depth", "normal", "edge", "clay", "camera", "preview_mp4", "zip"}
    assert urls["depth"].endswith("/") and urls["depth"].startswith("/files/projects/")
    assert client.get(urls["depth"] + "frame_0001.png").status_code == 200
    cam = client.get(urls["camera"])
    assert cam.status_code == 200 and cam.json()["frame_count"] == 49
    assert client.get(urls["preview_mp4"]).status_code == 200
    z = client.get(urls["zip"])
    assert z.status_code == 200 and z.content[:2] == b"PK"

    # same lock + shot + settings -> cached immediately
    r = client.post(f"{API}/locks/{lock_id}/shots/{shot_id}/passes", json=body)
    assert r.status_code == 200 and r.json()["cached"] is True
    cached_job = client.get(f"{API}/jobs/{r.json()['job_id']}").json()
    assert cached_job["status"] == "succeeded" and cached_job["result"]["pass_set_id"] == res["pass_set_id"]
    # other settings -> new job
    r = client.post(f"{API}/locks/{lock_id}/shots/{shot_id}/passes", json={**body, "passes": ["depth"]})
    assert r.status_code == 202
    assert wait_job(client, r.json()["job_id"])["status"] == "succeeded"

    jobs = client.get(f"{API}/projects/{pid}/jobs").json()["items"]
    assert len(jobs) == 3 and all(j["type"] == "passes" for j in jobs)
    assert client.get(f"{API}/projects/{pid}/jobs", params={"status": "running"}).json()["items"] == []
    assert client.post(f"{API}/locks/{lock_id}/shots/no_shot/passes", json=body).status_code == 404


def test_backends_listing(client: TestClient) -> None:
    items = client.get(f"{API}/backends").json()["items"]
    by = {b["id"]: b for b in items}
    assert {"fake_local", "wan22_vace", "ltx098_depth"} <= set(by)
    assert by["fake_local"]["available"] is True and by["fake_local"]["name"] == "fake_local"
    assert by["wan22_vace"]["available"] is False
    assert {"tiers", "fps", "frame_rule", "controls"} <= set(by["fake_local"])


def test_render_request_validation(client: TestClient) -> None:
    _, _, lock_id, shot_id = short_scene_lock(client)
    url = f"{API}/locks/{lock_id}/shots/{shot_id}/renders"
    r = client.post(url, json={"backend": "nope"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "unknown_backend"
    r = client.post(url, json={"backend": "ltx098_depth", "controls": ["depth", "edge"]})
    assert r.status_code == 422 and r.json()["error"]["code"] == "unsupported_backend_params"
    r = client.post(url, json={"backend": "fake_local", "controls": ["edge"]})
    assert r.status_code == 422 and r.json()["error"]["code"] == "unsupported_backend_params"
    # an 11 s shot is over LTX's 257-frame limit, and LTX does not chain segments (Wan does, Q5)
    _, _, lock11, shot11 = short_scene_lock(client, duration=11.0)
    r = client.post(f"{API}/locks/{lock11}/shots/{shot11}/renders", json={"backend": "ltx098_depth"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "unsupported_backend_params"
    assert "frames" in r.json()["error"]["message"]
    r = client.post(f"{API}/locks/{lock11}/shots/{shot11}/renders", json={"backend": "cosmos_transfer25"})
    assert r.status_code == 422  # cosmos offers only the "high" tier


def test_render_end_to_end_with_fake_backend_and_rescore(client: TestClient) -> None:
    _, _, lock_id, shot_id = short_scene_lock(client)
    body = {
        "backend": "fake_local",
        "tier": "draft",
        "controls": ["depth"],
        "seed": 1234,
        "auto_retry": {"enabled": True, "max_retries": 1},
        "side_by_side": True,
    }
    r = client.post(f"{API}/locks/{lock_id}/shots/{shot_id}/renders", json=body)
    assert r.status_code == 202, r.text
    job = wait_job(client, r.json()["job_id"], timeout=300)
    assert job["status"] == "succeeded", job
    assert job["gpu"]["type"] and job["gpu"]["cost_estimate_usd"] == 0.0
    render_id = job["result"]["render_id"]
    render = client.get(f"{API}/renders/{render_id}").json()
    expected = {
        "render_id", "lock_id", "shot_id", "backend", "model_versions", "tier", "seed", "prompt",
        "template_version", "input_hash", "frames", "fps", "resolution", "urls", "gpu", "camera_lock",
    }  # fmt: skip
    assert expected <= set(render)
    assert render["lock_id"] == lock_id and render["backend"] == "fake_local" and render["tier"] == "draft"
    assert render["fps"] == 16 and render["frames"] == 33 and render["template_version"] == "vp-1.1"
    assert render["seed"] in {a["seed"] for a in render["attempts"]}
    assert set(render["gpu"]) == {"type", "seconds", "cost_estimate_usd", "cold_start_s"}
    cl = render["camera_lock"]
    assert cl is not None
    assert {
        "score",
        "formula_version",
        "edge_f1",
        "depth_absrel",
        "rot_err_deg",
        "trans_err",
        "passed",
    } <= set(cl)
    assert cl["formula_version"] == "cls-0.1" and 0.0 <= cl["score"] <= 100.0
    assert 1 <= len(render["attempts"]) <= 2 and sum(a["kept"] for a in render["attempts"]) == 1
    assert client.get(render["urls"]["video"]).status_code == 200
    assert render["urls"]["side_by_side"] and client.get(render["urls"]["side_by_side"]).status_code == 200

    listed = client.get(f"{API}/locks/{lock_id}/renders").json()["items"]
    assert [x["render_id"] for x in listed] == [render_id]

    r = client.post(f"{API}/renders/{render_id}/score")
    assert r.status_code == 202
    sjob = wait_job(client, r.json()["job_id"], timeout=300)
    assert sjob["status"] == "succeeded", sjob
    assert sjob["result"]["camera_lock"]["formula_version"] == "cls-0.1"
    assert client.get(f"{API}/renders/rnd_missing").status_code == 404


def test_assets(client: TestClient) -> None:
    r = client.get(f"{API}/assets", params={"category": "vehicle.car"})
    assert r.status_code == 200
    items = r.json()["items"]
    assert items and all(i["category"] == "vehicle.car" for i in items)
    a = client.get(f"{API}/assets/{items[0]['asset_id']}").json()
    assert {"license", "author", "source_url", "glb_url"} <= set(a) and "glb_path" not in a
    glb = client.get(a["glb_url"])
    assert glb.status_code == 200 and glb.content[:4] == b"glTF"
    assert client.get(f"{API}/assets/nope").status_code == 404
    assert client.get(f"{API}/assets/..%2F..%2Fsecrets/glb").status_code == 404
