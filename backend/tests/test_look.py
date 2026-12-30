"""Q6: look drafts (first frame only, several seeds), picking one, and renders starting from it."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.media.encode import read_video
from app.video.backends.fake import FakeLocalBackend
from app.video.backends.wan_vace import WanVaceBackend
from app.video.base import RenderParams, ShotInputs
from app.video.executor import LocalFakeExecutor
from tests.test_api_renders import short_scene_lock, wait_job
from tests.test_api_scenes import API
from tests.test_video_helpers import write_synthetic_pass_set

RES = (128, 80)


def _inputs(pass_dir: Path, **kw: object) -> ShotInputs:
    return ShotInputs(
        pass_dir=pass_dir, camera_path=pass_dir / "camera.json", prompt="p", template_version="vp-1", **kw
    )


def _png(url: str, client: TestClient) -> np.ndarray:
    r = client.get(url)
    assert r.status_code == 200
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def test_still_is_the_first_frame_of_the_render(tmp_path: Path) -> None:
    pass_dir, _ = write_synthetic_pass_set(tmp_path / "p", duration_s=3.0, fps=12, width=128, height=72)
    params = RenderParams(seed=7, resolution=RES)
    for backend in (FakeLocalBackend(), WanVaceBackend(executor=LocalFakeExecutor())):
        still = backend.render_still(_inputs(pass_dir), params, tmp_path / f"{backend.name}.png")
        assert still.seed == 7 and still.resolution == RES and still.path.is_file()
        video = backend.render(_inputs(pass_dir), params, tmp_path / backend.name)
        first = read_video(video.video_path, max_frames=1)[0]
        img = cv2.cvtColor(cv2.imread(str(still.path)), cv2.COLOR_BGR2RGB)
        assert np.abs(img.astype(int) - first.astype(int)).mean() < 6.0  # same start (MP4 at 128x80 vs PNG)


def test_fake_backend_starts_from_a_reference(tmp_path: Path) -> None:
    pass_dir, _ = write_synthetic_pass_set(tmp_path / "p", duration_s=2.0, fps=12, width=128, height=72)
    ref = np.zeros((40, 64, 3), np.uint8)
    ref[..., 2] = 240  # blue, other size: resized to the render
    path = tmp_path / "ref.png"
    cv2.imwrite(str(path), cv2.cvtColor(ref, cv2.COLOR_RGB2BGR))
    res = FakeLocalBackend().render(
        _inputs(pass_dir, reference_image=path), RenderParams(resolution=RES), tmp_path / "o"
    )
    f0, f1 = read_video(res.video_path, max_frames=2)
    assert f0[..., 2].mean() > 200 and f0[..., 0].mean() < 40
    assert f1[..., 0].mean() > 40  # frame 1 is rendered from the controls again


def test_look_drafts_pick_and_render(client: TestClient) -> None:
    _, _, lock_id, shot_id = short_scene_lock(client)
    base = f"{API}/locks/{lock_id}/shots/{shot_id}"
    assert client.get(f"{base}/look").json() == {"look": None, "draft_sets": []}
    r = client.post(f"{base}/look-drafts", json={"backend": "fake_local", "count": 3, "seed": 100})
    assert r.status_code == 202, r.text
    assert r.json()["seeds"] == [100, 101, 102] and r.json()["remote"] is False
    job = wait_job(client, r.json()["job_id"], timeout=300)
    assert job["status"] == "succeeded", job.get("error")
    res = job["result"]
    assert [d["seed"] for d in res["drafts"]] == [100, 101, 102] and res["cost_estimate_usd"] == 0.0
    imgs = [_png(d["url"], client) for d in res["drafts"]]
    assert all(i.shape[:2] == (360, 640) for i in imgs)  # fake draft tier
    assert np.abs(imgs[0].astype(int) - imgs[1].astype(int)).mean() > 0.1  # seeds differ
    listed = client.get(f"{base}/look").json()
    assert listed["look"] is None and listed["draft_sets"][0]["draft_set_id"] == res["draft_set_id"]

    # pick: unknown seed / set -> 404
    assert (
        client.put(f"{base}/look", json={"draft_set_id": res["draft_set_id"], "seed": 5}).status_code == 404
    )
    assert client.put(f"{base}/look", json={"draft_set_id": "lks_nope", "seed": 100}).status_code == 404
    r = client.put(f"{base}/look", json={"draft_set_id": res["draft_set_id"], "seed": 101})
    assert r.status_code == 200, r.text
    look = r.json()["look"]
    assert look["seed"] == 101 and len(look["sha256"]) == 64 and look["url"].endswith(".png")
    assert client.get(f"{base}/look").json()["look"]["sha256"] == look["sha256"]

    # a render without a seed starts from the look and takes its seed; the look is in the hash
    body = {"backend": "fake_local", "tier": "draft", "auto_retry": {"enabled": False}, "side_by_side": False}
    r = client.post(f"{base}/renders", json=body)
    assert r.status_code == 202 and r.json()["seed"] == 101 and r.json()["look"]["sha256"] == look["sha256"]
    job = wait_job(client, r.json()["job_id"], timeout=300)
    assert job["status"] == "succeeded", job
    rnd = client.get(f"{API}/renders/{job['result']['render_id']}").json()
    assert rnd["look"]["sha256"] == look["sha256"] and rnd["look"]["seed"] == 101
    r2 = client.post(f"{base}/renders", json={**body, "seed": 101, "use_look": False})
    job2 = wait_job(client, r2.json()["job_id"], timeout=300)
    rnd2 = client.get(f"{API}/renders/{job2['result']['render_id']}").json()
    assert rnd2["look"] is None and rnd2["input_hash"] != rnd["input_hash"]

    # clearing the look: renders no longer use it
    assert client.delete(f"{base}/look").status_code == 204
    assert client.get(f"{base}/look").json()["look"] is None
    r = client.post(f"{base}/renders", json=body)
    assert r.json()["look"] is None


def test_look_drafts_validation(client: TestClient) -> None:
    _, _, lock_id, shot_id = short_scene_lock(client)
    base = f"{API}/locks/{lock_id}/shots/{shot_id}"
    r = client.post(f"{base}/look-drafts", json={"backend": "ltx098_depth"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "unsupported_backend_params"
    assert client.post(f"{base}/look-drafts", json={"count": 9}).status_code == 400
    assert client.post(f"{API}/locks/{lock_id}/shots/nope/look-drafts", json={}).status_code == 404
    r = client.post(f"{base}/look-drafts", json={"backend": "wan22_vace", "count": 1, "seed": 3})
    assert r.status_code == 202 and r.json()["remote"] is True  # runs on the local fake executor here
    job = wait_job(client, r.json()["job_id"], timeout=300)
    assert job["status"] == "succeeded", job
    assert job["result"]["drafts"][0]["resolution"] == [832, 480]  # Wan draft tier = 480p
