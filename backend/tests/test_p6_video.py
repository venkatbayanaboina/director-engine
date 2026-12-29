"""P6: frustum visibility + selective re-render (FR-VID-12), sequences (FR-VID-13), identity references
(FR-VID-11), first-frame anchors (FR-VID-10) and the segmentation palette (FR-PAS-09)."""

from __future__ import annotations

import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from app.blender.passes import SEG_MIN_CHANNEL, segmentation_palette
from app.blender.runner import PassSetResult
from app.media.encode import write_mp4
from app.media.passes import read_camera_json, write_rgb_png
from app.media.sequence import SequenceItem, stitch_sequence
from app.scene import mathutil as mu
from app.scene.camera import camera_matrix, object_world_aabb, sample_shot
from app.scene.hashing import shot_input_hash
from app.scene.patch_engine import apply_patch
from app.scene.visibility import aabb_in_frustum, shots_seeing, visible_object_ids
from app.schemas.patch import AddOp, UpdateOp
from app.schemas.scene import SceneGraph
from app.video.anchor import check_anchor_model
from app.video.base import VideoError
from tests.conftest import FAKE_H, FAKE_W, _raycast, fake_render_passes
from tests.test_api_renders import wait_job
from tests.test_api_scenes import API, generate, make_project

THREE = (
    "a detective next to a car in a rainy alley. "
    "three shots: wide establishing, close-up on the detective, orbit the car"
)


def fake_passes_with_seg(
    scene: SceneGraph, shot_id: str, out_dir: Path, *, passes: Sequence[str] = (), **kw: Any
) -> PassSetResult:
    """conftest's fake pass renderer + a ray-cast segmentation pass (object boxes, palette colors)."""
    res = fake_render_passes(scene, shot_id, out_dir, passes=passes, **kw)
    if "seg" not in passes:
        return res
    shot = scene.shot(shot_id)
    assert shot is not None
    objs = [o for o in scene.objects if o.visible]
    palette = segmentation_palette([o.id for o in scene.objects if o.visible])
    for s in sample_shot(shot, scene.render.fps):
        c2w = np.asarray(camera_matrix(s), dtype=np.float64)
        k = mu.intrinsics(s["focal_length_mm"], FAKE_W, FAKE_H)
        best = np.full((FAKE_H, FAKE_W), np.inf)
        seg = np.zeros((FAKE_H, FAKE_W, 3), dtype=np.uint8)
        for o in objs:
            lo, hi = object_world_aabb(scene, o)
            depth, _, _ = _raycast(c2w, k, [(lo, hi)], -1e6)
            hit = depth < best
            best = np.where(hit, depth, best)
            col = palette[o.id]
            seg[hit] = [int(col[i : i + 2], 16) for i in (1, 3, 5)]
        write_rgb_png(out_dir / "seg" / f"frame_{s['frame'] + 1:04d}.png", seg)
    cam = json.loads((out_dir / "camera.json").read_text())
    cam["segmentation"] = palette
    (out_dir / "camera.json").write_text(json.dumps(cam))
    return res


@pytest.fixture
def seg_client(api_app: FastAPI) -> Any:
    api_app.state.ctx.services.pass_renderer = fake_passes_with_seg
    with TestClient(api_app) as c:
        yield c


def three_shot_lock(
    client: TestClient, *, extra_ops: list[dict[str, Any]] | None = None
) -> tuple[str, str, dict[str, Any]]:
    pid = make_project(client)
    g = generate(client, pid, THREE)
    ops = [
        {"op": "update", "target": "shot", "id": s["id"], "set": {"duration_s": 2.0}}
        for s in g["scene"]["shots"]
    ]
    r = client.post(
        f"{API}/scenes/{g['scene_id']}/patch", json={"base_version": 1, "ops": ops + (extra_ops or [])}
    )
    assert r.status_code == 200, r.text
    lock = client.post(f"{API}/scenes/{g['scene_id']}/locks", json={}).json()
    return pid, g["scene_id"], client.get(f"{API}/locks/{lock['lock_id']}").json()


def render(client: TestClient, lock_id: str, shot_id: str, **body: Any) -> dict[str, Any]:
    r = client.post(
        f"{API}/locks/{lock_id}/shots/{shot_id}/renders", json={"seed": 1, "side_by_side": False, **body}
    )
    assert r.status_code == 202, r.text
    job = wait_job(client, r.json()["job_id"])
    assert job["status"] == "succeeded", job
    out: dict[str, Any] = client.get(f"{API}/renders/{job['result']['render_id']}").json()
    return out


def png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (64, 64), fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


# ---------------------------------------------------------------- visibility + hashing
def test_frustum_test_basics() -> None:
    c2w = mu.look_at_matrix([0.0, 1.0, 5.0], [0.0, 1.0, 0.0])
    assert aabb_in_frustum([-0.5, 0.5, -0.5], [0.5, 1.5, 0.5], c2w, 35.0, 16 / 9)
    assert not aabb_in_frustum([-0.5, 0.5, 9.5], [0.5, 1.5, 10.5], c2w, 35.0, 16 / 9)  # behind
    assert not aabb_in_frustum([30, 0.5, -0.5], [31, 1.5, 0.5], c2w, 35.0, 16 / 9)  # far right
    assert aabb_in_frustum([-100, -1, -100], [100, 0, 100], c2w, 35.0, 16 / 9)  # ground spans view


def test_shot_hash_ignores_objects_out_of_view(client: TestClient) -> None:
    _, _, lock = three_shot_lock(client)
    scene = SceneGraph.model_validate(lock["scene"])
    assert shots_seeing(scene, "dumpster_1") == ["shot_1", "shot_3"]
    far = {
        "id": "crate_far",
        "name": "crate",
        "category": "prop.box",
        "asset": {"kind": "primitive", "shape": "box"},
        "position": [0.0, 0.5, 60.0],
        "dimensions": [1.0, 1.0, 1.0],
    }
    s2 = apply_patch(scene, [AddOp(target="object", value=far)])
    assert "crate_far" not in visible_object_ids(s2, "shot_1")
    h = {sid: shot_input_hash(scene, sid, {}, "v") for sid in ("shot_1", "shot_2", "shot_3")}
    assert all(shot_input_hash(s2, sid, {}, "v") == h[sid] for sid in h)  # invisible -> same hashes
    s3 = apply_patch(scene, [UpdateOp(target="object", id="dumpster_1", set={"color": "#00ff00"})])
    assert shot_input_hash(s3, "shot_2", {}, "v") == h["shot_2"]
    assert shot_input_hash(s3, "shot_1", {}, "v") != h["shot_1"] != shot_input_hash(s3, "shot_3", {}, "v")
    hidden = apply_patch(scene, [UpdateOp(target="object", id="dumpster_1", set={"visible": False})])
    assert "dumpster_1" not in visible_object_ids(hidden, "shot_1")


def test_rerender_only_changed_shots(client: TestClient) -> None:
    _, sid, lock1 = three_shot_lock(client)
    version = client.get(f"{API}/scenes/{sid}").json()["current_version"]
    op = {"op": "update", "target": "object", "id": "dumpster_1", "set": {"color": "#00ff00"}}
    assert (
        client.post(f"{API}/scenes/{sid}/patch", json={"base_version": version, "ops": [op]}).status_code
        == 200
    )
    lock2 = client.post(f"{API}/scenes/{sid}/locks", json={}).json()["lock_id"]
    r = client.post(f"{API}/locks/{lock2}/rerender", json={"base_lock_id": lock1["lock_id"]})
    assert r.status_code == 200, r.text
    assert r.json()["changed"] == ["shot_1", "shot_3"] and r.json()["unchanged"] == ["shot_2"]
    r = client.post(
        f"{API}/locks/{lock2}/rerender",
        json={"base_lock_id": lock1["lock_id"], "render": {"seed": 2, "side_by_side": False}},
    )
    jobs = r.json()["jobs"]
    assert [j["shot_id"] for j in jobs] == ["shot_1", "shot_3"]
    assert all(wait_job(client, j["job_id"])["status"] == "succeeded" for j in jobs)
    same = client.post(f"{API}/locks/{lock2}/rerender", json={"base_lock_id": lock2}).json()
    assert same["changed"] == [] and len(same["unchanged"]) == 3
    assert client.post(f"{API}/locks/{lock2}/rerender", json={"base_lock_id": "lck_nope"}).status_code == 404


# ---------------------------------------------------------------- sequences
def _video(path: Path, n: int, fps: float, value: int, size: tuple[int, int] = (64, 48)) -> Path:
    frames = (np.full((size[1], size[0], 3), value + i % 3, dtype=np.uint8) for i in range(n))
    write_mp4(frames, path, fps)
    return path


def test_stitch_resamples_and_sums_durations(tmp_path: Path) -> None:
    a = _video(tmp_path / "a.mp4", 24, 24.0, 40)
    b = _video(tmp_path / "b.mp4", 24, 12.0, 200, size=(32, 24))  # 2 s at 12 fps, smaller
    info, spans = stitch_sequence([SequenceItem(a, 1.0, "a"), SequenceItem(b, 2.0, "b")], tmp_path / "s.mp4")
    assert info.fps == 24.0 and info.frames == 72 and (info.width, info.height) == (64, 48)
    assert [s.frames for s in spans] == [24, 48] and spans[1].source_fps == 12.0
    cap = cv2.VideoCapture(str(tmp_path / "s.mp4"))
    means = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        means.append(float(f.mean()))
    cap.release()
    assert len(means) == 72 and means[10] < 100 < means[40]


def test_sequence_api(client: TestClient) -> None:
    _, _, lock = three_shot_lock(client)
    lid = lock["lock_id"]
    r = client.post(f"{API}/locks/{lid}/sequence", json={"shot_ids": ["shot_3", "shot_1"]})
    job = wait_job(client, r.json()["job_id"])
    assert job["status"] == "failed" and job["error"]["code"] == "no_render"
    r1, r3 = render(client, lid, "shot_1"), render(client, lid, "shot_3")
    r = client.post(
        f"{API}/locks/{lid}/sequence",
        json={"shot_ids": ["shot_3", "shot_1"], "render_ids": {"shot_3": r3["render_id"]}},
    )
    assert r.status_code == 202, r.text
    job = wait_job(client, r.json()["job_id"])
    assert job["status"] == "succeeded", job
    res = job["result"]
    assert [s["shot_id"] for s in res["shots"]] == ["shot_1", "shot_3"]  # timeline order
    assert [s["render_id"] for s in res["shots"]] == [r1["render_id"], r3["render_id"]]
    fps = r1["fps"]  # output rate = first render's rate; frames = sum of round(duration × fps)
    assert (res["duration_s"], res["frames"], res["fps"]) == (pytest.approx(4.0), round(4 * fps), fps), res
    assert client.get(res["url"]).status_code == 200
    items = client.get(f"{API}/locks/{lid}/sequences").json()["items"]
    assert [i["sequence_id"] for i in items] == [res["sequence_id"]]
    assert client.get(f"{API}/sequences/{res['sequence_id']}").json()["url"] == res["url"]
    bad = client.post(
        f"{API}/locks/{lid}/sequence",
        json={"shot_ids": ["shot_1"], "render_ids": {"shot_1": r3["render_id"]}},
    )
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "invalid_render"
    assert client.post(f"{API}/locks/{lid}/sequence", json={"shot_ids": ["nope"]}).status_code == 404


# ---------------------------------------------------------------- references + identity
def test_reference_upload(client: TestClient) -> None:
    pid = make_project(client)
    url = f"{API}/projects/{pid}/references"
    r = client.post(url, files={"file": ("ref.jpg", png_bytes((200, 10, 10), fmt="JPEG"), "image/jpeg")})
    assert r.status_code == 201, r.text
    ref = r.json()
    assert ref["image_id"].startswith("img_") and ref["format"] == "jpeg" and ref["width"] == 64
    assert client.get(ref["url"]).content[:8] == b"\x89PNG\r\n\x1a\n"  # re-encoded
    assert client.post(url, files={"file": ("x.gif", b"GIF89a....", "image/gif")}).status_code == 415
    r = client.post(url, files={"file": ("x.png", b"\x89PNG\r\n\x1a\n" + b"\0" * 50, "image/png")})
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_image"
    assert [i["image_id"] for i in client.get(url).json()["items"]] == [ref["image_id"]]
    assert (
        client.post(
            f"{API}/projects/prj_nope/references", files={"file": ("a.png", png_bytes((1, 2, 3)))}
        ).status_code
        == 404
    )


def test_identity_references_tint_character(seg_client: TestClient) -> None:
    client = seg_client
    pid = make_project(client)
    ref = client.post(
        f"{API}/projects/{pid}/references", files={"file": ("ref.png", png_bytes((250, 20, 20)), "image/png")}
    ).json()
    g = generate(client, pid, THREE)
    det = next(o for o in g["scene"]["objects"] if o["category"].startswith("character."))
    ops = [
        {"op": "update", "target": "shot", "id": s["id"], "set": {"duration_s": 2.0}}
        for s in g["scene"]["shots"]
    ]
    ops.append(
        {
            "op": "update",
            "target": "object",
            "id": det["id"],
            "set": {"references": {"image_ids": [ref["image_id"]]}},
        }
    )
    assert (
        client.post(f"{API}/scenes/{g['scene_id']}/patch", json={"base_version": 1, "ops": ops}).status_code
        == 200
    )
    lid = client.post(f"{API}/scenes/{g['scene_id']}/locks", json={}).json()["lock_id"]
    rr = render(client, lid, "shot_2")
    assert rr["identity"]["applied"] is True and rr["identity"]["objects"] == {
        det["id"]: [f"{ref['image_id']}.png"]
    }
    assert rr["identity"]["backend"] == {"objects": [det["id"]], "applied": True}  # tinted via the seg mask
    assert rr["camera_lock"]["passed"] is True
    # an unknown reference id is rejected when the render is requested
    op = {
        "op": "update",
        "target": "object",
        "id": det["id"],
        "set": {"references": {"image_ids": ["img_missing"]}},
    }
    v = client.get(f"{API}/scenes/{g['scene_id']}").json()["current_version"]
    assert (
        client.post(f"{API}/scenes/{g['scene_id']}/patch", json={"base_version": v, "ops": [op]}).status_code
        == 200
    )
    lid2 = client.post(f"{API}/scenes/{g['scene_id']}/locks", json={}).json()["lock_id"]
    r = client.post(f"{API}/locks/{lid2}/shots/shot_2/renders", json={"seed": 1})
    assert r.status_code == 404


def test_identity_tint_changes_only_masked_red(tmp_path: Path) -> None:
    from app.video.backends.fake import apply_identity_tint

    rgb = np.full((4, 4, 3), 100, dtype=np.uint8)
    seg = np.zeros((4, 4, 3), dtype=np.uint8)
    seg[:2] = [10, 200, 30]
    out = apply_identity_tint(rgb, seg, {"o": (10, 200, 30, 250)})
    assert (out[:2, :, 0] == 190).all() and (out[2:, :, 0] == 100).all()
    assert (out[..., 1:] == 100).all()


# ---------------------------------------------------------------- first-frame anchor
def test_anchor_models() -> None:
    assert check_anchor_model("FLUX2_klein") == "flux2_klein"
    for blocked in ("flux_dev", "FLUX.1-dev", "black-forest-labs/FLUX.1-dev", "flux2-dev"):
        with pytest.raises(VideoError) as err:
            check_anchor_model(blocked)
        assert err.value.code == "blocked_model"
    with pytest.raises(VideoError) as err:
        check_anchor_model("midjourney")
    assert err.value.code == "unsupported_backend_params"


def test_anchor_render_records_reproducibility(client: TestClient) -> None:
    _, _, lock = three_shot_lock(client)
    lid = lock["lock_id"]
    r = client.post(
        f"{API}/locks/{lid}/shots/shot_1/renders",
        json={"first_frame_anchor": {"enabled": True, "model": "flux_dev"}},
    )
    assert r.status_code == 422 and r.json()["error"]["code"] == "blocked_model"
    r = client.post(
        f"{API}/locks/{lid}/shots/shot_1/renders",
        json={"backend": "ltx098_depth", "first_frame_anchor": {"enabled": True}},
    )
    assert r.status_code == 422 and r.json()["error"]["code"] == "unsupported_backend_params"
    out = render(client, lid, "shot_1", first_frame_anchor={"enabled": True, "model": "sdxl_controlnet"})
    a = out["first_frame_anchor"]
    assert a["model"] == "sdxl_controlnet" and a["simulated"] is True and a["seed"] == 1
    assert client.get(a["image"]).status_code == 200
    plain = render(client, lid, "shot_1")
    assert plain["first_frame_anchor"] is None and plain["input_hash"] != out["input_hash"]


# ---------------------------------------------------------------- segmentation palette
def test_segmentation_palette_unique_and_stable() -> None:
    ids = [f"obj_{i}" for i in range(300)]
    pal = segmentation_palette(ids)
    assert len(set(pal.values())) == 300 and "#000000" not in pal.values()
    assert all(max(int(c[i : i + 2], 16) for i in (1, 3, 5)) >= SEG_MIN_CHANNEL for c in pal.values())
    assert segmentation_palette(["obj_7", "obj_3"])["obj_7"] == pal["obj_7"]


def test_seg_pass_in_camera_json(seg_client: TestClient) -> None:
    _, _, lock = three_shot_lock(seg_client)
    r = seg_client.post(
        f"{API}/locks/{lock['lock_id']}/shots/shot_1/passes",
        json={"passes": ["depth", "seg"], "preview_mp4": False},
    )
    job = wait_job(seg_client, r.json()["job_id"])
    assert job["status"] == "succeeded", job
    assert "seg" in job["result"]["urls"]
    ws = seg_client.app.state.ctx.store.ws  # type: ignore[attr-defined]
    rec = seg_client.app.state.ctx.store.get_pass_set(job["result"]["pass_set_id"])  # type: ignore[attr-defined]
    cam = read_camera_json(ws.abs(rec.camera_path))
    assert set(cam.segmentation) == {o["id"] for o in lock["scene"]["objects"]}
