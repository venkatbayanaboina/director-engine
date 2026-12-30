"""Quality plan Q2: control profiles (per-step strength schedule), neutral sky (ctl-2), depth softening."""

from __future__ import annotations

import io
import json
import threading
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from fastapi.testclient import TestClient

from app.media.passes import PassSet
from app.video.backends.wan_vace import WanVaceBackend
from app.video.base import ProgressCb, RenderParams, ShotInputs
from app.video.controls import (
    CONTROL_PROFILES,
    CONTROLS_VERSION,
    SKY_CODE,
    ControlPack,
    build_control_pack,
    control_schedule,
    soften_depth,
)
from app.video.executor import ExecutorRequest, ExecutorResponse, LocalFakeExecutor
from tests.test_api_renders import short_scene_lock, wait_job
from tests.test_api_scenes import API
from tests.test_video_helpers import write_synthetic_pass_set

W, H = 256, 144


@pytest.fixture(scope="module")
def pass_set(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pass_dir, _ = write_synthetic_pass_set(tmp_path_factory.mktemp("cp"), duration_s=3.0, width=W, height=H)
    return pass_dir


# ---------------------------------------------------------------- schedule maths
def test_schedule_twenty_steps_per_profile() -> None:
    assert control_schedule("strict", 20) == [1.0] * 20
    assert control_schedule("balanced", 20) == [0.5] * 8 + [0.2] * 12  # first 40 % = 8 steps
    assert control_schedule("loose", 20) == [0.35] * 8 + [0.1] * 12


def test_schedule_short_runs_and_override() -> None:
    assert control_schedule("balanced", 4) == [0.5, 0.5, 0.2, 0.2]  # Lightning 4-step: ceil(1.6) = 2
    assert control_schedule("balanced", 1) == [0.5]
    assert control_schedule("loose", 10) == [0.35] * 4 + [0.1] * 6
    # expert conditioning_scale replaces the start value; end is capped at it; strict stays constant
    assert control_schedule("balanced", 5, 0.8) == [0.8, 0.8, 0.2, 0.2, 0.2]
    assert control_schedule("balanced", 5, 0.1) == [0.1] * 5
    assert control_schedule("strict", 3, 0.7) == [0.7] * 3
    with pytest.raises(ValueError):
        control_schedule("wild", 4)
    with pytest.raises(ValueError):
        control_schedule("strict", 0)


# ---------------------------------------------------------------- sky code + mask
def test_sky_code_and_mask_round_trip(pass_set: Path) -> None:
    ps = PassSet(pass_set)
    pack = build_control_pack(ps, 49, 16, (128, 72), ["depth"], control_profile="balanced")
    assert CONTROLS_VERSION == "ctl-2" and SKY_CODE == 127
    assert pack.sky_mask.shape == pack.depth_u8.shape and pack.sky_mask.dtype == np.bool_
    assert pack.sky_mask.any() and not pack.sky_mask.all()
    assert np.all(pack.depth_u8[pack.sky_mask] == SKY_CODE)
    assert pack.depth_u8[~pack.sky_mask].min() >= 1  # 0 is no longer used at all
    assert pack.meta["control_profile"] == "balanced" and pack.meta["sky_code"] == SKY_CODE
    back = ControlPack.from_npz_bytes(pack.to_npz_bytes())
    assert np.array_equal(back.sky_mask, pack.sky_mask) and np.array_equal(back.depth_u8, pack.depth_u8)
    d = back.depth_from_code(0)
    assert np.all(np.isinf(d[back.sky_mask[0]])) and np.all(np.isfinite(d[~back.sky_mask[0]]))
    # the mask matches the pass set's own sky (inf depth), sampled on the output grid
    gt_sky = ~np.isfinite(ps.depth(pack.src_indices[0]))[::2, ::2]
    assert np.array_equal(back.sky_mask[0], gt_sky)


def test_old_pack_version_is_rejected(pass_set: Path) -> None:
    pack = build_control_pack(PassSet(pass_set), 17, 16, (64, 36), ["depth"])
    data = pack.to_npz_bytes()
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        arrays = {k: np.array(z[k]) for k in z.files}
    manifest = json.loads(bytes(arrays["manifest"]).decode())
    manifest["version"] = "ctl-1"
    arrays["manifest"] = np.frombuffer(json.dumps(manifest).encode(), dtype=np.uint8)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ctl-1"):
        ControlPack.from_npz_bytes(buf.getvalue())


# ---------------------------------------------------------------- softening
def _step_frame() -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_]]:
    code = np.full((72, 128), 40, dtype=np.uint8)
    code[:, 64:] = 220  # a hard depth edge
    sky = np.zeros_like(code, dtype=np.bool_)
    sky[:10, :] = True
    code[sky] = SKY_CODE
    return code, sky


def _edge_width(code: npt.NDArray[np.uint8]) -> int:
    row = code[40].astype(np.int32)
    return int(np.count_nonzero((row > 45) & (row < 215)))  # pixels in the transition


def test_blur_strength_per_profile() -> None:
    code, sky = _step_frame()
    strict = soften_depth(code, sky, "strict")
    balanced = soften_depth(code, sky, "balanced")
    loose = soften_depth(code, sky, "loose")
    assert np.array_equal(strict, code)  # strict: untouched
    assert _edge_width(strict) == 0 < _edge_width(balanced) < _edge_width(loose)
    for out in (balanced, loose):
        assert np.all(out[sky] == SKY_CODE) and out[~sky].min() >= 1
        assert out.dtype == np.uint8 and out.shape == code.shape
    assert np.array_equal(soften_depth(code, sky, "loose"), loose)  # deterministic
    assert CONTROL_PROFILES["strict"].downscale == 1 and CONTROL_PROFILES["strict"].blur_sigma == 0.0


def test_pack_softening_follows_profile(pass_set: Path) -> None:
    ps = PassSet(pass_set)
    packs = {
        p: build_control_pack(ps, 17, 16, (W, H), ["depth"], control_profile=p) for p in CONTROL_PROFILES
    }
    assert all(np.array_equal(packs["strict"].sky_mask, pk.sky_mask) for pk in packs.values())
    geo = ~packs["strict"].sky_mask

    def roughness(pk: ControlPack) -> float:
        dx = np.abs(np.diff(pk.depth_u8.astype(np.int32), axis=2))
        return float(dx[geo[:, :, 1:] & geo[:, :, :-1]].max())

    assert roughness(packs["strict"]) > roughness(packs["balanced"]) > roughness(packs["loose"])


# ---------------------------------------------------------------- plumbing to the worker
class _Recording(LocalFakeExecutor):
    def __init__(self) -> None:
        self.requests: list[ExecutorRequest] = []
        self.packs: list[ControlPack] = []

    def run(
        self,
        request: ExecutorRequest,
        controls_npz: bytes,
        reference_png: bytes | None = None,
        progress_cb: ProgressCb | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ExecutorResponse:
        self.requests.append(request)
        self.packs.append(ControlPack.from_npz_bytes(controls_npz))
        return super().run(request, controls_npz, reference_png, progress_cb, cancel_event)


def _inputs(pass_dir: Path) -> ShotInputs:
    return ShotInputs(
        pass_dir=pass_dir, camera_path=pass_dir / "camera.json", prompt="p", template_version="vp-1"
    )


def test_schedule_reaches_executor_request(pass_set: Path, tmp_path: Path) -> None:
    rec = _Recording()
    be = WanVaceBackend(executor=rec)
    res = be.render(_inputs(pass_set), RenderParams(tier="high", resolution=(W, H)), tmp_path / "a")
    req = rec.requests[-1]
    assert req.control_profile == "balanced" and req.steps == 20
    assert req.control_schedule == [0.5] * 8 + [0.2] * 12
    assert req.conditioning_scale == 1.0  # constant for LTX / pre-ctl-2 workers
    assert rec.packs[-1].meta["control_profile"] == "balanced"
    assert (
        res.params["control_schedule"] == req.control_schedule and res.params["controls_version"] == "ctl-2"
    )

    be.render(
        _inputs(pass_set),
        RenderParams(control_profile="strict", conditioning_scale=0.6, resolution=(W, H)),
        tmp_path / "b",
    )
    req = rec.requests[-1]
    assert req.control_schedule == [0.6] * req.steps and req.conditioning_scale == 0.6


# ---------------------------------------------------------------- API
def test_api_accepts_control_profile(client: TestClient) -> None:
    _, _, lock_id, shot_id = short_scene_lock(client)
    url = f"{API}/locks/{lock_id}/shots/{shot_id}/renders"
    for extra in ({"control_profile": "wild"}, {"conditioning_scale": 3.0}):
        bad = client.post(url, json={"backend": "fake_local", **extra})
        assert bad.status_code == 400 and bad.json()["error"]["code"] == "validation_failed", bad.text
    body = {
        "backend": "fake_local",
        "tier": "draft",
        "seed": 5,
        "control_profile": "loose",
        "conditioning_scale": 0.4,
        "auto_retry": {"enabled": False},
        "side_by_side": False,
    }
    r = client.post(url, json=body)
    assert r.status_code == 202, r.text
    job = wait_job(client, r.json()["job_id"], timeout=300)
    assert job["status"] == "succeeded", job
    render = client.get(f"{API}/renders/{job['result']['render_id']}").json()
    assert render["backend"] == "fake_local"
    assert render["control"] == {
        "profile": "loose",
        "conditioning_scale": 0.4,
        "schedule": [0.4],  # fake draft = 1 step
        "controls_version": "ctl-2",
    }
    # default profile is balanced
    plain = {k: v for k, v in body.items() if k not in ("control_profile", "conditioning_scale")}
    r = client.post(url, json=plain)
    assert r.status_code == 202, r.text
    job = wait_job(client, r.json()["job_id"], timeout=300)
    assert job["status"] == "succeeded", job
    render = client.get(f"{API}/renders/{job['result']['render_id']}").json()
    assert render["control"]["profile"] == "balanced" and render["control"]["schedule"] == [0.5]
