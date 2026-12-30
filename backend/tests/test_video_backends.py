"""Backends behind the VideoBackend interface: fake end-to-end, remote backends via the local fake
executor, license guards, Modal executor errors, infra retry, pricing."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from app.media.compose import render_side_by_side_mp4
from app.media.encode import read_video
from app.media.passes import PassSet
from app.video.backends.cosmos_transfer import GUARDRAILS_ENABLED
from app.video.backends.ltx_098 import Ltx098DepthBackend, check_ltx_model_id
from app.video.backends.wan_vace import WanVaceBackend
from app.video.base import RenderParams, ShotInputs, VideoBackend, VideoError, get_backend, list_backends
from app.video.controls import ControlPack, build_control_pack
from app.video.executor import (
    GPU_UNAVAILABLE_MESSAGE,
    ExecutorRequest,
    ExecutorResponse,
    LocalFakeExecutor,
    ModalExecutor,
    get_executor,
    run_with_infra_retry,
)
from app.video.pricing import PRICE_TABLE_VERSION, estimate_cost_usd
from tests.test_video_helpers import write_synthetic_pass_set

W, H = 256, 144


@pytest.fixture(scope="module")
def pass_set(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pass_dir, _ = write_synthetic_pass_set(tmp_path_factory.mktemp("vb"), duration_s=3.0, width=W, height=H)
    return pass_dir


def _inputs(pass_dir: Path, **kw: object) -> ShotInputs:
    return ShotInputs(
        pass_dir=pass_dir,
        camera_path=pass_dir / "camera.json",
        prompt="a test prompt",
        template_version="vp-1",
        input_hash="sha256:test",
        **kw,
    )


def test_registry() -> None:
    names = {c.name for c in list_backends()}
    assert names == {"fake_local", "wan22_vace", "wan22_fun_camera", "ltx098_depth", "cosmos_transfer25"}
    for name in names:
        b = get_backend(name)
        assert isinstance(b, VideoBackend)
        assert b.capabilities().name == name
    wan = get_backend("wan22_vace").capabilities()
    assert (wan.fps, wan.frame_rule, wan.resolutions["standard"]) == (16, "4n+1", (1280, 720))
    ltx = get_backend("ltx098_depth").capabilities()
    assert (ltx.fps, ltx.frame_rule) == (24, "8n+1")
    with pytest.raises(VideoError) as e:
        get_backend("nope")
    assert e.value.code == "unknown_backend"


def test_fake_render_end_to_end(pass_set: Path, tmp_path: Path) -> None:
    progress: list[float] = []
    res = get_backend("fake_local").render(
        _inputs(pass_set, weather="fog"),
        RenderParams(seed=7, resolution=(W, H)),
        tmp_path,
        progress_cb=lambda f, _m: progress.append(f),
    )
    assert res.frames == 49 and res.fps == 16 and res.resolution == (W, H)
    assert res.gpu.type == "cpu-fake" and res.gpu.seconds == 0 and res.gpu.cost_estimate_usd == 0
    assert res.model_versions == {"base": "fake-1"}
    assert res.seed == 7 and res.template_version == "vp-1" and res.input_hash == "sha256:test"
    assert progress[-1] == 1.0
    assert len(res.control_frames) == 49 and res.control_frames[-1] == 72
    frames = read_video(res.video_path)
    assert len(frames) == 49 and frames[0].shape == (H, W, 3)
    sbs = render_side_by_side_mp4(pass_set, res.video_path, res.control_frames, tmp_path / "sbs.mp4", res.fps)
    assert sbs.frames == 49 and sbs.width == 2 * W
    record = json.loads((tmp_path / "render.json").read_text())
    assert record["params"]["steps"] == 1 and record["gpu"]["price_table_version"] == PRICE_TABLE_VERSION


def test_fake_render_seed_changes_output(pass_set: Path, tmp_path: Path) -> None:
    be = get_backend("fake_local")
    a = be.render(_inputs(pass_set), RenderParams(seed=1, resolution=(W, H)), tmp_path / "a")
    b = be.render(_inputs(pass_set), RenderParams(seed=2, resolution=(W, H)), tmp_path / "b")
    fa, fb = read_video(a.video_path), read_video(b.video_path)
    assert not np.array_equal(fa[0], fb[0])


def test_fake_render_cancel(pass_set: Path, tmp_path: Path) -> None:
    ev = threading.Event()
    ev.set()
    with pytest.raises(VideoError) as e:
        get_backend("fake_local").render(
            _inputs(pass_set), RenderParams(resolution=(W, H)), tmp_path, None, ev
        )
    assert e.value.code == "cancelled"
    assert not (tmp_path / "video.mp4").exists()


def test_param_validation(pass_set: Path, tmp_path: Path) -> None:
    ltx = get_backend("ltx098_depth")
    for params in (
        RenderParams(tier="high"),  # LTX has no high tier
        RenderParams(controls=["edge"]),  # depth required / edge unsupported
        RenderParams(resolution=(1280, 720)),  # not a multiple of 32
    ):
        with pytest.raises(VideoError) as e:
            ltx.render(_inputs(pass_set), params, tmp_path)
        assert e.value.code == "unsupported_backend_params"


def test_wan_through_local_fake_executor(pass_set: Path, tmp_path: Path) -> None:
    be = WanVaceBackend(executor=LocalFakeExecutor())
    res = be.render(
        _inputs(pass_set), RenderParams(seed=3, resolution=(W, H), controls=["depth", "edge"]), tmp_path
    )
    assert res.backend == "wan22_vace" and res.frames == 49 and res.fps == 16
    assert res.model_versions["base"].startswith("alibaba-pai/Wan2.2-VACE-Fun-A14B@")
    assert "Lightning" in res.model_versions["distill"]
    assert res.model_versions["executor"].startswith("local_fake")
    assert res.params["steps"] == 4 and res.params["guidance"] == 1.0 and res.gpu.type == "cpu-fake"
    high = be.models(RenderParams(tier="high"))
    assert [m.role for m in high] == ["base"]  # undistilled HQ: no Lightning LoRA


def test_ltx_frames_through_local_fake_executor(pass_set: Path, tmp_path: Path) -> None:
    res = Ltx098DepthBackend(executor=LocalFakeExecutor()).render(
        _inputs(pass_set), RenderParams(resolution=(256, 160)), tmp_path
    )
    assert res.frames == 73 and res.fps == 24  # 3 s at 24 fps, 8n+1
    assert "LTX-Video-ICLoRA-depth-13b-0.9.7" in res.model_versions["control"]


@pytest.mark.parametrize(
    "model_id",
    [
        "Lightricks/LTX-2",
        "Lightricks/LTX-2.5",
        "lightricks/ltx-2.3-22b-distilled",
        "someone/ltx2-fp8",
        "LTX_2",
    ],
)
def test_ltx2_ids_rejected(model_id: str) -> None:
    with pytest.raises(VideoError) as e:
        Ltx098DepthBackend(model_id=model_id)
    assert e.value.code == "blocked_model"
    assert "blocked" in e.value.message


@pytest.mark.parametrize(
    "model_id",
    [
        "Lightricks/LTX-Video-0.9.8-13B-distilled",
        "Lightricks/ltxv-2b-0.9.8-distilled",
        "Lightricks/LTX-Video-0.9.7-dev",
    ],
)
def test_ltx_09x_ids_allowed(model_id: str) -> None:
    check_ltx_model_id(model_id)


def test_cosmos_stub(pass_set: Path, tmp_path: Path) -> None:
    assert GUARDRAILS_ENABLED is True
    be = get_backend("cosmos_transfer25")
    with pytest.raises(VideoError, match="not implemented"):
        be.render(_inputs(pass_set), RenderParams(tier="high"), tmp_path)


def test_modal_executor_unconfigured(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # 1) package missing
    monkeypatch.setitem(sys.modules, "modal", None)
    req = ExecutorRequest(
        backend="wan22_vace",
        model_key="wan_vace",
        gpu_type="H100",
        model_versions={},
        prompt="p",
        seed=0,
        steps=4,
        guidance=1.0,
        num_frames=17,
        fps=16,
        width=64,
        height=64,
    )
    with pytest.raises(VideoError) as e:
        ModalExecutor().run(req, b"")
    assert e.value.code == "gpu_unavailable" and e.value.message == GPU_UNAVAILABLE_MESSAGE
    assert not e.value.retryable
    # 2) package present but no token
    monkeypatch.setitem(sys.modules, "modal", type(sys)("modal"))
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(VideoError) as e2:
        ModalExecutor().run(req, b"")
    assert e2.value.code == "gpu_unavailable"
    assert "DE_VIDEO_EXECUTOR=modal" in e2.value.message


def test_wan_with_modal_env_fails_cleanly(
    monkeypatch: pytest.MonkeyPatch, pass_set: Path, tmp_path: Path
) -> None:
    monkeypatch.setenv("DE_VIDEO_EXECUTOR", "modal")
    monkeypatch.setitem(sys.modules, "modal", None)
    assert get_executor().name == "modal"
    with pytest.raises(VideoError) as e:
        get_backend("wan22_vace").render(_inputs(pass_set), RenderParams(resolution=(W, H)), tmp_path)
    assert e.value.code == "gpu_unavailable"


def test_executor_default_is_fake(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DE_VIDEO_EXECUTOR", raising=False)
    assert get_executor().name == "local_fake"
    with pytest.raises(VideoError):
        get_executor("gcp")


class _Flaky:
    name = "flaky"

    def __init__(self, fails: int, retryable: bool) -> None:
        self.fails = fails
        self.retryable = retryable
        self.calls = 0

    def run(self, request, controls_npz, reference_png=None, progress_cb=None, cancel_event=None):  # type: ignore[no-untyped-def]
        self.calls += 1
        if self.calls <= self.fails:
            raise VideoError("gpu_unavailable", "boom", retryable=self.retryable)
        return ExecutorResponse(frames_jpeg=[], fps=16, width=1, height=1, gpu_type="H100", gpu_seconds=1.0)


def test_infra_retry_once_only_for_retryable() -> None:
    req = ExecutorRequest(
        backend="x",
        model_key="x",
        gpu_type="H100",
        model_versions={},
        prompt="p",
        seed=0,
        steps=1,
        guidance=1.0,
        num_frames=17,
        fps=16,
        width=8,
        height=8,
    )
    ok = _Flaky(1, True)
    run_with_infra_retry(ok, req, b"", None, None, None)
    assert ok.calls == 2
    twice = _Flaky(2, True)
    with pytest.raises(VideoError):
        run_with_infra_retry(twice, req, b"", None, None, None)
    assert twice.calls == 2
    model_err = _Flaky(1, False)
    with pytest.raises(VideoError):
        run_with_infra_retry(model_err, req, b"", None, None, None)
    assert model_err.calls == 1


def test_control_pack_roundtrip(pass_set: Path) -> None:
    ps = PassSet(pass_set)
    pack = build_control_pack(ps, 49, 16, (128, 72), ["depth", "edge"])
    assert pack.depth_u8.shape == (49, 72, 128) and pack.edge_u8 is not None
    assert pack.clay_gray is None and pack.depth_m is None  # fake-only extras are not sent to GPUs
    # ctl-2: sky is neutral mid-grey (127) and marked in a separate mask; nearest ≈ 255
    assert pack.sky_mask.any() and np.all(pack.depth_u8[pack.sky_mask] == 127)
    assert pack.depth_u8.max() >= 240 and pack.depth_u8[~pack.sky_mask].min() >= 1
    back = ControlPack.from_npz_bytes(pack.to_npz_bytes())
    assert np.array_equal(back.depth_u8, pack.depth_u8)
    assert back.sky_mask.dtype == np.bool_ and np.array_equal(back.sky_mask, pack.sky_mask)
    assert np.allclose(back.cameras[10].c2w, pack.cameras[10].c2w)
    d = back.depth_from_code(0)
    gt = ps.depth(0)
    small = gt[::2, ::2]
    ok = np.isfinite(small) & np.isfinite(d)
    assert np.median(np.abs(d[ok] - small[ok]) / small[ok]) < 0.05


def test_pricing() -> None:
    assert estimate_cost_usd("H100", 104.2) == pytest.approx(0.124, abs=1e-3)
    assert estimate_cost_usd("L40S", 90) == pytest.approx(0.0488, abs=1e-3)
    assert estimate_cost_usd("cpu-fake", 100) == 0.0
    with pytest.raises(KeyError):
        estimate_cost_usd("TPU", 1)


def test_modal_executor_waits_out_the_gpu_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    """Queue time is not billed: the client keeps polling past the job's own timeout and only
    passes that timeout to Modal (which caps the GPU time)."""
    import app.video.executor as ex_mod

    clock = {"t": 0.0}
    monkeypatch.setattr(ex_mod.time, "monotonic", lambda: clock["t"])
    seen: dict[str, object] = {}

    class Call:
        polls = 0
        cancelled = False

        def get(self, timeout: float) -> dict[str, object]:
            clock["t"] += 100.0  # every poll: 100 s of queue / render time
            Call.polls += 1
            if Call.polls < seen["ready_after"]:  # type: ignore[operator]
                raise TimeoutError
            return {
                "frames_jpeg": [],
                "fps": 16,
                "width": 64,
                "height": 64,
                "gpu_type": "H100",
                "gpu_seconds": 1.0,
                "cold_start_s": 0.0,
                "model_versions": {},
            }

        def cancel(self) -> None:
            Call.cancelled = True

    class Worker:
        class render:
            @staticmethod
            def spawn(*a: object) -> Call:
                return Call()

    class Cls:
        @staticmethod
        def from_name(app: str, name: str) -> Cls:
            return Cls()

        def with_options(self, gpu: str, timeout: int) -> type[Worker]:
            seen["timeout"] = timeout
            return Worker

    fake = type(sys)("modal")
    fake.Cls = Cls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modal", fake)
    monkeypatch.setattr(ex_mod, "modal_token_configured", lambda: True)
    req = ExecutorRequest(
        backend="wan22_fun_camera",
        model_key="wan_fun_camera",
        gpu_type="H100",
        model_versions={},
        prompt="p",
        seed=0,
        steps=4,
        guidance=1.0,
        num_frames=17,
        fps=16,
        width=64,
        height=64,
        timeout_s=300,
    )
    seen["ready_after"] = 9  # 900 s: far past timeout_s + 60, the old limit
    assert ModalExecutor(poll_s=0).run(req, b"").gpu_seconds == 1.0
    assert seen["timeout"] == 300 and not Call.cancelled
    Call.polls, clock["t"], seen["ready_after"] = 0, 0.0, 10**6
    with pytest.raises(VideoError) as e:
        ModalExecutor(poll_s=0, queue_allowance_s=600).run(req, b"")
    assert e.value.code == "render_failed" and Call.cancelled and clock["t"] > 900


def test_wan21_drafts_use_the_4_step_lora_file() -> None:
    from app.video.backends.wan_vace import WAN21_LIGHTX2V

    be = WanVaceBackend(base="wan21")
    p = RenderParams(tier="draft")
    assert be.uses_lightning(p) and WAN21_LIGHTX2V in be.models(p)
    assert WAN21_LIGHTX2V.repo_id.endswith("-Lightx2v") and len(WAN21_LIGHTX2V.revision) == 40
    assert WAN21_LIGHTX2V.filename and WAN21_LIGHTX2V.filename.startswith("loras/")
    assert be.video_params(p) == p  # 4 steps: no undistilled step floor
