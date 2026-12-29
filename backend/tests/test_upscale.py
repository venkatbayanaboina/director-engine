"""Upscale stage to 1080p / 1440p / 4K (ADR-018): sizes, streaming upscaler, job, API, provenance."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.media.encode import read_video, video_info, write_mp4
from app.video.base import VideoError
from app.video.upscale import (
    UPSCALERS,
    check_upscale,
    lanczos_frame,
    output_size,
    upscale_video,
)
from tests.test_api_renders import API, short_scene_lock, wait_job


def test_output_size_fits_box_keeps_aspect_and_multiple_of_8() -> None:
    assert output_size(1280, 720, "2160p") == (3840, 2160)
    assert output_size(1280, 704, "2160p") == (3840, 2112)  # LTX grid
    assert output_size(832, 480, "1080p") == (1872, 1080)
    assert output_size(1280, 720, "1440p") == (2560, 1440)
    for w, h in [output_size(1280, 704, t) for t in ("1080p", "1440p", "2160p")]:
        assert w % 8 == 0 and h % 8 == 0
    with pytest.raises(VideoError) as e:
        output_size(1920, 1080, "1080p")
    assert e.value.code == "unsupported_backend_params"


def test_check_upscale_rejects_unknown() -> None:
    assert check_upscale("2160p", "seedvr2_3b").remote
    for target, model in (("8k", "lanczos"), ("2160p", "esrgan_nc")):
        with pytest.raises(VideoError):
            check_upscale(target, model)
    assert all(not u.license.lower().startswith(("cc-by-nc", "non-commercial")) for u in UPSCALERS.values())


def test_lanczos_frame_preserves_content() -> None:
    rng = np.random.default_rng(0)
    small = rng.integers(0, 255, (36, 64, 3), dtype=np.uint8)
    up = lanczos_frame(small, (192, 108))
    assert up.shape == (108, 192, 3) and up.dtype == np.uint8
    back = np.asarray(cv2.resize(up, (64, 36), interpolation=cv2.INTER_AREA), dtype=np.float64)
    assert np.abs(back - small.astype(np.float64)).mean() < 25.0  # same picture, not invented content


def _clip(path: Path, w: int = 320, h: int = 180, n: int = 9) -> Path:
    frames = []
    for i in range(n):
        f = np.zeros((h, w, 3), np.uint8)
        f[:, : w // 2] = (200, 40, 40)
        f[h // 3 : h // 2, (i * 10) % w : (i * 10) % w + 30] = 255
        frames.append(f)
    write_mp4(frames, path, 16.0)
    return path


def test_upscale_video_streams_and_hooks_every_frame(tmp_path: Path) -> None:
    src = _clip(tmp_path / "src.mp4")
    calls: list[tuple[int, int]] = []

    def hook(rgb: np.ndarray) -> np.ndarray:
        calls.append(rgb.shape[:2])
        return rgb

    meta = upscale_video(src, tmp_path / "out.mp4", target="1080p", model="seedvr2_3b", frame_hook=hook)
    assert meta.simulated and meta.gpu["type"] == "cpu-fake" and meta.gpu["cost_estimate_usd"] == 0.0
    assert meta.gpu["projected_cost_usd"] > 0.0  # what the real GPU would cost (estimate)
    assert meta.resolution == [1920, 1080] and meta.source_resolution == [320, 180]
    assert meta.frames == 9 and len(calls) == 9 and set(calls) == {(1080, 1920)}
    w, h, fps, n = video_info(tmp_path / "out.mp4")
    assert (w, h, n) == (1920, 1080, 9) and abs(fps - 16.0) < 0.01
    assert "simulated" in meta.model_versions["executor"]


def test_upscale_cancel(tmp_path: Path) -> None:
    import threading

    ev = threading.Event()
    ev.set()
    with pytest.raises(VideoError) as e:
        upscale_video(
            _clip(tmp_path / "s.mp4"), tmp_path / "o.mp4", target="1080p", model="lanczos", cancel_event=ev
        )
    assert e.value.code == "cancelled"


def _render(client: TestClient, extra: dict[str, object] | None = None) -> tuple[str, dict[str, object]]:
    _, _, lock_id, shot_id = short_scene_lock(client)
    body: dict[str, object] = {"backend": "fake_local", "tier": "draft", "seed": 7, "side_by_side": False}
    body.update(extra or {})
    r = client.post(f"{API}/locks/{lock_id}/shots/{shot_id}/renders", json=body)
    assert r.status_code == 202, r.text
    job = wait_job(client, r.json()["job_id"], timeout=300)
    assert job["status"] == "succeeded", job
    return str(job["result"]["render_id"]), job


def test_upscale_endpoint_job_cache_and_provenance(client: TestClient) -> None:
    assert {u["id"] for u in client.get(f"{API}/upscalers").json()["items"]} >= {"lanczos", "seedvr2_3b"}
    rid, _ = _render(client)
    bad = client.post(f"{API}/renders/{rid}/upscale", json={"target": "2160p", "model": "nope"})
    assert bad.status_code == 422
    r = client.post(f"{API}/renders/{rid}/upscale", json={"target": "1080p", "model": "lanczos"})
    assert r.status_code == 202, r.text
    job = wait_job(client, r.json()["job_id"], timeout=300)
    assert job["status"] == "succeeded", job
    up = job["result"]["upscale"]
    assert up["resolution"] == [1920, 1080] and up["source_resolution"] == [640, 360]
    assert up["provenance"]["c2pa"] is True and up["provenance"]["watermark"]

    render = client.get(f"{API}/renders/{rid}").json()
    assert render["urls"]["upscaled"]["1080p_lanczos"].endswith("video_1080p_lanczos.mp4")
    assert render["resolution"] == [640, 360]  # the scored take is unchanged
    assert client.get(render["urls"]["upscaled"]["1080p_lanczos"]).status_code == 200

    again = client.post(f"{API}/renders/{rid}/upscale", json={"target": "1080p", "model": "lanczos"})
    assert again.status_code == 200 and again.json()["cached"] is True

    prov = client.get(f"{API}/renders/{rid}/provenance", params={"upscale": "1080p_lanczos"}).json()
    assert prov["labelled"] and prov["provenance"]["c2pa"] is True
    assert prov["verification"]["watermark"]["matches_render"]
    assert "c2pa.resized" in prov["verification"]["c2pa"]["actions"]
    assert client.get(f"{API}/renders/{rid}/provenance", params={"upscale": "2160p_x"}).status_code == 404


def test_render_with_upscale_option(client: TestClient) -> None:
    rid, job = _render(client, {"upscale": {"target": "1080p", "model": "lanczos"}})
    assert job["result"]["upscale"]["resolution"] == [1920, 1080]
    render = client.get(f"{API}/renders/{rid}").json()
    assert [u["key"] for u in render["upscales"]] == ["1080p_lanczos"]
    frames = read_video(Path(client.app.state.ctx.store.ws.abs(render["upscales"][0]["path"])), max_frames=1)  # type: ignore[attr-defined]
    assert frames[0].shape == (1080, 1920, 3)


def test_ensure_watermark_carries_or_reembeds(tmp_path: Path) -> None:
    from app.jobs.upscale_job import ensure_watermark
    from app.platform import watermark as wm

    payload, key = wm.make_payload("rnd_x", "director-engine"), "test-key"
    plain = _clip(tmp_path / "plain.mp4", 640, 360, 12)
    frames = read_video(plain)
    write_mp4([wm.embed_frame(f, payload, key) for f in frames], tmp_path / "marked.mp4", 16.0)
    for name, expected in (("marked.mp4", "carried_from_source"), ("plain.mp4", "embedded_after_upscale")):
        out = tmp_path / f"up_{name}"
        upscale_video(tmp_path / name, out, target="1080p", model="lanczos")
        info = ensure_watermark(out, payload, key)
        assert info["method"] == expected, info
        det = wm.detect_frames(read_video(out, max_frames=12), key, expected=payload)
        assert det.detected and det.payload == payload


def test_modal_without_token_is_gpu_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import app.video.upscale as ups

    monkeypatch.setattr(ups, "modal_token_configured", lambda: False)
    with pytest.raises(VideoError) as e:
        upscale_video(
            _clip(tmp_path / "s.mp4"),
            tmp_path / "o.mp4",
            target="1080p",
            model="seedvr2_3b",
            executor="modal",
        )
    assert e.value.code == "gpu_unavailable"
    assert not (tmp_path / "o.mp4").exists()


def test_modal_stream_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The client side of backend/gpu/upscale_app.py: JPEG chunk lists, then one metadata dict."""
    import types

    import app.video.upscale as ups

    seen: dict[str, object] = {}

    class Method:
        def remote_gen(self, request: dict[str, object], video: bytes):  # type: ignore[no-untyped-def]
            seen["request"], seen["bytes"] = request, len(video)
            w, h = int(request["width"]), int(request["height"])  # type: ignore[call-overload]
            frame = cv2.imencode(".jpg", np.full((h, w, 3), 90, np.uint8))[1].tobytes()
            for _ in range(2):
                yield [frame] * 4  # CHUNK-sized lists
            yield [frame]
            yield {"gpu_seconds": 12.5, "cold_start_s": 3.0}

    class Worker:
        upscale = Method()

    class Cls:
        @staticmethod
        def from_name(app: str, cls: str) -> Cls:
            seen["target"] = (app, cls)
            return Cls()

        def with_options(self, gpu: str):  # type: ignore[no-untyped-def]
            seen["gpu"] = gpu
            return Worker

    fake = types.SimpleNamespace(Cls=Cls)
    real_import = ups.importlib.import_module
    monkeypatch.setattr(ups.importlib, "import_module", lambda n: fake if n == "modal" else real_import(n))
    monkeypatch.setattr(ups, "modal_token_configured", lambda: True)

    meta = upscale_video(
        _clip(tmp_path / "s.mp4"), tmp_path / "o.mp4", target="1080p", model="seedvr2_3b", executor="modal"
    )
    assert seen["target"] == (ups.MODAL_UPSCALE_APP, ups.MODAL_UPSCALE_CLASS) and seen["gpu"] == "H100"
    assert seen["request"] == {  # type: ignore[comparison-overlap]
        "model": "seedvr2_3b",
        "model_versions": UPSCALERS["seedvr2_3b"].model_versions,
        "width": 1920,
        "height": 1080,
        "fps": 16.0,
        "upscale_version": ups.UPSCALE_VERSION,
    }
    assert not meta.simulated and meta.frames == 9
    assert (
        meta.gpu["seconds"] == 12.5 and meta.gpu["cold_start_s"] == 3.0 and meta.gpu["cost_estimate_usd"] > 0
    )
    assert video_info(tmp_path / "o.mp4")[:2] == (1920, 1080)
