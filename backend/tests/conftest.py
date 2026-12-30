"""Shared fixtures for the API tests (only used by tests that request them).

- `api_settings`: workspace in tmp_path, mock LLM, fake video executor, no web dist.
- `api_app` / `client`: the FastAPI app (lifespan run) with Blender replaced by `fake_render_passes`.
- `fake_render_passes`: writes a pass set per the pass-set contract by ray-casting the scene's object
  boxes and the ground plane at a small resolution — no Blender needed.
"""

from __future__ import annotations

import os
import shutil
import threading
import uuid
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.blender.runner import ALL_PASSES, COMPILER_VERSION, PassesCancelledError, PassSetResult
from app.media.passes import (
    CameraFrame,
    CameraJson,
    encode_normals,
    write_camera_json,
    write_depth_png,
    write_gray_png,
    write_rgb_png,
)
from app.scene import mathutil as mu
from app.scene.camera import camera_matrix, object_world_aabb, sample_shot
from app.scene.hashing import scene_hash
from app.schemas.scene import SceneGraph
from app.settings import Settings
from app.video.controls import depth_edges

FAKE_W, FAKE_H = 160, 90
NEAR, FAR = 0.1, 200.0
_SUN = np.array([0.4, 0.8, 0.45]) / np.linalg.norm([0.4, 0.8, 0.45])


def _raycast(
    c2w: npt.NDArray[np.float64], k: dict[str, float], boxes: list[tuple[Any, Any]], floor_y: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    u = (np.arange(FAKE_W) + 0.5 - k["cx"]) / k["fx"]
    v = -(np.arange(FAKE_H) + 0.5 - k["cy"]) / k["fy"]
    uu, vv = np.meshgrid(u, v)
    d = np.stack([uu, vv, -np.ones_like(uu)], axis=-1) @ c2w[:3, :3].T  # t along d = view-axis depth
    o = c2w[:3, 3]
    depth = np.full((FAKE_H, FAKE_W), np.inf)
    normal = np.zeros((FAKE_H, FAKE_W, 3))
    albedo = np.zeros((FAKE_H, FAKE_W, 3))
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = (floor_y - o[1]) / d[..., 1]
    hit = np.isfinite(tg) & (tg > NEAR)
    depth = np.where(hit, tg, depth)
    normal[hit] = [0.0, 1.0, 0.0]
    albedo[hit] = [0.5, 0.5, 0.5]
    for i, (lo, hi) in enumerate(boxes):
        lo_a, hi_a = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo_a - o) / d, (hi_a - o) / d
        tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
        tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
        hit = (tmax >= tmin) & (tmin > NEAR) & (tmin < depth)
        depth = np.where(hit, tmin, depth)
        p = o + tmin[..., None] * d
        c, half = (lo_a + hi_a) / 2, np.maximum((hi_a - lo_a) / 2, 1e-6)
        rel = (p - c) / half
        axis = np.argmax(np.abs(rel), axis=-1)
        n = np.zeros_like(p)
        np.put_along_axis(
            n, axis[..., None], np.sign(np.take_along_axis(rel, axis[..., None], axis=-1)), axis=-1
        )
        normal[hit] = n[hit]
        albedo[hit] = [0.3 + 0.1 * (i % 5), 0.4, 0.7 - 0.1 * (i % 4)]
    depth[depth >= FAR] = np.inf
    return depth, normal, albedo


def fake_render_passes(
    scene: SceneGraph,
    shot_id: str,
    out_dir: Path,
    *,
    passes: Sequence[str] = ALL_PASSES,
    resolution: tuple[int, int] | None = None,
    frame_step: int = 1,
    progress: Any = None,
    cancel: threading.Event | None = None,
    blender_bin: str | None = None,
    timeout_s: float = 0.0,
) -> PassSetResult:
    shot = scene.shot(shot_id)
    assert shot is not None
    fps = scene.render.fps
    boxes = [object_world_aabb(scene, o) for o in scene.objects if o.visible and o.asset.kind == "primitive"]
    boxes = [b for b in boxes if b[0][1] < b[1][1]]
    work = out_dir.parent / f".{out_dir.name}.fake-{uuid.uuid4().hex[:6]}"
    frames: list[CameraFrame] = []
    samples = sample_shot(shot, fps)
    for idx, s in enumerate(samples):
        if cancel is not None and cancel.is_set():
            shutil.rmtree(work, ignore_errors=True)
            raise PassesCancelledError("pass rendering was cancelled")
        c2w = np.asarray(camera_matrix(s), dtype=np.float64)
        k = mu.intrinsics(s["focal_length_mm"], FAKE_W, FAKE_H)
        depth, nrm_w, albedo = _raycast(c2w, k, boxes, scene.environment.floor_y)
        name = f"frame_{s['frame'] + 1:04d}.png"
        write_depth_png(work / "depth" / name, depth, NEAR, FAR)
        lam = np.clip(nrm_w @ _SUN, 0.0, 1.0)
        clay = np.where(
            np.isfinite(depth)[..., None], albedo * (0.3 + 0.7 * lam[..., None]), [0.6, 0.7, 0.85]
        )
        write_rgb_png(work / "clay" / name, np.rint(clay * 255).astype(np.uint8))
        write_rgb_png(work / "normal" / name, encode_normals(nrm_w @ c2w[:3, :3]))
        write_gray_png(work / "edge" / name, depth_edges(depth.astype(np.float32)))
        frames.append(
            CameraFrame(
                frame=s["frame"],
                t=s["t"],
                focal_length_mm=s["focal_length_mm"],
                fx=k["fx"],
                fy=k["fy"],
                cx=k["cx"],
                cy=k["cy"],
                c2w=c2w.tolist(),
            )
        )
        if progress is not None:
            progress((idx + 1) / len(samples), "fake")
    cam = CameraJson(
        scene_hash=scene_hash(scene),
        shot_id=shot_id,
        fps=fps,
        frame_count=len(frames),
        width=FAKE_W,
        height=FAKE_H,
        near=NEAR,
        far=FAR,
        frames=frames,
    )
    write_camera_json(work / "camera.json", cam)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.replace(work, out_dir)
    return PassSetResult(
        out_dir=out_dir,
        shot_id=shot_id,
        scene_hash=cam.scene_hash,
        passes=[p for p in ALL_PASSES if p in passes],
        frame_count=len(frames),
        fps=fps,
        width=FAKE_W,
        height=FAKE_H,
        near=NEAR,
        far=FAR,
        compiler_version=COMPILER_VERSION,
    )


@pytest.fixture(autouse=True)
def _no_real_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never use the developer's .env LLM provider or keys (no paid calls, no flakiness).
    Environment variables take precedence over .env in pydantic-settings; tests that need a provider
    set it explicitly."""
    monkeypatch.setenv("DE_LLM_PROVIDER", "mock")
    for var in ("DE_LLM_MODEL", "DE_LLM_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(key, "")


@pytest.fixture
def api_settings(tmp_path: Path) -> Settings:
    return Settings(
        workspace=tmp_path / "workspace",
        llm_provider="mock",
        video_executor="fake",
        web_dist=tmp_path / "no_web_dist",
        log_json=True,
        log_level="WARNING",
    )


@pytest.fixture
def api_app(api_settings: Settings) -> Iterator[FastAPI]:
    from app.main import create_app

    app = create_app(api_settings)
    app.state.ctx.services.pass_renderer = fake_render_passes
    yield app
    app.state.ctx.runner.shutdown(wait=True)


@pytest.fixture
def client(api_app: FastAPI) -> Iterator[TestClient]:
    with TestClient(api_app) as c:
        yield c
