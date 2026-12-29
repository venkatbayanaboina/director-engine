"""Synthetic pass sets for VIDEO/SCORING tests (no Blender needed).

Depth is ray-cast analytically for a ground plane and a few axis-aligned boxes, using the
canonical camera from ``app.scene.camera`` / ``app.scene.mathutil``, and written exactly per the
pass-set contract (linear16 depth, camera.json camjson-1, 1-based frame files).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt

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
from app.scene.camera import camera_matrix, sample_shot
from app.schemas.scene import CameraKeyframe, Shot
from app.video.controls import depth_edges

NEAR, FAR = 0.1, 100.0
GROUND_HALF = 25.0
# (min corner, max corner, RGB albedo)
BOXES: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[int, int, int]]] = [
    ((-1.0, 0.0, -1.0), (1.0, 1.6, 1.0), (200, 60, 50)),
    ((2.0, 0.0, -3.0), (3.2, 2.8, -1.8), (60, 160, 70)),
    ((-3.5, 0.0, 1.0), (-2.5, 0.9, 2.4), (70, 90, 200)),
    ((-1.5, 0.0, -6.0), (1.5, 4.0, -5.0), (180, 180, 60)),
]
SUN = np.array([0.4, 0.8, 0.45]) / np.linalg.norm([0.4, 0.8, 0.45])


def make_shot(duration_s: float = 3.0, moving: bool = True) -> Shot:
    if moving:
        kfs = [
            CameraKeyframe(t=0.0, position=[6.0, 2.6, 8.0], look_at=[0.0, 0.8, -1.0], focal_length_mm=30.0),
            CameraKeyframe(
                t=duration_s, position=[-2.5, 2.0, 9.0], look_at=[0.0, 0.8, -1.0], focal_length_mm=34.0
            ),
        ]
    else:
        kfs = [
            CameraKeyframe(t=0.0, position=[4.0, 2.2, 8.0], look_at=[0.0, 0.8, -1.0], focal_length_mm=30.0),
            CameraKeyframe(
                t=duration_s, position=[4.0, 2.2, 8.0], look_at=[0.0, 0.8, -1.0], focal_length_mm=30.0
            ),
        ]
    return Shot(
        id="shot_1", order=0, duration_s=duration_s, preset="custom", focus_target="box_a", keyframes=kfs
    )


def _raycast(
    c2w: npt.NDArray[np.float64], k: dict[str, float], w: int, h: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return (view-axis depth with inf for sky, world normals, albedo RGB 0..1)."""
    u = (np.arange(w) + 0.5 - k["cx"]) / k["fx"]
    v = -(np.arange(h) + 0.5 - k["cy"]) / k["fy"]
    uu, vv = np.meshgrid(u, v)
    dirs_cam = np.stack([uu, vv, -np.ones_like(uu)], axis=-1)  # t along this = view-axis depth
    r, o = c2w[:3, :3], c2w[:3, 3]
    d = dirs_cam @ r.T
    depth = np.full((h, w), np.inf)
    normal = np.zeros((h, w, 3))
    albedo = np.zeros((h, w, 3))
    # ground plane y = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = -o[1] / d[..., 1]
    hit = np.isfinite(tg) & (tg > NEAR)
    px, pz = o[0] + tg * d[..., 0], o[2] + tg * d[..., 2]
    hit &= (np.abs(px) <= GROUND_HALF) & (np.abs(pz) <= GROUND_HALF)
    depth = np.where(hit, tg, depth)
    normal[hit] = [0.0, 1.0, 0.0]
    albedo[hit] = [0.55, 0.55, 0.55]
    for lo, hi, col in BOXES:
        lo_a, hi_a = np.array(lo), np.array(hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo_a - o) / d
            t2 = (hi_a - o) / d
        tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
        tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
        hit = (tmax >= tmin) & (tmin > NEAR) & (tmin < depth)
        depth = np.where(hit, tmin, depth)
        p = o + tmin[..., None] * d
        c = (lo_a + hi_a) / 2
        half = (hi_a - lo_a) / 2
        rel = (p - c) / half
        axis = np.argmax(np.abs(rel), axis=-1)
        n = np.zeros_like(p)
        np.put_along_axis(
            n, axis[..., None], np.sign(np.take_along_axis(rel, axis[..., None], axis=-1)), axis=-1
        )
        normal[hit] = n[hit]
        albedo[hit] = np.array(col) / 255.0
    depth[depth >= FAR] = np.inf
    return depth, normal, albedo


def write_synthetic_pass_set(
    out_dir: Path,
    *,
    duration_s: float = 3.0,
    fps: int = 24,
    width: int = 256,
    height: int = 144,
    moving: bool = True,
) -> tuple[Path, CameraJson]:
    """Write passes/{shot_1}/ under out_dir and return (pass_dir, camera)."""
    shot = make_shot(duration_s, moving)
    pass_dir = out_dir / "passes" / "shot_1"
    frames: list[CameraFrame] = []
    for s in sample_shot(shot, fps):
        c2w = np.asarray(camera_matrix(s), dtype=np.float64)
        k = mu.intrinsics(s["focal_length_mm"], width, height)
        depth, nrm_w, albedo = _raycast(c2w, k, width, height)
        name_idx = s["frame"]
        write_depth_png(pass_dir / "depth" / f"frame_{name_idx + 1:04d}.png", depth, NEAR, FAR)
        lam = np.clip(nrm_w @ SUN, 0.0, 1.0)
        clay = np.where(
            np.isfinite(depth)[..., None], albedo * (0.3 + 0.7 * lam[..., None]), [0.6, 0.7, 0.85]
        )
        write_rgb_png(
            pass_dir / "clay" / f"frame_{name_idx + 1:04d}.png", np.rint(clay * 255).astype(np.uint8)
        )
        nrm_c = nrm_w @ c2w[:3, :3]  # world → camera (R^T n), row-vector form
        write_rgb_png(pass_dir / "normal" / f"frame_{name_idx + 1:04d}.png", encode_normals(nrm_c))
        write_gray_png(
            pass_dir / "edge" / f"frame_{name_idx + 1:04d}.png", depth_edges(depth.astype(np.float32))
        )
        frames.append(
            CameraFrame(
                frame=name_idx,
                t=s["t"],
                focal_length_mm=s["focal_length_mm"],
                fx=k["fx"],
                fy=k["fy"],
                cx=k["cx"],
                cy=k["cy"],
                c2w=c2w.tolist(),
            )
        )
    cam = CameraJson(
        scene_hash="sha256:synthetic",
        shot_id="shot_1",
        fps=fps,
        frame_count=len(frames),
        width=width,
        height=height,
        near=NEAR,
        far=FAR,
        frames=frames,
    )
    write_camera_json(pass_dir / "camera.json", cam)
    return pass_dir, cam
