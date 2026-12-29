"""Side-by-side videos (FR-VID-08) and pass previews (FR-PAS-07)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import cv2
import numpy as np

from app.media.encode import EncodeInfo, write_mp4
from app.media.passes import FloatImage, PassSet, U8Image


def _fit_height(img: U8Image, height: int) -> U8Image:
    if img.shape[0] == height:
        return img
    width = max(2, round(img.shape[1] * height / img.shape[0]))
    out: U8Image = np.asarray(cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA), dtype=np.uint8)
    return out


def _label(img: U8Image, text: str) -> U8Image:
    out = np.ascontiguousarray(img.copy())
    scale = max(0.35, img.shape[0] / 720.0 * 0.9)
    thick = max(1, round(scale * 2))
    org = (max(4, round(8 * scale)), max(12, round(28 * scale)))
    cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return out


def hstack_frames(
    left: U8Image, right: U8Image, labels: tuple[str, str] | None = ("blockout", "render")
) -> U8Image:
    h = right.shape[0]
    a = _fit_height(left, h)
    b = right
    if labels:
        a, b = _label(a, labels[0]), _label(b, labels[1])
    out: U8Image = np.concatenate([a, b], axis=1)
    return out


def side_by_side_mp4(
    left: Sequence[U8Image],
    right: Sequence[U8Image],
    path: Path,
    fps: float,
    labels: tuple[str, str] | None = ("blockout", "render"),
) -> EncodeInfo:
    """Blockout/clay | render. Both sequences must already be on the same frame grid."""
    if len(left) != len(right):
        raise ValueError(f"side-by-side needs equal frame counts (got {len(left)} and {len(right)}).")

    def gen() -> Iterator[U8Image]:
        for a, b in zip(left, right, strict=True):
            yield hstack_frames(a, b, labels)

    return write_mp4(gen(), path, fps)


def depth_to_vis(depth: FloatImage, near: float, far: float) -> U8Image:
    """Inverse-depth visualization (near = bright, sky = black), RGB uint8."""
    inv = np.where(np.isfinite(depth), 1.0 / np.maximum(depth, near), 0.0)
    lo, hi = 1.0 / far, 1.0 / near
    g = np.clip((inv - lo) / (hi - lo), 0.0, 1.0)
    g = np.sqrt(g)  # perceptual stretch so mid-range depth is visible
    u8 = np.rint(g * 255.0).astype(np.uint8)
    out: U8Image = np.repeat(u8[:, :, None], 3, axis=2)
    return out


def pass_preview_mp4(pass_dir: Path, out_path: Path) -> EncodeInfo:
    """FR-PAS-07: MP4 preview of the depth (left) and clay (right) passes at the authored fps."""
    ps = PassSet(pass_dir)
    cam = ps.camera
    has_clay = ps.has("clay")

    def gen() -> Iterator[U8Image]:
        for i in range(ps.n_frames):
            vis = depth_to_vis(ps.depth(i), cam.near, cam.far)
            if has_clay:
                yield hstack_frames(vis, ps.clay(i), ("depth", "clay"))
            else:
                yield vis

    return write_mp4(gen(), out_path, cam.fps)


def render_side_by_side_mp4(
    pass_dir: Path, video_path: Path, control_frames: Sequence[int], out_path: Path, fps: float
) -> EncodeInfo:
    """FR-VID-08 for a finished render: clay pass frames picked with the render's
    ``RenderResult.control_frames`` (authored index per output frame) | the rendered video."""
    from app.media.encode import read_video

    ps = PassSet(pass_dir)
    render = read_video(video_path)
    if len(render) != len(control_frames):
        raise ValueError(
            f"video has {len(render)} frames but {len(control_frames)} control frames were given"
        )
    source = (
        ps.clay if ps.has("clay") else (lambda i: depth_to_vis(ps.depth(i), ps.camera.near, ps.camera.far))
    )
    left = [source(i) for i in control_frames]
    return side_by_side_mp4(left, render, out_path, fps)
