"""MP4 encoding with OpenCV's VideoWriter (CMP-06).

The opencv-python-headless wheel bundles an **LGPL** FFmpeg build (no ``--enable-gpl``, no
libx264). We never shell out to an ``ffmpeg`` binary (which may be a GPL build).

Codec preference (first that round-trips wins, probed once per process):

1. ``avc1`` – H.264, browser-playable. On macOS the bundled FFmpeg encodes it with Apple's
   VideoToolbox (``h264_videotoolbox``); Linux wheels usually have no H.264 encoder.
   H.264 patent-pool licensing is an open legal question (docs/09 §5 #9).
2. ``vp09`` – VP9 in MP4 via the bundled libvpx (BSD); plays in Chrome/Firefox/Edge and
   recent Safari.
3. ``mp4v`` – MPEG-4 Part 2; always available but not playable in most browsers.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterable, Iterator
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel

from app.media.passes import U8Image

CODEC_PREFERENCE: tuple[str, ...] = ("avc1", "vp09", "mp4v")
BROWSER_PLAYABLE = {"avc1": True, "vp09": True, "mp4v": False}


class MediaError(Exception):
    code = "media_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class EncodeInfo(BaseModel):
    path: str
    codec: str
    browser_playable: bool
    frames: int
    fps: float
    width: int
    height: int


def _try_codec(codec: str, folder: Path) -> bool:
    path = folder / f"probe_{codec}.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*codec), 8.0, (64, 48))
    try:
        if not writer.isOpened():
            return False
        for i in range(3):
            writer.write(np.full((48, 64, 3), 40 * i, dtype=np.uint8))
    finally:
        writer.release()
    if not path.is_file() or path.stat().st_size == 0:
        return False
    cap = cv2.VideoCapture(str(path))
    try:
        ok, _ = cap.read()
        return bool(ok)
    finally:
        cap.release()


@lru_cache(maxsize=1)
def available_codec() -> str:
    """First codec in CODEC_PREFERENCE that encodes and decodes on this machine."""
    with tempfile.TemporaryDirectory(prefix="de_codec_probe_") as tmp:
        for codec in CODEC_PREFERENCE:
            if _try_codec(codec, Path(tmp)):
                return codec
    raise MediaError("No MP4 encoder is available in this OpenCV build (tried avc1, vp09, mp4v).")


def _even(n: int) -> int:
    return n - (n % 2)


def write_mp4(frames: Iterable[U8Image], path: Path, fps: float, codec: str | None = None) -> EncodeInfo:
    """Encode RGB uint8 frames to MP4. Odd dimensions are cropped to even (H.264 needs 4:2:0)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    chosen = codec or available_codec()
    it: Iterator[U8Image] = iter(frames)
    try:
        first = next(it)
    except StopIteration as exc:
        raise MediaError("Cannot encode a video with zero frames.") from exc
    if first.ndim != 3 or first.shape[2] != 3 or first.dtype != np.uint8:
        raise MediaError("Frames must be HxWx3 uint8 RGB.")
    h, w = _even(first.shape[0]), _even(first.shape[1])
    tmp_path = path.with_suffix(".partial.mp4")
    writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter.fourcc(*chosen), float(fps), (w, h))
    if not writer.isOpened():
        raise MediaError(f"OpenCV could not open an MP4 writer with codec {chosen!r}.")
    count = 0
    try:
        for frame in _chain(first, it):
            if frame.shape[0] < h or frame.shape[1] < w:
                raise MediaError("All frames of a video must have the same size.")
            writer.write(cv2.cvtColor(np.ascontiguousarray(frame[:h, :w]), cv2.COLOR_RGB2BGR))
            count += 1
    finally:
        writer.release()
    tmp_path.replace(path)  # atomic: no half-written file at the final path (NFR-REL-02)
    return EncodeInfo(
        path=str(path),
        codec=chosen,
        browser_playable=BROWSER_PLAYABLE.get(chosen, False),
        frames=count,
        fps=float(fps),
        width=w,
        height=h,
    )


def _chain(first: U8Image, rest: Iterator[U8Image]) -> Iterator[U8Image]:
    yield first
    yield from rest


def read_video(path: Path, max_frames: int | None = None) -> list[U8Image]:
    """Decode an MP4 to a list of RGB uint8 frames."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise MediaError(f"Cannot open video {path}.")
    out: list[U8Image] = []
    try:
        while max_frames is None or len(out) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            out.append(np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8))
    finally:
        cap.release()
    return out


def iter_video(path: Path) -> Iterator[U8Image]:
    """Decode an MP4 frame by frame (RGB uint8) without holding the whole video in memory (4K upscale)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise MediaError(f"Cannot open video {path}.")
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            yield np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
    finally:
        cap.release()


def video_info(path: Path) -> tuple[int, int, float, int]:
    """(width, height, fps, frame_count) from the container header."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise MediaError(f"Cannot open video {path}.")
    try:
        return (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            float(cap.get(cv2.CAP_PROP_FPS)),
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()


def video_fps(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    try:
        return float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()
