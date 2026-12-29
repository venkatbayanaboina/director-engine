"""Stitch per-shot render videos into one sequence MP4 in timeline order (FR-VID-13).

Every shot contributes exactly round(duration_s × fps) frames at the output frame rate, so the output
duration (frames / fps) equals the sum of the shot durations (to within one frame of rounding per shot).
The output frame rate and size are those of the first shot's video; other shots are resampled in time
(output frame k of a shot shows source frame round(k / fps × source_fps), clamped) and resized (area
interpolation) to the first shot's size. Frames are decoded and encoded streaming (OpenCV, avc1
preferred — `app.media.encode.write_mp4`), so memory stays at a few frames.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.media.encode import EncodeInfo, MediaError, write_mp4
from app.media.passes import U8Image


@dataclass(frozen=True)
class SequenceItem:
    video_path: Path
    duration_s: float
    label: str = ""


@dataclass(frozen=True)
class ShotSpan:
    label: str
    frames: int
    source_fps: float
    source_frames: int


def _probe(path: Path) -> tuple[float, int, int, int]:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise MediaError(f"Cannot open video {path.name}.")
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if fps <= 0 or w <= 0 or h <= 0:
        raise MediaError(f"Video {path.name} has no usable frame rate or size.")
    return fps, n, w, h


def _frames_of(
    item: SequenceItem, out_fps: float, size: tuple[int, int], spans: list[ShotSpan]
) -> Iterator[U8Image]:
    src_fps, n_src, _, _ = _probe(item.video_path)
    n_out = max(1, round(item.duration_s * out_fps))
    spans.append(ShotSpan(item.label, n_out, src_fps, n_src))
    cap = cv2.VideoCapture(str(item.video_path))
    try:
        cur: U8Image | None = None
        cur_idx = -1
        for k in range(n_out):
            want = min(round(k / out_fps * src_fps), max(n_src - 1, 0))
            while cur_idx < want:
                ok, bgr = cap.read()
                if not ok:
                    break
                cur_idx += 1
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if (rgb.shape[1], rgb.shape[0]) != size:
                    rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
                cur = np.asarray(rgb, dtype=np.uint8)
            if cur is None:
                raise MediaError(f"Video {item.video_path.name} has no decodable frames.")
            yield cur
    finally:
        cap.release()


def stitch_sequence(items: Sequence[SequenceItem], out_path: Path) -> tuple[EncodeInfo, list[ShotSpan]]:
    """Concatenate the items (already in timeline order) into `out_path`."""
    if not items:
        raise MediaError("A sequence needs at least one shot.")
    fps, _, w, h = _probe(items[0].video_path)
    size = (w - w % 2, h - h % 2)
    spans: list[ShotSpan] = []

    def all_frames() -> Iterator[U8Image]:
        for it in items:
            yield from _frames_of(it, fps, size, spans)

    info = write_mp4(all_frames(), out_path, fps)
    return info, spans
