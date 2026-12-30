"""Long shots as chained segments (quality plan Q5).

A video model renders at most ``caps.max_frames`` frames (Wan 2.1/2.2 VACE: 81 = 5 s at 16 fps).
A longer shot is split into segments on the backend's native frame grid that **overlap** by
``SEGMENT_OVERLAP`` frames (seg-2; seg-1 shared a single frame, and the first GPU check showed a
visible jump at the join).

Segment i + 1 starts ``SEGMENT_OVERLAP − 1`` frames before segment i ends:

* its first ``SEGMENT_KEEP`` frames are **kept** copies of segment i's frames there (VACE
  ``video[:K]`` = those frames, ``mask[:K]`` = black, held at full control strength by the worker),
  which gives the model the motion, not just one still, to continue from;
* its next ``SEGMENT_OVERLAP − SEGMENT_KEEP`` frames are generated again and **cross-faded** with
  segment i's last frames (linear weights), so the hand-over is gradual;
* the rest is new.

Each segment uses the same prompt and seed and its own slice of the depth control. Splitting is
even: every segment is a valid 4n+1 length of at most ``max_frames`` and at least ``min_frames``.
The stitched clip has exactly the shot's native frame count.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import numpy.typing as npt

SEGMENTS_VERSION = "seg-2"
SEGMENT_OVERLAP = 9  # frames two consecutive segments share (4n+1)
SEGMENT_KEEP = 5  # of those, frames given to the next segment as kept context (4n+1: 2 latent frames)

Segment = tuple[int, int]
"""Inclusive (first, last) output-frame indices of one segment."""

U8 = npt.NDArray[np.uint8]


def plan_segments(
    n_frames: int,
    max_frames: int,
    frame_step: int,
    min_frames: int = 1,
    overlap: int = SEGMENT_OVERLAP,
) -> list[Segment]:
    """Split ``n_frames`` native frames into segments of at most ``max_frames`` that overlap by
    ``overlap`` frames (one segment when the shot fits)."""
    if n_frames < 1 or max_frames < 2 or frame_step < 1 or overlap < 1:
        raise ValueError("bad segment request")
    if n_frames <= max_frames:
        return [(0, n_frames - 1)]
    if (n_frames - 1) % frame_step or (max_frames - 1) % frame_step or (overlap - 1) % frame_step:
        raise ValueError(
            f"frame counts must be {frame_step}n+1 (got {n_frames}, max {max_frames}, overlap {overlap})"
        )
    steps = (n_frames - 1) // frame_step
    max_steps = (max_frames - 1) // frame_step
    ov = (overlap - 1) // frame_step
    if max_steps <= 2 * ov:
        raise ValueError(f"the overlap ({overlap} frames) is too long for {max_frames}-frame clips")
    k = math.ceil((steps - ov) / (max_steps - ov))
    base, extra = divmod(steps + (k - 1) * ov, k)
    out: list[Segment] = []
    start = 0
    for i in range(k):
        end = start + (base + (1 if i < extra else 0)) * frame_step
        out.append((start, end))
        start = end - ov * frame_step
    if out[-1][1] != n_frames - 1:  # pragma: no cover - arithmetic guard
        raise ValueError("segment plan does not cover the shot")
    if len(out) > 1 and any(e - s + 1 < max(min_frames, 2 * overlap) for s, e in out):
        raise ValueError(f"a segment would be shorter than {max(min_frames, 2 * overlap)} frames")
    return out


def keep_range(segments: list[Segment], i: int, keep: int = SEGMENT_KEEP) -> tuple[int, int]:
    """Local (start, stop) indices, within segment ``i − 1``, of the frames segment ``i`` keeps."""
    if i == 0:
        raise ValueError("the first segment keeps nothing from a previous one")
    prev_s, _prev_e = segments[i - 1]
    start = segments[i][0] - prev_s
    return start, start + keep


def stitch_lengths(segments: list[Segment], overlap: int = SEGMENT_OVERLAP) -> list[int]:
    """New frames each segment adds to the stitched clip."""
    return [e - s + 1 if i == 0 else e - s + 1 - overlap for i, (s, e) in enumerate(segments)]


class Stitcher:
    """Joins the frames of consecutive segments as they arrive, cross-fading the overlaps.

    Feed every frame of every segment in order with :meth:`push`; it yields finished frames. Only
    the last ``overlap − keep`` frames of a segment are held back (until the next segment's
    matching frames arrive), so a 60 s shot is never all in memory."""

    def __init__(
        self, segments: list[Segment], overlap: int = SEGMENT_OVERLAP, keep: int = SEGMENT_KEEP
    ) -> None:
        if not 1 <= keep <= overlap:
            raise ValueError("need 1 <= keep <= overlap")
        self.segments = segments
        self.overlap = overlap if len(segments) > 1 else 1
        self.keep = keep if len(segments) > 1 else 1
        self.blend = self.overlap - self.keep
        self.tail: list[U8] = []
        self.emitted = 0

    def push(self, si: int, j: int, frame: U8) -> Iterator[U8]:
        s, e = self.segments[si]
        length = e - s + 1
        last = si == len(self.segments) - 1
        if si > 0 and j < self.keep:
            return  # a copy of the previous segment's frame, already counted
        if si > 0 and j < self.overlap:
            w = (j - self.keep + 1) / (self.blend + 1)
            prev = self.tail.pop(0)
            mixed = np.clip(
                np.rint((1.0 - w) * prev.astype(np.float32) + w * frame.astype(np.float32)), 0, 255
            )
            frame = mixed.astype(np.uint8)
        if not last and self.blend and j >= length - self.blend:
            self.tail.append(frame)  # blended with the next segment's frames
            return
        self.emitted += 1
        yield frame

    def flush(self) -> Iterator[U8]:
        for f in self.tail:  # only if a later segment never came (should not happen)
            self.emitted += 1
            yield f
        self.tail = []
