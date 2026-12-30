"""Q5: shots longer than a backend's max_frames render as chained segments that overlap (seg-2):
the next segment keeps the previous one's frames as context and the overlap is cross-faded."""

from __future__ import annotations

import itertools
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.media.encode import read_video
from app.media.passes import PassSet
from app.schemas.scene import MAX_SHOT_DURATION_S, SceneGraph
from app.video.backends.cosmos_transfer import COSMOS_CAPS
from app.video.backends.fake import FakeLocalBackend
from app.video.backends.wan_vace import WAN_CAPS, WanVaceBackend
from app.video.base import RenderParams, ShotInputs, VideoError
from app.video.controls import ControlPack, build_control_pack, control_depth_range
from app.video.executor import ExecutorRequest, ExecutorResponse, LocalFakeExecutor
from app.video.resample import validate_duration
from app.video.segments import (
    SEGMENT_KEEP,
    SEGMENT_OVERLAP,
    Stitcher,
    keep_range,
    plan_segments,
    stitch_lengths,
)
from tests.test_video_helpers import write_synthetic_pass_set

RES = (128, 80)


@pytest.fixture(scope="module")
def long_pass_set(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pass_dir, _ = write_synthetic_pass_set(
        tmp_path_factory.mktemp("seg"), duration_s=7.0, fps=12, width=128, height=72
    )
    return pass_dir


def _inputs(pass_dir: Path, **kw: object) -> ShotInputs:
    return ShotInputs(
        pass_dir=pass_dir,
        camera_path=pass_dir / "camera.json",
        prompt="a long test shot",
        template_version="vp-1",
        input_hash="sha256:test",
        **kw,
    )


def test_plan_segments_examples() -> None:
    assert plan_segments(81, 81, 4) == [(0, 80)]
    assert plan_segments(49, 81, 4) == [(0, 48)]
    assert plan_segments(113, 81, 4) == [(0, 60), (52, 112)]  # even split, 9 frames shared
    assert plan_segments(161, 81, 4) == [(0, 60), (52, 112), (104, 160)]
    assert plan_segments(85, 81, 4, min_frames=17) == [(0, 48), (40, 84)]
    sixty = plan_segments(961, 81, 4, min_frames=17)  # 60 s of Wan = 14 clips of 77
    assert len(sixty) == 14 and all(e - s + 1 == 77 for s, e in sixty)
    assert keep_range(plan_segments(113, 81, 4), 1) == (52, 52 + SEGMENT_KEEP)


@pytest.mark.parametrize("step,max_frames", [(4, 81), (8, 257), (4, 93)])
def test_plan_segments_invariants(step: int, max_frames: int) -> None:
    for n in range(1, 2000, step):
        segs = plan_segments(n, max_frames, step, min_frames=min(17, max_frames))
        assert segs[0][0] == 0 and segs[-1][1] == n - 1
        for (_s0, e0), (s1, _e1) in itertools.pairwise(segs):
            assert e0 - s1 + 1 == SEGMENT_OVERLAP  # consecutive segments share the overlap
        for s, e in segs:
            length = e - s + 1
            assert length <= max_frames and (length - 1) % step == 0
            if len(segs) > 1:
                assert length >= max(17, 2 * SEGMENT_OVERLAP)
        lengths = [e - s + 1 for s, e in segs]
        assert max(lengths) - min(lengths) <= step  # even split
        assert sum(stitch_lengths(segs)) == n


def test_plan_segments_rejects_bad_grids() -> None:
    with pytest.raises(ValueError):
        plan_segments(100, 81, 4)  # not 4n+1
    with pytest.raises(ValueError):
        plan_segments(0, 81, 4)
    with pytest.raises(ValueError):
        plan_segments(200, 17, 4, overlap=9)  # clips too short for the overlap


def test_stitcher_cross_fades_the_overlap() -> None:
    segs = plan_segments(113, 81, 4)
    st = Stitcher(segs)
    out: list[np.ndarray] = []
    for si, (s, e) in enumerate(segs):
        for j in range(e - s + 1):
            out.extend(st.push(si, j, np.full((2, 2, 3), 0 if si == 0 else 200, np.uint8)))
    out.extend(st.flush())
    assert len(out) == 113 == st.emitted
    vals = [int(f[0, 0, 0]) for f in out]
    a = segs[1][0] + SEGMENT_KEEP  # first blended frame
    assert vals[:a] == [0] * a  # segment 1, including the frames segment 2 kept
    assert vals[a : a + 4] == [40, 80, 120, 160]  # linear fade over the 4 re-generated frames
    assert vals[a + 4 :] == [200] * (113 - a - 4)
    single = Stitcher([(0, 9)])
    assert [len(list(single.push(0, j, np.zeros((1, 1, 3), np.uint8)))) for j in range(10)] == [1] * 10


def test_duration_limits() -> None:
    assert MAX_SHOT_DURATION_S == 60.0
    assert validate_duration(7.0, WAN_CAPS) == 113  # chained, no longer refused
    assert validate_duration(60.0, WAN_CAPS) == 961
    with pytest.raises(VideoError) as e:
        validate_duration(60.5, WAN_CAPS)
    assert "2–60 s" in e.value.message
    with pytest.raises(VideoError) as e:
        validate_duration(7.0, COSMOS_CAPS)  # no continuation: still refused
    assert e.value.details[0]["issue"] == "exceeds_backend_max_frames"


def test_segment_pack_is_a_slice_of_the_whole_pack(long_pass_set: Path) -> None:
    ps = PassSet(long_pass_set)
    whole = build_control_pack(ps, 113, 16, RES, ["depth", "edge"], control_profile="balanced")
    dr = control_depth_range(ps, 113)
    assert (whole.inv_lo, whole.inv_hi) == pytest.approx(dr)
    for first, last in plan_segments(113, 81, 4):
        part = build_control_pack(
            ps,
            113,
            16,
            RES,
            ["depth", "edge"],
            control_profile="balanced",
            frame_range=(first, last),
            depth_range=dr,
        )
        assert part.n_frames == last - first + 1
        assert part.src_indices == whole.src_indices[first : last + 1]
        assert np.array_equal(part.depth_u8, whole.depth_u8[first : last + 1])
        assert np.array_equal(part.sky_mask, whole.sky_mask[first : last + 1])
        assert part.edge_u8 is not None and whole.edge_u8 is not None
        assert np.array_equal(part.edge_u8, whole.edge_u8[first : last + 1])
        assert [c.c2w for c in part.cameras] == [c.c2w for c in whole.cameras[first : last + 1]]
        assert part.meta["segment"] == [first, last] and part.meta["shot_frames"] == 113
    with pytest.raises(ValueError):
        build_control_pack(ps, 113, 16, RES, ["depth"], frame_range=(100, 113))


class RecordingExecutor:
    """The local fake executor, recording each call (it keeps a reference image as frame 0)."""

    name = "local_fake"

    def __init__(self) -> None:
        self.inner = LocalFakeExecutor()
        self.calls: list[tuple[ExecutorRequest, bytes | None, ExecutorResponse]] = []
        self.packs: list[ControlPack] = []

    def run(
        self,
        request: ExecutorRequest,
        controls_npz: bytes,
        reference_png: bytes | None = None,
        progress_cb: object = None,
        cancel_event: threading.Event | None = None,
    ) -> ExecutorResponse:
        resp = self.inner.run(request, controls_npz, reference_png, progress_cb, cancel_event)  # type: ignore[arg-type]
        self.calls.append((request, reference_png, resp))
        self.packs.append(ControlPack.from_npz_bytes(controls_npz))
        return resp


def _rgb(b: bytes) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def test_wan_long_shot_chains_segments(long_pass_set: Path, tmp_path: Path) -> None:
    ex = RecordingExecutor()
    progress: list[tuple[float, str]] = []
    res = WanVaceBackend(executor=ex).render(
        _inputs(long_pass_set),
        RenderParams(seed=5, resolution=RES),
        tmp_path,
        lambda f, m: progress.append((f, m)),
    )
    assert res.frames == 113 and len(res.control_frames) == 113
    assert [r["frames"] for r in res.segments] == [[0, 60], [52, 112]]
    assert [r["continued"] for r in res.segments] == [False, True]
    assert [r["kept_frames"] for r in res.segments] == [0, SEGMENT_KEEP]
    assert res.params["segments_version"] == "seg-2"
    (req0, ref0, resp0), (req1, ref1, resp1) = ex.calls
    assert req0.num_frames == req1.num_frames == 61 and req0.seed == req1.seed == 5
    assert req0.prompt == req1.prompt and req1.extra["segment"] == [1, 2]
    assert req1.extra["segment_frames"] == [52, 112]
    p0, p1 = ex.packs
    assert ref0 is None and p0.keep_rgb is None
    # segment 2 keeps segment 1's frames 52..56 as its first frames
    assert p1.keep_rgb is not None and p1.keep_rgb.shape == (SEGMENT_KEEP, RES[1], RES[0], 3)
    for k in range(SEGMENT_KEEP):
        assert np.array_equal(p1.keep_rgb[k], _rgb(resp0.frames_jpeg[52 + k]))
    assert ref1 is not None and np.array_equal(_rgb(ref1), p1.keep_rgb[0])  # for worker 3
    # no look: segment 2 gets segment 1's first frame as its style reference
    assert p0.style_rgb is None and p1.style_rgb is not None
    assert np.array_equal(p1.style_rgb, _rgb(resp0.frames_jpeg[0]))
    assert resp1.extra["kept_frames"] == SEGMENT_KEEP
    video = read_video(res.video_path)
    assert len(video) == 113
    # the kept frames appear once, as segment 1 rendered them
    assert np.abs(video[54].astype(int) - _rgb(resp0.frames_jpeg[54]).astype(int)).mean() < 4.0
    assert progress[-1][0] == 1.0 and any("part 2/2" in m for _f, m in progress)
    assert all(b[0] >= a[0] - 1e-9 for a, b in itertools.pairwise(progress))


def test_wan_short_shot_is_one_call(tmp_path: Path) -> None:
    pass_dir, _ = write_synthetic_pass_set(tmp_path / "p", duration_s=3.0, fps=12, width=128, height=72)
    ex = RecordingExecutor()
    res = WanVaceBackend(executor=ex).render(
        _inputs(pass_dir), RenderParams(seed=1, resolution=RES), tmp_path
    )
    assert len(ex.calls) == 1 and res.segments == [] and "segments_version" not in res.params
    assert "segment" not in ex.calls[0][0].extra and ex.calls[0][1] is None


def test_wan_anchor_is_kept_as_first_frame(long_pass_set: Path, tmp_path: Path) -> None:
    anchor = np.zeros((RES[1], RES[0], 3), np.uint8)
    anchor[..., 0] = 250  # solid red: nothing the fake renderer would make
    path = tmp_path / "anchor.png"
    cv2.imwrite(str(path), cv2.cvtColor(anchor, cv2.COLOR_RGB2BGR))
    ex = RecordingExecutor()
    res = WanVaceBackend(executor=ex).render(
        _inputs(long_pass_set, reference_image=path), RenderParams(seed=2, resolution=RES), tmp_path / "out"
    )
    p0, p1 = ex.packs
    assert p0.keep_rgb is not None and p0.keep_rgb.shape[0] == 1 and p0.keep_rgb[0, ..., 0].mean() > 245
    assert p0.style_rgb is not None and p1.style_rgb is not None  # the look holds every segment
    assert np.array_equal(p1.style_rgb, p0.style_rgb) and ex.calls[0][1] is not None
    first = read_video(res.video_path, max_frames=1)[0]
    assert first[..., 0].mean() > 200 and first[..., 1].mean() < 40


def test_fake_backend_long_shot(long_pass_set: Path, tmp_path: Path) -> None:
    res = FakeLocalBackend().render(_inputs(long_pass_set), RenderParams(seed=1, resolution=RES), tmp_path)
    assert res.frames == 113  # fake max_frames is 161: one piece
    assert res.segments == []


def test_fake_backend_chains_past_its_limit(tmp_path: Path) -> None:
    pass_dir, _ = write_synthetic_pass_set(tmp_path / "p", duration_s=12.0, fps=6, width=96, height=54)
    res = FakeLocalBackend().render(
        _inputs(pass_dir), RenderParams(seed=1, resolution=(96, 56)), tmp_path / "o"
    )
    assert res.frames == 193 and [r["frames"] for r in res.segments] == [[0, 100], [92, 192]]
    assert len(read_video(res.video_path)) == 193


def test_long_shot_in_scene_schema() -> None:
    from tests.test_motion import CAR, _data

    kfs = [
        {"t": 0, "position": [0, 2, 14], "look_at": [0, 1, 0]},
        {"t": 45, "position": [0, 2, 9], "look_at": [0, 1, 0]},
    ]
    assert SceneGraph.model_validate(_data([CAR], [], duration_s=45, keyframes=kfs)).shots[0].duration_s == 45
    kfs[1]["t"] = 61
    with pytest.raises(ValueError):
        SceneGraph.model_validate(_data([CAR], [], duration_s=61, keyframes=kfs))
