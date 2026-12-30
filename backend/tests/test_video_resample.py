"""FR-CAM-06: native frame counts, duration limits, frame/camera resampling."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from app.video.backends.fake import FAKE_CAPS
from app.video.backends.ltx_098 import LTX_CAPS
from app.video.backends.wan_vace import WAN_CAPS
from app.video.base import VideoError
from app.video.resample import (
    native_frame_count,
    nearest_indices,
    resample_camera_json,
    slerp_rotation,
    source_positions,
    validate_duration,
    validate_resolution,
)
from tests.test_video_helpers import write_synthetic_pass_set


@pytest.mark.parametrize(
    ("duration", "fps", "rule", "expected"),
    [
        (5.0, 16, "4n+1", 81),  # Wan 2.2 A14B / VACE
        (5.0, 24, "8n+1", 121),  # LTX-Video 0.9.8
        (5.0, 24, "4n+1", 121),  # Wan 2.2 TI2V-5B
        (3.0, 16, "4n+1", 49),
        (2.0, 24, "8n+1", 49),
        (10.0, 24, "8n+1", 241),
        (4.3, 16, "4n+1", 69),
    ],
)
def test_native_frame_count(duration: float, fps: int, rule: str, expected: int) -> None:
    n = native_frame_count(duration, fps, rule)
    assert n == expected
    k = 4 if rule == "4n+1" else 8
    assert (n - 1) % k == 0


def test_duration_validation_errors() -> None:
    assert validate_duration(5.0, WAN_CAPS) == 81
    assert validate_duration(5.0, LTX_CAPS) == 121
    for bad in (1.5, 60.5):
        with pytest.raises(VideoError) as e:
            validate_duration(bad, LTX_CAPS)
        assert e.value.code == "unsupported_backend_params"
    assert validate_duration(7.0, WAN_CAPS) == 113  # over 81: rendered as chained segments (Q5)
    with pytest.raises(VideoError) as e:
        validate_duration(11.0, LTX_CAPS)  # 265 frames > 257 and LTX does not chain
    assert e.value.code == "unsupported_backend_params"
    assert "257" in e.value.message
    assert validate_duration(10.0, LTX_CAPS) == 241


def test_resolution_validation() -> None:
    assert validate_resolution((1280, 704), LTX_CAPS) == (1280, 704)
    with pytest.raises(VideoError):
        validate_resolution((1280, 720), LTX_CAPS)  # 720 is not a multiple of 32
    assert validate_resolution((256, 144), FAKE_CAPS) == (256, 144)


def test_nearest_indices_keep_endpoints() -> None:
    idx = nearest_indices(121, 81)
    assert idx[0] == 0 and idx[-1] == 120 and len(idx) == 81
    assert all(b >= a for a, b in itertools.pairwise(idx))
    assert nearest_indices(49, 49) == list(range(49))
    pos = source_positions(121, 81)
    assert pos[40] == pytest.approx(60.0)


def test_slerp_midpoint() -> None:
    def rz(deg: float) -> np.ndarray:
        a = np.radians(deg)
        return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])

    assert np.allclose(slerp_rotation(rz(0), rz(90), 0.5), rz(45))


def test_resample_camera_json(tmp_path) -> None:  # type: ignore[no-untyped-def]
    _, cam = write_synthetic_pass_set(tmp_path, duration_s=3.0, width=64, height=36)
    assert cam.frame_count == 73
    nat = resample_camera_json(cam, 49, 16, (128, 72))
    assert nat.frame_count == 49 and nat.fps == 16 and nat.width == 128
    assert nat.frames[0].c2w == cam.frames[0].c2w
    assert nat.frames[-1].c2w == cam.frames[-1].c2w
    assert nat.frames[0].fx == pytest.approx(cam.frames[0].fx * 2)
    lin = resample_camera_json(cam, 49, 16, mode="linear")
    mid = np.asarray(lin.frames[1].c2w)
    assert np.allclose(mid[:3, :3] @ mid[:3, :3].T, np.eye(3), atol=1e-9)
