"""media/: pass-set codec, MP4 encoding, side-by-side, previews, zips."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from app.media.archive import zip_pass_set
from app.media.compose import depth_to_vis, pass_preview_mp4, side_by_side_mp4
from app.media.encode import CODEC_PREFERENCE, available_codec, read_video, write_mp4
from app.media.passes import (
    PassSet,
    PassSetError,
    decode_depth,
    encode_depth,
    read_camera_json,
    read_depth_png,
    write_depth_png,
)
from tests.test_video_helpers import FAR, NEAR, write_synthetic_pass_set


def test_depth_codec_roundtrip_and_sky(tmp_path: Path) -> None:
    d = np.array([[NEAR, 1.0, 50.0], [99.0, np.inf, np.nan]], dtype=np.float32)
    raw = encode_depth(d, NEAR, FAR)
    assert raw.dtype == np.uint16
    assert raw[1, 1] == 65535 and raw[1, 2] == 65535  # sky
    assert raw[1, 0] < 65535  # geometry never collides with the sky value
    back = decode_depth(raw, NEAR, FAR)
    step = (FAR - NEAR) / 65535
    assert np.allclose(back[0], d[0], atol=step)
    assert np.isinf(back[1, 1]) and np.isinf(back[1, 2])
    p = tmp_path / "depth" / "frame_0001.png"
    write_depth_png(p, d, NEAR, FAR)
    assert np.allclose(read_depth_png(p, NEAR, FAR)[0], d[0], atol=step)


def test_pass_set_reader_and_validation(tmp_path: Path) -> None:
    pass_dir, cam = write_synthetic_pass_set(tmp_path, duration_s=2.0, width=96, height=54)
    ps = PassSet(pass_dir)
    assert ps.n_frames == cam.frame_count == 49
    ps.validate(["depth", "normal", "edge", "clay"])
    assert ps.depth(0).shape == (54, 96)
    assert ps.clay(0).shape == (54, 96, 3)
    n = ps.normal(0)
    lengths = np.linalg.norm(n, axis=-1)
    assert np.allclose(lengths[lengths > 0.5], 1.0, atol=0.03)
    assert read_camera_json(pass_dir / "camera.json").duration_s == pytest.approx(2.0)
    (pass_dir / "depth" / "frame_0049.png").unlink()
    with pytest.raises(PassSetError):
        ps.validate(["depth"])


def test_camera_json_version_checked(tmp_path: Path) -> None:
    pass_dir, _ = write_synthetic_pass_set(tmp_path, duration_s=2.0, width=64, height=36)
    p = pass_dir / "camera.json"
    p.write_text(p.read_text().replace('"camjson-1"', '"camjson-9"'))
    with pytest.raises(PassSetError, match="not supported"):
        read_camera_json(p)


def test_write_mp4_codec_and_roundtrip(tmp_path: Path) -> None:
    codec = available_codec()
    assert codec in CODEC_PREFERENCE
    frames = [np.full((72, 128, 3), 30 + 20 * i, dtype=np.uint8) for i in range(9)]
    info = write_mp4(frames, tmp_path / "v.mp4", 16)
    assert info.frames == 9 and info.codec == codec and (info.width, info.height) == (128, 72)
    assert info.browser_playable == (codec in ("avc1", "vp09"))
    back = read_video(tmp_path / "v.mp4")
    assert len(back) == 9
    assert abs(int(back[4].mean()) - 110) <= 6
    assert not (tmp_path / "v.partial.mp4").exists()


def test_write_mp4_crops_odd_sizes(tmp_path: Path) -> None:
    info = write_mp4([np.zeros((51, 77, 3), dtype=np.uint8)] * 3, tmp_path / "odd.mp4", 8)
    assert (info.width, info.height) == (76, 50)


def test_side_by_side_and_preview(tmp_path: Path) -> None:
    left = [np.full((54, 96, 3), 200, dtype=np.uint8)] * 5
    right = [np.full((108, 192, 3), 50, dtype=np.uint8)] * 5
    info = side_by_side_mp4(left, right, tmp_path / "sbs.mp4", 16)
    assert (info.width, info.height) == (384, 108) and info.frames == 5
    with pytest.raises(ValueError):
        side_by_side_mp4(left, right[:3], tmp_path / "bad.mp4", 16)
    pass_dir, cam = write_synthetic_pass_set(tmp_path, duration_s=2.0, width=96, height=54)
    prev = pass_preview_mp4(pass_dir, pass_dir / "preview.mp4")
    assert prev.frames == cam.frame_count and prev.width == 192


def test_depth_vis_near_is_bright() -> None:
    vis = depth_to_vis(np.array([[1.0, 10.0, np.inf]], dtype=np.float32), NEAR, FAR)
    assert vis[0, 0, 0] > vis[0, 1, 0] > vis[0, 2, 0] == 0


def test_zip_pass_set_contents_and_determinism(tmp_path: Path) -> None:
    pass_dir, cam = write_synthetic_pass_set(tmp_path, duration_s=2.0, width=64, height=36)
    z1 = zip_pass_set(pass_dir, tmp_path / "a.zip")
    z2 = zip_pass_set(pass_dir, tmp_path / "b.zip")
    assert z1.read_bytes() == z2.read_bytes()
    names = zipfile.ZipFile(z1).namelist()
    assert names[0] == "camera.json"
    for kind in ("depth", "normal", "edge", "clay"):
        assert f"{kind}/frame_0001.png" in names
        assert f"{kind}/frame_{cam.frame_count:04d}.png" in names
