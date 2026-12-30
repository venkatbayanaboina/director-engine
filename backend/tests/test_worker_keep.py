"""The GPU worker's kept-frame / look-reference helpers (worker video_app-4, Q5/Q6 fix).

These run without a GPU or torch: they check the pack the API sends is what the worker reads, and
the token arithmetic that holds kept content at full control strength."""

from __future__ import annotations

import numpy as np
import pytest

from app.video.controls import ControlPack
from app.video.segments import SEGMENT_KEEP

video_app = pytest.importorskip("gpu.video_app")  # needs the modal client (in .venv)


def _pack(n: int = 9, w: int = 64, h: int = 48) -> ControlPack:
    return ControlPack(
        n_frames=n,
        fps=16,
        width=w,
        height=h,
        src_indices=list(range(n)),
        depth_u8=np.zeros((n, h, w), np.uint8),
        inv_lo=0.0,
        inv_hi=1.0,
        cameras=[],
        sky_mask=np.zeros((n, h, w), bool),
    )


def test_worker_reads_kept_frames_and_style_from_the_pack() -> None:
    pack = _pack()
    pack.keep_rgb = np.full((SEGMENT_KEEP, 48, 64, 3), 7, np.uint8)
    pack.style_rgb = np.full((48, 64, 3), 9, np.uint8)
    _manifest, depth, edge, keep, style = video_app._unpack_controls(pack.to_npz_bytes())
    assert depth.shape == (9, 48, 64) and edge is None
    assert keep is not None and keep.shape == (SEGMENT_KEEP, 48, 64, 3) and int(keep[0, 0, 0, 0]) == 7
    assert style is not None and int(style[0, 0, 0]) == 9
    plain = video_app._unpack_controls(_pack().to_npz_bytes())
    assert plain[3] is None and plain[4] is None


def test_keep_frames_sets_black_masks() -> None:
    from PIL import Image

    size = (64, 48)
    control = [Image.new("RGB", size, (127, 127, 127)) for _ in range(9)]
    masks = [Image.new("L", size, 255) for _ in range(9)]
    kept = [Image.new("RGB", (32, 24), (200, 10, 10)) for _ in range(SEGMENT_KEEP)]
    video_app._keep_frames(control, masks, kept, size)
    for k in range(9):
        assert control[k].size == size
        expect_kept = k < SEGMENT_KEEP
        assert (masks[k].getpixel((0, 0)) == 0) is expect_kept
        assert (control[k].getpixel((5, 5))[0] > 150) is expect_kept


@pytest.mark.parametrize(
    "kept,refs,latent_frames",
    [(0, 0, 0), (1, 0, 1), (SEGMENT_KEEP, 0, 2), (1, 1, 2), (SEGMENT_KEEP, 1, 3), (9, 0, 3)],
)
def test_keep_token_count(kept: int, refs: int, latent_frames: int) -> None:
    # 832×480 → latent 104×60 → patch (1, 2, 2) → 52×30 = 1560 tokens per latent frame
    assert video_app.keep_token_count(832, 480, kept, refs) == latent_frames * 1560


def test_lightning_full_diffs_are_split_out() -> None:
    keys = [
        "diffusion_model.blocks.0.self_attn.q.lora_down.weight",
        "diffusion_model.blocks.0.self_attn.q.diff_b",
        "diffusion_model.head.head.diff",
        "diffusion_model.head.head.diff_b",
        "diffusion_model.patch_embedding.diff",
        "diffusion_model.patch_embedding.diff_b",
        "diffusion_model.blocks.0.norm3.diff",
    ]
    lora, diffs = video_app.split_full_diffs(keys)
    assert not any("head.head" in k or "patch_embedding" in k for k in lora)
    assert "diffusion_model.blocks.0.norm3.diff" in lora  # diffusers drops norm diffs itself
    assert sorted(diffs) == ["patch_embedding", "proj_out"] and len(diffs["proj_out"]) == 2
