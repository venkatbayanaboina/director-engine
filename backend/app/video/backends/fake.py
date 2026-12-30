"""``fake_local``: a CPU "render" so the whole pipeline (render → gallery → scoring) works on
the dev laptop with no GPU and no model weights.

The image is synthesized from the control pack (codec-robust "depth watermark" design)::

    T = world-anchored gray texture (3D checker + per-cell value noise, fog-attenuated) + gray noise
    R = 40 + 175·(clay shading × time-of-day tint, fogged by weather) + T
    G = C(time of day) + T
    B = 40 + 175·(1 − g) + T          g = normalized inverse depth in (0, 1], 0 on the sky mask

Because the texture T is added equally to all channels it lives in luma only, so H.264/VP9
4:2:0 chroma subsampling cannot leak it into ``B − G = 175·(1 − g) + const``: that difference is
the "encoded depth channel" :class:`app.scoring.depth_estimator.PassThroughEstimator` reads back
(affine in inverse depth, which the scorer's scale/shift alignment absorbs). The texture is
computed by back-projecting each pixel with the camera, so it is anchored to the world and gives
the pose estimator real, consistent features. Far surfaces and the sky turn blue (aerial
perspective). Gray noise is keyed by the seed, so different seeds give slightly different takes.

Sky comes from the pack's ``sky_mask`` (ctl-2: the sky *code* is neutral grey, not 0). When the
pack carries exact metric depth (fake extras, always for local renders), ``g`` is computed from
it, so the softening a control profile applies to the GPU-bound depth code does not blur the
fake's depth watermark; otherwise ``g`` is the control code / 255.

GPU type ``cpu-fake``, GPU seconds 0, cost $0.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from app.media.passes import U8Image
from app.video.backends.common import StillResult, check_cancel, finish, prepare, prepare_still, write_still
from app.video.base import BackendCaps, ProgressCb, RenderParams, RenderResult, ShotInputs, VideoError
from app.video.controls import ControlPack
from app.video.segments import Stitcher

FAKE_VERSION = "fake-1"

# per time of day: (surface red tint 0..1, sky red 0..1, green constant C)
_LOOK = {
    "dawn": (0.85, 0.75, 105.0),
    "day": (0.95, 0.55, 125.0),
    "golden_hour": (1.0, 0.95, 100.0),
    "dusk": (0.6, 0.35, 70.0),
    "night": (0.3, 0.05, 40.0),
}
# fog density (1/m) and fog red level 0..1 per weather (None = sky)
_FOG: dict[str, tuple[float, float | None]] = {
    "clear": (0.004, None),
    "overcast": (0.012, 0.7),
    "rain": (0.03, 0.5),
    "snow": (0.04, 0.95),
    "fog": (0.12, 0.85),
}
_TEXTURE_AMPLITUDE = 35.0
_CELL_M = 1.0
_GRID_OFFSET = np.array([0.273, 0.519, 0.341], dtype=np.float32)
_GRAY_NOISE = 1.5


def _cell_noise(
    ix: npt.NDArray[np.float32], iy: npt.NDArray[np.float32], iz: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    h = np.sin(ix * 12.9898 + iy * 78.233 + iz * 37.719) * 43758.5453
    out: npt.NDArray[np.float32] = (h - np.floor(h)).astype(np.float32)
    return out


def fake_render_frame(
    pack: ControlPack, j: int, weather: str, time_of_day: str, rng: np.random.Generator
) -> U8Image:
    code = pack.depth_u8[j]
    sky = pack.sky_mask[j]
    if pack.depth_m is not None:  # exact depth keeps the texture locked to the world
        d = np.where(sky, 0.0, pack.depth_m[j].astype(np.float32)).astype(np.float32)
        inv = np.where(sky, pack.inv_lo, 1.0 / np.maximum(d, 1e-9))
        gn = np.clip((inv - pack.inv_lo) / max(pack.inv_hi - pack.inv_lo, 1e-12), 0.0, 1.0)
        g = np.where(sky, 0.0, (1.0 + 254.0 * gn) / 255.0).astype(np.float32)  # same scale as code / 255
    else:
        d = np.where(sky, 0.0, pack.depth_from_code(j)).astype(np.float32)
        g = np.where(sky, 0.0, code.astype(np.float32) / 255.0).astype(np.float32)
    cam = pack.cameras[j]
    h, w = code.shape
    u = (np.arange(w, dtype=np.float32) + 0.5 - cam.cx) / cam.fx
    v = -(np.arange(h, dtype=np.float32) + 0.5 - cam.cy) / cam.fy
    uu, vv = np.meshgrid(u, v)
    # camera space (GL: looks down −Z), depth is distance along the view axis
    pc = np.stack([uu * d, vv * d, -d], axis=-1)
    c2w = np.asarray(cam.c2w, dtype=np.float32)
    pw = pc @ c2w[:3, :3].T + c2w[:3, 3]
    pw = pw + _GRID_OFFSET  # keep surfaces at round coordinates (floor y = 0, box faces) off cell borders
    cells = np.floor(pw / _CELL_M)
    parity = (cells.sum(axis=-1) % 2.0 + 2.0) % 2.0
    big = np.floor(pw / (2.0 * _CELL_M))
    noise = _cell_noise(big[..., 0], big[..., 1], big[..., 2])
    tex = 0.6 * parity + 0.4 * noise - 0.5  # in [-0.5, 0.5]
    if pack.clay_gray is not None:
        shade = pack.clay_gray[j].astype(np.float32) / 255.0
    else:
        shade = 0.5 + 0.5 * (code.astype(np.float32) / 255.0)
    tint, sky_r, green = _LOOK.get(time_of_day, _LOOK["day"])
    density, fog_r = _FOG.get(weather, _FOG["clear"])
    fog_level = sky_r if fog_r is None else fog_r
    f = np.exp(-density * d)
    red = f * (tint * shade) + (1.0 - f) * fog_level
    red[sky] = sky_r
    t = _TEXTURE_AMPLITUDE * f * tex
    t[sky] = 0.0
    t += np.asarray(rng.normal(0.0, _GRAY_NOISE, size=t.shape), dtype=np.float32)
    img = np.empty((h, w, 3), dtype=np.float32)
    img[..., 0] = 40.0 + 175.0 * red + t
    img[..., 1] = green + t
    img[..., 2] = 40.0 + 175.0 * (1.0 - g) + t
    out: U8Image = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    return out


def fake_render_frames(pack: ControlPack, weather: str, time_of_day: str, seed: int) -> Iterator[U8Image]:
    rng = np.random.default_rng(seed)
    for j in range(pack.n_frames):
        yield fake_render_frame(pack, j, weather, time_of_day, rng)


FAKE_CAPS = BackendCaps(
    name="fake_local",
    display_name="Fake local (CPU, no model)",
    fps=16,
    frame_rule="4n+1",
    max_frames=161,
    min_frames=17,
    resolutions={"draft": (640, 360), "standard": (1280, 720), "high": (1280, 720)},
    resolution_multiple=8,
    controls=("depth", "edge"),
    tiers=("draft", "standard", "high"),
    default_steps={"draft": 1, "standard": 1, "high": 1},
    default_guidance={"draft": 0.0, "standard": 0.0, "high": 0.0},
    supports_reference_image=True,
    supports_identity=True,
    supports_continuation=True,
    remote=False,
    license_note="Own code; no third-party model. Output is a synthetic stand-in, not a real render.",
)


IDENTITY_BLEND = 0.6


def identity_tints(inputs: ShotInputs) -> dict[str, tuple[int, int, int, int]]:
    """object id -> (seg R, seg G, seg B, reference mean red) for objects with identity references whose
    segmentation color is known (camera.json `segmentation`). Missing seg pass -> {}."""
    if not inputs.identity_refs:
        return {}
    try:
        palette = json.loads(inputs.camera_path.read_text(encoding="utf-8")).get("segmentation") or {}
    except (OSError, ValueError):
        return {}
    out: dict[str, tuple[int, int, int, int]] = {}
    for oid, paths in sorted(inputs.identity_refs.items()):
        color = palette.get(oid)
        reds = []
        for p in paths:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is not None:
                reds.append(float(img[..., 2].mean()))
        if isinstance(color, str) and len(color) == 7 and reds:
            r, g, b = (int(color[i : i + 2], 16) for i in (1, 3, 5))
            out[oid] = (r, g, b, round(sum(reds) / len(reds)))
    return out


def apply_identity_tint(rgb: U8Image, seg: U8Image, tints: dict[str, tuple[int, int, int, int]]) -> U8Image:
    """Blend the red channel of each referenced object's pixels toward its reference's mean red.

    Only R changes: the depth watermark lives in B − G, so Camera Lock scoring is unaffected."""
    out = rgb.copy()
    for r, g, b, ref_red in tints.values():
        mask = (seg[..., 0] == r) & (seg[..., 1] == g) & (seg[..., 2] == b)
        if mask.any():
            red = out[..., 0].astype(np.float32)
            red[mask] = (1.0 - IDENTITY_BLEND) * red[mask] + IDENTITY_BLEND * ref_red
            out[..., 0] = np.clip(np.rint(red), 0, 255).astype(np.uint8)
    return out


class FakeLocalBackend:
    name = "fake_local"

    def capabilities(self) -> BackendCaps:
        return FAKE_CAPS

    def render(
        self,
        inputs: ShotInputs,
        params: RenderParams,
        out_dir: Path,
        progress_cb: ProgressCb | None = None,
        cancel_event: threading.Event | None = None,
    ) -> RenderResult:
        caps = FAKE_CAPS
        prep = prepare(caps, inputs, params, include_fake_extras=True)
        t0 = time.perf_counter()

        tints = identity_tints(inputs)
        seg_cache: dict[int, U8Image] = {}

        def seg_for(j: int) -> U8Image | None:
            src = prep.src_indices[j]
            if src not in seg_cache:
                path = inputs.pass_dir / "seg" / f"frame_{src + 1:04d}.png"
                bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if bgr is None:
                    return None
                rgb_seg = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                size = prep.resolution
                seg_cache.clear()
                seg_cache[src] = np.asarray(
                    cv2.resize(rgb_seg, size, interpolation=cv2.INTER_NEAREST), dtype=np.uint8
                )
            return seg_cache[src]

        keep = None
        if inputs.reference_image is not None:  # like the VACE worker: a reference is kept as frame 0
            bgr = cv2.imread(str(inputs.reference_image), cv2.IMREAD_COLOR)
            if bgr is None:
                raise VideoError("unsupported_backend_params", "The reference image could not be read.")
            keep = np.asarray(
                cv2.cvtColor(
                    cv2.resize(bgr, prep.resolution, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
                ),
                dtype=np.uint8,
            )

        def frames() -> Iterator[U8Image]:
            done = 0
            # Q5: a long shot renders segment by segment and is joined like the GPU backends do
            # (overlap kept / cross-faded, app/video/segments.py). The fake output depends only on the
            # controls, so the joins are seamless here.
            stitcher = Stitcher(prep.segments)
            for si, (first, _last) in enumerate(prep.segments):
                pack = prep.pack_for(si)
                for j, rgb in enumerate(
                    fake_render_frames(pack, inputs.weather, inputs.time_of_day, params.seed)
                ):
                    check_cancel(cancel_event)
                    if si == 0 and j == 0 and keep is not None:
                        rgb = keep
                    if tints and (seg := seg_for(first + j)) is not None:
                        rgb = apply_identity_tint(rgb, seg, tints)
                    for out in stitcher.push(si, j, rgb):
                        done += 1
                        if progress_cb:
                            progress_cb(0.95 * done / prep.n_frames, "fake render")
                        yield out
            yield from stitcher.flush()

        result = finish(
            caps=caps,
            inputs=inputs,
            params=params,
            prep=prep,
            frames=frames(),
            out_dir=out_dir,
            model_versions={"base": FAKE_VERSION},
            gpu_type="cpu-fake",
            gpu_seconds=0.0,
            cold_start_s=0.0,
            progress_cb=progress_cb,
            segments=(
                [
                    {"frames": [a, b], "gpu_seconds": 0.0, "continued": i > 0}
                    for i, (a, b) in enumerate(prep.segments)
                ]
                if prep.segmented
                else None
            ),
        )
        result.timings_ms["render_cpu"] = round((time.perf_counter() - t0) * 1000.0, 1)
        if inputs.identity_refs:
            result.params["identity"] = {"objects": sorted(tints), "applied": bool(tints)}
        return result

    def render_still(
        self,
        inputs: ShotInputs,
        params: RenderParams,
        out_path: Path,
        progress_cb: ProgressCb | None = None,
        cancel_event: threading.Event | None = None,
    ) -> StillResult:
        """Q6 look draft on the CPU: frame 0 of the fake render ($0, no model)."""
        prep = prepare_still(FAKE_CAPS, inputs, params, include_fake_extras=True)
        check_cancel(cancel_event)
        rgb = next(fake_render_frames(prep.pack_for(0), inputs.weather, inputs.time_of_day, params.seed))
        if progress_cb:
            progress_cb(1.0, "fake look draft")
        return write_still(
            rgb,
            out_path,
            seed=params.seed,
            gpu_type="cpu-fake",
            gpu_seconds=0.0,
            model_versions={"base": FAKE_VERSION},
        )
