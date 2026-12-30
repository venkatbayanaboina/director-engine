"""Build the native-grid control package sent to a video model (docs/04 §4.4 step 2).

Depth control video: **normalized inverse depth**, near = bright (the appearance VACE/LTX depth
controls were trained on, Depth-Anything-style). Normalization uses one range for the whole shot
(no per-frame flicker): ``g = (1/d − 1/d_max) / (1/d_min − 1/d_max)`` over valid pixels, encoded
as ``1 + round(254·g)``.

Sky (no geometry) is **neutral mid-grey** (:data:`SKY_CODE` = 127, "unknown") since ctl-2, not 0:
a black sky read as "far and empty" and made videos dark and flat. Which pixels are sky is kept in
a separate boolean ``sky_mask``, so consumers never infer sky from the code value.

Control profiles (quality plan Q2) make the control guide instead of force:

=========  =================  =================================  ===================
profile    strength at start  strength after the first 40 %       depth softening
=========  =================  =================================  ===================
strict     1.0                1.0                                none
balanced   0.5                0.2                                ½ downscale, σ 0.2 %
loose      0.35               0.1                                ¼ downscale, σ 0.4 %
=========  =================  =================================  ===================

Softening (a downscale-and-upscale plus a light Gaussian blur of the depth control, σ as a
fraction of the frame width) keeps blocky primitive edges from becoming blocky objects. It runs
here, on the API side, so it is deterministic and testable without a GPU.

Edge control: the pass set's edge frames when present, otherwise Canny on the depth pass.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from math import ceil
from typing import Any, Literal

import cv2
import numpy as np
import numpy.typing as npt

from app.media.passes import CameraFrame, PassSet
from app.video.resample import nearest_indices, resample_cameras

CONTROLS_VERSION = "ctl-2"
SKY_CODE = 127  # neutral mid-grey: "unknown", neither near nor far

ControlProfile = Literal["strict", "balanced", "loose"]


@dataclass(frozen=True)
class ProfileSpec:
    start: float  # control strength for the first ``switch`` fraction of the denoising steps
    end: float  # control strength for the remaining steps
    switch: float  # fraction of steps that use ``start``
    downscale: int  # depth downscale-and-upscale factor (1 = none)
    blur_sigma: float  # Gaussian blur sigma as a fraction of the frame width (0 = none)


CONTROL_PROFILES: dict[str, ProfileSpec] = {
    "strict": ProfileSpec(start=1.0, end=1.0, switch=0.4, downscale=1, blur_sigma=0.0),
    "balanced": ProfileSpec(start=0.5, end=0.2, switch=0.4, downscale=2, blur_sigma=0.002),
    "loose": ProfileSpec(start=0.35, end=0.1, switch=0.4, downscale=4, blur_sigma=0.004),
}


def profile_spec(profile: str) -> ProfileSpec:
    try:
        return CONTROL_PROFILES[profile]
    except KeyError:
        raise ValueError(f"unknown control profile {profile!r} (use {', '.join(CONTROL_PROFILES)})") from None


def control_schedule(profile: str, steps: int, start_override: float | None = None) -> list[float]:
    """Per-step control strength multipliers for ``steps`` denoising steps.

    Step ``i`` uses the start strength while ``i < ceil(switch · steps)`` (the first 40 %), then the
    end strength. ``start_override`` (the expert ``conditioning_scale``) replaces the start value;
    the end value is capped at it, and ``strict`` stays constant at it.
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    spec = profile_spec(profile)
    start = spec.start if start_override is None else float(start_override)
    end = start if profile == "strict" else min(spec.end, start)
    n_start = ceil(spec.switch * steps - 1e-9)
    return [start if i < n_start else end for i in range(steps)]


def soften_depth(
    code: npt.NDArray[np.uint8], sky: npt.NDArray[np.bool_], profile: str
) -> npt.NDArray[np.uint8]:
    """Downscale-and-upscale plus a light Gaussian blur of one depth control frame (by profile).

    Geometry pixels stay in the valid code range 1..255; sky pixels are reset to :data:`SKY_CODE`
    afterwards so the mask and the code agree exactly. ``strict`` returns the frame unchanged.
    """
    spec = profile_spec(profile)
    if spec.downscale <= 1 and spec.blur_sigma <= 0.0:
        return code
    h, w = code.shape
    x = code.astype(np.float32)
    if spec.downscale > 1:
        small = (max(1, w // spec.downscale), max(1, h // spec.downscale))
        x = np.asarray(cv2.resize(x, small, interpolation=cv2.INTER_AREA), dtype=np.float32)
        x = np.asarray(cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR), dtype=np.float32)
    sigma = spec.blur_sigma * w
    if sigma > 0.0:
        x = np.asarray(
            cv2.GaussianBlur(x, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE),
            dtype=np.float32,
        )
    out = np.clip(np.rint(x), 1, 255).astype(np.uint8)
    out[sky] = SKY_CODE
    return out


@dataclass
class ControlPack:
    n_frames: int
    fps: int
    width: int
    height: int
    src_indices: list[int]
    depth_u8: npt.NDArray[np.uint8]  # (N, H, W), 1..255 = near→bright inverse depth, sky = SKY_CODE
    inv_lo: float  # 1 / d_max
    inv_hi: float  # 1 / d_min
    cameras: list[CameraFrame]
    sky_mask: npt.NDArray[np.bool_]  # (N, H, W), True = sky (no geometry)
    edge_u8: npt.NDArray[np.uint8] | None = None  # (N, H, W)
    clay_gray: npt.NDArray[np.uint8] | None = None  # (N, H, W), fake executor only
    depth_m: npt.NDArray[np.float16] | None = None  # (N, H, W) metric depth, fake executor only
    meta: dict[str, Any] = field(default_factory=dict)
    # Q5/Q6: frames the model must keep as given, as frames 0..K−1 (K, H, W, 3) RGB: the picked
    # look / first-frame anchor (K = 1), or a long shot's previous segment's frames (K = SEGMENT_KEEP)
    keep_rgb: npt.NDArray[np.uint8] | None = None
    # Q6: an image the model should match in look (VACE reference image), (H, W, 3) RGB
    style_rgb: npt.NDArray[np.uint8] | None = None
    # camera-only backends: (N, 19) per-frame pose rows (app/video/camera_pose.py, campose-1)
    camera_poses: npt.NDArray[np.float64] | None = None

    def depth_from_code(self, j: int) -> npt.NDArray[np.float32]:
        """Approximate metric depth (inf for sky) decoded from the control code."""
        code = self.depth_u8[j].astype(np.float32)
        g = (code - 1.0) / 254.0
        inv = self.inv_lo + g * (self.inv_hi - self.inv_lo)
        d = (1.0 / np.maximum(inv, 1e-9)).astype(np.float32)
        d[self.sky_mask[j]] = np.inf
        out: npt.NDArray[np.float32] = d
        return out

    def control_rgb(self, j: int, kind: str = "depth") -> npt.NDArray[np.uint8]:
        src = self.depth_u8[j] if kind == "depth" else self.edge_u8[j] if self.edge_u8 is not None else None
        if src is None:
            raise ValueError(f"control {kind!r} is not in this pack")
        out: npt.NDArray[np.uint8] = np.repeat(src[:, :, None], 3, axis=2)
        return out

    # ------------------------------------------------------------ wire format
    def to_npz_bytes(self) -> bytes:
        arrays: dict[str, Any] = {
            "depth_u8": self.depth_u8,
            "sky_mask": np.asarray(self.sky_mask, dtype=np.bool_),
            "c2w": np.asarray([c.c2w for c in self.cameras], dtype=np.float64),
            "K": np.asarray(
                [[[c.fx, 0, c.cx], [0, c.fy, c.cy], [0, 0, 1]] for c in self.cameras], dtype=np.float64
            ),
        }
        if self.edge_u8 is not None:
            arrays["edge_u8"] = self.edge_u8
        if self.clay_gray is not None:
            arrays["clay_gray"] = self.clay_gray
        if self.depth_m is not None:
            arrays["depth_m"] = self.depth_m
        if self.keep_rgb is not None:
            arrays["keep_rgb"] = self.keep_rgb
        if self.style_rgb is not None:
            arrays["style_rgb"] = self.style_rgb
        if self.camera_poses is not None:
            arrays["camera_poses"] = self.camera_poses
        manifest = {
            "version": CONTROLS_VERSION,
            "n_frames": self.n_frames,
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "src_indices": self.src_indices,
            "inv_lo": self.inv_lo,
            "inv_hi": self.inv_hi,
            "focal_length_mm": [c.focal_length_mm for c in self.cameras],
            "meta": self.meta,
        }
        arrays["manifest"] = np.frombuffer(json.dumps(manifest).encode("utf-8"), dtype=np.uint8)
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        return buf.getvalue()

    @classmethod
    def from_npz_bytes(cls, data: bytes) -> ControlPack:
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            manifest = json.loads(bytes(z["manifest"]).decode("utf-8"))
            if manifest.get("version") != CONTROLS_VERSION:
                raise ValueError(f"unsupported control pack version {manifest.get('version')!r}")
            c2w = z["c2w"]
            k = z["K"]
            focals = manifest["focal_length_mm"]
            cams = [
                CameraFrame(
                    frame=j,
                    t=j / manifest["fps"],
                    focal_length_mm=float(focals[j]),
                    fx=float(k[j, 0, 0]),
                    fy=float(k[j, 1, 1]),
                    cx=float(k[j, 0, 2]),
                    cy=float(k[j, 1, 2]),
                    c2w=c2w[j].tolist(),
                )
                for j in range(manifest["n_frames"])
            ]
            return cls(
                n_frames=int(manifest["n_frames"]),
                fps=int(manifest["fps"]),
                width=int(manifest["width"]),
                height=int(manifest["height"]),
                src_indices=[int(i) for i in manifest["src_indices"]],
                depth_u8=np.array(z["depth_u8"]),
                inv_lo=float(manifest["inv_lo"]),
                inv_hi=float(manifest["inv_hi"]),
                cameras=cams,
                sky_mask=np.array(z["sky_mask"], dtype=np.bool_),
                edge_u8=np.array(z["edge_u8"]) if "edge_u8" in z.files else None,
                clay_gray=np.array(z["clay_gray"]) if "clay_gray" in z.files else None,
                depth_m=np.array(z["depth_m"]) if "depth_m" in z.files else None,
                keep_rgb=np.array(z["keep_rgb"]) if "keep_rgb" in z.files else None,
                style_rgb=np.array(z["style_rgb"]) if "style_rgb" in z.files else None,
                camera_poses=np.array(z["camera_poses"]) if "camera_poses" in z.files else None,
                meta=dict(manifest.get("meta", {})),
            )


def _resize(img: npt.NDArray[Any], size: tuple[int, int], nearest: bool = False) -> npt.NDArray[Any]:
    w, h = size
    if img.shape[1] == w and img.shape[0] == h:
        return img
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA if w < img.shape[1] else cv2.INTER_LINEAR
    out: npt.NDArray[Any] = cv2.resize(img, (w, h), interpolation=interp)
    return out


def depth_edges(depth: npt.NDArray[np.float32]) -> npt.NDArray[np.uint8]:
    """Fallback edge control when the pass set has no edge pass."""
    finite = np.isfinite(depth)
    if not finite.any():
        return np.zeros(depth.shape, dtype=np.uint8)
    d = np.where(finite, depth, np.max(depth[finite]))
    lo, hi = float(d.min()), float(d.max())
    n = np.zeros_like(d) if hi - lo < 1e-9 else (d - lo) / (hi - lo)
    out = np.asarray(cv2.Canny(np.rint(n * 255).astype(np.uint8), 20, 50), dtype=np.uint8)
    return out


def control_depth_range(passes: PassSet, n_frames: int) -> tuple[float, float]:
    """(inv_lo, inv_hi) of the depth code over every authored frame the ``n_frames`` output uses.

    Computed over the **whole shot**, so the segments of a long shot (Q5) share one depth code."""
    cam = passes.camera
    d_min, d_max = np.inf, 0.0
    for i in sorted(set(nearest_indices(cam.frame_count, n_frames))):
        d = passes.depth(i)
        valid = d[np.isfinite(d)]
        if valid.size:
            d_min = min(d_min, float(valid.min()))
            d_max = max(d_max, float(valid.max()))
    if not np.isfinite(d_min):  # all sky
        d_min, d_max = cam.near, cam.far
    d_min = max(d_min, cam.near)
    d_max = max(d_max, d_min * 1.001)
    return 1.0 / d_max, 1.0 / d_min


def build_control_pack(
    passes: PassSet,
    n_frames: int,
    fps: int,
    resolution: tuple[int, int],
    controls: list[str],
    *,
    control_profile: str = "strict",
    include_fake_extras: bool = False,
    frame_range: tuple[int, int] | None = None,
    depth_range: tuple[float, float] | None = None,
) -> ControlPack:
    """``control_profile`` sets the depth softening (``strict`` = the raw code, the default here).
    ``include_fake_extras`` adds clay luminance and float16 metric depth, which only the CPU
    fake renderer uses (never sent to a GPU worker).

    ``frame_range`` = inclusive (first, last) output frames of one segment of a long shot (Q5):
    the pack then holds only those frames, sampled on the whole shot's ``n_frames`` grid.
    ``depth_range`` = (inv_lo, inv_hi) to use (default: :func:`control_depth_range`)."""
    profile_spec(control_profile)  # unknown profile -> ValueError before any work
    cam = passes.camera
    first, last = frame_range if frame_range is not None else (0, n_frames - 1)
    if not 0 <= first <= last < n_frames:
        raise ValueError(f"frame_range {frame_range} is outside 0..{n_frames - 1}")
    idx = nearest_indices(cam.frame_count, n_frames)[first : last + 1]
    inv_lo, inv_hi = depth_range if depth_range is not None else control_depth_range(passes, n_frames)
    total_frames = n_frames
    n_frames = last - first + 1
    w, h = resolution
    depth_u8 = np.zeros((n_frames, h, w), dtype=np.uint8)
    sky_mask = np.zeros((n_frames, h, w), dtype=np.bool_)
    edge_u8 = np.zeros((n_frames, h, w), dtype=np.uint8) if "edge" in controls else None
    clay = np.zeros((n_frames, h, w), dtype=np.uint8) if include_fake_extras and passes.has("clay") else None
    depth_m = np.zeros((n_frames, h, w), dtype=np.float16) if include_fake_extras else None
    has_edge = passes.has("edge")
    cache: dict[
        int,
        tuple[
            npt.NDArray[np.uint8],
            npt.NDArray[np.bool_],
            npt.NDArray[np.uint8] | None,
            npt.NDArray[np.uint8] | None,
            npt.NDArray[np.float32] | None,
        ],
    ] = {}
    for j, i in enumerate(idx):
        if i not in cache:
            cache.clear()  # consecutive output frames reuse at most the previous source frame
            d = passes.depth(i)
            finite = np.isfinite(d)
            inv = np.where(finite, 1.0 / np.maximum(d, 1e-9), 0.0)
            g = np.clip((inv - inv_lo) / (inv_hi - inv_lo), 0.0, 1.0)
            code = np.where(finite, 1.0 + np.rint(254.0 * g), float(SKY_CODE)).astype(np.uint8)
            code_r = _resize(code, (w, h), nearest=True)
            sky_r = np.asarray(_resize((~finite).astype(np.uint8), (w, h), nearest=True), dtype=np.bool_)
            code_r = soften_depth(code_r, sky_r, control_profile)
            e_r = None
            if edge_u8 is not None:
                e = passes.edge(i) if has_edge else depth_edges(d)
                e_r = _resize(e, (w, h), nearest=True)
            c_r = None
            if clay is not None:
                c_r = _resize(cv2.cvtColor(passes.clay(i), cv2.COLOR_RGB2GRAY), (w, h))
            d_r = None
            if depth_m is not None:
                d_r = np.asarray(_resize(d, (w, h), nearest=True), dtype=np.float32)
            cache[i] = (code_r, sky_r, e_r, c_r, d_r)
        code_r, sky_r, e_r, c_r, d_r = cache[i]
        if depth_m is not None and d_r is not None:
            depth_m[j] = np.where(np.isfinite(d_r), d_r, 0.0).astype(np.float16)
        depth_u8[j] = code_r
        sky_mask[j] = sky_r
        if edge_u8 is not None and e_r is not None:
            edge_u8[j] = e_r
        if clay is not None and c_r is not None:
            clay[j] = c_r
    cams = resample_cameras(cam, total_frames, fps, (w, h))[first : last + 1]
    return ControlPack(
        n_frames=n_frames,
        fps=fps,
        width=w,
        height=h,
        src_indices=idx,
        depth_u8=depth_u8,
        inv_lo=inv_lo,
        inv_hi=inv_hi,
        cameras=cams,
        sky_mask=sky_mask,
        edge_u8=edge_u8,
        clay_gray=clay,
        depth_m=depth_m,
        meta={
            "near": cam.near,
            "far": cam.far,
            "src_fps": cam.fps,
            "src_frames": cam.frame_count,
            "control_profile": control_profile,
            "sky_code": SKY_CODE,
            **({"segment": [first, last], "shot_frames": total_frames} if frame_range is not None else {}),
        },
    )
