"""Build the native-grid control package sent to a video model (docs/04 §4.4 step 2).

Depth control video: **normalized inverse depth**, near = bright (the appearance VACE/LTX depth
controls were trained on, Depth-Anything-style). Normalization uses one range for the whole shot
(no per-frame flicker): ``g = (1/d − 1/d_max) / (1/d_min − 1/d_max)`` over valid pixels, encoded
as ``1 + round(254·g)``; value **0 is reserved for sky** (no geometry).

Edge control: the pass set's edge frames when present, otherwise Canny on the depth pass.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from app.media.passes import CameraFrame, PassSet
from app.video.resample import nearest_indices, resample_cameras

CONTROLS_VERSION = "ctl-1"


@dataclass
class ControlPack:
    n_frames: int
    fps: int
    width: int
    height: int
    src_indices: list[int]
    depth_u8: npt.NDArray[np.uint8]  # (N, H, W), 0 = sky, 1..255 = near→bright inverse depth
    inv_lo: float  # 1 / d_max
    inv_hi: float  # 1 / d_min
    cameras: list[CameraFrame]
    edge_u8: npt.NDArray[np.uint8] | None = None  # (N, H, W)
    clay_gray: npt.NDArray[np.uint8] | None = None  # (N, H, W), fake executor only
    depth_m: npt.NDArray[np.float16] | None = None  # (N, H, W) metric depth, fake executor only
    meta: dict[str, Any] = field(default_factory=dict)

    def depth_from_code(self, j: int) -> npt.NDArray[np.float32]:
        """Approximate metric depth (inf for sky) decoded from the control code."""
        code = self.depth_u8[j].astype(np.float32)
        g = (code - 1.0) / 254.0
        inv = self.inv_lo + g * (self.inv_hi - self.inv_lo)
        d = (1.0 / np.maximum(inv, 1e-9)).astype(np.float32)
        d[self.depth_u8[j] == 0] = np.inf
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
                edge_u8=np.array(z["edge_u8"]) if "edge_u8" in z.files else None,
                clay_gray=np.array(z["clay_gray"]) if "clay_gray" in z.files else None,
                depth_m=np.array(z["depth_m"]) if "depth_m" in z.files else None,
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


def build_control_pack(
    passes: PassSet,
    n_frames: int,
    fps: int,
    resolution: tuple[int, int],
    controls: list[str],
    *,
    include_fake_extras: bool = False,
) -> ControlPack:
    """``include_fake_extras`` adds clay luminance and float16 metric depth, which only the CPU
    fake renderer uses (never sent to a GPU worker)."""
    cam = passes.camera
    idx = nearest_indices(cam.frame_count, n_frames)
    unique = sorted(set(idx))
    # pass 1: global depth range over the frames we will use
    d_min, d_max = np.inf, 0.0
    for i in unique:
        d = passes.depth(i)
        valid = d[np.isfinite(d)]
        if valid.size:
            d_min = min(d_min, float(valid.min()))
            d_max = max(d_max, float(valid.max()))
    if not np.isfinite(d_min):  # all sky
        d_min, d_max = cam.near, cam.far
    d_min = max(d_min, cam.near)
    d_max = max(d_max, d_min * 1.001)
    inv_lo, inv_hi = 1.0 / d_max, 1.0 / d_min
    w, h = resolution
    depth_u8 = np.zeros((n_frames, h, w), dtype=np.uint8)
    edge_u8 = np.zeros((n_frames, h, w), dtype=np.uint8) if "edge" in controls else None
    clay = np.zeros((n_frames, h, w), dtype=np.uint8) if include_fake_extras and passes.has("clay") else None
    depth_m = np.zeros((n_frames, h, w), dtype=np.float16) if include_fake_extras else None
    has_edge = passes.has("edge")
    cache: dict[
        int,
        tuple[
            npt.NDArray[np.uint8],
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
            code = np.where(finite, 1.0 + np.rint(254.0 * g), 0.0).astype(np.uint8)
            code_r = _resize(code, (w, h), nearest=True)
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
            cache[i] = (code_r, e_r, c_r, d_r)
        code_r, e_r, c_r, d_r = cache[i]
        if depth_m is not None and d_r is not None:
            depth_m[j] = np.where(np.isfinite(d_r), d_r, 0.0).astype(np.float16)
        depth_u8[j] = code_r
        if edge_u8 is not None and e_r is not None:
            edge_u8[j] = e_r
        if clay is not None and c_r is not None:
            clay[j] = c_r
    cams = resample_cameras(cam, n_frames, fps, (w, h))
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
        edge_u8=edge_u8,
        clay_gray=clay,
        depth_m=depth_m,
        meta={"near": cam.near, "far": cam.far, "src_fps": cam.fps, "src_frames": cam.frame_count},
    )
