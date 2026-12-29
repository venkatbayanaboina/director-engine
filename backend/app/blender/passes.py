"""Pass-set post-processing in normal Python (outside Blender): decode depth/normal PNGs and derive
the edge pass from depth + normal discontinuities with OpenCV (FR-PAS-04).

Pass-set contract (BUILD_BRIEF, docs/04 §4.3):
  depth/frame_####.png  16-bit gray, d = near + v/65535·(far − near), sky = 65535.
  normal/frame_####.png 8-bit RGB camera-space normal (+X right, +Y up, +Z toward the camera),
                        rgb = (n·0.5 + 0.5)·255; sky = (0, 0, 0).
  edge/frame_####.png   8-bit gray, 255 = edge.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

DEPTH_SKY = 65535
EDGE_DEPTH_REL = 0.03  # occluding-contour threshold: relative jump in inverse depth (≈ 3 % depth step)
EDGE_NORMAL_DEG = 30.0  # crease threshold between neighbouring normals
EDGE_NOISE_LSB = 6.0  # depth-quantization noise floor, in LSBs

F32 = npt.NDArray[np.float32]
U8 = npt.NDArray[np.uint8]
U16 = npt.NDArray[np.uint16]
Bool = npt.NDArray[np.bool_]


def frame_name(frame_index: int) -> str:
    """Contract file name for a 0-based shot frame index (frame_0001.png = frame 0)."""
    return f"frame_{frame_index + 1:04d}.png"


def read_depth_png(path: Path) -> U16:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"cannot read depth frame {path}")
    if img.ndim == 3:
        img = img[:, :, 0]
    if img.dtype != np.uint16:
        raise ValueError(f"depth frame {path} is {img.dtype}, expected 16-bit")
    return np.ascontiguousarray(img, dtype=np.uint16)


def read_rgb_png(path: Path) -> U8:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read frame {path}")
    return np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), dtype=np.uint8)


def decode_depth(code: U16, near: float, far: float) -> tuple[F32, Bool]:
    """Depth in meters along the view axis (sky = +inf) and the sky mask."""
    sky = code == DEPTH_SKY
    d = (near + code.astype(np.float64) / 65535.0 * (far - near)).astype(np.float32)
    d[sky] = np.inf
    return d, sky


def encode_depth(depth: npt.NDArray[np.floating], near: float, far: float) -> U16:
    """Inverse of decode_depth (used by tests and tools); non-finite = sky."""
    d = np.asarray(depth, dtype=np.float64)
    finite = np.isfinite(d)
    v = np.clip((np.where(finite, d, far) - near) / (far - near), 0.0, 65534.0 / 65535.0)
    out = np.rint(v * 65535.0).astype(np.uint16)
    out[~finite] = DEPTH_SKY
    return out


def decode_normals(rgb: U8) -> tuple[F32, Bool]:
    """Unit camera-space normals and the validity mask (sky pixels are (0, 0, 0))."""
    valid = np.any(rgb != 0, axis=2)
    n = rgb.astype(np.float32) / 255.0 * 2.0 - 1.0
    length = np.linalg.norm(n, axis=2, keepdims=True)
    n = n / np.maximum(length, 1e-6)
    n[~valid] = 0.0
    return n.astype(np.float32), valid


def edge_map(
    depth_code: U16,
    normal_rgb: U8,
    near: float,
    far: float,
    *,
    depth_rel: float = EDGE_DEPTH_REL,
    normal_deg: float = EDGE_NORMAL_DEG,
) -> U8:
    """Edges from depth and normal discontinuities, 1 px wide, 255 = edge.

    Occluding contours: inverse depth is affine in image space on any plane, so its second
    difference (cv2.filter2D with [1, −2, 1]) is ~0 on surfaces and strongly negative on the
    *near* side of a depth jump (sky has inverse depth 0, so silhouettes against the sky count).
    Creases: the angle between neighbouring normals exceeds `normal_deg`.
    """
    d, sky = decode_depth(depth_code, near, far)
    inv = np.where(sky, 0.0, 1.0 / np.maximum(d, 1e-6)).astype(np.float32)
    lsb = (far - near) / 65535.0
    with np.errstate(divide="ignore", invalid="ignore"):
        noise = np.where(sky, 0.0, EDGE_NOISE_LSB * lsb / np.maximum(d, 1e-6)).astype(np.float32)
    thr = np.maximum(depth_rel, noise)
    k = np.array([[1.0, -2.0, 1.0]], dtype=np.float32)
    edges = np.zeros(depth_code.shape, dtype=bool)
    for kernel in (k, k.T):
        second = cv2.filter2D(inv, cv2.CV_32F, kernel, borderType=cv2.BORDER_REPLICATE)
        rel = np.where(sky, 0.0, second / np.maximum(inv, 1e-12))
        edges |= (rel < -thr) & ~sky

    # creases: mark the nearer pixel of each neighbouring pair (the occluding side on contours)
    n, valid = decode_normals(normal_rgb)
    cos_lim = float(np.cos(np.radians(normal_deg)))
    crease_x = valid[:, 1:] & valid[:, :-1] & (np.sum(n[:, 1:] * n[:, :-1], axis=2) < cos_lim)
    first_x = d[:, :-1] <= d[:, 1:]
    edges[:, :-1] |= crease_x & first_x
    edges[:, 1:] |= crease_x & ~first_x
    crease_y = valid[1:, :] & valid[:-1, :] & (np.sum(n[1:, :] * n[:-1, :], axis=2) < cos_lim)
    first_y = d[:-1, :] <= d[1:, :]
    edges[:-1, :] |= crease_y & first_y
    edges[1:, :] |= crease_y & ~first_y
    return np.where(edges, 255, 0).astype(np.uint8)


def write_edge_frame(depth_path: Path, normal_path: Path, out_path: Path, near: float, far: float) -> None:
    edges = edge_map(read_depth_png(depth_path), read_rgb_png(normal_path), near, far)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), edges, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise OSError(f"cannot write {out_path}")


# ---------------------------------------------------------------- segmentation (FR-PAS-09)
SEG_BACKGROUND = "#000000"  # sky and ground
SEG_MIN_CHANNEL = 64  # every palette color has a channel >= 64, far from the black background


def segmentation_palette(object_ids: list[str]) -> dict[str, str]:
    """Deterministic, unique `#rrggbb` per object id (sha256 of the id; collisions re-salted).

    The color depends only on the id (and on the ids sorted before it only in the rare collision case),
    so an object keeps its color across shots and versions."""
    import hashlib

    used = {SEG_BACKGROUND}
    out: dict[str, str] = {}
    for oid in sorted(object_ids):
        salt = 0
        while True:
            h = hashlib.sha256(f"{oid}#{salt}".encode() if salt else oid.encode()).digest()
            r, g, b = h[0], h[1], h[2]
            color = f"#{r:02x}{g:02x}{b:02x}"
            if max(r, g, b) >= SEG_MIN_CHANNEL and color not in used:
                break
            salt += 1
        used.add(color)
        out[oid] = color
    return out


def read_seg_png(path: Path) -> U8:
    """Segmentation frame as RGB uint8 (H, W, 3)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read segmentation frame {path}")
    out: U8 = np.ascontiguousarray(img[:, :, ::-1])
    return out
