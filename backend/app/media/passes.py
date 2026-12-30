"""Read/write pass sets per the pass-set contract (BUILD_BRIEF, docs/04 §4.3).

Layout of ``passes/{shot_id}/``::

    depth/frame_0001.png   16-bit gray, linear depth along the view axis:
                           d = near + (v / 65535) · (far − near); v = 65535 → no geometry (sky)
    normal/frame_0001.png  8-bit RGB camera-space normals, rgb = (n · 0.5 + 0.5) · 255
    edge/frame_0001.png    8-bit gray, 255 = edge
    clay/frame_0001.png    8-bit RGB
    camera.json            version "camjson-1"

Frame files are 1-based (``frame_0001.png`` = frame index 0). Images are returned as RGB
(OpenCV's BGR is converted at the boundary).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

CAMERA_JSON_VERSION = "camjson-1"
DEPTH_ENCODING = "linear16"
SKY_VALUE = 65535

PassKind = Literal["depth", "normal", "edge", "clay", "seg"]
PASS_KINDS: tuple[PassKind, ...] = ("depth", "normal", "edge", "clay", "seg")

FloatImage = npt.NDArray[np.float32]
U8Image = npt.NDArray[np.uint8]
U16Image = npt.NDArray[np.uint16]


class PassSetError(Exception):
    """A pass set on disk does not follow the contract."""

    code = "invalid_pass_set"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class CameraFrame(BaseModel):
    model_config = ConfigDict(extra="ignore")

    frame: int = Field(ge=0)
    t: float
    focal_length_mm: float
    fx: float
    fy: float
    cx: float
    cy: float
    c2w: list[list[float]] = Field(min_length=4, max_length=4)


class CameraJson(BaseModel):
    """camera.json (contract camjson-1). Unknown extra keys are ignored for forward compatibility."""

    model_config = ConfigDict(extra="ignore")

    version: str = CAMERA_JSON_VERSION
    scene_hash: str = ""
    shot_id: str = ""
    fps: int = Field(ge=1, le=240)
    frame_count: int = Field(ge=1)
    width: int = Field(ge=8)
    height: int = Field(ge=8)
    sensor_width_mm: float = 36.0
    near: float = Field(gt=0)
    far: float = Field(gt=0)
    depth_encoding: str = DEPTH_ENCODING
    coordinate_system: str = "right-handed, +Y up, meters (glTF)"
    segmentation: dict[str, str] = Field(default_factory=dict)  # object id -> "#rrggbb" (seg pass)
    moving_objects: list[str] = Field(
        default_factory=list
    )  # objects with Shot.object_motion (seg-masked in scoring)
    frames: list[CameraFrame]

    @property
    def duration_s(self) -> float:
        return (self.frame_count - 1) / self.fps

    def c2w_array(self) -> npt.NDArray[np.float64]:
        return np.asarray([f.c2w for f in self.frames], dtype=np.float64)

    def k_matrix(self, index: int) -> npt.NDArray[np.float64]:
        f = self.frames[index]
        return np.array([[f.fx, 0.0, f.cx], [0.0, f.fy, f.cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def frame_filename(index: int) -> str:
    """0-based frame index → 1-based file name."""
    return f"frame_{index + 1:04d}.png"


def read_camera_json(path: Path) -> CameraJson:
    try:
        data: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PassSetError(f"Cannot read camera.json at {path}: {exc}") from exc
    cam = CameraJson.model_validate(data)
    if cam.version != CAMERA_JSON_VERSION:
        raise PassSetError(
            f"camera.json version {cam.version!r} is not supported (expected {CAMERA_JSON_VERSION})."
        )
    if cam.depth_encoding != DEPTH_ENCODING:
        raise PassSetError(
            f"Depth encoding {cam.depth_encoding!r} is not supported (expected {DEPTH_ENCODING})."
        )
    if cam.far <= cam.near:
        raise PassSetError("camera.json: far must be greater than near.")
    if len(cam.frames) != cam.frame_count:
        raise PassSetError(
            f"camera.json lists {len(cam.frames)} frames but frame_count is {cam.frame_count}."
        )
    return cam


def write_camera_json(path: Path, cam: CameraJson) -> None:
    Path(path).write_text(json.dumps(cam.model_dump(mode="json"), indent=1), encoding="utf-8")


# ---------------------------------------------------------------- depth codec
def encode_depth(depth: npt.NDArray[np.floating[Any]], near: float, far: float) -> U16Image:
    """Metric depth (inf/nan = sky) → linear16. Geometry is clamped to [near, far) so it never
    collides with the sky value 65535."""
    d = np.asarray(depth, dtype=np.float64)
    sky = ~np.isfinite(d)
    v = np.clip((np.where(sky, far, d) - near) / (far - near), 0.0, 1.0) * 65535.0
    out = np.minimum(np.rint(v), SKY_VALUE - 1).astype(np.uint16)
    out[sky] = SKY_VALUE
    return out


def decode_depth(raw: U16Image, near: float, far: float) -> FloatImage:
    """linear16 → metric depth in meters (float32), sky = +inf."""
    v = raw.astype(np.float32)
    d = (near + (v / 65535.0) * (far - near)).astype(np.float32)
    d[raw == SKY_VALUE] = np.inf
    return d


# ---------------------------------------------------------------- image I/O
def _imread(path: Path, flags: int) -> Any:
    img = cv2.imread(str(path), flags)
    if img is None:
        raise PassSetError(f"Cannot read image {path}.")
    return img


def read_depth_png(path: Path, near: float, far: float) -> FloatImage:
    raw = _imread(path, cv2.IMREAD_UNCHANGED)
    if raw.dtype != np.uint16 or raw.ndim != 2:
        raise PassSetError(f"{path} must be a 16-bit single-channel PNG (got {raw.dtype}, ndim={raw.ndim}).")
    return decode_depth(raw, near, far)


def write_depth_png(path: Path, depth: npt.NDArray[np.floating[Any]], near: float, far: float) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), encode_depth(depth, near, far)):
        raise PassSetError(f"Cannot write {path}.")


def read_rgb_png(path: Path) -> U8Image:
    bgr = _imread(path, cv2.IMREAD_COLOR)
    out: U8Image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return out


def write_rgb_png(path: Path, rgb: U8Image) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)):
        raise PassSetError(f"Cannot write {path}.")


def read_gray_png(path: Path) -> U8Image:
    img: U8Image = _imread(path, cv2.IMREAD_GRAYSCALE)
    return img


def write_gray_png(path: Path, gray: U8Image) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), np.ascontiguousarray(gray)):
        raise PassSetError(f"Cannot write {path}.")


def encode_normals(normals: npt.NDArray[np.floating[Any]]) -> U8Image:
    out: U8Image = np.clip(np.rint((normals * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    return out


def decode_normals(rgb: U8Image) -> FloatImage:
    out: FloatImage = np.asarray((rgb.astype(np.float32) / 255.0) * 2.0 - 1.0, dtype=np.float32)
    return out


# ---------------------------------------------------------------- pass set
class PassSet:
    """Lazy, per-frame reader for one shot's pass directory (memory-friendly on an 8 GB laptop)."""

    def __init__(self, pass_dir: Path, camera: CameraJson | None = None) -> None:
        self.dir = Path(pass_dir)
        if not self.dir.is_dir():
            raise PassSetError(f"Pass directory {self.dir} does not exist.")
        self.camera = camera if camera is not None else read_camera_json(self.dir / "camera.json")
        self.n_frames = self.camera.frame_count

    def has(self, kind: PassKind) -> bool:
        return (self.dir / kind / frame_filename(0)).is_file()

    def path(self, kind: PassKind, index: int) -> Path:
        if not 0 <= index < self.n_frames:
            raise PassSetError(f"Frame index {index} out of range 0..{self.n_frames - 1}.")
        return self.dir / kind / frame_filename(index)

    def depth(self, index: int) -> FloatImage:
        return read_depth_png(self.path("depth", index), self.camera.near, self.camera.far)

    def clay(self, index: int) -> U8Image:
        return read_rgb_png(self.path("clay", index))

    def normal(self, index: int) -> FloatImage:
        return decode_normals(read_rgb_png(self.path("normal", index)))

    def edge(self, index: int) -> U8Image:
        return read_gray_png(self.path("edge", index))

    def seg(self, index: int) -> U8Image:
        """Segmentation frame (RGB); object colors are in `camera.segmentation`."""
        return read_rgb_png(self.path("seg", index))

    def validate(self, kinds: Sequence[PassKind] = ("depth",)) -> None:
        """Check that every requested pass has all frames at the declared resolution."""
        for kind in kinds:
            folder = self.dir / kind
            if not folder.is_dir():
                raise PassSetError(f"Pass '{kind}' is missing in {self.dir}.")
            files = sorted(p.name for p in folder.glob("frame_*.png"))
            expected = [frame_filename(i) for i in range(self.n_frames)]
            if files != expected:
                raise PassSetError(
                    f"Pass '{kind}' has {len(files)} frames; camera.json declares {self.n_frames}."
                )
            first = cv2.imread(str(folder / expected[0]), cv2.IMREAD_UNCHANGED)
            if first is None or first.shape[0] != self.camera.height or first.shape[1] != self.camera.width:
                raise PassSetError(
                    f"Pass '{kind}' resolution does not match camera.json "
                    f"({self.camera.width}x{self.camera.height})."
                )
