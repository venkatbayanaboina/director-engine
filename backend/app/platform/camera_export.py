"""Camera export to DCC tools (FR-PRJ-06): Nuke `.chan`, USD ASCII `.usda`, FBX ASCII 7.4, JSON.

Source: `app.scene.camera.sample_shot` (one sample per output frame) and `camera_matrix` (camera-to-
world, camera looks down −Z, +Y up, right-handed, Y-up world, meters — the scene graph convention).
Frames are numbered from **1** in every format (frame 1 = sample index 0 = `frame_0001.png`).

Conventions (see docs/ops/camera-export.md):

* **Nuke .chan** — `frame tx ty tz rx ry rz vfov` (8 columns; the last column is the *vertical field
  of view in degrees*, which is what Nuke's Camera "Import chan file" and Blender's chan exporter use;
  `chan_last="focal"` writes the focal length in mm instead). Rotations are degrees in Nuke's default
  camera rotation order **ZXY**: Nuke applies Z first, then X, then Y, i.e. with column vectors
  `R = Ry(ry) · Rx(rx) · Rz(rz)`. Nuke cameras also look down −Z with +Y up, so the camera-to-world
  rotation is decomposed directly (`euler_zxy_from_matrix`). To get the same focal length in Nuke,
  set the camera's horizontal aperture to 36 mm (we use a 36 mm-wide sensor, horizontal fit).
* **USD .usda** — `upAxis = "Y"`, `metersPerUnit = 1`, `timeCodesPerSecond = fps`; a `Camera` prim with
  `xformOp:transform` time samples (USD matrices are row-vector convention: the transpose of our
  column-vector matrix; rows = camera X/Y/Z axes, last row = position). `focalLength`,
  `horizontalAperture` and `verticalAperture` are in USD's **tenths of a scene unit**: with
  `metersPerUnit = 1` a value of 1.0 is 100 mm, so 35 mm → 0.35 and the 36 mm sensor → 0.36 (as
  Blender's USD exporter writes them). The field of view is unaffected by the unit (ratio).
* **FBX ASCII 7.4** — Y-up, `UnitScaleFactor = 100` (1 unit = 1 m), rotation order XYZ
  (`R = Rz·Ry·Rx`, the scene graph's own convention). FBX cameras look down their local **+X** axis,
  so the node rotation is `R_c2w · Ry(+90°)` (same correction as Blender's FBX exporter).
  Animation: linear keys on every frame for Lcl Translation, Lcl Rotation and FocalLength.
  Best effort: written without the FBX SDK; verified by re-parsing, not in every DCC (limitations in
  the docs).
* **JSON** — per frame: position, look_at, roll, focal length, c2w matrix, Euler angles of both orders.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any, Final

from app.scene import mathutil as mu
from app.scene.camera import FrameSample, camera_matrix

FBX_TICKS_PER_SECOND: Final = 46_186_158_000
MM_PER_INCH: Final = 25.4
USD_TENTH_UNIT_MM: Final = 100.0  # tenths of a 1-meter scene unit, in mm
Mat3 = list[list[float]]


# ---------------------------------------------------------------- rotation helpers
def _rx(a: float) -> Mat3:
    c, s = math.cos(a), math.sin(a)
    return [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]


def _ry(a: float) -> Mat3:
    c, s = math.cos(a), math.sin(a)
    return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]


def _rz(a: float) -> Mat3:
    c, s = math.cos(a), math.sin(a)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def mat3_mul(a: Mat3, b: Mat3) -> Mat3:
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def rot3(m: Sequence[Sequence[float]]) -> Mat3:
    return [[float(m[i][j]) for j in range(3)] for i in range(3)]


def matrix_from_euler_zxy(rx: float, ry: float, rz: float) -> Mat3:
    """Nuke ZXY (degrees): R = Ry · Rx · Rz."""
    return mat3_mul(_ry(math.radians(ry)), mat3_mul(_rx(math.radians(rx)), _rz(math.radians(rz))))


def euler_zxy_from_matrix(r: Mat3) -> tuple[float, float, float]:
    """Inverse of `matrix_from_euler_zxy` -> (rx, ry, rz) degrees, rx in [-90, 90]."""
    sx = max(-1.0, min(1.0, -r[1][2]))
    rx = math.asin(sx)
    if abs(math.cos(rx)) > 1e-9:
        ry = math.atan2(r[0][2], r[2][2])
        rz = math.atan2(r[1][0], r[1][1])
    else:  # gimbal lock (looking straight up/down): fold roll into ry
        rz = 0.0
        ry = math.atan2(-r[2][0], r[0][0])
    return math.degrees(rx), math.degrees(ry), math.degrees(rz)


def matrix_from_euler_xyz(rx: float, ry: float, rz: float) -> Mat3:
    """FBX eEulerXYZ / scene graph (degrees): R = Rz · Ry · Rx."""
    return mat3_mul(_rz(math.radians(rz)), mat3_mul(_ry(math.radians(ry)), _rx(math.radians(rx))))


def euler_xyz_from_matrix(r: Mat3) -> tuple[float, float, float]:
    sy = max(-1.0, min(1.0, -r[2][0]))
    ry = math.asin(sy)
    if abs(math.cos(ry)) > 1e-9:
        rx = math.atan2(r[2][1], r[2][2])
        rz = math.atan2(r[1][0], r[0][0])
    else:
        rz = 0.0
        rx = math.atan2(-r[1][2], r[1][1])
    return math.degrees(rx), math.degrees(ry), math.degrees(rz)


def unwrap(prev: float | None, angle: float) -> float:
    """Keep Euler curves continuous (no ±360° jumps between frames)."""
    if prev is None:
        return angle
    while angle - prev > 180.0:
        angle -= 360.0
    while angle - prev < -180.0:
        angle += 360.0
    return angle


def _fmt(x: float) -> str:
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


# ---------------------------------------------------------------- frames
def camera_frames(samples: list[FrameSample], width: int, height: int) -> list[dict[str, Any]]:
    aspect = width / height
    out: list[dict[str, Any]] = []
    prev_zxy: list[float | None] = [None, None, None]
    prev_xyz: list[float | None] = [None, None, None]
    fbx_fix = _ry(math.radians(90.0))
    for s in samples:
        c2w = camera_matrix(s)
        r = rot3(c2w)
        zxy = euler_zxy_from_matrix(r)
        zxy_u = tuple(unwrap(prev_zxy[i], zxy[i]) for i in range(3))
        prev_zxy = list(zxy_u)
        xyz = euler_xyz_from_matrix(mat3_mul(r, fbx_fix))
        xyz_u = tuple(unwrap(prev_xyz[i], xyz[i]) for i in range(3))
        prev_xyz = list(xyz_u)
        focal = float(s["focal_length_mm"])
        out.append(
            {
                "frame": int(s["frame"]) + 1,
                "t": float(s["t"]),
                "position": [float(c2w[0][3]), float(c2w[1][3]), float(c2w[2][3])],
                "look_at": [float(v) for v in s["look_at"]],
                "roll_deg": float(s["roll_deg"]),
                "focal_length_mm": focal,
                "vfov_deg": mu.vfov_deg(focal, aspect),
                "hfov_deg": mu.hfov_deg(focal),
                "c2w": [[float(v) for v in row] for row in c2w],
                "euler_zxy_deg": list(zxy_u),
                "fbx_euler_xyz_deg": list(xyz_u),
            }
        )
    return out


# ---------------------------------------------------------------- writers
def export_chan(frames: list[dict[str, Any]], *, last: str = "vfov") -> str:
    key = "vfov_deg" if last == "vfov" else "focal_length_mm"
    lines = []
    for f in frames:
        vals = [*f["position"], *f["euler_zxy_deg"], f[key]]
        lines.append(f"{f['frame']} " + " ".join(_fmt(v) for v in vals))
    return "\n".join(lines) + "\n"


def export_usda(
    frames: list[dict[str, Any]], *, fps: int, width: int, height: int, name: str, near: float, far: float
) -> str:
    prim = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name) or "shot"
    if prim[0].isdigit():
        prim = "_" + prim
    h_ap = mu.SENSOR_WIDTH_MM / USD_TENTH_UNIT_MM
    v_ap = (mu.SENSOR_WIDTH_MM * height / width) / USD_TENTH_UNIT_MM
    first, last = frames[0]["frame"], frames[-1]["frame"]
    focal_samples = ",\n".join(
        f"            {f['frame']}: {_fmt(f['focal_length_mm'] / USD_TENTH_UNIT_MM)}" for f in frames
    )

    def mat(m: list[list[float]]) -> str:  # column-vector 4x4 -> USD row-vector (transpose)
        rows = [[m[j][i] for j in range(4)] for i in range(4)]
        return "( " + ", ".join("(" + ", ".join(_fmt(v) for v in row) + ")" for row in rows) + " )"

    xform_samples = ",\n".join(f"            {f['frame']}: {mat(f['c2w'])}" for f in frames)
    return f"""#usda 1.0
(
    defaultPrim = "{prim}"
    doc = "Director Engine camera export. Y-up, meters; lens values in tenths of a unit (0.35 = 35 mm)."
    endTimeCode = {last}
    framesPerSecond = {fps}
    metersPerUnit = 1
    startTimeCode = {first}
    timeCodesPerSecond = {fps}
    upAxis = "Y"
)

def Xform "{prim}"
{{
    def Camera "camera"
    {{
        float2 clippingRange = ({_fmt(near)}, {_fmt(far)})
        float focalLength.timeSamples = {{
{focal_samples}
        }}
        float horizontalAperture = {_fmt(h_ap)}
        token projection = "perspective"
        float verticalAperture = {_fmt(v_ap)}
        matrix4d xformOp:transform.timeSamples = {{
{xform_samples}
        }}
        uniform token[] xformOpOrder = ["xformOp:transform"]
    }}
}}
"""


_FBX_TIME_MODES: Final = {120: 1, 100: 2, 60: 3, 50: 4, 48: 5, 30: 6, 25: 10, 24: 11, 96: 15, 72: 16}


def _fbx_curve(cid: int, times: list[int], values: list[float]) -> str:
    n = len(times)
    return f"""	AnimationCurve: {cid}, "AnimCurve::", "" {{
		Default: {_fmt(values[0])}
		KeyVer: 4009
		KeyTime: *{n} {{
			a: {",".join(str(t) for t in times)}
		}}
		KeyValueFloat: *{n} {{
			a: {",".join(_fmt(v) for v in values)}
		}}
		KeyAttrFlags: *1 {{
			a: 24836
		}}
		KeyAttrDataFloat: *4 {{
			a: 0,0,218434821,0
		}}
		KeyAttrRefCount: *1 {{
			a: {n}
		}}
	}}
"""


def export_fbx_ascii(
    frames: list[dict[str, Any]], *, fps: int, width: int, height: int, name: str, near: float, far: float
) -> str:
    times = [round(f["frame"] * FBX_TICKS_PER_SECOND / fps) for f in frames]
    stop = times[-1]
    pos = [f["position"] for f in frames]
    rot = [f["fbx_euler_xyz_deg"] for f in frames]
    focal = [f["focal_length_mm"] for f in frames]
    film_w = mu.SENSOR_WIDTH_MM / MM_PER_INCH
    film_h = film_w * height / width
    mode = _FBX_TIME_MODES.get(fps, 14)
    attr, model, stack, layer = 1001, 2001, 3001, 3002
    cn_t, cn_r, cn_f = 4001, 4002, 4003
    curves: list[tuple[int, int, str, list[float]]] = []  # (curve id, node id, channel, values)
    cid = 5001
    for node, chans, series in ((cn_t, "XYZ", pos), (cn_r, "XYZ", rot)):
        for i, ch in enumerate(chans):
            curves.append((cid, node, f"d|{ch}", [float(v[i]) for v in series]))
            cid += 1
    curves.append((cid, cn_f, "d|FocalLength", focal))
    label = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in name) or "shot"
    p0, r0 = pos[0], rot[0]
    objects = f"""	NodeAttribute: {attr}, "NodeAttribute::{label}_camera", "Camera" {{
		Properties70:  {{
			P: "FocalLength", "Number", "", "A",{_fmt(focal[0])}
			P: "FilmWidth", "double", "Number", "",{_fmt(film_w)}
			P: "FilmHeight", "double", "Number", "",{_fmt(film_h)}
			P: "ApertureMode", "enum", "", "",3
			P: "GateFit", "enum", "", "",2
			P: "AspectRatioMode", "enum", "", "",2
			P: "AspectWidth", "double", "Number", "",{width}
			P: "AspectHeight", "double", "Number", "",{height}
			P: "NearPlane", "double", "Number", "",{_fmt(near)}
			P: "FarPlane", "double", "Number", "",{_fmt(far)}
		}}
		TypeFlags: "Camera"
		GeometryVersion: 124
		Position: 0,0,0
		Up: 0,1,0
		LookAt: 1,0,0
		ShowInfoOnMoving: 1
		ShowAudio: 0
		AudioColor: 0,1,0
		CameraOrthoZoom: 1
	}}
	Model: {model}, "Model::{label}_camera", "Camera" {{
		Version: 232
		Properties70:  {{
			P: "RotationOrder", "enum", "", "",0
			P: "RotationActive", "bool", "", "",1
			P: "InheritType", "enum", "", "",1
			P: "DefaultAttributeIndex", "int", "Integer", "",0
			P: "Lcl Translation", "Lcl Translation", "", "A",{_fmt(p0[0])},{_fmt(p0[1])},{_fmt(p0[2])}
			P: "Lcl Rotation", "Lcl Rotation", "", "A",{_fmt(r0[0])},{_fmt(r0[1])},{_fmt(r0[2])}
		}}
		Shading: Y
		Culling: "CullingOff"
	}}
	AnimationStack: {stack}, "AnimStack::{label}", "" {{
		Properties70:  {{
			P: "LocalStart", "KTime", "Time", "",{times[0]}
			P: "LocalStop", "KTime", "Time", "",{stop}
			P: "ReferenceStart", "KTime", "Time", "",{times[0]}
			P: "ReferenceStop", "KTime", "Time", "",{stop}
		}}
	}}
	AnimationLayer: {layer}, "AnimLayer::BaseLayer", "" {{
	}}
	AnimationCurveNode: {cn_t}, "AnimCurveNode::T", "" {{
		Properties70:  {{
			P: "d|X", "Number", "", "A",{_fmt(p0[0])}
			P: "d|Y", "Number", "", "A",{_fmt(p0[1])}
			P: "d|Z", "Number", "", "A",{_fmt(p0[2])}
		}}
	}}
	AnimationCurveNode: {cn_r}, "AnimCurveNode::R", "" {{
		Properties70:  {{
			P: "d|X", "Number", "", "A",{_fmt(r0[0])}
			P: "d|Y", "Number", "", "A",{_fmt(r0[1])}
			P: "d|Z", "Number", "", "A",{_fmt(r0[2])}
		}}
	}}
	AnimationCurveNode: {cn_f}, "AnimCurveNode::FocalLength", "" {{
		Properties70:  {{
			P: "d|FocalLength", "Number", "", "A",{_fmt(focal[0])}
		}}
	}}
""" + "".join(_fbx_curve(c, times, vals) for c, _n, _ch, vals in curves)
    conns = [
        f'	C: "OO",{model},0',
        f'	C: "OO",{attr},{model}',
        f'	C: "OO",{layer},{stack}',
        f'	C: "OO",{cn_t},{layer}',
        f'	C: "OO",{cn_r},{layer}',
        f'	C: "OO",{cn_f},{layer}',
        f'	C: "OP",{cn_t},{model}, "Lcl Translation"',
        f'	C: "OP",{cn_r},{model}, "Lcl Rotation"',
        f'	C: "OP",{cn_f},{attr}, "FocalLength"',
    ] + [f'	C: "OP",{c},{n}, "{ch}"' for c, n, ch, _v in curves]
    n_objects = 1 + 1 + 1 + 1 + 1 + 3 + len(curves)
    return f"""; FBX 7.4.0 project file
; Director Engine camera export (ASCII, written without the FBX SDK)
; ----------------------------------------------------

FBXHeaderExtension:  {{
	FBXHeaderVersion: 1003
	FBXVersion: 7400
	Creator: "Director Engine camera export"
}}
GlobalSettings:  {{
	Version: 1000
	Properties70:  {{
		P: "UpAxis", "int", "Integer", "",1
		P: "UpAxisSign", "int", "Integer", "",1
		P: "FrontAxis", "int", "Integer", "",2
		P: "FrontAxisSign", "int", "Integer", "",1
		P: "CoordAxis", "int", "Integer", "",0
		P: "CoordAxisSign", "int", "Integer", "",1
		P: "OriginalUpAxis", "int", "Integer", "",1
		P: "OriginalUpAxisSign", "int", "Integer", "",1
		P: "UnitScaleFactor", "double", "Number", "",100
		P: "OriginalUnitScaleFactor", "double", "Number", "",100
		P: "TimeMode", "enum", "", "",{mode}
		P: "CustomFrameRate", "double", "Number", "",{fps}
		P: "TimeSpanStart", "KTime", "Time", "",{times[0]}
		P: "TimeSpanStop", "KTime", "Time", "",{stop}
	}}
}}

Definitions:  {{
	Version: 100
	Count: {n_objects + 1}
	ObjectType: "GlobalSettings" {{
		Count: 1
	}}
	ObjectType: "NodeAttribute" {{
		Count: 1
	}}
	ObjectType: "Model" {{
		Count: 1
	}}
	ObjectType: "AnimationStack" {{
		Count: 1
	}}
	ObjectType: "AnimationLayer" {{
		Count: 1
	}}
	ObjectType: "AnimationCurveNode" {{
		Count: 3
	}}
	ObjectType: "AnimationCurve" {{
		Count: {len(curves)}
	}}
}}

Objects:  {{
{objects}}}

Connections:  {{
{chr(10).join(conns)}
}}

Takes:  {{
	Current: "{label}"
	Take: "{label}" {{
		FileName: "{label}.tak"
		LocalTime: {times[0]},{stop}
		ReferenceTime: {times[0]},{stop}
	}}
}}
"""


def export_json(
    frames: list[dict[str, Any]], *, fps: int, width: int, height: int, meta: dict[str, Any]
) -> str:
    return json.dumps(
        {
            "version": "camexport-1",
            "coordinate_system": "right-handed, +Y up, meters; camera looks down -Z (glTF)",
            "frame_numbering": "1-based (frame 1 = frame_0001.png)",
            "fps": fps,
            "width": width,
            "height": height,
            "sensor_width_mm": mu.SENSOR_WIDTH_MM,
            "euler_conventions": {
                "euler_zxy_deg": "Nuke ZXY: R = Ry*Rx*Rz (column vectors)",
                "fbx_euler_xyz_deg": "FBX XYZ of R_c2w*Ry(90deg): R = Rz*Ry*Rx; FBX camera looks down +X",
            },
            **meta,
            "frames": frames,
        },
        indent=2,
    )
