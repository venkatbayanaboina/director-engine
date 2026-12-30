"""Blender pass worker, API side (C-04, SI-03, ADR-011/012, docs/04 §4.3).

`render_passes()` turns a locked scene + shot into the pass-set contract directory:
  1. builds a self-contained JSON payload: per-object meshes (`primitive_mesh`), world matrices already
     converted to Blender Z-up (M_blender = C · M_canonical, C: (x, y, z) → (x, −z, y)), lights with
     converted units (OI-07 table below), and the PRE-SAMPLED per-frame camera (`camera.sample_shot`;
     Blender never interpolates). Cameras need no extra local rotation: canonical and Blender cameras
     both look down local −Z with +Y up, so C2W_blender = C · C2W_canonical.
  2. runs `blender --background --factory-startup --python compile_bpy.py -- payload.json out` with a
     timeout, streaming `DE_PROGRESS` lines, cancellable;
  3. post-processes in normal Python: edge pass (OpenCV, `passes.py`), `camera.json` (c2w computed here
     in canonical Y-up coordinates and cross-checked against Blender's camera within 1e-5).

Light units (OI-07). The scene's renderer-neutral `intensity` is defined as three.js physically-based
units (r155+, `decay = 2`), so the browser preview uses it unchanged:
  type   three.js (preview)                  Blender (clay pass)              measured check
  sun    DirectionalLight.intensity = I      Sun strength = I  [W/m²]         white diffuse ⟂: I/π
  point  PointLight.intensity = I [cd]       Point power = 4π·I [W]           I/(π·d²) at distance d
  spot   SpotLight.intensity = I [cd],       Spot power = 4π·I [W],           as point, inside the cone
         angle = spot_angle_deg/2            spot_size = spot_angle_deg
  area   RectAreaLight.intensity = I [nit]   Area power = π·I·w·h [W]         on-axis intensity I·w·h
  ambient (both): AmbientLight(0.5) ≙ uniform world radiance 0.5/π.
  Scenes without lights get one default sun: intensity 2.5, direction (−0.4, −1, −0.3).
  Area lights without `direction` face −Y (down). Positions are world coordinates (`attached_to`
  is informational in P3).

Schema 1.1: a scatter group becomes ONE merged mesh (its instances from `scatter.instance_matrices`,
one seg colour for the group); backdrop objects are moved and scaled per shot (`backdrop.py`) so the
far plane, and with it the linear depth precision, follows the scene layer only. Moving objects
(`Shot.object_motion`, `motion.py`) and lights attached to them carry `frame_matrices`, one world matrix
per payload frame, pre-sampled like the camera; a shot with motion always renders seg, and camera.json
lists `moving_objects` so the scorer can mask them.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import queue
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from app.assets import gltf_io as gio
from app.assets.primitives import primitive_mesh
from app.assets.store import resolve_ref_asset
from app.blender import passes as pp
from app.scene import camera as cam
from app.scene import mathutil as mu
from app.scene import motion as mot
from app.scene.backdrop import backdrop_transforms, far_with_backdrops
from app.scene.hashing import scene_hash
from app.scene.scatter import instance_matrices, local_extent
from app.schemas.scene import Light, PrimitiveAsset, SceneGraph, SceneObject

COMPILER_VERSION = "bpy-4"  # must equal compile_bpy.py (P6: seg, .glb; Q1: emissive clay; Q4: moving objects)
PAYLOAD_VERSION = "de-bpy-payload-1"
CAMJSON_VERSION = "camjson-1"
COMPILE_SCRIPT = Path(__file__).with_name("compile_bpy.py")
MAC_BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"

ALL_PASSES = ("depth", "normal", "edge", "clay", "seg")
DEFAULT_PASSES = ("depth", "normal", "edge", "clay")  # seg (FR-PAS-09) is optional
NEAR_M = 0.1
FAR_MARGIN = 1.05
SCENE_FAR_CAP_M = 40000.0  # covers the largest bounds (±10 km) from anywhere inside them
SCATTER_WARN_VERTICES = 1_000_000  # a group this big makes slow passes
SCATTER_MAX_VERTICES = 4_000_000  # above this a group's instances are drawn as boxes
MOTION_FAR_STEP = 6  # sampled frames between moving-object far-plane checks
CAMERA_TOLERANCE = 1e-5
DEFAULT_TIMEOUT_S = 1800.0
TIMEOUT_PER_FRAME_S = 2.0  # long shots (up to 60 s, Q5): the timeout grows with the frame count
SEED = 0
# Cycles' Vector Transform "camera" space looks down +Z; flip so +Z points toward the camera.
NORMAL_FLIP_Z = True

CLAY_ALBEDO = 0.8
CLAY_SAMPLES = 8  # EEVEE TAA samples; 16 is visually identical (mean diff 0.01 levels) and 1.6x slower
AMBIENT_THREE = 0.5
DEFAULT_SUN_INTENSITY = 2.5
DEFAULT_SUN_DIRECTION = (-0.4, -1.0, -0.3)

# canonical (x, y, z) -> Blender (x, -z, y)
C_TO_BLENDER: mu.Mat4 = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]
C_FROM_BLENDER: mu.Mat4 = [[C_TO_BLENDER[j][i] for j in range(4)] for i in range(4)]

ProgressFn = Callable[[float, str], None]


class BlenderNotFoundError(RuntimeError):
    code = "blender_not_found"


class BlenderFailedError(RuntimeError):
    code = "blender_failed"


class PassesCancelledError(RuntimeError):
    code = "cancelled"


class CameraMismatchError(RuntimeError):
    code = "camera_mismatch"


class PassSetResult(BaseModel):
    out_dir: Path
    shot_id: str
    scene_hash: str
    passes: list[str]
    frame_count: int
    fps: int
    width: int
    height: int
    near: float
    far: float
    timings_s: dict[str, float] = Field(default_factory=dict)
    blender_version: str = ""
    compiler_version: str = COMPILER_VERSION
    camera_max_abs_error: float = 0.0
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- conversions
def to_blender(m: mu.Mat4) -> mu.Mat4:
    return mu.matmul(C_TO_BLENDER, m)


def from_blender(m: mu.Mat4) -> mu.Mat4:
    return mu.matmul(C_FROM_BLENDER, m)


def srgb_hex_to_linear(color: str) -> list[float]:
    out = []
    for i in (1, 3, 5):
        c = int(color[i : i + 2], 16) / 255.0
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return out


def light_energy(light: Light) -> float:
    """Blender light strength/power from the renderer-neutral intensity (OI-07 table)."""
    i = float(light.intensity)
    if light.type == "sun":
        return i
    if light.type in ("point", "spot"):
        return 4.0 * math.pi * i
    w, h = light.size or [1.0, 1.0]
    return math.pi * i * float(w) * float(h)


def _aim(position: Sequence[float], direction: Sequence[float]) -> mu.Mat4:
    """Canonical matrix at `position` whose local −Z points along `direction`."""
    p = mu.v3(position)
    return mu.look_at_matrix(p, mu.add(p, mu.normalize(mu.v3(direction))), 0.0)


def light_payload(light: Light) -> dict[str, Any]:
    pos = light.position or [0.0, 0.0, 0.0]
    if light.type == "point":
        m = mu.compose_trs(pos, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    else:
        default_dir = [0.0, -1.0, 0.0]
        m = _aim(pos, light.direction or default_dir)
    return {
        "id": light.id,
        "type": light.type,
        "color_linear": srgb_hex_to_linear(light.color),
        "energy": light_energy(light),
        "cast_shadows": light.cast_shadows,
        "spot_angle_deg": float(light.spot_angle_deg or 45.0),
        "size": [float(s) for s in (light.size or [1.0, 1.0])],
        "matrix_world": to_blender(m),
    }


_MESH_CACHE: dict[tuple[str, float, tuple[float, ...]], tuple[list[Any], list[Any]]] = {}
_MESH_CACHE_MAX = 64


def asset_mesh(path: Path, dimensions: Sequence[float]) -> tuple[list[Any], list[Any]]:
    """Triangles of a .glb (node transforms applied), fitted to `dimensions` exactly like the browser:
    per-axis scale so the three.js `Box3.setFromObject` box equals the dimensions, centered on it."""
    key = (str(path), path.stat().st_mtime, tuple(round(float(d), 6) for d in dimensions))
    hit = _MESH_CACHE.get(key)
    if hit is not None:
        return hit
    parts, lo, hi, _ = gio.read_glb_meshes(path.read_bytes())
    verts, tris = gio.fit_to_box(parts, lo, hi, dimensions)
    out = ([list(v) for v in verts], [list(t) for t in tris])
    if len(_MESH_CACHE) >= _MESH_CACHE_MAX:
        _MESH_CACHE.clear()
    _MESH_CACHE[key] = out
    return out


def _object_mesh(obj: SceneObject, warnings: list[str]) -> tuple[list[Any], list[Any]]:
    if isinstance(obj.asset, PrimitiveAsset):
        verts, tris = primitive_mesh(obj.asset.shape, obj.dimensions, obj.shape_params)
        return [list(v) for v in verts], [list(t) for t in tris]
    path = resolve_ref_asset(obj.asset)
    if path is not None:
        try:
            return asset_mesh(path, obj.dimensions)
        except (gio.GlbError, OSError, ValueError) as exc:
            warnings.append(
                f"object '{obj.id}': could not read {obj.asset.kind} asset '{obj.asset.asset_id}' ({exc})"
            )
    else:
        warnings.append(f"object '{obj.id}': {obj.asset.kind} asset '{obj.asset.asset_id}' not found")
    warnings.append(f"object '{obj.id}': using its bounding box")
    verts, tris = primitive_mesh("box", obj.dimensions, None)
    return [list(v) for v in verts], [list(t) for t in tris]


def _scatter_mesh(
    obj: SceneObject, verts: list[Any], tris: list[Any], warnings: list[str]
) -> tuple[list[Any], list[Any]]:
    """All instances of a scatter group merged into one mesh in the object's local frame."""
    mats = instance_matrices(obj)
    if len(verts) * len(mats) > SCATTER_MAX_VERTICES:
        warnings.append(f"object '{obj.id}': {len(mats)} instances are too detailed; drawn as boxes")
        bv, bt = primitive_mesh("box", obj.dimensions, None)
        verts, tris = [list(v) for v in bv], [list(t) for t in bt]
    elif len(verts) * len(mats) > SCATTER_WARN_VERTICES:
        warnings.append(f"object '{obj.id}': {len(verts) * len(mats)} vertices; passes will be slow")
    v = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    m = np.asarray(mats, dtype=np.float64)  # (k, 4, 4)
    world = np.einsum("kij,nj->kni", m[:, :3, :3], v) + m[:, None, :3, 3]
    t = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    offs = (np.arange(len(mats), dtype=np.int64) * len(v))[:, None, None]
    return world.reshape(-1, 3).tolist(), (t[None, :, :] + offs).reshape(-1, 3).tolist()


def _corners(m: mu.Mat4, dims: Sequence[float]) -> list[mu.V3]:
    hx, hy, hz = (float(d) / 2.0 for d in dims)
    return [
        mu.transform_point(m, (sx * hx, sy * hy, sz * hz))
        for sx in (-1, 1)
        for sy in (-1, 1)
        for sz in (-1, 1)
    ]


def _far_plane(points: list[mu.V3], c2ws: list[mu.Mat4]) -> float:
    far = 0.0
    for c2w in c2ws:
        w2c = mu.invert_rigid(c2w)
        for p in points:
            far = max(far, -mu.transform_point(w2c, p)[2])
    far = math.ceil(far * FAR_MARGIN + 0.5)
    return float(min(max(far, NEAR_M + 10.0), SCENE_FAR_CAP_M))


def build_payload(
    scene: SceneGraph,
    shot_id: str,
    *,
    passes: Sequence[str] = DEFAULT_PASSES,
    resolution: tuple[int, int] | None = None,
    frame_step: int = 1,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """(payload for compile_bpy.py, camera.json document, warnings). Pure Python, no Blender."""
    shot = scene.shot(shot_id)
    if shot is None:
        raise ValueError(f"shot '{shot_id}' does not exist")
    unknown = sorted(set(passes) - set(ALL_PASSES))
    if unknown or not passes:
        raise ValueError(f"unknown passes {unknown}; choose from {list(ALL_PASSES)}")
    if frame_step < 1:
        raise ValueError("frame_step must be >= 1")
    width, height = resolution or (scene.render.resolution[0], scene.render.resolution[1])
    fps = scene.render.fps
    warnings: list[str] = []

    samples = cam.sample_shot(shot, fps)[::frame_step]
    c2ws = [cam.camera_matrix(s) for s in samples]
    env = scene.environment
    visible = [o for o in scene.objects if o.visible]
    moving = mot.moving_ids(scene, shot)
    times = [float(s["t"]) for s in samples]
    # far plane from the scene layer (and the ground) only; backdrops are then fitted behind it
    points: list[mu.V3] = []
    path_times = times[::MOTION_FAR_STEP] + times[-1:]
    for obj in visible:
        if obj.layer == "scene":
            if obj.id in moving:
                for t in path_times:
                    points.extend(_corners(mot.world_matrix_at(scene, shot, obj, t), local_extent(obj)))
            else:
                points.extend(_corners(cam.object_world_matrix(scene, obj), local_extent(obj)))
    if env.ground.kind == "plane":
        gw, gd = (float(x) for x in env.ground.size)
        ground_m = mu.compose_trs([0.0, env.floor_y, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        points.extend(_corners(ground_m, [gw, 0.0, gd]))
    far = _far_plane(points, c2ws)
    moved = backdrop_transforms(scene, shot, far, warnings)
    backdrop_points: list[mu.V3] = []

    objects: list[dict[str, Any]] = []
    palette = pp.segmentation_palette([o.id for o in visible])
    for obj in visible:
        verts, tris = _object_mesh(obj, warnings)
        if obj.scatter is not None:
            verts, tris = _scatter_mesh(obj, verts, tris, warnings)
        per_frame: list[mu.Mat4] | None = None
        if obj.id in moving:
            per_frame = [mot.world_matrix_at(scene, shot, obj, t) for t in times]
            if obj.id in moved:
                per_frame = [mu.matmul(moved[obj.id], mf) for mf in per_frame]
            m = per_frame[0]
        else:
            m = cam.object_world_matrix(scene, obj)
            if obj.id in moved:
                m = mu.matmul(moved[obj.id], m)
        if obj.layer == "backdrop":
            for mf in per_frame[::MOTION_FAR_STEP] + per_frame[-1:] if per_frame else [m]:
                backdrop_points.extend(_corners(mf, local_extent(obj)))
        item: dict[str, Any] = {
            "id": obj.id,
            "vertices": verts,
            "triangles": tris,
            "color_linear": srgb_hex_to_linear(obj.color or "#808080"),
            "seg_rgb": _hex_rgb(palette[obj.id]),
            "matrix_world": to_blender(m),
            "emission": float(obj.emission_strength) if obj.emissive else 0.0,
        }
        if per_frame is not None:
            # one matrix per payload frame (same order as payload["frames"]); keyed CONSTANT in Blender
            item["frame_matrices"] = [to_blender(mf) for mf in per_frame]
        objects.append(item)
    if backdrop_points:
        far = far_with_backdrops(far, backdrop_points, c2ws)
    if env.ground.kind == "plane":
        gw, gd = (float(x) for x in env.ground.size)
        verts_g, tris_g = primitive_mesh("plane", [gw, 0.01, gd], None)
        m = mu.compose_trs([0.0, env.floor_y, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        objects.append(
            {
                "id": "de_ground",
                "vertices": [list(v) for v in verts_g],
                "triangles": [list(t) for t in tris_g],
                "color_linear": srgb_hex_to_linear(env.ground.color),
                "seg_rgb": _hex_rgb(pp.SEG_BACKGROUND),
                "matrix_world": to_blender(m),
            }
        )
    if not objects:
        warnings.append("no visible geometry: passes will be empty (all sky)")

    lights = []
    for lt in scene.lights:
        lp = light_payload(lt)
        if lt.attached_to and lt.attached_to in moving:
            frames_m = []
            for t in times:
                pos, direction = mot.light_at(scene, shot, lt, t)
                moved_lt = lt.model_copy(update={"position": pos, "direction": direction})
                frames_m.append(light_payload(moved_lt)["matrix_world"])
            lp["matrix_world"] = frames_m[0]
            lp["frame_matrices"] = frames_m
        lights.append(lp)
    if not lights:
        default = Light(
            id="de_default_sun",
            type="sun",
            intensity=DEFAULT_SUN_INTENSITY,
            direction=list(DEFAULT_SUN_DIRECTION),
        )
        lights.append(light_payload(default))

    frames_payload = []
    frames_doc = []
    for s, c2w in zip(samples, c2ws, strict=True):
        frames_payload.append(
            {
                "frame": s["frame"],
                "blender_frame": s["frame"] + 1,
                "focal_length_mm": s["focal_length_mm"],
                "matrix_world": to_blender(c2w),
            }
        )
        k = mu.intrinsics(s["focal_length_mm"], width, height)
        frames_doc.append(
            {
                "frame": s["frame"],
                "t": s["t"],
                "focal_length_mm": s["focal_length_mm"],
                "fx": k["fx"],
                "fy": k["fy"],
                "cx": k["cx"],
                "cy": k["cy"],
                "c2w": c2w,
            }
        )

    render = [p for p in ("depth", "normal", "clay") if p in passes or (p != "clay" and "edge" in passes)]
    moving_visible = sorted(o.id for o in visible if o.id in moving)
    if "seg" in passes or moving_visible:
        render.append("seg")  # moving objects need seg: Camera Lock scoring masks them out
    ambient = AMBIENT_THREE / math.pi
    payload: dict[str, Any] = {
        "payload_version": PAYLOAD_VERSION,
        "compiler_version": COMPILER_VERSION,
        "shot_id": shot_id,
        "width": width,
        "height": height,
        "fps": fps,
        "frame_start": frames_payload[0]["blender_frame"],
        "frame_end": frames_payload[-1]["blender_frame"],
        "frame_step": frame_step,
        "sensor_width_mm": mu.SENSOR_WIDTH_MM,
        "near": NEAR_M,
        "far": far,
        "clip_start": NEAR_M / 2.0,
        "clip_end": far * 2.0,
        "seed": SEED,
        "normal_flip_z": NORMAL_FLIP_Z,
        "passes": render,
        "objects": objects,
        "lights": lights,
        "clay": {"albedo": CLAY_ALBEDO, "samples": CLAY_SAMPLES, "ambient_rgb_linear": [ambient] * 3},
        "frames": frames_payload,
    }
    camera_doc: dict[str, Any] = {
        "version": CAMJSON_VERSION,
        "scene_hash": scene_hash(scene),
        "shot_id": shot_id,
        "fps": fps,
        "frame_count": len(frames_doc),
        "frame_step": frame_step,
        "width": width,
        "height": height,
        "sensor_width_mm": mu.SENSOR_WIDTH_MM,
        "near": NEAR_M,
        "far": far,
        "depth_encoding": "linear16",
        "coordinate_system": "right-handed, +Y up, meters (glTF)",
        "segmentation": palette,
        "frames": frames_doc,
    }
    if moving_visible:
        camera_doc["moving_objects"] = moving_visible
        camera_doc["motion_version"] = mot.MOTION_VERSION
    return payload, camera_doc, warnings


def _hex_rgb(color: str) -> list[int]:
    return [int(color[i : i + 2], 16) for i in (1, 3, 5)]


# ---------------------------------------------------------------- Blender process
def find_blender(blender_bin: str | None = None) -> str:
    candidates = [blender_bin, os.environ.get("DE_BLENDER_BIN"), shutil.which("blender"), MAC_BLENDER]
    for c in candidates:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return c
    raise BlenderNotFoundError(
        "Blender not found: install Blender 4.2 LTS or later and put it on PATH, or set DE_BLENDER_BIN "
        "to the executable (macOS: /Applications/Blender.app/Contents/MacOS/Blender)."
    )


def _blender_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env["PYTHONNOUSERSITE"] = "1"
    return env


def _signal_group(proc: subprocess.Popen[str], sig: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, sig)


def _run_blender(
    cmd: list[str],
    *,
    timeout_s: float,
    cancel: threading.Event | None,
    on_line: Callable[[str], None],
) -> tuple[int, list[str]]:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        bufsize=1,
        env=_blender_env(),
        start_new_session=True,  # own process group, so cancel also stops any children
    )
    lines: queue.Queue[str | None] = queue.Queue()

    def pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line.rstrip("\n"))
        lines.put(None)

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    tail: list[str] = []
    deadline = time.monotonic() + timeout_s
    finished = False
    try:
        while not finished:
            if cancel is not None and cancel.is_set():
                raise PassesCancelledError("pass rendering was cancelled")
            if time.monotonic() > deadline:
                raise BlenderFailedError(f"Blender timed out after {timeout_s:.0f} s")
            try:
                line = lines.get(timeout=0.1)
            except queue.Empty:
                continue
            if line is None:
                finished = True
                continue
            tail.append(line)
            del tail[:-200]
            on_line(line)
        return proc.wait(timeout=30), tail
    finally:
        if proc.poll() is None:
            _signal_group(proc, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _signal_group(proc, signal.SIGKILL)
                proc.wait()
        reader.join(timeout=5)


# ---------------------------------------------------------------- main entry point
def _check_camera(meta: dict[str, Any], camera_doc: dict[str, Any]) -> float:
    readback = {int(c["blender_frame"]): c for c in meta["camera"]}
    worst = 0.0
    for fr in camera_doc["frames"]:
        rb = readback.get(int(fr["frame"]) + 1)
        if rb is None:
            raise CameraMismatchError(f"Blender did not report camera frame {fr['frame']}")
        c2w = from_blender(rb["matrix_world"])
        err = max(abs(c2w[i][j] - fr["c2w"][i][j]) for i in range(4) for j in range(4))
        err = max(err, abs(float(rb["lens"]) - fr["focal_length_mm"]) / fr["focal_length_mm"])
        worst = max(worst, err)
        if err > CAMERA_TOLERANCE or rb["sensor_fit"] != "HORIZONTAL":
            raise CameraMismatchError(
                f"frame {fr['frame']}: Blender camera differs from the canonical camera by {err:.3g} "
                f"(limit {CAMERA_TOLERANCE}, sensor_fit {rb['sensor_fit']})"
            )
        if abs(float(rb["sensor_width"]) - mu.SENSOR_WIDTH_MM) > 1e-9:
            raise CameraMismatchError(f"frame {fr['frame']}: sensor width {rb['sensor_width']} != 36 mm")
    return worst


def render_passes(
    scene: SceneGraph,
    shot_id: str,
    out_dir: Path,
    *,
    passes: Sequence[str] = DEFAULT_PASSES,
    resolution: tuple[int, int] | None = None,
    frame_step: int = 1,
    progress: ProgressFn | None = None,
    cancel: threading.Event | None = None,
    blender_bin: str | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> PassSetResult:
    """Render the pass set of one shot into `out_dir` (the shot's pass directory, replaced atomically)."""
    t_start = time.perf_counter()

    def report(frac: float, msg: str) -> None:
        if progress is not None:
            progress(min(max(frac, 0.0), 1.0), msg)

    blender = find_blender(blender_bin)
    payload, camera_doc, warnings = build_payload(
        scene, shot_id, passes=passes, resolution=resolution, frame_step=frame_step
    )
    timings: dict[str, float] = {"payload": time.perf_counter() - t_start}
    report(0.02, "payload")

    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    work = out_dir.parent / f".{out_dir.name}.partial-{uuid.uuid4().hex[:8]}"
    work.mkdir()
    try:
        with tempfile.TemporaryDirectory(prefix="de_bpy_") as tmp:
            payload_path = Path(tmp) / "payload.json"
            payload_path.write_text(json.dumps(payload), encoding="utf-8")
            cmd = [
                blender,
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "2",
                "--python",
                str(COMPILE_SCRIPT),
                "--",
                str(payload_path),
                str(work),
            ]
            errors: list[str] = []

            def on_line(line: str) -> None:
                if line.startswith("DE_PROGRESS "):
                    parts = line.split()
                    try:
                        frac = float(parts[1])
                    except (IndexError, ValueError):
                        return
                    report(0.03 + 0.87 * frac, f"render {parts[2] if len(parts) > 2 else ''}".strip())
                elif line.startswith("DE_WARNING "):
                    warnings.append(line[len("DE_WARNING ") :])
                elif line.startswith("DE_ERROR "):
                    errors.append(line[len("DE_ERROR ") :])

            t_bl = time.perf_counter()
            n_frames = len(camera_doc.get("frames", [])) or 1
            limit = max(timeout_s, TIMEOUT_PER_FRAME_S * n_frames)
            code, tail = _run_blender(cmd, timeout_s=limit, cancel=cancel, on_line=on_line)
            timings["blender_total"] = time.perf_counter() - t_bl
        meta_path = work / "blender_meta.json"
        if code != 0 or errors or not meta_path.is_file():
            detail = errors[0] if errors else "\n".join(tail[-20:])
            raise BlenderFailedError(f"Blender exited with code {code}: {detail}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_path.unlink()
        for k, v in meta.get("timings_s", {}).items():
            timings[f"blender_{k}"] = float(v)
        cam_err = _check_camera(meta, camera_doc)

        frame_ids = [int(f["frame"]) for f in camera_doc["frames"]]
        for name in payload["passes"]:
            missing = [i for i in frame_ids if not (work / name / pp.frame_name(i)).is_file()]
            if missing:
                raise BlenderFailedError(
                    f"pass '{name}' is missing {len(missing)} frame(s), e.g. {missing[0]}"
                )

        if "edge" in passes:
            t_edge = time.perf_counter()
            near, far = float(camera_doc["near"]), float(camera_doc["far"])

            def one(i: int) -> None:
                if cancel is not None and cancel.is_set():
                    raise PassesCancelledError("pass rendering was cancelled")
                f = pp.frame_name(i)
                pp.write_edge_frame(work / "depth" / f, work / "normal" / f, work / "edge" / f, near, far)

            with ThreadPoolExecutor(max_workers=4) as pool:
                for n_done, _ in enumerate(pool.map(one, frame_ids), start=1):
                    report(0.90 + 0.09 * n_done / len(frame_ids), "edge")
            timings["edge"] = time.perf_counter() - t_edge
        for name in ("depth", "normal"):
            if name not in passes:
                shutil.rmtree(work / name, ignore_errors=True)

        (work / "camera.json").write_text(json.dumps(camera_doc, indent=1), encoding="utf-8")
        if out_dir.exists():
            shutil.rmtree(out_dir)
        work.rename(out_dir)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    timings["total"] = time.perf_counter() - t_start
    report(1.0, "done")
    return PassSetResult(
        out_dir=out_dir,
        shot_id=shot_id,
        scene_hash=str(camera_doc["scene_hash"]),
        passes=[p for p in ALL_PASSES if p in passes or (p == "seg" and p in payload["passes"])],
        frame_count=int(camera_doc["frame_count"]),
        fps=int(camera_doc["fps"]),
        width=int(camera_doc["width"]),
        height=int(camera_doc["height"]),
        near=float(camera_doc["near"]),
        far=float(camera_doc["far"]),
        timings_s={k: round(v, 3) for k, v in timings.items()},
        blender_version=str(meta.get("blender_version", "")),
        compiler_version=COMPILER_VERSION,
        camera_max_abs_error=cam_err,
        warnings=warnings,
    )
