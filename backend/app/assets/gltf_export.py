"""Binary glTF 2.0 (.glb) export of a scene version (FR-PRJ-03), no external dependencies.

- One mesh per visible object: primitive geometry from `primitives.primitive_mesh` (library /
  generated / upload assets are exported as a box of the object's dimensions, with
  `extras.asset_ref`), flat-shaded (each triangle gets its own 3 vertices and face normal),
  POSITION + NORMAL (float32) + indices (uint32).
- One node per object (hidden objects keep their node, without a mesh, so children stay correct).
  Node `matrix` = the canonical local matrix T·R·S (mathutil.compose_trs) written column-major;
  `parent_id` becomes the glTF node hierarchy, so local matrices compose exactly like the scene graph.
- One material per distinct object color: baseColorFactor = sRGB hex converted to linear.
- Ground plane (environment.ground.kind == "plane") as node "ground" at floor_y.
- A perspective camera node for the chosen shot's first keyframe (shot_id None -> first shot by
  order): yfov from mathutil.vfov_deg, aspectRatio from render.resolution, node matrix =
  look_at_matrix (glTF cameras look down −Z with +Y up, same as the scene graph).
- `asset.extras.attributions` (FR-AST-04) and per-node `extras` with the object id / category.
"""

from __future__ import annotations

import json
import math
import struct
import sys
from array import array
from typing import Any

from app.assets.primitives import Tri, Vertex, primitive_mesh
from app.scene import mathutil as mu
from app.scene.hashing import scene_hash
from app.scene.scatter import instance_matrices
from app.schemas.categories import default_color
from app.schemas.scene import PrimitiveAsset, SceneGraph, SceneObject

GLB_MAGIC = 0x46546C67  # "glTF"
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942
FLOAT = 5126
UINT32 = 5125
ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963
Z_NEAR = 0.1
Z_FAR = 200.0


def srgb_to_linear(hex_color: str) -> list[float]:
    """'#RRGGBB' -> linear RGBA (alpha 1) for glTF baseColorFactor."""
    out: list[float] = []
    for i in (1, 3, 5):
        c = int(hex_color[i : i + 2], 16) / 255.0
        lin = c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
        out.append(round(lin, 6))
    return [*out, 1.0]


def column_major(m: mu.Mat4) -> list[float]:
    return [float(m[r][c]) for c in range(4) for r in range(4)]


def _sub(a: Vertex, b: Vertex) -> Vertex:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def flat_shade(verts: list[Vertex], tris: list[Tri]) -> tuple[list[float], list[float]]:
    """Un-index the mesh: per triangle 3 positions + the face normal (flat shading)."""
    pos: list[float] = []
    nrm: list[float] = []
    for a, b, c in tris:
        pa, pb, pc = verts[a], verts[b], verts[c]
        n = mu.cross(_sub(pb, pa), _sub(pc, pa))
        ln = mu.norm(n)
        nn = (0.0, 1.0, 0.0) if ln < 1e-15 else (n[0] / ln, n[1] / ln, n[2] / ln)
        for p in (pa, pb, pc):
            pos += p
            nrm += nn
    return pos, nrm


class _Builder:
    def __init__(self) -> None:
        self.bin = bytearray()
        self.buffer_views: list[dict[str, Any]] = []
        self.accessors: list[dict[str, Any]] = []
        self.meshes: list[dict[str, Any]] = []
        self.materials: list[dict[str, Any]] = []
        self.material_index: dict[str, int] = {}
        self.nodes: list[dict[str, Any]] = []

    def _view(self, data: bytes, target: int) -> int:
        while len(self.bin) % 4:
            self.bin.append(0)
        self.buffer_views.append(
            {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data), "target": target}
        )
        self.bin += data
        return len(self.buffer_views) - 1

    def _accessor(self, view: int, component: int, count: int, kind: str, **extra: Any) -> int:
        self.accessors.append(
            {"bufferView": view, "componentType": component, "count": count, "type": kind, **extra}
        )
        return len(self.accessors) - 1

    def material(self, color: str) -> int:
        key = color.lower()
        if key not in self.material_index:
            self.material_index[key] = len(self.materials)
            self.materials.append(
                {
                    "name": f"color_{key[1:]}",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": srgb_to_linear(key),
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.8,
                    },
                }
            )
        return self.material_index[key]

    def mesh(self, name: str, verts: list[Vertex], tris: list[Tri], material: int) -> int:
        pos, nrm = flat_shade(verts, tris)
        count = len(pos) // 3
        lo = [min(pos[i::3]) for i in range(3)]
        hi = [max(pos[i::3]) for i in range(3)]
        p_acc = self._accessor(self._view(_f32(pos), ARRAY_BUFFER), FLOAT, count, "VEC3", min=lo, max=hi)
        n_acc = self._accessor(self._view(_f32(nrm), ARRAY_BUFFER), FLOAT, count, "VEC3")
        idx = array("I", range(count))
        if sys.byteorder == "big":  # pragma: no cover
            idx.byteswap()
        i_acc = self._accessor(self._view(idx.tobytes(), ELEMENT_ARRAY_BUFFER), UINT32, count, "SCALAR")
        self.meshes.append(
            {
                "name": name,
                "primitives": [
                    {
                        "attributes": {"POSITION": p_acc, "NORMAL": n_acc},
                        "indices": i_acc,
                        "material": material,
                        "mode": 4,
                    }
                ],
            }
        )
        return len(self.meshes) - 1


def _f32(values: list[float]) -> bytes:
    arr = array("f", values)
    if sys.byteorder == "big":  # pragma: no cover
        arr.byteswap()
    return arr.tobytes()


def _object_mesh(obj: SceneObject) -> tuple[list[Vertex], list[Tri], dict[str, Any]]:
    extras: dict[str, Any] = {}
    if isinstance(obj.asset, PrimitiveAsset):
        verts, tris = primitive_mesh(obj.asset.shape, obj.dimensions, obj.shape_params)
    else:
        verts, tris = primitive_mesh("box", obj.dimensions, None)
        extras["asset_ref"] = {"kind": obj.asset.kind, "asset_id": obj.asset.asset_id}
    if obj.scatter is not None:  # one merged mesh for the group, like the pass worker
        extras["scatter"] = obj.scatter.model_dump(mode="json")
        n = len(verts)
        mats = instance_matrices(obj)
        verts = [mu.transform_point(m, v) for m in mats for v in verts]
        tris = [(t[0] + k * n, t[1] + k * n, t[2] + k * n) for k in range(len(mats)) for t in tris]
    return verts, tris, extras


def _shot_for(scene: SceneGraph, shot_id: str | None) -> Any:
    if shot_id is None:
        return min(scene.shots, key=lambda s: (s.order, s.id))
    shot = scene.shot(shot_id)
    if shot is None:
        raise ValueError(f"unknown shot '{shot_id}'")
    return shot


def export_scene_glb(scene: SceneGraph, shot_id: str | None, attributions: list[dict[str, str]]) -> bytes:
    """Serialize the scene as a binary glTF 2.0 file (bytes)."""
    b = _Builder()
    node_of: dict[str, int] = {}
    for obj in scene.objects:
        node: dict[str, Any] = {
            "name": obj.name,
            "matrix": column_major(mu.compose_trs(obj.position, obj.rotation_deg, obj.scale)),
            "extras": {
                "id": obj.id,
                "category": obj.category,
                "support": obj.support,
                "material_hint": obj.material_hint,
                "visible": obj.visible,
                "layer": obj.layer,
            },
        }
        if obj.visible:  # hidden objects keep their node (hierarchy) but get no mesh
            verts, tris, extras = _object_mesh(obj)
            color = obj.color or default_color(obj.category)
            node["mesh"] = b.mesh(obj.id, verts, tris, b.material(color))
            node["extras"].update(extras)
        node_of[obj.id] = len(b.nodes)
        b.nodes.append(node)
    roots: list[int] = []
    for obj in scene.objects:
        if obj.parent_id is not None and obj.parent_id in node_of:
            b.nodes[node_of[obj.parent_id]].setdefault("children", []).append(node_of[obj.id])
        else:
            roots.append(node_of[obj.id])

    env = scene.environment
    if env.ground.kind == "plane":
        gw, gd = env.ground.size
        verts, tris = primitive_mesh("plane", [gw, 0.01, gd], None)
        mesh = b.mesh("ground", verts, tris, b.material(env.ground.color))
        roots.append(len(b.nodes))
        b.nodes.append(
            {
                "name": "ground",
                "mesh": mesh,
                "translation": [0.0, float(env.floor_y), 0.0],
                "extras": {"id": "ground", "category": "environment.ground"},
            }
        )

    cameras: list[dict[str, Any]] = []
    if scene.shots:
        shot = _shot_for(scene, shot_id)
        kf = shot.keyframes[0]
        w, h = scene.render.resolution
        cameras.append(
            {
                "name": shot.id,
                "type": "perspective",
                "perspective": {
                    "yfov": math.radians(mu.vfov_deg(kf.focal_length_mm, w / h)),
                    "aspectRatio": w / h,
                    "znear": Z_NEAR,
                    "zfar": Z_FAR,
                },
            }
        )
        roots.append(len(b.nodes))
        b.nodes.append(
            {
                "name": f"camera_{shot.id}",
                "camera": 0,
                "matrix": column_major(mu.look_at_matrix(kf.position, kf.look_at, kf.roll_deg)),
                "extras": {
                    "shot_id": shot.id,
                    "focal_length_mm": kf.focal_length_mm,
                    "sensor_width_mm": mu.SENSOR_WIDTH_MM,
                },
            }
        )

    while len(b.bin) % 4:
        b.bin.append(0)
    doc: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "Director Engine gltf_export",
            "extras": {
                "attributions": attributions,
                "scene_id": scene.scene_id,
                "scene_hash": scene_hash(scene),
                "title": scene.title,
            },
        },
        "scene": 0,
        "scenes": [{"name": scene.title, "nodes": roots}],
        "nodes": b.nodes,
        "meshes": b.meshes,
        "materials": b.materials,
        "accessors": b.accessors,
        "bufferViews": b.buffer_views,
        "buffers": [{"byteLength": len(b.bin)}],
    }
    if cameras:
        doc["cameras"] = cameras
    json_bytes = bytearray(json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    while len(json_bytes) % 4:
        json_bytes += b" "
    total = 12 + 8 + len(json_bytes) + 8 + len(b.bin)
    out = bytearray(struct.pack("<III", GLB_MAGIC, 2, total))
    out += struct.pack("<II", len(json_bytes), CHUNK_JSON) + json_bytes
    out += struct.pack("<II", len(b.bin), CHUNK_BIN) + b.bin
    return bytes(out)
