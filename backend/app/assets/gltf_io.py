"""Small, strict glTF 2.0 binary (.glb) reader / writer (FR-AST-05..07, NFR-SEC-04).

Reader (no third-party glTF library; struct + numpy):
- `parse_glb(data)`   header + chunk structure (magic "glTF", version 2, declared length, JSON chunk
  first, optional BIN chunk, 4-byte alignment) and the JSON document.
- `check_document(doc, bin, limits)` rejects external URIs (buffers/images must live in the BIN chunk,
  a bufferView, or a `data:` URI no larger than `limits.max_data_uri_bytes`), out-of-range
  accessors/bufferViews, and documents over the node / mesh / primitive / vertex limits.
- `scene_meshes(doc, bin)` triangles of the default scene with node transforms applied (TRS or
  matrix); modes 4 (triangles), 5 (strip), 6 (fan); other modes are skipped.
- `three_box(...)` the bounding box exactly as three.js `Box3.setFromObject` computes it (precise =
  false): each primitive's local position bounds, its 8 corners transformed by the node's world matrix.
  The browser fits assets to `dimensions` with that box (frontend `GltfFit`), so the Blender compiler
  and generated assets use the same rule.

Writer: `write_glb(parts, extras)` one node / one mesh, one primitive per color (indexed triangles,
float32 positions + flat normals), deterministic bytes.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

GLB_MAGIC = 0x46546C67  # b"glTF"
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942
FLOAT = 5126
UNSIGNED_INT = 5125
UNSIGNED_SHORT = 5123
UNSIGNED_BYTE = 5121
ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963
_COMPONENT = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]


class GlbError(ValueError):
    """The file is not a valid / acceptable .glb. `code` is an API error code."""

    def __init__(self, message: str, code: str = "invalid_glb") -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Limits:
    max_bytes: int = 50 * 1024 * 1024
    max_nodes: int = 2000
    max_meshes: int = 500
    max_primitives: int = 2000
    max_vertices: int = 500_000
    max_triangles: int = 1_000_000
    max_accessors: int = 10_000
    max_data_uri_bytes: int = 8 * 1024 * 1024


@dataclass
class MeshPart:
    """World-space triangles of one primitive (positions (N,3), triangle indices (M,3))."""

    positions: F64
    triangles: I64
    color: str = "#9a9a9a"


# ---------------------------------------------------------------- parsing
def parse_glb(data: bytes) -> tuple[dict[str, Any], bytes]:
    if len(data) < 20:
        raise GlbError("The file is too small to be a .glb (glTF binary).", "unsupported_media_type")
    magic, version, total = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        raise GlbError("Not a .glb file: the 'glTF' magic bytes are missing.", "unsupported_media_type")
    if version != 2:
        raise GlbError(f"Unsupported glTF binary version {version}; only glTF 2.0 is accepted.")
    if total != len(data):
        raise GlbError(f"The .glb header declares {total} bytes but the file has {len(data)}.")
    off = 12
    doc: dict[str, Any] | None = None
    bin_chunk = b""
    index = 0
    while off < len(data):
        if off + 8 > len(data):
            raise GlbError("Truncated chunk header in the .glb.")
        length, ctype = struct.unpack_from("<II", data, off)
        start, end = off + 8, off + 8 + length
        if end > len(data) or length % 4 != 0:
            raise GlbError("A .glb chunk is truncated or not 4-byte aligned.")
        if index == 0:
            if ctype != CHUNK_JSON:
                raise GlbError("The first .glb chunk must be the JSON chunk.")
            try:
                parsed = json.loads(data[start:end].decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise GlbError(f"The .glb JSON chunk is not valid JSON ({exc.__class__.__name__}).") from exc
            if not isinstance(parsed, dict):
                raise GlbError("The .glb JSON chunk must be an object.")
            doc = parsed
        elif index == 1 and ctype == CHUNK_BIN:
            bin_chunk = data[start:end]
        elif ctype in (CHUNK_JSON, CHUNK_BIN):
            raise GlbError("The .glb has more than one JSON or BIN chunk.")
        off = end
        index += 1
    if doc is None:
        raise GlbError("The .glb has no JSON chunk.")
    asset = doc.get("asset")
    if not isinstance(asset, dict) or str(asset.get("version", "")).split(".")[0] != "2":
        raise GlbError("The glTF asset.version must be 2.x.")
    return doc, bin_chunk


def _list(doc: dict[str, Any], key: str) -> list[Any]:
    v = doc.get(key, [])
    if not isinstance(v, list):
        raise GlbError(f"glTF '{key}' must be an array.")
    return v


def _data_uri(uri: str, limit: int) -> bytes:
    if not uri.startswith("data:"):
        raise GlbError(
            "External URIs are not allowed: buffers and images must be embedded in the .glb "
            f"(got a reference to '{uri[:60]}').",
            "external_reference",
        )
    head, _, payload = uri.partition(",")
    if not head.endswith(";base64"):
        raise GlbError("Only base64 data: URIs are supported.")
    if len(payload) * 3 // 4 > limit:
        raise GlbError(f"An embedded data: URI is larger than {limit // (1024 * 1024)} MB.")
    try:
        return base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise GlbError("An embedded data: URI is not valid base64.") from exc


def load_buffers(doc: dict[str, Any], bin_chunk: bytes, limits: Limits) -> list[bytes]:
    out: list[bytes] = []
    for i, b in enumerate(_list(doc, "buffers")):
        if not isinstance(b, dict):
            raise GlbError(f"buffers[{i}] is not an object.")
        uri = b.get("uri")
        data = bin_chunk if uri is None and i == 0 else None
        if data is None:
            if not isinstance(uri, str):
                raise GlbError(f"buffers[{i}] has no data (only buffer 0 may use the BIN chunk).")
            data = _data_uri(uri, limits.max_data_uri_bytes)
        length = b.get("byteLength")
        if not isinstance(length, int) or length < 0 or length > len(data):
            raise GlbError(f"buffers[{i}].byteLength does not match its data.")
        out.append(data[:length])
    return out


def check_document(doc: dict[str, Any], bin_chunk: bytes, limits: Limits | None = None) -> dict[str, int]:
    """Validate references and limits; returns counts (nodes, meshes, primitives, vertices, triangles)."""
    lim = limits or Limits()
    for key in ("images",):
        for i, img in enumerate(_list(doc, key)):
            if not isinstance(img, dict):
                raise GlbError(f"{key}[{i}] is not an object.")
            if "uri" in img:
                _data_uri(str(img["uri"]), lim.max_data_uri_bytes)
            elif "bufferView" not in img:
                raise GlbError(f"{key}[{i}] has neither a bufferView nor an embedded data: URI.")
    buffers = load_buffers(doc, bin_chunk, lim)
    views = _list(doc, "bufferViews")
    for i, v in enumerate(views):
        if not isinstance(v, dict):
            raise GlbError(f"bufferViews[{i}] is not an object.")
        b, off, length = v.get("buffer"), v.get("byteOffset", 0), v.get("byteLength")
        if not (isinstance(b, int) and 0 <= b < len(buffers)):
            raise GlbError(f"bufferViews[{i}].buffer is out of range.")
        if not (isinstance(off, int) and isinstance(length, int) and off >= 0 and length >= 0):
            raise GlbError(f"bufferViews[{i}] has an invalid range.")
        if off + length > len(buffers[b]):
            raise GlbError(f"bufferViews[{i}] reads past the end of its buffer.")
    accessors = _list(doc, "accessors")
    if len(accessors) > lim.max_accessors:
        raise GlbError(f"Too many accessors ({len(accessors)} > {lim.max_accessors}).", "glb_too_complex")
    for i, a in enumerate(accessors):
        _accessor_layout(doc, i, a)
    nodes, meshes = _list(doc, "nodes"), _list(doc, "meshes")
    if len(nodes) > lim.max_nodes:
        raise GlbError(f"Too many nodes ({len(nodes)} > {lim.max_nodes}).", "glb_too_complex")
    if len(meshes) > lim.max_meshes:
        raise GlbError(f"Too many meshes ({len(meshes)} > {lim.max_meshes}).", "glb_too_complex")
    n_prims = n_verts = n_tris = 0
    for mi, m in enumerate(meshes):
        prims = m.get("primitives") if isinstance(m, dict) else None
        if not isinstance(prims, list):
            raise GlbError(f"meshes[{mi}].primitives must be an array.")
        for p in prims:
            n_prims += 1
            attrs = p.get("attributes") if isinstance(p, dict) else None
            if not isinstance(attrs, dict) or not isinstance(attrs.get("POSITION"), int):
                raise GlbError(f"meshes[{mi}] has a primitive without POSITION.")
            pos = _get(accessors, attrs["POSITION"], "accessors")
            count = int(pos.get("count", 0))
            n_verts += count
            idx = p.get("indices")
            n_tris += (
                int(_get(accessors, idx, "accessors").get("count", 0)) if isinstance(idx, int) else count
            ) // 3
    if n_prims > lim.max_primitives:
        raise GlbError(f"Too many mesh primitives ({n_prims} > {lim.max_primitives}).", "glb_too_complex")
    if n_verts > lim.max_vertices:
        raise GlbError(f"Too many vertices ({n_verts} > {lim.max_vertices}).", "glb_too_complex")
    if n_tris > lim.max_triangles:
        raise GlbError(f"Too many triangles ({n_tris} > {lim.max_triangles}).", "glb_too_complex")
    _check_node_graph(doc, nodes, len(meshes))
    return {
        "nodes": len(nodes),
        "meshes": len(meshes),
        "primitives": n_prims,
        "vertices": n_verts,
        "triangles": n_tris,
    }


def _get(items: list[Any], idx: Any, what: str) -> dict[str, Any]:
    if not isinstance(idx, int) or not 0 <= idx < len(items) or not isinstance(items[idx], dict):
        raise GlbError(f"Reference to {what}[{idx}] is out of range.")
    item: dict[str, Any] = items[idx]
    return item


def _check_node_graph(doc: dict[str, Any], nodes: list[Any], n_meshes: int) -> None:
    for i, n in enumerate(nodes):
        if not isinstance(n, dict):
            raise GlbError(f"nodes[{i}] is not an object.")
        if "mesh" in n and not (isinstance(n["mesh"], int) and 0 <= n["mesh"] < n_meshes):
            raise GlbError(f"nodes[{i}].mesh is out of range.")
        for c in n.get("children", []):
            if not (isinstance(c, int) and 0 <= c < len(nodes)):
                raise GlbError(f"nodes[{i}].children has an out-of-range index.")
    # cycle check (a node graph must be a forest)
    state = [0] * len(nodes)
    for root in range(len(nodes)):
        stack: list[tuple[int, bool]] = [(root, False)]
        while stack:
            k, done = stack.pop()
            if done:
                state[k] = 2
                continue
            if state[k] == 2:
                continue
            if state[k] == 1:
                raise GlbError("The glTF node hierarchy contains a cycle.")
            state[k] = 1
            stack.append((k, True))
            stack.extend((c, False) for c in nodes[k].get("children", []) if state[c] != 2)


def _accessor_layout(doc: dict[str, Any], i: int, a: Any) -> tuple[int, int, int, int, str, int]:
    """(buffer, byte offset, stride, count, struct fmt, n components) of a tightly checked accessor."""
    if not isinstance(a, dict):
        raise GlbError(f"accessors[{i}] is not an object.")
    ctype, atype, count = a.get("componentType"), a.get("type"), a.get("count")
    if ctype not in _COMPONENT or atype not in _NCOMP or not isinstance(count, int) or count < 0:
        raise GlbError(f"accessors[{i}] has an invalid componentType/type/count.")
    if "sparse" in a:
        raise GlbError(f"accessors[{i}] uses sparse storage, which is not supported.")
    fmt, size = _COMPONENT[ctype]
    ncomp = _NCOMP[atype]
    if "bufferView" not in a:
        return -1, 0, size * ncomp, count, fmt, ncomp
    views = _list(doc, "bufferViews")
    view = _get(views, a["bufferView"], "bufferViews")
    stride = view.get("byteStride") or size * ncomp
    if not isinstance(stride, int) or stride < size * ncomp:
        raise GlbError(f"accessors[{i}] has an invalid byteStride.")
    off = int(view.get("byteOffset", 0)) + int(a.get("byteOffset", 0))
    need = 0 if count == 0 else stride * (count - 1) + size * ncomp
    if int(a.get("byteOffset", 0)) + need > int(view.get("byteLength", 0)):
        raise GlbError(f"accessors[{i}] reads past the end of its bufferView.")
    return int(view["buffer"]), off, stride, count, fmt, ncomp


def read_accessor(doc: dict[str, Any], buffers: list[bytes], i: int) -> npt.NDArray[np.float64]:
    accessors = _list(doc, "accessors")
    a = _get(accessors, i, "accessors")
    b, off, stride, count, fmt, ncomp = _accessor_layout(doc, i, a)
    if b < 0:
        return np.zeros((count, ncomp), dtype=np.float64)
    dtype = np.dtype("<" + fmt)
    if count == 0:
        return np.zeros((0, ncomp), dtype=np.float64)
    item = dtype.itemsize * ncomp
    if off + stride * (count - 1) + item > len(buffers[b]):
        raise GlbError(f"accessors[{i}] reads past the end of its buffer.")
    buf = np.frombuffer(buffers[b], dtype=np.uint8)[off:]
    rows = np.lib.stride_tricks.as_strided(buf, shape=(count, item), strides=(stride, 1), writeable=False)
    out = np.ascontiguousarray(rows).view(dtype).reshape(count, ncomp).astype(np.float64)
    if a.get("normalized") and fmt in ("B", "H", "b", "h"):
        out /= {"B": 255.0, "H": 65535.0, "b": 127.0, "h": 32767.0}[fmt]
    if not np.all(np.isfinite(out)):
        raise GlbError(f"accessors[{i}] contains NaN or infinite values.")
    return out


# ---------------------------------------------------------------- transforms
def _quat_matrix(q: Sequence[float]) -> F64:
    x, y, z, w = (float(c) for c in q)
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def node_matrix(node: dict[str, Any]) -> F64:
    if "matrix" in node:
        m = node["matrix"]
        if not (isinstance(m, list) and len(m) == 16):
            raise GlbError("A node matrix must have 16 numbers.")
        out: F64 = np.asarray(m, dtype=np.float64).reshape(4, 4).T  # column-major in glTF
        return out
    t = np.asarray(node.get("translation", [0, 0, 0]), dtype=np.float64)
    r = _quat_matrix(node.get("rotation", [0, 0, 0, 1]))
    s = np.asarray(node.get("scale", [1, 1, 1]), dtype=np.float64)
    m4 = np.eye(4)
    m4[:3, :3] = r * s[None, :]
    m4[:3, 3] = t
    return m4


def _scene_roots(doc: dict[str, Any]) -> list[int]:
    scenes = _list(doc, "scenes")
    nodes = _list(doc, "nodes")
    if scenes:
        k = doc.get("scene", 0)
        sc = _get(scenes, k if isinstance(k, int) else 0, "scenes")
        return [int(n) for n in sc.get("nodes", []) if isinstance(n, int) and 0 <= n < len(nodes)]
    children = {c for n in nodes if isinstance(n, dict) for c in n.get("children", [])}
    return [i for i in range(len(nodes)) if i not in children]


def _walk(doc: dict[str, Any]) -> list[tuple[int, F64]]:
    """(mesh index, world matrix) for every mesh node of the default scene."""
    nodes = _list(doc, "nodes")
    out: list[tuple[int, F64]] = []
    stack = [(r, np.eye(4)) for r in reversed(_scene_roots(doc))]
    while stack:
        k, parent = stack.pop()
        node = _get(nodes, k, "nodes")
        world = parent @ node_matrix(node)
        if isinstance(node.get("mesh"), int):
            out.append((int(node["mesh"]), world))
        stack.extend((c, world) for c in reversed(node.get("children", [])))
    return out


def _triangles(mode: int, idx: npt.NDArray[np.int64]) -> npt.NDArray[np.int64] | None:
    if mode == 4:
        n = len(idx) - len(idx) % 3
        return idx[:n].reshape(-1, 3)
    if mode in (5, 6) and len(idx) >= 3:
        k = np.arange(len(idx) - 2)
        if mode == 5:
            a, b, c = idx[k], idx[k + 1], idx[k + 2]
            odd = (k % 2) == 1
            a2 = np.where(odd, b, a)
            b2 = np.where(odd, a, b)
            return np.stack([a2, b2, c], axis=1)
        return np.stack([np.full_like(k, idx[0]), idx[k + 1], idx[k + 2]], axis=1)
    return None


def _material_color(doc: dict[str, Any], prim: dict[str, Any]) -> str:
    mats = doc.get("materials", [])
    mi = prim.get("material")
    try:
        f = mats[mi]["pbrMetallicRoughness"]["baseColorFactor"]
        rgb = [float(c) for c in f[:3]]
    except (KeyError, IndexError, TypeError, ValueError):
        return "#9a9a9a"

    def to_srgb(c: float) -> int:
        c = min(max(c, 0.0), 1.0)
        s = c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
        return round(s * 255)

    return "#" + "".join(f"{to_srgb(c):02x}" for c in rgb)


def scene_meshes(doc: dict[str, Any], buffers: list[bytes]) -> tuple[list[MeshPart], F64, F64, list[str]]:
    """World-space mesh parts, the three.js-style box (lo, hi) and warnings."""
    meshes = _list(doc, "meshes")
    parts: list[MeshPart] = []
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    warnings: list[str] = []
    for mi, world in _walk(doc):
        for prim in _get(meshes, mi, "meshes").get("primitives", []):
            pos = read_accessor(doc, buffers, int(prim["attributes"]["POSITION"]))[:, :3]
            if len(pos) == 0:
                continue
            # three.js Box3.setFromObject (precise = false): local bounds -> 8 corners -> world
            plo, phi = pos.min(axis=0), pos.max(axis=0)
            corners = np.array(
                [[x, y, z] for x in (plo[0], phi[0]) for y in (plo[1], phi[1]) for z in (plo[2], phi[2])]
            )
            wc = corners @ world[:3, :3].T + world[:3, 3]
            lo = np.minimum(lo, wc.min(axis=0))
            hi = np.maximum(hi, wc.max(axis=0))
            mode = int(prim.get("mode", 4))
            if isinstance(prim.get("indices"), int):
                idx = read_accessor(doc, buffers, int(prim["indices"]))[:, 0].astype(np.int64)
                if len(idx) and (idx.min() < 0 or idx.max() >= len(pos)):
                    raise GlbError("A mesh index points past the end of its vertex list.")
            else:
                idx = np.arange(len(pos), dtype=np.int64)
            tris = _triangles(mode, idx)
            if tris is None:
                warnings.append(f"mesh {mi}: primitive mode {mode} (points/lines) skipped")
                continue
            wpos = pos @ world[:3, :3].T + world[:3, 3]
            if np.linalg.det(world[:3, :3]) < 0:  # mirrored node: keep triangles CCW
                tris = tris[:, [0, 2, 1]]
            parts.append(MeshPart(wpos, tris, _material_color(doc, prim)))
    if not parts:
        raise GlbError("The .glb contains no triangle meshes in its default scene.")
    return parts, lo, hi, warnings


def read_glb_meshes(data: bytes, limits: Limits | None = None) -> tuple[list[MeshPart], F64, F64, list[str]]:
    doc, bin_chunk = parse_glb(data)
    check_document(doc, bin_chunk, limits)
    buffers = load_buffers(doc, bin_chunk, limits or Limits())
    return scene_meshes(doc, buffers)


def fit_to_box(
    parts: list[MeshPart], lo: F64, hi: F64, dimensions: Sequence[float]
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Merge parts into one mesh centered on the box center and scaled per axis so the box equals
    `dimensions` (frontend `GltfFit` rule; a zero-size axis keeps scale 1). Vertices are welded."""
    size = hi - lo
    center = (lo + hi) / 2.0
    scale = np.array([float(d) / s if s > 1e-9 else 1.0 for d, s in zip(dimensions, size, strict=True)])
    verts: list[F64] = []
    tris: list[I64] = []
    base = 0
    for p in parts:
        verts.append((p.positions - center) * scale)
        tris.append(p.triangles + base)
        base += len(p.positions)
    allv = np.concatenate(verts)
    allt = np.concatenate(tris)
    q = np.round(allv, 6)
    uniq, inverse = np.unique(q, axis=0, return_inverse=True)
    t = inverse.reshape(-1)[allt]
    keep = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
    t = t[keep]
    return [(float(a), float(b), float(c)) for a, b, c in uniq], [(int(a), int(b), int(c)) for a, b, c in t]


# ---------------------------------------------------------------- writing
def _pad(b: bytes, fill: bytes) -> bytes:
    return b + fill * ((4 - len(b) % 4) % 4)


def _srgb_hex_to_linear_rgba(color: str) -> list[float]:
    h = color.lstrip("#")
    out = []
    for i in (0, 2, 4):
        c = int(h[i : i + 2], 16) / 255.0
        out.append(round(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4, 5))
    return [*out, 1.0]


def write_glb(parts: Sequence[MeshPart], *, name: str, extras: dict[str, Any] | None = None) -> bytes:
    """Deterministic .glb: one node/mesh, one primitive per color, flat normals (vertices unshared)."""
    by_color: dict[str, list[F64]] = {}
    for p in parts:
        tris = p.positions[p.triangles]  # (M, 3, 3)
        by_color.setdefault(p.color.lower(), []).append(tris)
    bin_data = bytearray()
    views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    prims: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []
    for mi, color in enumerate(sorted(by_color)):
        tris = np.round(np.concatenate(by_color[color]), 5) + 0.0
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        n = np.where(ln > 1e-12, n / np.maximum(ln, 1e-12), np.array([0.0, 1.0, 0.0]))
        pos = tris.reshape(-1, 3).astype("<f4")
        nrm = np.repeat(n[:, None, :], 3, axis=1).reshape(-1, 3).astype("<f4")
        idx = np.arange(len(pos), dtype="<u4")
        attrs: dict[str, int] = {}
        for key, arr, target in (("POSITION", pos, ARRAY_BUFFER), ("NORMAL", nrm, ARRAY_BUFFER)):
            raw = arr.tobytes()
            views.append({"buffer": 0, "byteOffset": len(bin_data), "byteLength": len(raw), "target": target})
            bin_data += _pad(raw, b"\x00")
            acc: dict[str, Any] = {
                "bufferView": len(views) - 1,
                "componentType": FLOAT,
                "count": len(arr),
                "type": "VEC3",
            }
            if key == "POSITION":
                acc["min"] = [round(float(x), 6) for x in arr.min(axis=0)]
                acc["max"] = [round(float(x), 6) for x in arr.max(axis=0)]
            accessors.append(acc)
            attrs[key] = len(accessors) - 1
        raw = idx.tobytes()
        views.append(
            {"buffer": 0, "byteOffset": len(bin_data), "byteLength": len(raw), "target": ELEMENT_ARRAY_BUFFER}
        )
        bin_data += _pad(raw, b"\x00")
        accessors.append(
            {"bufferView": len(views) - 1, "componentType": UNSIGNED_INT, "count": len(idx), "type": "SCALAR"}
        )
        prims.append({"attributes": attrs, "indices": len(accessors) - 1, "material": mi, "mode": 4})
        materials.append(
            {
                "name": f"mat_{color.lstrip('#')}",
                "pbrMetallicRoughness": {
                    "baseColorFactor": _srgb_hex_to_linear_rgba(color),
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.8,
                },
            }
        )
    asset: dict[str, Any] = {"version": "2.0", "generator": "director-engine app/assets/gltf_io"}
    if extras:
        asset["extras"] = extras
    gltf = {
        "asset": asset,
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [{"name": name, "primitives": prims}],
        "materials": materials,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(bin_data)}],
    }
    jb = _pad(json.dumps(gltf, sort_keys=True, separators=(",", ":")).encode("utf-8"), b" ")
    bb = bytes(bin_data)
    total = 12 + 8 + len(jb) + 8 + len(bb)
    out = struct.pack("<III", GLB_MAGIC, 2, total)
    out += struct.pack("<II", len(jb), CHUNK_JSON) + jb
    out += struct.pack("<II", len(bb), CHUNK_BIN) + bb
    return out
