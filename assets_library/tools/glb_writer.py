"""Minimal, deterministic glTF 2.0 binary (.glb) writer and reader.

One mesh, one primitive per color (non-indexed triangles, flat normals), one material per color
(pbrMetallicRoughness, metallic 0). Positions are quantized to 1e-5 m before the float32 cast.
Byte-identical output for identical input: JSON with sorted keys and no whitespace, float32
little-endian buffers, 4-byte aligned chunks.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Sequence
from typing import Any

import numpy as np

from .shapes import F64, Part

GLB_MAGIC = 0x46546C67  # "glTF"
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942
FLOAT = 5126
ARRAY_BUFFER = 34962


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(color: str) -> list[float]:
    """glTF baseColorFactor is linear; our palette is authored in sRGB hex."""
    h = color.lstrip("#")
    rgb = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return [round(_srgb_to_linear(c), 5) for c in rgb] + [1.0]


def _pad(b: bytes, fill: bytes) -> bytes:
    return b + fill * ((4 - len(b) % 4) % 4)


def flat_normals(tris: F64) -> F64:
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    out: F64 = np.repeat(n[:, None, :], 3, axis=1)
    return out


def write_glb(parts: Sequence[Part], *, name: str, extras: dict[str, Any] | None = None) -> bytes:
    by_color: dict[str, list[F64]] = {}
    for p in parts:
        by_color.setdefault(p.color.lower(), []).append(p.tris)
    colors = sorted(by_color)
    bin_data = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    primitives: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []
    for mi, color in enumerate(colors):
        # quantize to 10 µm so rebuilds are byte-identical across platforms (libm ulp differences)
        tris = np.round(np.concatenate(by_color[color]), 5) + 0.0
        pos = tris.reshape(-1, 3).astype("<f4")
        nrm = flat_normals(tris).reshape(-1, 3).astype("<f4")
        attrs: dict[str, int] = {}
        for key, arr in (("POSITION", pos), ("NORMAL", nrm)):
            raw = arr.tobytes()
            buffer_views.append(
                {"buffer": 0, "byteOffset": len(bin_data), "byteLength": len(raw), "target": ARRAY_BUFFER}
            )
            bin_data += _pad(raw, b"\x00")
            acc: dict[str, Any] = {
                "bufferView": len(buffer_views) - 1,
                "componentType": FLOAT,
                "count": int(arr.shape[0]),
                "type": "VEC3",
            }
            if key == "POSITION":
                acc["min"] = [round(float(x), 6) for x in arr.min(axis=0)]
                acc["max"] = [round(float(x), 6) for x in arr.max(axis=0)]
            accessors.append(acc)
            attrs[key] = len(accessors) - 1
        primitives.append({"attributes": attrs, "material": mi, "mode": 4})
        materials.append(
            {
                "name": f"mat_{color.lstrip('#')}",
                "pbrMetallicRoughness": {
                    "baseColorFactor": hex_to_linear_rgba(color),
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.8,
                },
            }
        )
    asset: dict[str, Any] = {"version": "2.0", "generator": "director-engine assets_library/tools/glb_writer"}
    if extras:
        asset["extras"] = extras
    gltf = {
        "asset": asset,
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [{"name": name, "primitives": primitives}],
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_data)}],
    }
    json_bytes = _pad(json.dumps(gltf, sort_keys=True, separators=(",", ":")).encode("utf-8"), b" ")
    bin_bytes = bytes(bin_data)
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    out = struct.pack("<III", GLB_MAGIC, 2, total)
    out += struct.pack("<II", len(json_bytes), CHUNK_JSON) + json_bytes
    out += struct.pack("<II", len(bin_bytes), CHUNK_BIN) + bin_bytes
    return out


def read_glb(data: bytes) -> tuple[dict[str, Any], bytes]:
    """Parse a .glb into (json, bin). Raises ValueError if malformed."""
    if len(data) < 20:
        raise ValueError("file too small for a GLB")
    magic, version, total = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC or version != 2 or total != len(data):
        raise ValueError("bad GLB header")
    jlen, jtype = struct.unpack_from("<II", data, 12)
    if jtype != CHUNK_JSON:
        raise ValueError("first chunk is not JSON")
    doc: dict[str, Any] = json.loads(data[20 : 20 + jlen].decode("utf-8"))
    off = 20 + jlen
    bin_chunk = b""
    if off < len(data):
        blen, btype = struct.unpack_from("<II", data, off)
        if btype != CHUNK_BIN:
            raise ValueError("second chunk is not BIN")
        bin_chunk = data[off + 8 : off + 8 + blen]
    return doc, bin_chunk


def glb_bounds(data: bytes) -> tuple[list[float], list[float]]:
    """Bounding box from the POSITION accessors' min/max."""
    doc, _ = read_glb(data)
    lo = [float("inf")] * 3
    hi = [float("-inf")] * 3
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            acc = doc["accessors"][prim["attributes"]["POSITION"]]
            lo = [min(a, b) for a, b in zip(lo, acc["min"], strict=True)]
            hi = [max(a, b) for a, b in zip(hi, acc["max"], strict=True)]
    return lo, hi
