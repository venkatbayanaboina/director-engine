"""Built-in primitive meshes (FR-AST-01). NORMATIVE geometry: mirrored by the browser and Blender.

All meshes are in object-local space (meters, +Y up), centered on the bounding-box center, with
w, h, d = dimensions and hx, hy, hz = w/2, h/2, d/2. Triangles are CCW seen from outside (outward
normals by the right-hand rule). Indices are 0-based into the returned vertex list.

box(cx, cy, cz, hx, hy, hz) — used by box and as a building block. 8 corners; corner k has
  x = cx ± hx (+ if k & 1), y = cy ± hy (+ if k & 2), z = cz ± hz (+ if k & 4).
  Quads (each CCW from outside; quad [a,b,c,d] -> triangles (a,b,c), (a,c,d)), in this order:
  −X [0,4,6,2], +X [5,1,3,7], −Y [0,1,5,4], +Y [2,6,7,3], −Z [0,2,3,1], +Z [4,5,7,6].
  Building blocks are appended in the documented order; each adds 8 vertices and 12 triangles.

Ring convention (cylinder, cone, sphere): N = 32 segments, θ_i = 2π·i/N (i = 0..N−1),
  ring point = (hx·r·cos θ_i, y, hz·r·sin θ_i). Because N is a multiple of 4 the ring reaches
  exactly ±hx and ±hz, so the bounding box is exact.

plane — if h > 0.01: box(0,0,0,hx,hy,hz). Else a single quad at y = 0 facing +Y:
  v0 (−hx,0,−hz), v1 (−hx,0,+hz), v2 (+hx,0,+hz), v3 (+hx,0,−hz); triangles (0,1,2), (0,2,3).
  (Its bounding box has zero height.)
cylinder — axis Y, elliptical section. v[i] bottom ring (y = −hy), v[N+i] top ring (y = +hy),
  v[2N] bottom center, v[2N+1] top center. Per i (j = (i+1) mod N): side (b_i, t_i, t_j),
  (b_i, t_j, b_j); bottom cap (bc, b_i, b_j); top cap (tc, t_j, t_i).
cone — apex +Y. v[i] base ring (y = −hy), v[N] apex (0, +hy, 0), v[N+1] base center.
  Per i: side (b_i, apex, b_j); base (bc, b_i, b_j).
sphere — UV ellipsoid, N = 32 longitude segments, M = 16 latitude bands. v[0] top pole (0,+hy,0);
  rings k = 1..M−1 with φ_k = π·k/M, y = hy·cos φ_k, r = sin φ_k, vertex index 1 + (k−1)·N + i;
  last vertex the bottom pole (0,−hy,0). Per i: top cap (r1_i, top, r1_j); for k = 1..M−2 with
  upper ring u = k and lower ring l = k+1: (l_i, u_i, u_j), (l_i, u_j, l_j); bottom cap
  (bottom, r(M−1)_i, r(M−1)_j).
room_shell — a floor slab plus up to 4 walls, no ceiling (so cameras can look in).
  shape_params: wall_thickness wt (default 0.2), floor_thickness ft (default 0.1),
  open_sides ⊆ {"front","back","left","right"} (default ["front"]; front = +Z, back = −Z,
  left = −X, right = +X), openings: list of {side, x, y, w, h} holes in walls.
  Clamps: ft ≤ h, wt ≤ min(w, d)/2. Let y0 = −hy + ft (floor top), H = h − ft (wall height).
  Blocks in order: floor slab box over x∈[−hx,hx], y∈[−hy,y0], z∈[−hz,hz]; then the walls that are
  not open, in the order back, front, left, right:
    back  : x∈[xl, xr], z∈[−hz, −hz+wt]      front: x∈[xl, xr], z∈[hz−wt, hz]
    left  : x∈[−hx, −hx+wt], z∈[−hz, hz]     right: x∈[hx−wt, hx], z∈[−hz, hz]
  with xl = −hx + wt if the left wall exists else −hx, xr = hx − wt if the right wall exists else hx;
  all walls span y∈[y0, hy]. (Left/right walls run the full depth; front/back fit between them.)
  Openings: `x` = opening center along the wall's run axis (+X for back/front, +Z for left/right),
  relative to the wall's center; `y` = sill height above the floor top; `w`, `h` = size. Openings are
  clipped to the wall, sorted by start (ties: by input order), and an opening that starts inside the
  previous one is trimmed to start at its end (empty ones dropped). A wall over the run interval
  [u0, u1] and height [y0, hy] is emitted as blocks, cursor c = u0; for each opening [a, b] with
  vertical span [s, e] (s = y0 + y, e = y0 + y + h, clipped): a full-height block [c, a] if a > c,
  a block [a, b]×[y0, s] if s > y0, a block [a, b]×[e, hy] if e < hy; c = b. Finally a full-height
  block [c, u1] if u1 > c. Walls with zero run length or height emit nothing.
  If every wall is open the bounding box height is only ft.
stairs — `steps` n (default 10, integer 1..100), rising toward −Z. Step k = 0..n−1 is the block
  x∈[−hx,hx], y∈[−hy, −hy + (k+1)·h/n], z∈[hz − (k+1)·d/n, hz − k·d/n]. (Step 0 is the low front step.)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

Vertex = tuple[float, float, float]
Tri = tuple[int, int, int]
Mesh = tuple[list[Vertex], list[Tri]]

SEGMENTS = 32
SPHERE_BANDS = 16
SHAPES = ("box", "plane", "cylinder", "sphere", "cone", "room_shell", "stairs")
SIDES = ("back", "front", "left", "right")

_BOX_QUADS: tuple[tuple[int, int, int, int], ...] = (
    (0, 4, 6, 2),  # -X
    (5, 1, 3, 7),  # +X
    (0, 1, 5, 4),  # -Y
    (2, 6, 7, 3),  # +Y
    (0, 2, 3, 1),  # -Z
    (4, 5, 7, 6),  # +Z
)


def _append_box(
    verts: list[Vertex], tris: list[Tri], lo: tuple[float, float, float], hi: tuple[float, float, float]
) -> None:
    base = len(verts)
    for k in range(8):
        verts.append((hi[0] if k & 1 else lo[0], hi[1] if k & 2 else lo[1], hi[2] if k & 4 else lo[2]))
    for a, b, c, d in _BOX_QUADS:
        tris.append((base + a, base + b, base + c))
        tris.append((base + a, base + c, base + d))


def _box(hx: float, hy: float, hz: float) -> Mesh:
    verts: list[Vertex] = []
    tris: list[Tri] = []
    _append_box(verts, tris, (-hx, -hy, -hz), (hx, hy, hz))
    return verts, tris


def _ring(hx: float, hz: float, y: float, r: float = 1.0) -> list[Vertex]:
    out: list[Vertex] = []
    for i in range(SEGMENTS):
        th = 2.0 * math.pi * i / SEGMENTS
        out.append((_snap(hx * r * math.cos(th)), y, _snap(hz * r * math.sin(th))))
    return out


def _snap(v: float) -> float:
    """Remove floating noise like 6e-17 so axis-aligned ring points are exactly 0."""
    return 0.0 if abs(v) < 1e-12 else v


def _cylinder(hx: float, hy: float, hz: float) -> Mesh:
    n = SEGMENTS
    verts = _ring(hx, hz, -hy) + _ring(hx, hz, hy) + [(0.0, -hy, 0.0), (0.0, hy, 0.0)]
    bc, tc = 2 * n, 2 * n + 1
    tris: list[Tri] = []
    for i in range(n):
        j = (i + 1) % n
        tris += [(i, n + i, n + j), (i, n + j, j), (bc, i, j), (tc, n + j, n + i)]
    return verts, tris


def _cone(hx: float, hy: float, hz: float) -> Mesh:
    n = SEGMENTS
    verts = [*_ring(hx, hz, -hy), (0.0, hy, 0.0), (0.0, -hy, 0.0)]
    apex, bc = n, n + 1
    tris: list[Tri] = []
    for i in range(n):
        j = (i + 1) % n
        tris += [(i, apex, j), (bc, i, j)]
    return verts, tris


def _sphere(hx: float, hy: float, hz: float) -> Mesh:
    n, m = SEGMENTS, SPHERE_BANDS
    verts: list[Vertex] = [(0.0, hy, 0.0)]
    for k in range(1, m):
        phi = math.pi * k / m
        verts += _ring(hx, hz, _snap(hy * math.cos(phi)), math.sin(phi))
    verts.append((0.0, -hy, 0.0))
    top, bottom = 0, len(verts) - 1

    def r(k: int, i: int) -> int:
        return 1 + (k - 1) * n + (i % n)

    tris: list[Tri] = []
    for i in range(n):
        tris.append((r(1, i), top, r(1, i + 1)))
    for k in range(1, m - 1):
        for i in range(n):
            tris += [(r(k + 1, i), r(k, i), r(k, i + 1)), (r(k + 1, i), r(k, i + 1), r(k + 1, i + 1))]
    for i in range(n):
        tris.append((bottom, r(m - 1, i), r(m - 1, i + 1)))
    return verts, tris


def _num(params: Mapping[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    v = params.get(key, default)
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
        v = default
    return min(max(float(v), lo), hi)


def _wall_blocks(
    u0: float, u1: float, v0: float, v1: float, openings: list[tuple[float, float, float, float]]
) -> list[tuple[float, float, float, float]]:
    """Split a wall [u0,u1] x [v0,v1] around openings (a, b, s, e) -> blocks (ua, ub, va, vb)."""
    if u1 <= u0 or v1 <= v0:
        return []
    clipped: list[tuple[float, float, float, float]] = []
    for a, b, s, e in openings:
        a, b = max(a, u0), min(b, u1)
        s, e = max(s, v0), min(e, v1)
        if b > a and e > s:
            clipped.append((a, b, s, e))
    clipped.sort(key=lambda o: o[0])  # stable: ties keep input order
    blocks: list[tuple[float, float, float, float]] = []
    c = u0
    for a, b, s, e in clipped:
        a = max(a, c)
        if b <= a:
            continue
        if a > c:
            blocks.append((c, a, v0, v1))
        if s > v0:
            blocks.append((a, b, v0, s))
        if e < v1:
            blocks.append((a, b, e, v1))
        c = b
    if u1 > c:
        blocks.append((c, u1, v0, v1))
    return blocks


def _room_shell(hx: float, hy: float, hz: float, params: Mapping[str, Any]) -> Mesh:
    w, h, d = 2 * hx, 2 * hy, 2 * hz
    ft = _num(params, "floor_thickness", 0.1, 0.0, h)
    wt = _num(params, "wall_thickness", 0.2, 0.001, min(w, d) / 2)
    raw_open = params.get("open_sides", ["front"])
    open_sides = {s for s in raw_open if isinstance(s, str)} if isinstance(raw_open, list) else {"front"}
    walls = [s for s in SIDES if s not in open_sides]
    y0 = -hy + ft
    openings: dict[str, list[tuple[float, float, float, float]]] = {s: [] for s in SIDES}
    raw_openings = params.get("openings", [])
    for o in raw_openings if isinstance(raw_openings, list) else []:
        if not isinstance(o, Mapping) or o.get("side") not in SIDES:
            continue
        ox = _num(o, "x", 0.0, -1e4, 1e4)
        oy = _num(o, "y", 0.0, 0.0, 1e4)
        ow = _num(o, "w", 0.0, 0.0, 1e4)
        oh = _num(o, "h", 0.0, 0.0, 1e4)
        openings[str(o["side"])].append((ox - ow / 2, ox + ow / 2, y0 + oy, y0 + oy + oh))

    verts: list[Vertex] = []
    tris: list[Tri] = []
    if ft > 0:
        _append_box(verts, tris, (-hx, -hy, -hz), (hx, y0, hz))
    xl = -hx + wt if "left" in walls else -hx
    xr = hx - wt if "right" in walls else hx
    for side in walls:
        if side in ("back", "front"):
            z_lo, z_hi = (-hz, -hz + wt) if side == "back" else (hz - wt, hz)
            for ua, ub, va, vb in _wall_blocks(xl, xr, y0, hy, openings[side]):
                _append_box(verts, tris, (ua, va, z_lo), (ub, vb, z_hi))
        else:
            x_lo, x_hi = (-hx, -hx + wt) if side == "left" else (hx - wt, hx)
            for ua, ub, va, vb in _wall_blocks(-hz, hz, y0, hy, openings[side]):
                _append_box(verts, tris, (x_lo, va, ua), (x_hi, vb, ub))
    return verts, tris


def _stairs(hx: float, hy: float, hz: float, params: Mapping[str, Any]) -> Mesh:
    n = int(_num(params, "steps", 10, 1, 100))
    h, d = 2 * hy, 2 * hz
    verts: list[Vertex] = []
    tris: list[Tri] = []
    for k in range(n):
        top = hy if k == n - 1 else -hy + (k + 1) * h / n
        front = hz - k * d / n
        back = -hz if k == n - 1 else hz - (k + 1) * d / n
        _append_box(verts, tris, (-hx, -hy, back), (hx, top, front))
    return verts, tris


def primitive_mesh(shape: str, dimensions: Sequence[float], shape_params: dict[str, Any] | None) -> Mesh:
    """Mesh of a built-in primitive (see module docstring for the exact, mirrored geometry)."""
    if len(dimensions) != 3 or any(not math.isfinite(float(v)) or float(v) <= 0 for v in dimensions):
        raise ValueError(f"dimensions must be 3 positive numbers, got {list(dimensions)!r}")
    hx, hy, hz = (float(v) / 2.0 for v in dimensions)
    params: Mapping[str, Any] = shape_params or {}
    if shape == "box":
        return _box(hx, hy, hz)
    if shape == "plane":
        if float(dimensions[1]) > 0.01:
            return _box(hx, hy, hz)
        verts: list[Vertex] = [(-hx, 0.0, -hz), (-hx, 0.0, hz), (hx, 0.0, hz), (hx, 0.0, -hz)]
        return verts, [(0, 1, 2), (0, 2, 3)]
    if shape == "cylinder":
        return _cylinder(hx, hy, hz)
    if shape == "cone":
        return _cone(hx, hy, hz)
    if shape == "sphere":
        return _sphere(hx, hy, hz)
    if shape == "room_shell":
        return _room_shell(hx, hy, hz, params)
    if shape == "stairs":
        return _stairs(hx, hy, hz, params)
    raise ValueError(f"unknown primitive shape '{shape}'")


def room_floor_thickness(dimensions: Sequence[float], shape_params: Mapping[str, Any] | None) -> float:
    """Floor-slab thickness of a room_shell after clamping (used for support heights)."""
    return _num(shape_params or {}, "floor_thickness", 0.1, 0.0, float(dimensions[1]))


def room_wall_thickness(dimensions: Sequence[float], shape_params: Mapping[str, Any] | None) -> float:
    """Wall thickness of a room_shell after clamping."""
    return _num(
        shape_params or {}, "wall_thickness", 0.2, 0.001, min(float(dimensions[0]), float(dimensions[2])) / 2
    )
