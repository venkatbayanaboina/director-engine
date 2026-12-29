"""Primitive meshes (FR-AST-01): exact extents, CCW outward winding, documented layouts."""

from __future__ import annotations

from typing import Any

import pytest

from app.assets.primitives import SEGMENTS, SPHERE_BANDS, primitive_mesh, room_floor_thickness
from app.scene import mathutil as mu

DIMS = [(1.0, 1.0, 1.0), (2.0, 0.5, 3.0), (0.3, 4.5, 0.3), (8.0, 3.0, 6.0)]


def extents(verts: list[tuple[float, float, float]]) -> tuple[list[float], list[float]]:
    return [min(v[a] for v in verts) for a in range(3)], [max(v[a] for v in verts) for a in range(3)]


def assert_exact(verts: list[tuple[float, float, float]], dims: tuple[float, float, float]) -> None:
    lo, hi = extents(verts)
    for a in range(3):
        assert lo[a] == pytest.approx(-dims[a] / 2, abs=1e-12)
        assert hi[a] == pytest.approx(dims[a] / 2, abs=1e-12)


def ext(verts: list[tuple[float, float, float]]) -> Any:
    lo, hi = extents(verts)
    return pytest.approx(lo, abs=1e-9), pytest.approx(hi, abs=1e-9)


def normal(verts: list[Any], tri: tuple[int, int, int]) -> mu.V3:
    a, b, c = (verts[i] for i in tri)
    return mu.cross(mu.sub(b, a), mu.sub(c, a))


def centroid(verts: list[Any], tri: tuple[int, int, int]) -> mu.V3:
    a, b, c = (verts[i] for i in tri)
    return ((a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3, (a[2] + b[2] + c[2]) / 3)


def assert_outward_convex(verts: list[Any], tris: list[tuple[int, int, int]], center: mu.V3) -> None:
    for t in tris:
        n = normal(verts, t)
        assert mu.norm(n) > 1e-12, f"degenerate triangle {t}"
        assert mu.dot(n, mu.sub(centroid(verts, t), center)) > 0, f"inward triangle {t}"


def assert_boxes_outward(verts: list[Any], tris: list[tuple[int, int, int]]) -> None:
    """Meshes built from box blocks: 8 vertices + 12 triangles per block, each block convex."""
    assert len(verts) % 8 == 0 and len(tris) == len(verts) // 8 * 12
    for blk in range(len(verts) // 8):
        bv = verts[blk * 8 : blk * 8 + 8]
        c = tuple(sum(v[a] for v in bv) / 8 for a in range(3))
        assert_outward_convex(verts, tris[blk * 12 : blk * 12 + 12], c)  # type: ignore[arg-type]


@pytest.mark.parametrize("dims", DIMS)
@pytest.mark.parametrize("shape", ["box", "cylinder", "sphere", "cone"])
def test_convex_shapes_exact_and_outward(shape: str, dims: tuple[float, float, float]) -> None:
    verts, tris = primitive_mesh(shape, dims, None)
    assert_exact(verts, dims)
    assert all(0 <= i < len(verts) for t in tris for i in t)
    assert_outward_convex(verts, tris, (0.0, 0.0, 0.0))


def test_vertex_and_triangle_counts() -> None:
    n, m = SEGMENTS, SPHERE_BANDS
    assert [len(x) for x in primitive_mesh("box", [1, 1, 1], None)] == [8, 12]
    assert [len(x) for x in primitive_mesh("cylinder", [1, 1, 1], None)] == [2 * n + 2, 4 * n]
    assert [len(x) for x in primitive_mesh("cone", [1, 1, 1], None)] == [n + 2, 2 * n]
    assert [len(x) for x in primitive_mesh("sphere", [1, 1, 1], None)] == [(m - 1) * n + 2, 2 * n * (m - 1)]


def test_box_corner_layout() -> None:
    verts, tris = primitive_mesh("box", [2, 4, 6], None)
    assert (
        verts[0] == (-1, -2, -3)
        and verts[7] == (1, 2, 3)
        and verts[1] == (1, -2, -3)
        and verts[4] == (-1, -2, 3)
    )
    assert tris[:2] == [(0, 4, 6), (0, 6, 2)]


def test_plane_thin_is_quad_thick_is_box() -> None:
    verts, tris = primitive_mesh("plane", [4, 0.01, 2], None)
    assert verts == [(-2, 0, -1), (-2, 0, 1), (2, 0, 1), (2, 0, -1)]
    assert tris == [(0, 1, 2), (0, 2, 3)]
    for t in tris:
        assert normal(verts, t)[1] > 0  # faces +Y
    verts, tris = primitive_mesh("plane", [4, 0.2, 2], None)
    assert len(verts) == 8
    assert_exact(verts, (4, 0.2, 2))


@pytest.mark.parametrize("dims", DIMS)
def test_room_shell_default(dims: tuple[float, float, float]) -> None:
    verts, tris = primitive_mesh("room_shell", dims, None)
    assert_exact(verts, dims)
    assert_boxes_outward(verts, tris)
    if min(dims[0], dims[2]) > 0.4:
        assert len(verts) == 8 * 4  # slab + back, left, right (front open)
    # no ceiling: nothing covers the room center from above except the slab top
    lo_y = -dims[1] / 2 + min(0.1, dims[1])
    slab = verts[:8]
    assert max(v[1] for v in slab) == pytest.approx(lo_y)


def test_room_shell_walls_and_params() -> None:
    dims = (8.0, 3.0, 6.0)
    verts, tris = primitive_mesh(
        "room_shell", dims, {"open_sides": [], "wall_thickness": 0.3, "floor_thickness": 0.2}
    )
    assert len(verts) == 8 * 5
    assert_exact(verts, dims)
    assert_boxes_outward(verts, tris)
    back = verts[8:16]  # back wall fits between side walls
    assert ext(back) == ([-3.7, -1.3, -3.0], [3.7, 1.5, -2.7])
    left = verts[24:32]
    assert ext(left) == ([-4.0, -1.3, -3.0], [-3.7, 1.5, 3.0])
    all_open, _ = primitive_mesh("room_shell", dims, {"open_sides": ["front", "back", "left", "right"]})
    assert len(all_open) == 8
    assert room_floor_thickness(dims, {"floor_thickness": 0.2}) == 0.2
    assert room_floor_thickness(dims, None) == 0.1


def test_room_shell_bad_params_fall_back() -> None:
    verts, _ = primitive_mesh("room_shell", (8, 3, 6), {"open_sides": "front", "wall_thickness": "thick",
                                                         "openings": "door"})  # fmt: skip
    assert len(verts) == 8 * 4


def test_room_shell_openings_split_walls() -> None:
    dims = (8.0, 3.0, 6.0)
    door = {"side": "back", "x": 0.0, "y": 0.0, "w": 1.0, "h": 2.0}
    window = {"side": "left", "x": 1.0, "y": 1.0, "w": 1.0, "h": 1.0}
    verts, tris = primitive_mesh("room_shell", dims, {"openings": [door, window, {"side": "roof"}, 5]})
    assert_exact(verts, dims)
    assert_boxes_outward(verts, tris)
    # slab + back (left part, lintel, right part) + left (front part, sill, lintel, rest) + right
    assert len(verts) // 8 == 1 + 3 + 4 + 1
    blocks = [ext(verts[i : i + 8]) for i in range(0, len(verts), 8)]
    # back wall: walls span y from -1.4 (floor top) to 1.5; door occupies x in [-0.5, 0.5], y up to 0.6
    assert blocks[1] == ([-3.8, -1.4, -3.0], [-0.5, 1.5, -2.8])
    assert blocks[2] == ([-0.5, 0.6, -3.0], [0.5, 1.5, -2.8])
    assert blocks[3] == ([0.5, -1.4, -3.0], [3.8, 1.5, -2.8])
    # left window at z in [0.5, 1.5], sill 1 m above floor top
    assert blocks[5] == ([-4.0, -1.4, 0.5], [-3.8, -0.4, 1.5])
    assert blocks[6] == ([-4.0, 0.6, 0.5], [-3.8, 1.5, 1.5])


def test_room_shell_overlapping_and_clipped_openings() -> None:
    a = {"side": "right", "x": 0.0, "y": 0.0, "w": 2.0, "h": 5.0}  # taller than the wall: clipped
    b = {"side": "right", "x": 0.5, "y": 0.0, "w": 1.0, "h": 1.0}  # starts inside a: trimmed away
    c = {"side": "right", "x": 0.5, "y": 0.0, "w": 2.0, "h": 1.0}  # trimmed to start at a's end
    verts, tris = primitive_mesh("room_shell", (8, 3, 6), {"open_sides": ["front", "back", "left"],
                                                          "openings": [a, b, c]})  # fmt: skip
    assert_boxes_outward(verts, tris)
    blocks = [extents(verts[i : i + 8]) for i in range(8, len(verts), 8)]
    assert [(round(b[0][2], 6), round(b[1][2], 6)) for b in blocks] == [(-3, -1), (1, 1.5), (1.5, 3)]


@pytest.mark.parametrize("steps", [1, 4, 10, None])
def test_stairs(steps: int | None) -> None:
    dims = (1.2, 3.0, 4.0)
    verts, tris = primitive_mesh("stairs", dims, None if steps is None else {"steps": steps})
    n = steps or 10
    assert len(verts) == 8 * n
    assert_exact(verts, dims)
    assert_boxes_outward(verts, tris)
    first, last = extents(verts[:8]), extents(verts[-8:])
    assert first[1][1] == pytest.approx(-1.5 + 3.0 / n) and first[1][2] == pytest.approx(
        2.0
    )  # low step at +Z
    assert last[1][1] == pytest.approx(1.5) and last[0][2] == pytest.approx(-2.0)


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        primitive_mesh("torus", [1, 1, 1], None)
    with pytest.raises(ValueError):
        primitive_mesh("box", [1, 0, 1], None)
    with pytest.raises(ValueError):
        primitive_mesh("box", [1, 1], None)
