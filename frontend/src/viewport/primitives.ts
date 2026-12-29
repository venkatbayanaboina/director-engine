/**
 * Blockout primitive geometry (FR-VWR-01) — line-for-line port of backend/app/assets/primitives.py,
 * whose module docstring is the NORMATIVE geometry spec shared by the browser and Blender.
 *
 * All meshes are object-local (meters, +Y up), centered on the bounding-box center, exact size =
 * dimensions; CCW triangles with outward normals. The object's canonical world matrix (T·R·S) then
 * places them exactly where the validator and Blender expect. Summary:
 *  - box; plane (box if h > 0.01, else a single quad at y = 0 facing +Y)
 *  - cylinder / cone / sphere: 32-segment rings (sphere 16 bands), elliptical when w ≠ d; cone apex +Y
 *  - room_shell: floor slab (floor_thickness, default 0.1) + walls (wall_thickness, default 0.2) on the
 *    sides not in open_sides (default ["front"] = +Z), no ceiling; openings cut as wall blocks
 *  - stairs: `steps` (default 10, 1..100) solid steps rising toward −Z
 */
import * as THREE from "three";
import type { Shape } from "../scene/types";

export type Vertex = [number, number, number];
export type Tri = [number, number, number];
export interface Mesh {
  verts: Vertex[];
  tris: Tri[];
}

export const SEGMENTS = 32;
export const SPHERE_BANDS = 16;
const SIDES = ["back", "front", "left", "right"] as const;
type Side = (typeof SIDES)[number];

const BOX_QUADS: readonly [number, number, number, number][] = [
  [0, 4, 6, 2], // -X
  [5, 1, 3, 7], // +X
  [0, 1, 5, 4], // -Y
  [2, 6, 7, 3], // +Y
  [0, 2, 3, 1], // -Z
  [4, 5, 7, 6], // +Z
];

function appendBox(m: Mesh, lo: Vertex, hi: Vertex): void {
  const base = m.verts.length;
  for (let k = 0; k < 8; k++) {
    m.verts.push([k & 1 ? hi[0] : lo[0], k & 2 ? hi[1] : lo[1], k & 4 ? hi[2] : lo[2]]);
  }
  for (const [a, b, c, d] of BOX_QUADS) {
    m.tris.push([base + a, base + b, base + c]);
    m.tris.push([base + a, base + c, base + d]);
  }
}

function box(hx: number, hy: number, hz: number): Mesh {
  const m: Mesh = { verts: [], tris: [] };
  appendBox(m, [-hx, -hy, -hz], [hx, hy, hz]);
  return m;
}

function snap(v: number): number {
  return Math.abs(v) < 1e-12 ? 0.0 : v;
}

function ring(hx: number, hz: number, y: number, r = 1.0): Vertex[] {
  const out: Vertex[] = [];
  for (let i = 0; i < SEGMENTS; i++) {
    const th = (2.0 * Math.PI * i) / SEGMENTS;
    out.push([snap(hx * r * Math.cos(th)), y, snap(hz * r * Math.sin(th))]);
  }
  return out;
}

function cylinder(hx: number, hy: number, hz: number): Mesh {
  const n = SEGMENTS;
  const verts: Vertex[] = [...ring(hx, hz, -hy), ...ring(hx, hz, hy), [0.0, -hy, 0.0], [0.0, hy, 0.0]];
  const bc = 2 * n;
  const tc = 2 * n + 1;
  const tris: Tri[] = [];
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    tris.push([i, n + i, n + j], [i, n + j, j], [bc, i, j], [tc, n + j, n + i]);
  }
  return { verts, tris };
}

function cone(hx: number, hy: number, hz: number): Mesh {
  const n = SEGMENTS;
  const verts: Vertex[] = [...ring(hx, hz, -hy), [0.0, hy, 0.0], [0.0, -hy, 0.0]];
  const apex = n;
  const bc = n + 1;
  const tris: Tri[] = [];
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    tris.push([i, apex, j], [bc, i, j]);
  }
  return { verts, tris };
}

function sphere(hx: number, hy: number, hz: number): Mesh {
  const n = SEGMENTS;
  const m = SPHERE_BANDS;
  const verts: Vertex[] = [[0.0, hy, 0.0]];
  for (let k = 1; k < m; k++) {
    const phi = (Math.PI * k) / m;
    verts.push(...ring(hx, hz, snap(hy * Math.cos(phi)), Math.sin(phi)));
  }
  verts.push([0.0, -hy, 0.0]);
  const top = 0;
  const bottom = verts.length - 1;
  const r = (k: number, i: number) => 1 + (k - 1) * n + (i % n);
  const tris: Tri[] = [];
  for (let i = 0; i < n; i++) tris.push([r(1, i), top, r(1, i + 1)]);
  for (let k = 1; k < m - 1; k++) {
    for (let i = 0; i < n; i++) {
      tris.push([r(k + 1, i), r(k, i), r(k, i + 1)], [r(k + 1, i), r(k, i + 1), r(k + 1, i + 1)]);
    }
  }
  for (let i = 0; i < n; i++) tris.push([bottom, r(m - 1, i), r(m - 1, i + 1)]);
  return { verts, tris };
}

function num(params: Readonly<Record<string, unknown>>, key: string, dflt: number, lo: number, hi: number): number {
  let v = key in params ? params[key] : dflt;
  if (typeof v !== "number" || !Number.isFinite(v)) v = dflt;
  return Math.min(Math.max(Number(v), lo), hi);
}

type Opening = [number, number, number, number];

/** Split a wall [u0,u1] × [v0,v1] around openings (a, b, s, e) → blocks (ua, ub, va, vb). */
export function wallBlocks(u0: number, u1: number, v0: number, v1: number, openings: Opening[]): Opening[] {
  if (u1 <= u0 || v1 <= v0) return [];
  const clipped: Opening[] = [];
  for (const [a0, b0, s0, e0] of openings) {
    const a = Math.max(a0, u0);
    const b = Math.min(b0, u1);
    const s = Math.max(s0, v0);
    const e = Math.min(e0, v1);
    if (b > a && e > s) clipped.push([a, b, s, e]);
  }
  clipped.sort((x, y) => x[0] - y[0]); // Array.prototype.sort is stable: ties keep input order
  const blocks: Opening[] = [];
  let c = u0;
  for (const [a0, b, s, e] of clipped) {
    const a = Math.max(a0, c);
    if (b <= a) continue;
    if (a > c) blocks.push([c, a, v0, v1]);
    if (s > v0) blocks.push([a, b, v0, s]);
    if (e < v1) blocks.push([a, b, e, v1]);
    c = b;
  }
  if (u1 > c) blocks.push([c, u1, v0, v1]);
  return blocks;
}

function roomShell(hx: number, hy: number, hz: number, params: Readonly<Record<string, unknown>>): Mesh {
  const w = 2 * hx;
  const h = 2 * hy;
  const d = 2 * hz;
  const ft = num(params, "floor_thickness", 0.1, 0.0, h);
  const wt = num(params, "wall_thickness", 0.2, 0.001, Math.min(w, d) / 2);
  const rawOpen = "open_sides" in params ? params.open_sides : ["front"];
  const openSides = Array.isArray(rawOpen)
    ? new Set(rawOpen.filter((s): s is string => typeof s === "string"))
    : new Set(["front"]);
  const walls = SIDES.filter((s) => !openSides.has(s));
  const y0 = -hy + ft;
  const openings: Record<Side, Opening[]> = { back: [], front: [], left: [], right: [] };
  const rawOpenings = params.openings;
  for (const o of Array.isArray(rawOpenings) ? rawOpenings : []) {
    if (typeof o !== "object" || o === null) continue;
    const rec = o as Record<string, unknown>;
    const side = rec.side;
    if (typeof side !== "string" || !(SIDES as readonly string[]).includes(side)) continue;
    const ox = num(rec, "x", 0.0, -1e4, 1e4);
    const oy = num(rec, "y", 0.0, 0.0, 1e4);
    const ow = num(rec, "w", 0.0, 0.0, 1e4);
    const oh = num(rec, "h", 0.0, 0.0, 1e4);
    openings[side as Side].push([ox - ow / 2, ox + ow / 2, y0 + oy, y0 + oy + oh]);
  }
  const m: Mesh = { verts: [], tris: [] };
  if (ft > 0) appendBox(m, [-hx, -hy, -hz], [hx, y0, hz]);
  const xl = walls.includes("left") ? -hx + wt : -hx;
  const xr = walls.includes("right") ? hx - wt : hx;
  for (const side of walls) {
    if (side === "back" || side === "front") {
      const [zLo, zHi] = side === "back" ? [-hz, -hz + wt] : [hz - wt, hz];
      for (const [ua, ub, va, vb] of wallBlocks(xl, xr, y0, hy, openings[side])) appendBox(m, [ua, va, zLo], [ub, vb, zHi]);
    } else {
      const [xLo, xHi] = side === "left" ? [-hx, -hx + wt] : [hx - wt, hx];
      for (const [ua, ub, va, vb] of wallBlocks(-hz, hz, y0, hy, openings[side])) appendBox(m, [xLo, va, ua], [xHi, vb, ub]);
    }
  }
  return m;
}

function stairs(hx: number, hy: number, hz: number, params: Readonly<Record<string, unknown>>): Mesh {
  const n = Math.trunc(num(params, "steps", 10, 1, 100));
  const h = 2 * hy;
  const d = 2 * hz;
  const m: Mesh = { verts: [], tris: [] };
  for (let k = 0; k < n; k++) {
    const top = k === n - 1 ? hy : -hy + ((k + 1) * h) / n;
    const front = hz - (k * d) / n;
    const back = k === n - 1 ? -hz : hz - ((k + 1) * d) / n;
    appendBox(m, [-hx, -hy, back], [hx, top, front]);
  }
  return m;
}

/** Mesh of a built-in primitive (exact mirror of primitive_mesh in backend/app/assets/primitives.py). */
export function primitiveMesh(
  shape: Shape | string,
  dimensions: readonly number[],
  shapeParams: Readonly<Record<string, unknown>> | null | undefined,
): Mesh {
  if (dimensions.length !== 3 || dimensions.some((v) => !Number.isFinite(v) || v <= 0)) {
    throw new Error(`dimensions must be 3 positive numbers, got ${JSON.stringify(dimensions)}`);
  }
  const hx = dimensions[0]! / 2.0;
  const hy = dimensions[1]! / 2.0;
  const hz = dimensions[2]! / 2.0;
  const params = shapeParams ?? {};
  switch (shape) {
    case "box":
      return box(hx, hy, hz);
    case "plane":
      if (dimensions[1]! > 0.01) return box(hx, hy, hz);
      return {
        verts: [
          [-hx, 0.0, -hz],
          [-hx, 0.0, hz],
          [hx, 0.0, hz],
          [hx, 0.0, -hz],
        ],
        tris: [
          [0, 1, 2],
          [0, 2, 3],
        ],
      };
    case "cylinder":
      return cylinder(hx, hy, hz);
    case "cone":
      return cone(hx, hy, hz);
    case "sphere":
      return sphere(hx, hy, hz);
    case "room_shell":
      return roomShell(hx, hy, hz, params);
    case "stairs":
      return stairs(hx, hy, hz, params);
    default:
      throw new Error(`unknown primitive shape '${shape}'`);
  }
}

/**
 * three.js geometry for a primitive. Spheres keep shared vertices (smooth normals); every other shape
 * is flat-shaded (non-indexed) so box edges and cylinder caps stay crisp.
 */
export function primitiveGeometry(
  shape: Shape,
  dims: readonly [number, number, number],
  params: Readonly<Record<string, unknown>> | null | undefined = null,
): THREE.BufferGeometry {
  let mesh: Mesh;
  try {
    mesh = primitiveMesh(shape, dims, params);
  } catch {
    mesh = primitiveMesh("box", dims.map((v) => (Number.isFinite(v) && v > 0 ? v : 1)), null);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(mesh.verts.flat(), 3));
  g.setIndex(mesh.tris.flat());
  if (shape === "sphere") {
    g.computeVertexNormals();
    return g;
  }
  const flat = g.toNonIndexed();
  g.dispose();
  flat.computeVertexNormals();
  return flat;
}
