/**
 * Scatter groups: deterministic instance placement, mirrored line for line from
 * backend/app/scene/scatter.py (same mulberry32 stream, seven draws per instance: position ×3,
 * scale, rotation ×3). Results match the Blender passes to floating-point noise (Math.cos/sin/pow
 * may differ from CPython's libm in the last bit).
 *
 * Instance matrices are in the object's local frame: world = objectWorldMatrix · instance · mesh.
 */
import * as mu from "../camera/math";
import type { SceneObject } from "./types";

type ScatterObject = Pick<SceneObject, "dimensions" | "scatter" | "support">;

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1) >>> 0;
    t = ((t + Math.imul(t ^ (t >>> 7), t | 61)) >>> 0) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function instanceHalf(obj: ScatterObject): mu.V3 {
  const sc = obj.scatter!;
  const smax = 1 + sc.scale_jitter;
  const [dx, dy, dz] = obj.dimensions;
  if (sc.rotation_jitter_deg <= 0)
    return [(dx * smax) / 2, (dy * smax) / 2, (dz * smax) / 2];
  if (obj.support === "grounded") {
    const r = (Math.hypot(dx, dz) * smax) / 2;
    return [r, (dy * smax) / 2, r];
  }
  const r = (Math.sqrt(dx * dx + dy * dy + dz * dz) * smax) / 2;
  return [r, r, r];
}

/** Full local size of the object's bounding box: `dimensions`, or the whole group for a scatter. */
export function localExtent(obj: ScatterObject): mu.V3 {
  if (!obj.scatter)
    return [obj.dimensions[0], obj.dimensions[1], obj.dimensions[2]];
  const h = instanceHalf(obj);
  const rs = obj.scatter.region_size;
  if (obj.support === "grounded")
    return [rs[0] + 2 * h[0], 2 * h[1], rs[2] + 2 * h[2]];
  return [rs[0] + 2 * h[0], rs[1] + 2 * h[1], rs[2] + 2 * h[2]];
}

/** Per-instance local matrices (T · R · S), in instance order. */
export function instanceMatrices(obj: ScatterObject): mu.Mat4[] {
  if (!obj.scatter) return [mu.composeTrs([0, 0, 0], [0, 0, 0], [1, 1, 1])];
  const sc = obj.scatter;
  const rnd = mulberry32(sc.seed);
  const [rx, ry, rz] = sc.region_size;
  const grounded = obj.support === "grounded";
  const h = obj.dimensions[1];
  const hmax = h * (1 + sc.scale_jitter);
  const inner = sc.inner_ratio;
  const out: mu.Mat4[] = [];
  for (let i = 0; i < sc.count; i++) {
    const u1 = rnd();
    const u2 = rnd();
    const u3 = rnd();
    let off: mu.V3;
    if (sc.region === "box") {
      off = [(u1 - 0.5) * rx, (u2 - 0.5) * ry, (u3 - 0.5) * rz];
    } else if (sc.region === "ring") {
      const a = 2 * Math.PI * u1;
      const r = Math.sqrt(inner * inner + (1 - inner * inner) * u2);
      off = [
        (Math.cos(a) * r * rx) / 2,
        (u3 - 0.5) * ry,
        (Math.sin(a) * r * rz) / 2,
      ];
    } else {
      const cz = 2 * u1 - 1;
      const phi = 2 * Math.PI * u2;
      const sxy = Math.sqrt(Math.max(0, 1 - cz * cz));
      const i3 = inner * inner * inner;
      const r = Math.pow(i3 + (1 - i3) * u3, 1 / 3);
      off = [
        (sxy * Math.cos(phi) * r * rx) / 2,
        (cz * r * ry) / 2,
        (sxy * Math.sin(phi) * r * rz) / 2,
      ];
    }
    const s = 1 + sc.scale_jitter * (2 * rnd() - 1);
    const j = sc.rotation_jitter_deg;
    let rot: mu.V3 = [
      j * (2 * rnd() - 1),
      j * (2 * rnd() - 1),
      j * (2 * rnd() - 1),
    ];
    if (grounded) {
      off = [off[0], -hmax / 2 + (h * s) / 2, off[2]];
      rot = [0, rot[1], 0];
    }
    out.push(mu.composeTrs(off, rot, [s, s, s]));
  }
  return out;
}
