/**
 * Backdrop layer in the viewer: the same per-shot homothety as backend/app/scene/backdrop.py
 * (M' = T(C)·S(f)·T(−C)·M about the centroid C of the shot's camera keyframes), so planets and
 * skylines thousands of kilometres away show behind the scene at their on-screen size.
 *
 * Viewer approximation: the scene far distance F is the farthest scene-layer box corner (and the
 * ground) from C, not the pass worker's per-frame frustum depth. Placement order and on-screen size
 * are the same; the exact depth of a backdrop can differ a little from the passes.
 */
import { objectWorldAabb } from "../camera/camera";
import * as mu from "../camera/math";
import type { Scene, Shot } from "./types";

export const BACKDROP_NEAR = 1.2;
export const BACKDROP_SPAN = 0.6;

function centroid(shot: Shot): mu.V3 {
  const n = shot.keyframes.length;
  let x = 0;
  let y = 0;
  let z = 0;
  for (const k of shot.keyframes) {
    x += k.position[0];
    y += k.position[1];
    z += k.position[2];
  }
  return [x / n, y / n, z / n];
}

export function homothety(c: mu.V3, f: number): mu.Mat4 {
  return [
    [f, 0, 0, c[0] * (1 - f)],
    [0, f, 0, c[1] * (1 - f)],
    [0, 0, f, c[2] * (1 - f)],
    [0, 0, 0, 1],
  ];
}

/** Farthest scene-layer point (box corners, ground corners) from the shot's keyframe centroid. */
export function sceneFar(scene: Scene, shot: Shot): number {
  const c = centroid(shot);
  let far = 10;
  const corner = (p: mu.V3) => {
    far = Math.max(far, mu.norm(mu.sub(p, c)));
  };
  for (const o of scene.objects) {
    if (!o.visible || o.layer === "backdrop") continue;
    const [lo, hi] = objectWorldAabb(scene, o);
    for (const x of [lo[0], hi[0]]) for (const y of [lo[1], hi[1]]) for (const z of [lo[2], hi[2]]) corner([x, y, z]);
  }
  const env = scene.environment;
  if (env.ground.kind === "plane") {
    const [gw, gd] = env.ground.size;
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) corner([(sx * gw) / 2, env.floor_y, (sz * gd) / 2]);
  }
  return far * 1.05;
}

/** Map of backdrop object id → homothety to left-multiply its world matrix (empty: no backdrops). */
export function backdropTransforms(scene: Scene, shot: Shot | null | undefined): Map<string, mu.Mat4> {
  const out = new Map<string, mu.Mat4>();
  if (!shot || !scene.objects.some((o) => o.layer === "backdrop" && o.visible)) return out;
  const c = centroid(shot);
  const items: [number, string][] = [];
  for (const o of [...scene.objects].sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))) {
    if (o.layer !== "backdrop" || !o.visible) continue;
    const [lo, hi] = objectWorldAabb(scene, o);
    const center: mu.V3 = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
    const r = 0.5 * mu.norm(mu.sub(hi, lo));
    const near = mu.norm(mu.sub(center, c)) - r;
    if (near <= 1e-6 * Math.max(r, 1)) continue; // camera inside it: true size
    items.push([near, o.id]);
  }
  if (items.length === 0) return out;
  const far = sceneFar(scene, shot);
  const logs = items.map(([n]) => Math.log(n));
  const loL = Math.min(...logs);
  const hiL = Math.max(...logs);
  items.forEach(([near, id], i) => {
    const u = hiL - loL < 1e-12 ? 0 : ((logs[i] ?? loL) - loL) / (hiL - loL);
    out.set(id, homothety(c, (far * (BACKDROP_NEAR + BACKDROP_SPAN * u)) / near));
  });
  return out;
}
