/**
 * Moving objects — port of backend/app/scene/motion.py (schema 1.1 `Shot.object_motion`, mot-1).
 *
 * A track gives an object's LOCAL transform (relative to its parent) at shot times. Within [k, k+1],
 * u = (t − t_k)/(t_{k+1} − t_k), s = ease(u) with the interp of key k; position, rotation_deg (plain
 * numbers: 0 → 360 is one turn) and scale are lerped with s. Before the first / after the last key the
 * object holds that key; a key without rotation_deg / scale uses the object's own. Children move with
 * their parent, lights attached to a moving object keep their offset to it.
 */
import * as mu from "../camera/math";
import { localExtent } from "./scatter";
import type { Light, ObjectKeyframe, ObjectTrack, SceneObject, Shot } from "./types";

export const MOTION_VERSION = "mot-1";

type MotionObject = Pick<SceneObject, "id" | "position" | "rotation_deg" | "scale" | "dimensions" | "parent_id"> &
  Partial<Pick<SceneObject, "scatter" | "support">>;
interface MotionScene {
  objects: readonly MotionObject[];
}
type MotionShot = Pick<Shot, "duration_s" | "object_motion">;

function ease(u: number, interp: string): number {
  return interp === "linear" ? u : u * u * (3.0 - 2.0 * u);
}

function keyTrs(obj: MotionObject, k: ObjectKeyframe): [mu.V3, mu.V3, mu.V3] {
  return [mu.v3(k.position), mu.v3(k.rotation_deg ?? obj.rotation_deg), mu.v3(k.scale ?? obj.scale)];
}

export function trackOf(shot: MotionShot | null | undefined, objectId: string): ObjectTrack | undefined {
  return shot?.object_motion?.find((tr) => tr.object_id === objectId);
}

/** (position, rotation_deg, scale) in the parent's space at shot time t. */
export function sampleTrack(obj: MotionObject, track: ObjectTrack, t: number): [mu.V3, mu.V3, mu.V3] {
  const keys = track.keyframes;
  const first = keys[0];
  const last = keys[keys.length - 1];
  if (!first || !last) return [mu.v3(obj.position), mu.v3(obj.rotation_deg), mu.v3(obj.scale)];
  if (t <= first.t || keys.length === 1) return keyTrs(obj, first);
  if (t >= last.t) return keyTrs(obj, last);
  let idx = 0;
  for (let i = 0; i < keys.length - 1; i++) {
    if ((keys[i] as ObjectKeyframe).t <= t && t <= (keys[i + 1] as ObjectKeyframe).t) {
      idx = i;
      break;
    }
  }
  const a = keys[idx] as ObjectKeyframe;
  const b = keys[idx + 1] as ObjectKeyframe;
  const span = b.t - a.t;
  const u = span <= 1e-12 ? 0.0 : (t - a.t) / span;
  const s = ease(u, a.interp);
  const [pa, ra, sa] = keyTrs(obj, a);
  const [pb, rb, sb] = keyTrs(obj, b);
  return [mu.lerp3(pa, pb, s), mu.lerp3(ra, rb, s), mu.lerp3(sa, sb, s)];
}

export function localMatrix(obj: MotionObject, shot: MotionShot | null | undefined, t: number): mu.Mat4 {
  const track = trackOf(shot, obj.id);
  if (!track) return mu.composeTrs(obj.position, obj.rotation_deg, obj.scale);
  const [p, r, s] = sampleTrack(obj, track, t);
  return mu.composeTrs(p, r, s);
}

/** World matrix at shot time t (the rest pose without a shot or a track). */
export function worldMatrixAt(scene: MotionScene, shot: MotionShot | null | undefined, obj: MotionObject, t: number): mu.Mat4 {
  const m = localMatrix(obj, shot, t);
  if (obj.parent_id) {
    const parent = scene.objects.find((o) => o.id === obj.parent_id);
    if (parent) return mu.matmul(worldMatrixAt(scene, shot, parent, t), m);
  }
  return m;
}

/** Objects that move in the shot: tracked ones and every descendant of one. */
export function movingIds(scene: MotionScene, shot: MotionShot | null | undefined): Set<string> {
  const tracked = new Set((shot?.object_motion ?? []).map((tr) => tr.object_id));
  const out = new Set<string>();
  if (tracked.size === 0) return out;
  const parents = new Map(scene.objects.map((o) => [o.id, o.parent_id] as const));
  for (const id of parents.keys()) {
    let cur: string | null | undefined = id;
    for (let hops = 0; cur && hops <= parents.size; hops++) {
      if (tracked.has(cur)) {
        out.add(id);
        break;
      }
      cur = parents.get(cur);
    }
  }
  return out;
}

export function invertAffine(m: mu.Mat4): mu.Mat4 {
  const g = (i: number, j: number) => mu.at(m, i, j);
  const [a, b, c, d, e, f, gg, h, i] = [g(0, 0), g(0, 1), g(0, 2), g(1, 0), g(1, 1), g(1, 2), g(2, 0), g(2, 1), g(2, 2)];
  const co = [
    [e * i - f * h, -(b * i - c * h), b * f - c * e],
    [-(d * i - f * gg), a * i - c * gg, -(a * f - c * d)],
    [d * h - e * gg, -(a * h - b * gg), a * e - b * d],
  ];
  const det = a * (co[0]?.[0] ?? 0) + b * (co[1]?.[0] ?? 0) + c * (co[2]?.[0] ?? 0);
  if (Math.abs(det) < 1e-18) throw new Error("matrix is not invertible");
  const r = co.map((row) => row.map((v) => v / det));
  const t = [g(0, 3), g(1, 3), g(2, 3)];
  const out = r.map((row) => [row[0] ?? 0, row[1] ?? 0, row[2] ?? 0, -((row[0] ?? 0) * (t[0] ?? 0) + (row[1] ?? 0) * (t[1] ?? 0) + (row[2] ?? 0) * (t[2] ?? 0))]);
  out.push([0, 0, 0, 1]);
  return out;
}

/** (position, direction) of a light at time t: an attached light keeps its offset to its moving object. */
export function lightAt(
  scene: MotionScene,
  shot: MotionShot | null | undefined,
  light: Pick<Light, "attached_to" | "position" | "direction">,
  t: number,
  moving?: Set<string>,
): [number[] | null, number[] | null] {
  const ids = moving ?? movingIds(scene, shot);
  if (!light.attached_to || !ids.has(light.attached_to)) return [light.position, light.direction];
  const obj = scene.objects.find((o) => o.id === light.attached_to);
  if (!obj) return [light.position, light.direction];
  const delta = mu.matmul(worldMatrixAt(scene, shot, obj, t), invertAffine(worldMatrixAt(scene, null, obj, 0)));
  const pos = light.position ? [...mu.transformPoint(delta, mu.v3(light.position))] : null;
  let dir: number[] | null = null;
  if (light.direction) {
    const v = mu.v3(light.direction);
    const row = (k: number): number => mu.at(delta, k, 0) * v[0] + mu.at(delta, k, 1) * v[1] + mu.at(delta, k, 2) * v[2];
    dir = [...mu.normalize([row(0), row(1), row(2)])];
  }
  return [pos, dir];
}

/** World AABB of the bounding box (a group's region) at shot time t. */
export function worldAabbAt(scene: MotionScene, shot: MotionShot | null | undefined, obj: MotionObject, t: number): [mu.V3, mu.V3] {
  const m = worldMatrixAt(scene, shot, obj, t);
  const ext = localExtent({ dimensions: obj.dimensions, scatter: obj.scatter ?? null, support: obj.support ?? "grounded" });
  const lo: mu.V3 = [Infinity, Infinity, Infinity];
  const hi: mu.V3 = [-Infinity, -Infinity, -Infinity];
  for (const sx of [-1, 1])
    for (const sy of [-1, 1])
      for (const sz of [-1, 1]) {
        const p = mu.transformPoint(m, [(sx * ext[0]) / 2, (sy * ext[1]) / 2, (sz * ext[2]) / 2]);
        for (let k = 0; k < 3; k++) {
          lo[k] = Math.min(lo[k] as number, p[k] as number);
          hi[k] = Math.max(hi[k] as number, p[k] as number);
        }
      }
  return [lo, hi];
}

/** 0, step, 2·step, … and duration_s (as motion.sample_times). */
export function sampleTimes(shot: Pick<Shot, "duration_s">, stepS: number): number[] {
  const n = Math.max(1, Math.ceil(shot.duration_s / stepS - 1e-9));
  const out: number[] = [];
  for (let i = 0; i < n; i++) out.push(Math.min(shot.duration_s, i * stepS));
  out.push(shot.duration_s);
  return out;
}
