/**
 * Camera module — line-for-line port of backend/app/scene/camera.py (ADR-012, FR-PAS-08).
 *
 * Sampling rule (docs/05 §4.4): frame i is sampled at t = i / fps, i = 0 .. round(duration·fps).
 * Within a segment [k, k+1], u = (t − t_k)/(t_{k+1} − t_k) and s = ease(u), where ease is the identity
 * for `linear` and smoothstep 3u² − 2u³ for `ease_in_out` (taken from keyframe k).
 * position and look_at are lerped with s; focal length is lerped in 1/f with s; roll is lerped with s.
 */
import type {
  CameraKeyframe,
  Interp,
  Preset,
  Scene,
  SceneObject,
  Shot,
} from "../scene/types";
import { movingIds, sampleTimes, worldAabbAt } from "../scene/motion";
import { localExtent } from "../scene/scatter";
import * as mu from "./math";

export const CAMERA_MODULE_VERSION = "cam-2";
export const MIN_CAMERA_CLEARANCE = 0.3; // meters above the floor
export const FRAME_FILL = 0.6; // fraction of the frame the subject spans at the nominal distance
export const PATH_STEP_S = 0.5; // moving focus target: path sampling for preset framing
export const FRAME_AREA = 0.15; // minimum fraction of the frame area a thin subject covers at the nominal distance

/** Minimal keyframe shape accepted by the sampler (generated or resolved keyframes). */
export interface KeyframeLike {
  t: number;
  position: readonly number[];
  look_at: readonly number[];
  focal_length_mm: number;
  roll_deg: number;
  interp: Interp | string;
}

export interface FrameSample {
  frame: number;
  t: number;
  position: number[];
  look_at: number[];
  focal_length_mm: number;
  roll_deg: number;
}

export function frameCount(durationS: number, fps: number): number {
  return mu.pyRoundInt(durationS * fps) + 1;
}

export function ease(u: number, interp: string): number {
  if (interp === "linear") {
    return u;
  }
  return u * u * (3.0 - 2.0 * u);
}

/** Camera (position, look_at, focal_mm, roll_deg) at time t (clamped to the shot). */
export function sampleAt(
  keyframes: readonly KeyframeLike[],
  t: number,
): [mu.V3, mu.V3, number, number] {
  const first = keyframes[0];
  const last = keyframes[keyframes.length - 1];
  if (first === undefined || last === undefined) {
    throw new Error("a shot needs at least one keyframe");
  }
  if (t <= first.t) {
    const k = first;
    return [mu.v3(k.position), mu.v3(k.look_at), k.focal_length_mm, k.roll_deg];
  }
  if (t >= last.t) {
    const k = last;
    return [mu.v3(k.position), mu.v3(k.look_at), k.focal_length_mm, k.roll_deg];
  }
  let idx = 0;
  for (let i = 0; i < keyframes.length - 1; i++) {
    const ki = keyframes[i]!;
    const kn = keyframes[i + 1]!;
    if (ki.t <= t && t <= kn.t) {
      idx = i;
      break;
    }
  }
  const a = keyframes[idx]!;
  const b = keyframes[idx + 1]!;
  const span = b.t - a.t;
  const u = span <= 1e-12 ? 0.0 : (t - a.t) / span;
  const s = ease(u, a.interp);
  const pos = mu.lerp3(mu.v3(a.position), mu.v3(b.position), s);
  const look = mu.lerp3(mu.v3(a.look_at), mu.v3(b.look_at), s);
  const focal =
    1.0 / mu.lerp(1.0 / a.focal_length_mm, 1.0 / b.focal_length_mm, s);
  const roll = mu.lerp(a.roll_deg, b.roll_deg, s);
  return [pos, look, focal, roll];
}

export function sampleShot(
  shot: { duration_s: number; keyframes: readonly KeyframeLike[] },
  fps: number,
): FrameSample[] {
  const out: FrameSample[] = [];
  const n = frameCount(shot.duration_s, fps);
  for (let i = 0; i < n; i++) {
    const t = Math.min(i / fps, shot.duration_s);
    const [pos, look, focal, roll] = sampleAt(shot.keyframes, t);
    out.push({
      frame: i,
      t,
      position: [...pos],
      look_at: [...look],
      focal_length_mm: focal,
      roll_deg: roll,
    });
  }
  return out;
}

export function cameraMatrix(
  sample: Pick<FrameSample, "position" | "look_at" | "roll_deg">,
): mu.Mat4 {
  return mu.lookAtMatrix(sample.position, sample.look_at, sample.roll_deg);
}

// ---------------------------------------------------------------- object transforms
type ObjectLike = Pick<
  SceneObject,
  "id" | "position" | "rotation_deg" | "scale" | "dimensions" | "parent_id"
> &
  Partial<Pick<SceneObject, "scatter" | "support" | "layer">>;
interface SceneLike {
  objects: readonly ObjectLike[];
}

function findObject(scene: SceneLike, id: string): ObjectLike | undefined {
  return scene.objects.find((o) => o.id === id);
}

export function objectWorldMatrix(scene: SceneLike, obj: ObjectLike): mu.Mat4 {
  const local = mu.composeTrs(obj.position, obj.rotation_deg, obj.scale);
  if (obj.parent_id) {
    const parent = findObject(scene, obj.parent_id);
    if (parent !== undefined) {
      return mu.matmul(objectWorldMatrix(scene, parent), local);
    }
  }
  return local;
}

/** World AABB of the object's (rotated, scaled) bounding box; a scatter group's whole region. */
export function objectWorldAabb(
  scene: SceneLike,
  obj: ObjectLike,
): [mu.V3, mu.V3] {
  const m = objectWorldMatrix(scene, obj);
  const ext = localExtent({
    dimensions: obj.dimensions,
    scatter: obj.scatter ?? null,
    support: obj.support ?? "grounded",
  });
  const hx = ext[0] / 2.0;
  const hy = ext[1] / 2.0;
  const hz = ext[2] / 2.0;
  const xs: number[] = [];
  const ys: number[] = [];
  const zs: number[] = [];
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      for (const sz of [-1, 1]) {
        const p = mu.transformPoint(m, [sx * hx, sy * hy, sz * hz]);
        xs.push(p[0]);
        ys.push(p[1]);
        zs.push(p[2]);
      }
    }
  }
  return [
    [Math.min(...xs), Math.min(...ys), Math.min(...zs)],
    [Math.max(...xs), Math.max(...ys), Math.max(...zs)],
  ];
}

export function objectWorldCenter(scene: SceneLike, obj: ObjectLike): mu.V3 {
  return mu.transformPoint(objectWorldMatrix(scene, obj), [0.0, 0.0, 0.0]);
}

// ---------------------------------------------------------------- presets
function p(
  params: Readonly<Record<string, number>> | null | undefined,
  key: string,
  dflt: number,
): number {
  if (params && key in params) {
    return Number(params[key]);
  }
  return dflt;
}

function kf(
  t: number,
  pos: mu.V3,
  look: mu.V3,
  focal: number,
  interp: Interp = "ease_in_out",
): CameraKeyframe {
  const r = pos.map((c) => mu.pyRound(c, 4)) as mu.V3;
  return {
    t: mu.pyRound(t, 6),
    position: r,
    look_at: look.map((c) => mu.pyRound(c, 4)) as mu.V3,
    focal_length_mm: mu.pyRound(focal, 4),
    roll_deg: 0.0,
    interp,
  };
}

type PresetScene = Pick<Scene, "objects" | "environment" | "render">;

/**
 * Deterministic keyframes for a preset framed around the focus target.
 * Params (all optional): distance, height, degrees, azimuth_deg, focal_length_mm, rise, distance_side.
 */
/** Nominal framing distance cap: 120 m, more for big subjects, none for a backdrop (a planet). */
function maxFramingDistance(obj: ObjectLike, dims: mu.V3): number {
  if (obj.layer === "backdrop") return Infinity;
  return Math.max(120.0, 2.0 * Math.max(dims[0], dims[1], dims[2]));
}

export function presetKeyframes(
  scene: PresetScene,
  preset: Preset,
  focusTarget: string,
  durationS: number,
  params: Readonly<Record<string, number>> | null = null,
  motionShot: Pick<Shot, "duration_s" | "object_motion"> | null = null,
): CameraKeyframe[] {
  const obj = findObject(scene, focusTarget);
  if (obj === undefined) {
    throw new Error(`focus target '${focusTarget}' does not exist`);
  }
  let [lo, hi] = objectWorldAabb(scene, obj);
  if (motionShot && movingIds(scene, motionShot).has(focusTarget)) {
    // a moving focus target: frame its whole path
    const boxes = sampleTimes(motionShot, PATH_STEP_S).map((t) => worldAabbAt(scene, motionShot, obj, t));
    lo = [0, 1, 2].map((k) => Math.min(...boxes.map((bx) => bx[0][k] as number))) as mu.V3;
    hi = [0, 1, 2].map((k) => Math.max(...boxes.map((bx) => bx[1][k] as number))) as mu.V3;
  }
  const c: mu.V3 = [
    (lo[0] + hi[0]) / 2,
    (lo[1] + hi[1]) / 2,
    (lo[2] + hi[2]) / 2,
  ];
  const dims: mu.V3 = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
  const floor = scene.environment.floor_y;
  const [w, h] = scene.render.resolution;
  const focal = p(params, "focal_length_mm", 35.0);
  const az = mu.radians(p(params, "azimuth_deg", 0.0));
  // Framing: the subject's extent perpendicular to the view fills FRAME_FILL of the frame
  // height or width (whichever needs more distance), measured at its near face.
  const tanV = Math.tan(mu.radians(mu.vfovDeg(focal, w / h)) / 2.0);
  const tanH = Math.tan(mu.radians(mu.hfovDeg(focal)) / 2.0);
  const widthPerp =
    Math.abs(dims[0] * Math.cos(az)) + Math.abs(dims[2] * Math.sin(az));
  const depthAlong =
    Math.abs(dims[0] * Math.sin(az)) + Math.abs(dims[2] * Math.cos(az));
  const fit = Math.max(
    dims[1] / (2.0 * FRAME_FILL * tanV),
    widthPerp / (2.0 * FRAME_FILL * tanH),
  );
  // ...but thin subjects (lamp posts, people) are brought closer until they cover FRAME_AREA of the
  // frame, as long as at least 75% of their extent stays in view (docs/08 framing rule).
  const byArea = Math.sqrt(
    (dims[1] * widthPerp) / (4.0 * tanV * tanH * FRAME_AREA),
  );
  const nearFace = Math.max(Math.min(fit, byArea), 0.45 * fit);
  const defaultDist = Math.min(
    Math.max(nearFace, 0.5) + depthAlong / 2.0,
    maxFramingDistance(obj, dims),
  );
  const dist = p(params, "distance", defaultDist);
  const eyeDefault = Math.max(c[1] + 0.15 * dims[1] + 0.12 * dist, floor + 0.5);
  let eye = p(params, "height", eyeDefault);
  eye = Math.max(eye, floor + MIN_CAMERA_CLEARANCE);
  const back: mu.V3 = [Math.sin(az), 0.0, Math.cos(az)]; // from target toward camera
  const right: mu.V3 = [Math.cos(az), 0.0, -Math.sin(az)];
  const look = c;

  const atPos = (d: number, side = 0.0, y: number | null = null): mu.V3 => {
    const q = mu.add(mu.add(c, mu.mul(back, d)), mu.mul(right, side));
    return [
      q[0],
      y === null ? eye : Math.max(y, floor + MIN_CAMERA_CLEARANCE),
      q[2],
    ];
  };

  const T = durationS;
  if (preset === "static" || preset === "custom") {
    const p0 = atPos(dist);
    return [kf(0, p0, look, focal), kf(T, p0, look, focal)];
  }
  if (preset === "dolly_in") {
    return [
      kf(0, atPos(dist * 1.3), look, focal),
      kf(T, atPos(dist * 0.8), look, focal),
    ];
  }
  if (preset === "dolly_out") {
    return [
      kf(0, atPos(dist * 0.8), look, focal),
      kf(T, atPos(dist * 1.3), look, focal),
    ];
  }
  if (preset === "orbit") {
    const deg = p(params, "degrees", 90.0);
    const n = Math.max(2, Math.ceil(Math.abs(deg) / 10.0));
    const kfs: CameraKeyframe[] = [];
    for (let i = 0; i < n + 1; i++) {
      const a = az + mu.radians(-deg / 2 + (deg * i) / n);
      const q: mu.V3 = [
        c[0] + Math.sin(a) * dist,
        eye,
        c[2] + Math.cos(a) * dist,
      ];
      kfs.push(kf((T * i) / n, q, look, focal, "linear"));
    }
    return kfs;
  }
  if (preset === "pan") {
    const deg = p(params, "degrees", 30.0);
    const p0 = atPos(dist);
    const kfs: CameraKeyframe[] = [];
    const fracs = [-0.5, 0.5];
    for (let i = 0; i < fracs.length; i++) {
      const a = mu.radians(deg * fracs[i]!);
      const d = mu.sub(c, p0);
      // rotate the view direction about +Y
      const rd: mu.V3 = [
        d[0] * Math.cos(a) + d[2] * Math.sin(a),
        d[1],
        -d[0] * Math.sin(a) + d[2] * Math.cos(a),
      ];
      kfs.push(kf(T * i, p0, mu.add(p0, rd), focal));
    }
    return kfs;
  }
  if (preset === "tilt") {
    const deg = p(params, "degrees", 20.0);
    const p0 = atPos(dist);
    const span = Math.tan(mu.radians(deg / 2)) * mu.norm(mu.sub(c, p0));
    return [
      kf(0, p0, [c[0], c[1] - span, c[2]], focal),
      kf(T, p0, [c[0], c[1] + span, c[2]], focal),
    ];
  }
  if (preset === "truck") {
    const side = p(params, "distance_side", Math.max(2.0, dist * 0.6));
    return [
      kf(
        0,
        atPos(dist, -side / 2),
        mu.add(look, mu.mul(right, -side / 2)),
        focal,
      ),
      kf(
        T,
        atPos(dist, side / 2),
        mu.add(look, mu.mul(right, side / 2)),
        focal,
      ),
    ];
  }
  if (preset === "crane") {
    const rise = p(params, "rise", Math.max(2.0, dims[1]));
    return [
      kf(0, atPos(dist, 0, eye), look, focal),
      kf(T, atPos(dist, 0, eye + rise), look, focal),
    ];
  }
  if (preset === "flythrough") {
    return [
      kf(0, atPos(dist * 1.6, -dist * 0.6), look, focal, "linear"),
      kf(T / 2, atPos(dist * 1.0, dist * 0.2), look, focal, "linear"),
      kf(T, atPos(dist * 0.7, dist * 0.9), look, focal, "linear"),
    ];
  }
  throw new Error(`unknown preset '${String(preset)}'`);
}

/** Keyframes of a shot, applying the preset if requested (used by local/offline edits). */
export function shotKeyframesForPreset(
  scene: PresetScene,
  shot: Shot,
  preset: Preset,
  params: Record<string, number> | null,
): CameraKeyframe[] {
  return presetKeyframes(
    scene,
    preset,
    shot.focus_target,
    shot.duration_s,
    params,
    shot,
  );
}
