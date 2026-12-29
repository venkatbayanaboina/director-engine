/**
 * Canonical transform math — line-for-line port of backend/app/scene/mathutil.py (docs/05 §2).
 *
 * Matrices are 4×4, row-major nested arrays, column-vector convention: p_world = M · p_local.
 * Golden-tested against backend/tests/golden/camera_vectors.json (FR-PAS-08). Do not "improve"
 * the arithmetic order here without changing the Python reference in the same way.
 */

export type Mat4 = number[][];
export type V3 = [number, number, number];

export const SENSOR_WIDTH_MM = 36.0;

/** CPython: radians(x) = x * (pi / 180), degrees(x) = x * (180 / pi). */
const DEG_TO_RAD = Math.PI / 180.0;
const RAD_TO_DEG = 180.0 / Math.PI;

export function radians(x: number): number {
  return x * DEG_TO_RAD;
}

export function degrees(x: number): number {
  return x * RAD_TO_DEG;
}

/**
 * Python 3.12 `sum()` over floats (Neumaier compensated summation, start = 0).
 * Used wherever the Python reference calls `sum(...)`, so results match bit-for-bit where possible.
 */
export function pySum(values: readonly number[]): number {
  let f = 0.0;
  let c = 0.0;
  for (const x of values) {
    const t = f + x;
    if (Math.abs(f) >= Math.abs(x)) {
      c += f - t + x;
    } else {
      c += x - t + f;
    }
    f = t;
  }
  if (c !== 0 && Number.isFinite(c)) {
    f += c;
  }
  return f;
}

/**
 * Python's round(x, ndigits) for finite floats: rounds the exact binary value to the nearest decimal
 * with ties to even. A tie at `ndigits` digits is only possible when x · 2^(ndigits+1) is an odd integer.
 */
export function pyRound(x: number, ndigits: number): number {
  if (!Number.isFinite(x)) return x;
  const probe = x * 2 ** (ndigits + 1);
  if (Number.isInteger(probe) && Math.abs(probe) % 2 === 1) {
    // exact tie: x·10^d = n + 0.5 exactly; choose the even neighbour
    const scaled = x * 10 ** ndigits; // exact for these values (dyadic, small)
    const lo = Math.floor(scaled);
    const n = lo % 2 === 0 ? lo : lo + 1;
    return n / 10 ** ndigits;
  }
  const r = Number(x.toFixed(ndigits)); // toFixed rounds the exact value; no tie here
  return r === 0 ? (x < 0 || Object.is(x, -0) ? -0 : 0) : r;
}

/** Python's round(x) → int (ties to even). */
export function pyRoundInt(x: number): number {
  const f = Math.floor(x);
  const diff = x - f;
  if (diff > 0.5) return f + 1;
  if (diff < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

export function v3(a: readonly number[]): V3 {
  return [Number(a[0]), Number(a[1]), Number(a[2])];
}

export function add(a: V3, b: V3): V3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function sub(a: V3, b: V3): V3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function mul(a: V3, s: number): V3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function dot(a: V3, b: V3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function cross(a: V3, b: V3): V3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

export function norm(a: V3): number {
  return Math.sqrt(dot(a, a));
}

export function normalize(a: V3): V3 {
  const n = norm(a);
  if (n < 1e-12) {
    throw new Error("cannot normalize a zero vector");
  }
  return [a[0] / n, a[1] / n, a[2] / n];
}

export function lerp(a: number, b: number, u: number): number {
  return a + (b - a) * u;
}

export function lerp3(a: V3, b: V3, u: number): V3 {
  return [lerp(a[0], b[0], u), lerp(a[1], b[1], u), lerp(a[2], b[2], u)];
}

export function identity(): Mat4 {
  const m: Mat4 = [];
  for (let i = 0; i < 4; i++) {
    const row: number[] = [];
    for (let j = 0; j < 4; j++) row.push(i === j ? 1.0 : 0.0);
    m.push(row);
  }
  return m;
}

/** Element accessor that satisfies noUncheckedIndexedAccess for fixed 4×4 matrices. */
export function at(m: Mat4, i: number, j: number): number {
  return (m[i] as number[])[j] as number;
}

export function matmul(a: Mat4, b: Mat4): Mat4 {
  const out: Mat4 = [];
  for (let i = 0; i < 4; i++) {
    const row: number[] = [];
    for (let j = 0; j < 4; j++) {
      const terms: number[] = [];
      for (let k = 0; k < 4; k++) terms.push(at(a, i, k) * at(b, k, j));
      row.push(pySum(terms));
    }
    out.push(row);
  }
  return out;
}

export function transformPoint(m: Mat4, p: V3): V3 {
  const x = at(m, 0, 0) * p[0] + at(m, 0, 1) * p[1] + at(m, 0, 2) * p[2] + at(m, 0, 3);
  const y = at(m, 1, 0) * p[0] + at(m, 1, 1) * p[1] + at(m, 1, 2) * p[2] + at(m, 1, 3);
  const z = at(m, 2, 0) * p[0] + at(m, 2, 1) * p[1] + at(m, 2, 2) * p[2] + at(m, 2, 3);
  return [x, y, z];
}

/** R = Rz · Ry · Rx (X applied first, about fixed parent axes). */
export function rotationMatrixDeg(rotDeg: readonly number[]): Mat4 {
  const rx = radians(Number(rotDeg[0]));
  const ry = radians(Number(rotDeg[1]));
  const rz = radians(Number(rotDeg[2]));
  const cx = Math.cos(rx);
  const sx = Math.sin(rx);
  const cy = Math.cos(ry);
  const sy = Math.sin(ry);
  const cz = Math.cos(rz);
  const sz = Math.sin(rz);
  const mx: Mat4 = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, cx, -sx, 0.0],
    [0.0, sx, cx, 0.0],
    [0.0, 0.0, 0.0, 1.0],
  ];
  const my: Mat4 = [
    [cy, 0.0, sy, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [-sy, 0.0, cy, 0.0],
    [0.0, 0.0, 0.0, 1.0],
  ];
  const mz: Mat4 = [
    [cz, -sz, 0.0, 0.0],
    [sz, cz, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
  ];
  return matmul(mz, matmul(my, mx));
}

/**
 * World (or parent-relative) matrix = T · (Rz·Ry·Rx) · S.
 * The primitive's mesh is built at `dimensions` size centered on its bounding-box center,
 * so `scale` is only the extra multiplier from the scene graph.
 */
export function composeTrs(
  position: readonly number[],
  rotationDeg: readonly number[],
  scale: readonly number[],
): Mat4 {
  const r = rotationMatrixDeg(rotationDeg);
  const s = [Number(scale[0]), Number(scale[1]), Number(scale[2])] as V3;
  return [
    [at(r, 0, 0) * s[0], at(r, 0, 1) * s[1], at(r, 0, 2) * s[2], Number(position[0])],
    [at(r, 1, 0) * s[0], at(r, 1, 1) * s[1], at(r, 1, 2) * s[2], Number(position[1])],
    [at(r, 2, 0) * s[0], at(r, 2, 1) * s[1], at(r, 2, 2) * s[2], Number(position[2])],
    [0.0, 0.0, 0.0, 1.0],
  ];
}

/**
 * Camera-to-world matrix. Camera looks along local −Z, local +Y is up (glTF).
 * World up is +Y; when looking (almost) straight up/down, world up falls back to −Z.
 * Positive roll turns the image counter-clockwise as seen by the viewer.
 */
export function lookAtMatrix(position: readonly number[], lookAt: readonly number[], rollDeg = 0.0): Mat4 {
  const p = v3(position);
  const fwd = normalize(sub(v3(lookAt), p));
  let upW: V3 = [0.0, 1.0, 0.0];
  if (norm(cross(fwd, upW)) < 1e-6) {
    upW = [0.0, 0.0, -1.0];
  }
  let right = normalize(cross(fwd, upW));
  let up = cross(right, fwd);
  if (rollDeg) {
    const a = radians(rollDeg);
    const ca = Math.cos(a);
    const sa = Math.sin(a);
    const newRight = add(mul(right, ca), mul(up, sa));
    const newUp = add(mul(up, ca), mul(right, -sa));
    right = newRight;
    up = newUp;
  }
  const z = mul(fwd, -1.0);
  return [
    [right[0], up[0], z[0], p[0]],
    [right[1], up[1], z[1], p[1]],
    [right[2], up[2], z[2], p[2]],
    [0.0, 0.0, 0.0, 1.0],
  ];
}

/** Inverse of a rotation+translation matrix (camera-to-world → world-to-camera). */
export function invertRigid(m: Mat4): Mat4 {
  const rT: number[][] = [];
  for (let i = 0; i < 3; i++) {
    const row: number[] = [];
    for (let j = 0; j < 3; j++) row.push(at(m, j, i));
    rT.push(row);
  }
  const t: V3 = [at(m, 0, 3), at(m, 1, 3), at(m, 2, 3)];
  const ti: number[] = [];
  for (let i = 0; i < 3; i++) {
    const terms: number[] = [];
    for (let k = 0; k < 3; k++) terms.push(at(rT, i, k) * t[k]!);
    ti.push(-pySum(terms));
  }
  return [
    [at(rT, 0, 0), at(rT, 0, 1), at(rT, 0, 2), ti[0]!],
    [at(rT, 1, 0), at(rT, 1, 1), at(rT, 1, 2), ti[1]!],
    [at(rT, 2, 0), at(rT, 2, 1), at(rT, 2, 2), ti[2]!],
    [0.0, 0.0, 0.0, 1.0],
  ];
}

// ---------------------------------------------------------------- lens
export function hfovDeg(focalMm: number): number {
  return degrees(2.0 * Math.atan(SENSOR_WIDTH_MM / (2.0 * focalMm)));
}

/** three.js PerspectiveCamera.fov (vertical), horizontal sensor fit, 36 mm wide. */
export function vfovDeg(focalMm: number, aspect: number): number {
  return degrees(2.0 * Math.atan(SENSOR_WIDTH_MM / aspect / (2.0 * focalMm)));
}

/** Inverse of hfovDeg: focal length (mm) giving the horizontal field of view. */
export function focalFromHfovDeg(hfov: number): number {
  return SENSOR_WIDTH_MM / (2.0 * Math.tan(radians(hfov) / 2.0));
}

export interface Intrinsics {
  fx: number;
  fy: number;
  cx: number;
  cy: number;
}

/** Pinhole intrinsics in pixels. Square pixels, principal point at the image center. */
export function intrinsics(focalMm: number, width: number, height: number): Intrinsics {
  const fx = (focalMm * width) / SENSOR_WIDTH_MM;
  return { fx, fy: fx, cx: width / 2.0, cy: height / 2.0 };
}

/**
 * World point → [u, v, depth]. u right, v down, origin at the top-left pixel corner.
 * depth is the distance along the viewing axis (positive in front of the camera).
 */
export function project(
  c2w: Mat4,
  focalMm: number,
  width: number,
  height: number,
  point: readonly number[],
): [number, number, number] {
  const w2c = invertRigid(c2w);
  const [xc, yc, zc] = transformPoint(w2c, v3(point));
  const depth = -zc;
  const k = intrinsics(focalMm, width, height);
  if (depth <= 1e-9) {
    return [NaN, NaN, depth];
  }
  const u = k.cx + (k.fx * xc) / depth;
  const v = k.cy - (k.fy * yc) / depth;
  return [u, v, depth];
}
