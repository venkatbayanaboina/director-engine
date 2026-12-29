/**
 * Bridges between the canonical row-major Mat4 (camera/math.ts) and three.js.
 * Objects and cameras get their matrix set directly (matrixAutoUpdate = false) — never via Euler props.
 */
import * as THREE from "three";
import { at, type Mat4 } from "../camera/math";

/** THREE.Matrix4.set() takes row-major arguments, matching our nested lists. */
export function toThree(m: Mat4, target = new THREE.Matrix4()): THREE.Matrix4 {
  return target.set(
    at(m, 0, 0), at(m, 0, 1), at(m, 0, 2), at(m, 0, 3),
    at(m, 1, 0), at(m, 1, 1), at(m, 1, 2), at(m, 1, 3),
    at(m, 2, 0), at(m, 2, 1), at(m, 2, 2), at(m, 2, 3),
    at(m, 3, 0), at(m, 3, 1), at(m, 3, 2), at(m, 3, 3),
  );
}

export function fromThree(m: THREE.Matrix4): Mat4 {
  const e = m.elements; // column-major
  const out: Mat4 = [];
  for (let i = 0; i < 4; i++) {
    out.push([e[i]!, e[i + 4]!, e[i + 8]!, e[i + 12]!]);
  }
  return out;
}

/** Apply a canonical matrix to a three.js object that does not auto-update its matrix. */
export function applyMatrix(obj: THREE.Object3D, m: Mat4): void {
  obj.matrixAutoUpdate = false;
  toThree(m, obj.matrix);
  obj.matrixWorldNeedsUpdate = true;
}

/**
 * Decompose a (parent-relative) matrix into scene-graph fields: position, rotation_deg with
 * R = Rz·Ry·Rx (three.js Euler order "ZYX" builds exactly Rz·Ry·Rx), and per-axis scale.
 * Used only to turn gizmo results back into patch values.
 */
export function decomposeTrs(m: THREE.Matrix4): {
  position: [number, number, number];
  rotation_deg: [number, number, number];
  scale: [number, number, number];
} {
  const p = new THREE.Vector3();
  const q = new THREE.Quaternion();
  const s = new THREE.Vector3();
  m.decompose(p, q, s);
  const e = new THREE.Euler().setFromQuaternion(q, "ZYX");
  const deg = THREE.MathUtils.radToDeg;
  return {
    position: [p.x, p.y, p.z],
    rotation_deg: [deg(e.x), deg(e.y), deg(e.z)],
    scale: [s.x, s.y, s.z],
  };
}
