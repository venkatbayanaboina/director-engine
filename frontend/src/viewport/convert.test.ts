import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { composeTrs, lookAtMatrix, rotationMatrixDeg, vfovDeg } from "../camera/math";
import { decomposeTrs, fromThree, toThree } from "./convert";

describe("three.js bridge", () => {
  it("toThree/fromThree round-trip row-major matrices", () => {
    const m = composeTrs([1, 2, 3], [10, 20, 30], [1, 2, 0.5]);
    const back = fromThree(toThree(m));
    back.forEach((row, i) => row.forEach((v, j) => expect(v).toBeCloseTo(m[i]![j]!, 12)));
  });

  it("three.js Euler order ZYX equals the canonical R = Rz·Ry·Rx", () => {
    const r = rotationMatrixDeg([10, 20, 30]);
    const d = THREE.MathUtils.degToRad;
    const t = new THREE.Matrix4().makeRotationFromEuler(new THREE.Euler(d(10), d(20), d(30), "ZYX"));
    const back = fromThree(t);
    back.forEach((row, i) => row.forEach((v, j) => expect(v).toBeCloseTo(r[i]![j]!, 12)));
  });

  it("decomposeTrs inverts composeTrs", () => {
    const src = { position: [1, -2, 3], rotation_deg: [-45, 35, 60], scale: [1.5, 0.5, 2] };
    const out = decomposeTrs(toThree(composeTrs(src.position, src.rotation_deg, src.scale)));
    out.position.forEach((v, i) => expect(v).toBeCloseTo(src.position[i]!, 9));
    out.rotation_deg.forEach((v, i) => expect(v).toBeCloseTo(src.rotation_deg[i]!, 9));
    out.scale.forEach((v, i) => expect(v).toBeCloseTo(src.scale[i]!, 9));
  });

  it("a three.js camera with the canonical matrix + vfov projects like project()", () => {
    const c2w = lookAtMatrix([0, 1.6, 12], [0.8, 0.9, -2], 0);
    const cam = new THREE.PerspectiveCamera(vfovDeg(35, 1280 / 720), 1280 / 720, 0.1, 100);
    cam.matrixAutoUpdate = false;
    toThree(c2w, cam.matrix);
    cam.updateMatrixWorld(true);
    cam.updateProjectionMatrix();
    const ndc = new THREE.Vector3(0.8, 0.7, -2).project(cam);
    const u = (ndc.x + 1) * 0.5 * 1280;
    const v = (1 - ndc.y) * 0.5 * 720;
    // golden: project(...) = (640.0, 377.69214121208995)
    expect(u).toBeCloseTo(640.0, 6);
    expect(v).toBeCloseTo(377.69214121208995, 6);
  });
});
