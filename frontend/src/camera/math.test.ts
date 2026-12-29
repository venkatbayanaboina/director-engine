import { describe, expect, it } from "vitest";
import { loadGolden, maxAbsDiff } from "../test/golden";
import * as mu from "./math";

interface Golden {
  version: string;
  tolerance: number;
  rotation: { rotation_deg: number[]; matrix: number[][] }[];
  compose_trs: { position: number[]; rotation_deg: number[]; scale: number[]; matrix: number[][] }[];
  look_at: { position: number[]; look_at: number[]; roll_deg: number; matrix: number[][] }[];
  lens: { focal_mm: number; aspect: number; vfov_deg: number; hfov_deg: number }[];
  projection: {
    position: number[];
    look_at: number[];
    roll_deg: number;
    focal_mm: number;
    width: number;
    height: number;
    point: number[];
    uvd: number[];
  }[];
}

const g = loadGolden<Golden>();
const tol = g.tolerance;

function expectClose(actual: unknown, expected: unknown, label: string): void {
  const d = maxAbsDiff(actual, expected);
  expect(d.diff, `${label}: worst diff at ${d.path}`).toBeLessThanOrEqual(tol);
}

describe("mathutil port (golden vectors)", () => {
  it("uses the cam-2 vectors with a 1e-6 tolerance", () => {
    expect(g.version).toBe("cam-2");
    expect(tol).toBeLessThanOrEqual(1e-6);
  });

  it.each(g.rotation.map((v, i) => [i, v] as const))("rotation_matrix_deg #%i", (_i, v) => {
    expectClose(mu.rotationMatrixDeg(v.rotation_deg), v.matrix, `R(${v.rotation_deg.join(",")})`);
  });

  it.each(g.compose_trs.map((v, i) => [i, v] as const))("compose_trs #%i", (_i, v) => {
    expectClose(mu.composeTrs(v.position, v.rotation_deg, v.scale), v.matrix, "TRS");
  });

  it.each(g.look_at.map((v, i) => [i, v] as const))("look_at_matrix #%i (incl. straight-down fallback, roll)", (_i, v) => {
    expectClose(mu.lookAtMatrix(v.position, v.look_at, v.roll_deg), v.matrix, "look_at");
  });

  it.each(g.lens.map((v, i) => [i, v] as const))("lens #%i", (_i, v) => {
    expect(Math.abs(mu.vfovDeg(v.focal_mm, v.aspect) - v.vfov_deg)).toBeLessThanOrEqual(tol);
    expect(Math.abs(mu.hfovDeg(v.focal_mm) - v.hfov_deg)).toBeLessThanOrEqual(tol);
    expect(Math.abs(mu.focalFromHfovDeg(v.hfov_deg) - v.focal_mm)).toBeLessThanOrEqual(1e-9 * v.focal_mm + tol);
  });

  it.each(g.projection.map((v, i) => [i, v] as const))("project #%i", (_i, v) => {
    const c2w = mu.lookAtMatrix(v.position, v.look_at, v.roll_deg);
    expectClose(mu.project(c2w, v.focal_mm, v.width, v.height, v.point), v.uvd, "uvd");
  });

  it("invert_rigid inverts a camera matrix", () => {
    const m = mu.lookAtMatrix([5, 5, 5], [0, 0, 0], 15);
    expectClose(mu.matmul(mu.invertRigid(m), m), mu.identity(), "inv·m");
  });

  it("intrinsics follow the 36 mm horizontal sensor", () => {
    expect(mu.intrinsics(36, 1280, 720)).toEqual({ fx: 1280, fy: 1280, cx: 640, cy: 360 });
  });
});

describe("Python rounding helpers", () => {
  it("round(x, n) matches CPython including ties to even", () => {
    expect(mu.pyRound(0.03125, 4)).toBe(0.0312); // exact tie → even
    expect(mu.pyRound(0.09375, 4)).toBe(0.0938);
    expect(mu.pyRound(-0.03125, 4)).toBe(-0.0312);
    expect(mu.pyRound(2.675, 2)).toBe(2.67); // 2.675 is really 2.67499999…
    expect(mu.pyRound(1.00005, 4)).toBe(1.0001); // 1.00005 is really 1.0000500000000001…
    expect(mu.pyRound(8.98333333, 4)).toBe(8.9833);
    expect(Object.is(mu.pyRound(-0.00001, 4), -0)).toBe(true);
  });

  it("round(x) → int is banker's rounding", () => {
    expect(mu.pyRoundInt(120.5)).toBe(120);
    expect(mu.pyRoundInt(121.5)).toBe(122);
    expect(mu.pyRoundInt(120.4999)).toBe(120);
    expect(mu.pyRoundInt(-2.5)).toBe(-2);
  });

  it("pySum is compensated like Python 3.12 sum()", () => {
    expect(mu.pySum([0.1, 0.2, 0.3])).toBe(0.6); // naive left fold gives 0.6000000000000001
    expect(mu.pySum([1e16, 1.0, -1e16])).toBe(1.0);
  });
});
