import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { Shape } from "../scene/types";
import { maxAbsDiff } from "../test/golden";
import { loadFixture } from "../test/fixtures";
import { primitiveGeometry, primitiveMesh, wallBlocks } from "./primitives";

interface Case {
  shape: Shape;
  dimensions: [number, number, number];
  shape_params: Record<string, unknown> | null;
  verts: number[][];
  tris: number[][];
}

const golden = loadFixture<{ cases: Case[] }>("viewport/__fixtures__/primitives_golden.json");

describe("primitive meshes mirror backend/app/assets/primitives.py", () => {
  it.each(golden.cases.map((c, i) => [i, c.shape, c] as const))("case %i: %s", (_i, _s, c) => {
    const m = primitiveMesh(c.shape, c.dimensions, c.shape_params);
    expect(m.tris).toEqual(c.tris);
    expect(m.verts.length).toBe(c.verts.length);
    const d = maxAbsDiff(m.verts, c.verts);
    expect(d.diff, d.path).toBeLessThanOrEqual(1e-12);
  });
});

describe("primitive geometry", () => {
  const shapes: Shape[] = ["box", "plane", "cylinder", "sphere", "cone", "room_shell", "stairs"];
  const dims: [number, number, number] = [2.5, 3, 4.2];
  it.each(shapes)("%s spans exactly its dimensions, centered on the bbox center", (shape) => {
    const g = primitiveGeometry(shape, dims, null);
    g.computeBoundingBox();
    const b = g.boundingBox!;
    const size = b.getSize(new THREE.Vector3());
    expect(size.x).toBeCloseTo(dims[0], 6);
    expect(size.y).toBeCloseTo(dims[1], 6);
    expect(size.z).toBeCloseTo(dims[2], 6);
    expect(b.getCenter(new THREE.Vector3()).length()).toBeLessThan(1e-6);
    expect(g.getAttribute("normal")).toBeDefined();
  });

  it("outward normals: every box face normal points away from the center", () => {
    const g = primitiveGeometry("box", [1, 2, 3]);
    const pos = g.getAttribute("position");
    const nrm = g.getAttribute("normal");
    for (let i = 0; i < pos.count; i++) {
      const dot = pos.getX(i) * nrm.getX(i) + pos.getY(i) * nrm.getY(i) + pos.getZ(i) * nrm.getZ(i);
      expect(dot).toBeGreaterThan(0);
    }
  });

  it("wall blocks trim overlapping openings", () => {
    expect(wallBlocks(0, 10, 0, 3, [[2, 4, 0, 2], [3, 5, 1, 2]])).toEqual([
      [0, 2, 0, 3],
      [2, 4, 2, 3],
      [4, 5, 0, 1],
      [4, 5, 2, 3],
      [5, 10, 0, 3],
    ]);
  });
});
