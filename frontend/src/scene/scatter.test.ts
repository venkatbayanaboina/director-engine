import { describe, expect, it } from "vitest";
import { objectWorldAabb, objectWorldMatrix } from "../camera/camera";
import * as mu from "../camera/math";
import {
  backdropTransforms,
  BACKDROP_NEAR,
  BACKDROP_SPAN,
  sceneFar,
} from "./backdrop";
import { demoScene } from "./demo";
import { normalizeObject } from "./normalize";
import { instanceMatrices, localExtent, mulberry32 } from "./scatter";
import type { Scene, SceneObject } from "./types";

// the same reference values as backend/tests/test_big_scenes.py
const MULBERRY_1 = [
  0.6270739405881613, 0.002735721180215478, 0.5274470399599522,
];
const MULBERRY_123456789 = [
  0.2577907438389957, 0.9707721115555614, 0.7853280142880976,
];

function rocks(over: Partial<SceneObject> = {}): SceneObject {
  return {
    ...normalizeObject({
      id: "rocks_1",
      name: "rocks",
      category: "nature.rock",
      asset: { kind: "primitive", shape: "box" },
      position: [0, 0, 0],
      dimensions: [2, 1.5, 1],
      support: "flying",
      scatter: {
        count: 3,
        region: "shell",
        region_size: [40, 10, 30],
        inner_ratio: 0.5,
        seed: 9,
        scale_jitter: 0.4,
        rotation_jitter_deg: 45,
      },
    }),
    ...over,
  };
}

describe("scatter", () => {
  it("mulberry32 matches the backend", () => {
    const a = mulberry32(1);
    expect([a(), a(), a()]).toEqual(MULBERRY_1);
    const b = mulberry32(123456789);
    expect([b(), b(), b()]).toEqual(MULBERRY_123456789);
  });

  it("places instances like the backend (backend/app/scene/scatter.py)", () => {
    const mats = instanceMatrices(rocks());
    // golden values from the Python implementation
    const expected = [
      [[5.964441889, -1.895470031, -6.059529445], 1.119855675],
      [[6.509231925, 3.685378523, 5.255450939], 0.843803032],
      [[-1.973858488, -1.879007602, -11.881374293], 0.608725866],
    ] as const;
    expected.forEach(([t, m00], i) => {
      const m = mats[i]!;
      for (let r = 0; r < 3; r++) expect(m[r]![3]).toBeCloseTo(t[r]!, 7);
      expect(m[0]![0]).toBeCloseTo(m00, 7);
    });
  });

  it("grounded groups stand on their floor and the AABB covers the group", () => {
    const o = rocks({
      support: "grounded",
      scatter: {
        ...rocks().scatter!,
        count: 100,
        region: "box",
        region_size: [30, 0, 30],
      },
    });
    const ext = localExtent(o);
    expect(ext[1]).toBeCloseTo(1.5 * 1.4);
    for (const m of instanceMatrices(o)) {
      const s = m[1]![1]!; // yaw-only rotation: the Y column is the uniform scale
      expect(m[1]![3]! - (1.5 * s) / 2).toBeCloseTo(-ext[1] / 2, 9);
    }
    const scene: Scene = { ...demoScene(), objects: [o] };
    const [lo, hi] = objectWorldAabb(scene, o);
    expect(hi[0] - lo[0]).toBeCloseTo(ext[0]);
  });
});

describe("backdrop", () => {
  it("keeps on-screen size from the keyframe centroid and lands behind the scene", () => {
    const base = demoScene();
    const planet: SceneObject = {
      ...rocks({
        id: "planet_1",
        scatter: null,
        layer: "backdrop",
        position: [0, 0, -4e8],
        dimensions: [1.4e8, 1.4e8, 1.4e8],
      }),
    };
    const scene: Scene = { ...base, objects: [...base.objects, planet] };
    const shot = scene.shots[0]!;
    const moved = backdropTransforms(scene, shot);
    const h = moved.get("planet_1");
    expect(h).toBeDefined();
    const n = shot.keyframes.length;
    const c: mu.V3 = [0, 1, 2].map(
      (a) => shot.keyframes.reduce((acc, k) => acc + k.position[a]!, 0) / n,
    ) as mu.V3;
    const m = objectWorldMatrix(scene, planet);
    const p = mu.transformPoint(m, [0.5, 0.5, 0.5]);
    const q = mu.transformPoint(h!, p);
    const dp = mu.sub(p, c);
    const dq = mu.sub(q, c);
    // same direction from C
    expect(dq[0] / mu.norm(dq)).toBeCloseTo(dp[0] / mu.norm(dp), 9);
    expect(dq[1] / mu.norm(dq)).toBeCloseTo(dp[1] / mu.norm(dp), 9);
    const far = sceneFar(scene, shot);
    const center = mu.transformPoint(h!, [0, 0, -4e8]);
    const r = 0.5 * mu.norm([1.4e8, 1.4e8, 1.4e8]) * h![0]![0]!;
    const near = mu.norm(mu.sub(center, c)) - r;
    expect(near).toBeGreaterThanOrEqual(BACKDROP_NEAR * far - 1e-6);
    expect(near).toBeLessThanOrEqual(
      (BACKDROP_NEAR + BACKDROP_SPAN) * far + 1e-6,
    );
  });
});
