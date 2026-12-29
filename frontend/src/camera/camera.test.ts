import { describe, expect, it } from "vitest";
import { normalizeScene } from "../scene/normalize";
import type { Preset } from "../scene/types";
import type { SceneGraph } from "../schema-types/scene";
import { loadGolden, maxAbsDiff } from "../test/golden";
import * as cam from "./camera";

interface SampleJson {
  frame: number;
  t: number;
  position: number[];
  look_at: number[];
  focal_length_mm: number;
  roll_deg: number;
}

interface Golden {
  tolerance: number;
  explicit_shot: { shot: SceneGraph["shots"][number]; fps: number; samples: SampleJson[] };
  presets: {
    scene: SceneGraph;
    duration_s: number;
    fps: number;
    shots: { preset: Preset; params: Record<string, number> | null; keyframes: unknown[]; samples: SampleJson[] }[];
  };
  world_aabb: { id: string; aabb: number[][] }[];
}

const g = loadGolden<Golden>();
const tol = g.tolerance;
const scene = normalizeScene(g.presets.scene);

function expectClose(actual: unknown, expected: unknown, label: string): void {
  const d = maxAbsDiff(actual, expected);
  expect(d.diff, `${label}: worst diff at ${d.path}`).toBeLessThanOrEqual(tol);
}

describe("camera port (golden vectors)", () => {
  it("frame_count = round(duration·fps) + 1", () => {
    expect(cam.frameCount(5, 24)).toBe(121);
    expect(cam.frameCount(5, 16)).toBe(81);
    expect(cam.frameCount(2.0625, 8)).toBe(17); // round(16.5) = 16 (ties to even)
  });

  it("ease: smoothstep and linear", () => {
    expect(cam.ease(0.25, "linear")).toBe(0.25);
    expect(cam.ease(0.5, "ease_in_out")).toBe(0.5);
    expect(cam.ease(0.25, "ease_in_out")).toBeCloseTo(0.15625, 12);
  });

  it("sample_shot on the explicit shot matches every frame", () => {
    const shot = normalizeScene({ objects: g.presets.scene.objects, shots: [g.explicit_shot.shot] }).shots[0]!;
    const samples = cam.sampleShot(shot, g.explicit_shot.fps);
    expect(samples.length).toBe(g.explicit_shot.samples.length);
    expectClose(samples, g.explicit_shot.samples, "explicit samples");
  });

  it("sample_at clamps outside the shot", () => {
    const shot = scene.shots[0]!;
    const [p0] = cam.sampleAt(shot.keyframes, -1);
    const [p1] = cam.sampleAt(shot.keyframes, 99);
    expect(p0).toEqual(shot.keyframes[0]!.position);
    expect(p1).toEqual(shot.keyframes[shot.keyframes.length - 1]!.position);
  });

  it.each(g.presets.shots.map((s) => [s.preset, s] as const))("preset %s: keyframes and samples", (_name, s) => {
    const kfs = cam.presetKeyframes(scene, s.preset, "car_1", g.presets.duration_s, s.params);
    expectClose(kfs, s.keyframes, `${s.preset} keyframes`);
    const samples = cam.sampleShot({ duration_s: g.presets.duration_s, keyframes: kfs }, g.presets.fps);
    const every6 = samples.filter((_x, i) => i % 6 === 0);
    expect(every6.length).toBe(s.samples.length);
    expectClose(every6, s.samples, `${s.preset} samples`);
  });

  it.each(g.world_aabb.map((w) => [w.id, w] as const))("object_world_aabb %s", (id, w) => {
    const obj = scene.objects.find((o) => o.id === id)!;
    expectClose(cam.objectWorldAabb(scene, obj), w.aabb, `aabb ${id}`);
  });

  it("object_world_matrix composes parents", () => {
    const parented = {
      objects: [
        { id: "table", position: [1, 0.4, 0] as [number, number, number], rotation_deg: [0, 90, 0] as [number, number, number], scale: [1, 1, 1] as [number, number, number], dimensions: [2, 0.8, 1] as [number, number, number], parent_id: null },
        { id: "cup", position: [0.5, 0.5, 0] as [number, number, number], rotation_deg: [0, 0, 0] as [number, number, number], scale: [1, 1, 1] as [number, number, number], dimensions: [0.1, 0.1, 0.1] as [number, number, number], parent_id: "table" },
      ],
    };
    const c = cam.objectWorldCenter(parented, parented.objects[1]!);
    // child x=0.5 in parent space; parent yawed +90° maps +X to −Z
    expectClose(c, [1, 0.9, -0.5], "parented center");
  });

  it("unknown focus target throws", () => {
    expect(() => cam.presetKeyframes(scene, "orbit", "nope", 5)).toThrow(/does not exist/);
  });
});
