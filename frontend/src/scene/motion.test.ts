import { describe, expect, it } from "vitest";
import { presetKeyframes } from "../camera/camera";
import type * as G from "../schema-types/scene";
import golden from "./motion.golden.json";
import { invertAffine, lightAt, MOTION_VERSION, movingIds, sampleTrack, worldMatrixAt } from "./motion";
import { normalizeScene } from "./normalize";
import { applyPatchLocal } from "./patch";
import type { Scene } from "./types";

const scene: Scene = normalizeScene(golden.scene as unknown as G.SceneGraph);
const shot = scene.shots[0]!;

function close(a: readonly number[], b: readonly number[], tol = 1e-9): void {
  expect(a.length).toBe(b.length);
  a.forEach((v, i) => expect(Math.abs(v - (b[i] as number))).toBeLessThan(tol));
}

describe("object motion (mot-1) mirrors backend/app/scene/motion.py", () => {
  it("uses the same version", () => {
    expect(golden.version).toBe(MOTION_VERSION);
  });

  it("matches the Python world matrices of a child of a moving object", () => {
    const glow = scene.objects.find((o) => o.id === "glow_1")!;
    golden.times.forEach((t, i) => {
      const m = worldMatrixAt(scene, shot, glow, t);
      golden.glow[i]!.forEach((row, r) => close(m[r]!, row));
    });
  });

  it("matches the Python attached light positions and directions", () => {
    const light = scene.lights[0]!;
    golden.times.forEach((t, i) => {
      const [pos, dir] = lightAt(scene, shot, light, t);
      const [gp, gd] = golden.light[i] as [number[], number[]];
      close(pos!, gp);
      close(dir!, gd);
    });
  });

  it("frames the whole path of a moving focus target like the Python preset", () => {
    const kfs = presetKeyframes(scene, "static", "car_1", 4.0, null, shot);
    golden.preset.forEach((g, i) => {
      close(kfs[i]!.position, g.position, 1e-6);
      close(kfs[i]!.look_at, g.look_at, 1e-6);
    });
  });

  it("holds keys, keeps the object's own rotation and finds descendants", () => {
    const car = scene.objects.find((o) => o.id === "car_1")!;
    const tr = shot.object_motion[0]!;
    expect(sampleTrack(car, tr, 0)[0]).toEqual([-4, 0.7, 0]);
    expect(sampleTrack(car, tr, 0)[1]).toEqual([0, 10, 0]); // the first key has no rotation
    expect(sampleTrack(car, tr, 9)[0]).toEqual([6, 0.7, -5]);
    expect([...movingIds(scene, shot)].sort()).toEqual(["car_1", "glow_1"]);
    expect(movingIds(scene, { ...shot, object_motion: [] }).size).toBe(0);
    const m = [
      [2, 0, 0, 1],
      [0, 0.5, 0.1, 2],
      [0, 0.2, 3, 3],
      [0, 0, 0, 1],
    ];
    const id = invertAffine(m);
    const back = id.map((row) => row.map((_v, j) => [0, 1, 2, 3].reduce((acc, k) => acc + row[k]! * m[k]![j]!, 0)));
    back.forEach((row, i) => close(row, [0, 1, 2, 3].map((j) => (i === j ? 1 : 0)), 1e-12));
  });

  it("local patches rescale tracks with the duration and drop them with their object", () => {
    const longer = applyPatchLocal(scene, [{ op: "update", target: "shot", id: "shot_1", set: { duration_s: 8 } }]);
    expect(longer.shots[0]!.object_motion[0]!.keyframes.map((k) => k.t)).toEqual([1, 5, 8]);
    const ghost = { ...scene, objects: [...scene.objects, { ...scene.objects[0]!, id: "spare_1", parent_id: null }] };
    const gone = applyPatchLocal(ghost, [
      { op: "update", target: "shot", id: "shot_1", set: { focus_target: "spare_1" } },
      { op: "remove", target: "object", id: "car_1" },
    ]);
    expect(gone.shots[0]!.object_motion).toEqual([]);
  });
});
