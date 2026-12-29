import { describe, expect, it } from "vitest";
import { frameCount } from "../camera/camera";
import { demoScene } from "./demo";
import { applyPatchLocal } from "./patch";
import {
  MAX_SHOTS,
  buildAddShotOps,
  buildDeleteShotOps,
  buildDuplicateShotOps,
  buildReorderOps,
  locateSequenceFrame,
  sequenceFrameOf,
  sequenceLayout,
  sortedShots,
} from "./shots";
import type { Scene } from "./types";

/** Demo scene with three shots: shot_1 (5 s, order 1), shot_2 (2.5 s), shot_3 (3 s). */
function threeShots(): Scene {
  let s = demoScene();
  for (const [preset, dur] of [
    ["orbit", 2.5],
    ["static", 3],
  ] as const) {
    const built = buildAddShotOps(s, { preset, focusTarget: "car_1", durationS: dur });
    if ("error" in built) throw new Error(built.error);
    s = applyPatchLocal(s, built.ops);
  }
  return s;
}

const order = (s: Scene) => sortedShots(s.shots).map((x) => x.id);

describe("shot patch building", () => {
  it("adds a shot at the end with preset keyframes and a unique id", () => {
    const s = threeShots();
    expect(order(s)).toEqual(["shot_1", "shot_2", "shot_3"]);
    const added = s.shots.find((x) => x.id === "shot_2")!;
    expect(added.order).toBe(2);
    expect(added.preset).toBe("orbit");
    expect(added.keyframes[0]?.t).toBe(0);
    expect(added.keyframes.at(-1)?.t).toBe(2.5);
    expect(added.name).toMatch(/orbit on/);
  });

  it("refuses a 13th shot and an unknown focus target", () => {
    let s = demoScene();
    for (let i = 1; i < MAX_SHOTS; i++) {
      const b = buildAddShotOps(s, { preset: "static", focusTarget: "car_1" });
      if ("error" in b) throw new Error(b.error);
      s = applyPatchLocal(s, b.ops);
    }
    expect(s.shots).toHaveLength(MAX_SHOTS);
    expect(buildAddShotOps(s, { preset: "static", focusTarget: "car_1" })).toHaveProperty("error");
    expect(buildDuplicateShotOps(s, "shot_1")).toHaveProperty("error");
    expect(buildAddShotOps(demoScene(), { preset: "static", focusTarget: "nope" })).toHaveProperty("error");
  });

  it("reorder emits update ops only for shots whose order changes", () => {
    const s = threeShots();
    // move the last shot to the front
    const ops = buildReorderOps(s, "shot_3", 0);
    // orders were 1, 2, 3 → 0 (shot_3), 1, 2: shot_1 and shot_2 already have theirs
    expect(ops).toEqual([{ op: "update", target: "shot", id: "shot_3", set: { order: 0 } }]);
    expect(order(applyPatchLocal(s, ops))).toEqual(["shot_3", "shot_1", "shot_2"]);
    // move the first shot to the end
    const ops2 = buildReorderOps(s, "shot_1", 2);
    expect(order(applyPatchLocal(s, ops2))).toEqual(["shot_2", "shot_3", "shot_1"]);
    // no-op move
    const s2 = applyPatchLocal(s, buildReorderOps(s, "shot_1", 0));
    expect(buildReorderOps(s2, "shot_2", 1)).toEqual([]);
    // out-of-range targets clamp; unknown ids do nothing
    expect(order(applyPatchLocal(s, buildReorderOps(s, "shot_1", 99)))).toEqual(["shot_2", "shot_3", "shot_1"]);
    expect(buildReorderOps(s, "missing", 0)).toEqual([]);
  });

  it("duplicate inserts the copy right after the original", () => {
    const s = threeShots();
    const b = buildDuplicateShotOps(s, "shot_1");
    if ("error" in b) throw new Error(b.error);
    const next = applyPatchLocal(s, b.ops);
    expect(order(next)).toEqual(["shot_1", b.id, "shot_2", "shot_3"]);
    const copy = next.shots.find((x) => x.id === b.id)!;
    const src = next.shots.find((x) => x.id === "shot_1")!;
    expect(copy.keyframes).toEqual(src.keyframes);
    expect(copy.name).toMatch(/copy$/);
  });

  it("never deletes the last shot", () => {
    const s = threeShots();
    expect(buildDeleteShotOps(s, "shot_2")).toEqual([{ op: "remove", target: "shot", id: "shot_2" }]);
    expect(buildDeleteShotOps(demoScene(), "shot_1")).toBeNull();
    expect(buildDeleteShotOps(s, "missing")).toBeNull();
  });
});

describe("sequence time map", () => {
  const fps = 24;
  const shots = [
    { id: "b", order: 2, duration_s: 2.5 },
    { id: "a", order: 1, duration_s: 5 },
    { id: "c", order: 3, duration_s: 3 },
  ];
  const layout = sequenceLayout(shots, fps);

  it("lays shots out back-to-back in timeline order", () => {
    expect(layout.segments.map((s) => [s.shotId, s.start, s.frames, s.startS])).toEqual([
      ["a", 0, 120, 0],
      ["b", 120, 60, 5],
      ["c", 180, 72, 7.5],
    ]);
    expect(layout.durationS).toBe(10.5);
    expect(layout.totalFrames).toBe(253); // 252 frames + the final frame of the last shot
  });

  it("maps a global frame to (shot, local frame) with cuts at shot boundaries", () => {
    expect(locateSequenceFrame(layout, 0)).toMatchObject({ shotId: "a", localFrame: 0, index: 0 });
    expect(locateSequenceFrame(layout, 119)).toMatchObject({ shotId: "a", localFrame: 119 });
    expect(locateSequenceFrame(layout, 120)).toMatchObject({ shotId: "b", localFrame: 0, index: 1 }); // the cut
    expect(locateSequenceFrame(layout, 150)).toMatchObject({ shotId: "b", localFrame: 30, localT: 1.25 });
    expect(locateSequenceFrame(layout, 180)).toMatchObject({ shotId: "c", localFrame: 0 });
    // the very last frame is the last shot's final frame (t = duration)
    const end = locateSequenceFrame(layout, 252)!;
    expect(end).toMatchObject({ shotId: "c", localFrame: 72 });
    expect(end.localFrame).toBe(frameCount(3, fps) - 1);
    // clamped
    expect(locateSequenceFrame(layout, -5)).toMatchObject({ shotId: "a", localFrame: 0 });
    expect(locateSequenceFrame(layout, 9999)).toMatchObject({ shotId: "c", localFrame: 72 });
    expect(locateSequenceFrame(sequenceLayout([], fps), 3)).toBeNull();
  });

  it("round-trips (shot, local frame) → global frame", () => {
    for (let g = 0; g < layout.totalFrames; g++) {
      const loc = locateSequenceFrame(layout, g)!;
      expect(sequenceFrameOf(layout, loc.shotId, loc.localFrame)).toBe(g);
    }
    // the end frame of a non-final shot is the next shot's first frame, so it clamps to the last own frame
    expect(sequenceFrameOf(layout, "a", 120)).toBe(119);
    expect(sequenceFrameOf(layout, "missing", 3)).toBe(0);
  });
});
