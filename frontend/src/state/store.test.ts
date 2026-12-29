import { describe, expect, it } from "vitest";
import { buildAddShotOps } from "../scene/shots";
import { commit, loadDemo, redo, select, setFrame, setSequenceFrame, setSequenceMode, undo, useStore } from "./store";

describe("undo/redo (demo mode, local snapshots)", () => {
  it("keeps ≥ 100 steps and walks them back and forth", async () => {
    loadDemo();
    for (let i = 1; i <= 120; i++) {
      expect(await commit([{ op: "update", target: "object", id: "car_1", set: { position: [i * 0.01, 0.7, -2] } }], `step ${i}`)).toBe(true);
    }
    expect(useStore.getState().undoStack).toHaveLength(120);
    for (let i = 0; i < 110; i++) await undo();
    const car = () => useStore.getState().scene?.objects.find((o) => o.id === "car_1");
    expect(car()?.position[0]).toBeCloseTo(0.1, 9);
    expect(useStore.getState().redoStack).toHaveLength(110);
    await redo();
    expect(car()?.position[0]).toBeCloseTo(0.11, 9);
    // a new edit clears the redo stack
    await commit([{ op: "update", target: "object", id: "car_1", set: { color: "#ff0000" } }], "color");
    expect(useStore.getState().redoStack).toHaveLength(0);
  });

  it("refuses edits to locked objects without creating an undo step", async () => {
    loadDemo();
    await commit([{ op: "update", target: "object", id: "car_1", set: { locked: true } }], "lock");
    const before = useStore.getState().undoStack.length;
    expect(await commit([{ op: "update", target: "object", id: "car_1", set: { position: [0, 0.7, 0] } }], "move")).toBe(false);
    expect(useStore.getState().undoStack.length).toBe(before);
    expect(useStore.getState().toasts.at(-1)?.kind).toBe("error");
  });
});

describe("sequence playback state", () => {
  it("switches the active shot (camera cut) as the sequence frame crosses shot boundaries", async () => {
    loadDemo();
    const scene = useStore.getState().scene!;
    const built = buildAddShotOps(scene, { preset: "orbit", focusTarget: "car_1", durationS: 2 });
    if ("error" in built) throw new Error(built.error);
    expect(await commit(built.ops, "add shot")).toBe(true);
    setSequenceMode(true);
    expect(useStore.getState().viewMode).toBe("shot");
    setSequenceFrame(0);
    expect(useStore.getState()).toMatchObject({ activeShotId: "shot_1", frame: 0, seqFrame: 0 });
    setSequenceFrame(5 * 24 + 10); // 10 frames into the second shot
    expect(useStore.getState()).toMatchObject({ activeShotId: built.id, frame: 10, seqFrame: 130 });
    // scrubbing the shot timeline keeps the sequence frame in sync
    setFrame(20);
    expect(useStore.getState().seqFrame).toBe(140);
    // selecting a shot jumps to its start
    select({ kind: "shot", id: "shot_1" });
    expect(useStore.getState()).toMatchObject({ activeShotId: "shot_1", frame: 0, seqFrame: 0 });
    setSequenceMode(false);
    expect(useStore.getState().sequenceMode).toBe(false);
  });
});
