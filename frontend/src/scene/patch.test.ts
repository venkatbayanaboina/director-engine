import { describe, expect, it } from "vitest";
import { demoScene } from "./demo";
import { LocalPatchError, applyPatchLocal, uniqueId } from "./patch";

describe("local patch engine", () => {
  it("updates by ID without touching other nodes", () => {
    const s = demoScene();
    const next = applyPatchLocal(s, [{ op: "update", target: "object", id: "car_1", set: { position: [-0.5, 0.7, -2] } }]);
    expect(next.objects.find((o) => o.id === "car_1")?.position).toEqual([-0.5, 0.7, -2]);
    expect(next.objects.find((o) => o.id === "wall_left")).toEqual(s.objects.find((o) => o.id === "wall_left"));
    expect(s.objects.find((o) => o.id === "car_1")?.position).toEqual([0.8, 0.7, -2]); // input untouched
  });

  it("is atomic and rejects edits to locked objects", () => {
    const s = applyPatchLocal(demoScene(), [{ op: "update", target: "object", id: "car_1", set: { locked: true } }]);
    expect(() =>
      applyPatchLocal(s, [
        { op: "update", target: "object", id: "lamp_1", set: { color: "#ffffff" } },
        { op: "update", target: "object", id: "car_1", set: { position: [0, 0.7, 0] } },
      ]),
    ).toThrow(LocalPatchError);
    // unlocking is always allowed
    expect(applyPatchLocal(s, [{ op: "update", target: "object", id: "car_1", set: { locked: false } }]).objects[2]?.locked).toBe(false);
  });

  it("removing an object removes attached lights; focus target must survive", () => {
    const s = demoScene();
    const next = applyPatchLocal(s, [{ op: "remove", target: "object", id: "lamp_1" }]);
    expect(next.lights.some((l) => l.id === "lamp_1_bulb")).toBe(false);
    expect(() => applyPatchLocal(s, [{ op: "remove", target: "object", id: "car_1" }])).toThrow(/Retarget/);
  });

  it("apply_preset regenerates keyframes", () => {
    const next = applyPatchLocal(demoScene(), [{ op: "apply_preset", shot_id: "shot_1", preset: "orbit", preset_params: { degrees: 60 } }]);
    const shot = next.shots[0]!;
    expect(shot.preset).toBe("orbit");
    expect(shot.keyframes[0]?.t).toBe(0);
    expect(shot.keyframes.at(-1)?.t).toBe(5);
  });

  it("add requires a new valid ID", () => {
    const s = demoScene();
    const value = { id: "car_1", name: "x", category: "misc.other", asset: { kind: "primitive", shape: "box" }, position: [0, 0.5, 0], dimensions: [1, 1, 1] };
    expect(() => applyPatchLocal(s, [{ op: "add", target: "object", value }])).toThrow(/already exists/);
    const id = uniqueId(s, "car_1");
    expect(id).toBe("car_2");
    expect(applyPatchLocal(s, [{ op: "add", target: "object", value: { ...value, id } }]).objects).toHaveLength(6);
  });
});
