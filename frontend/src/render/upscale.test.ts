import { describe, expect, it } from "vitest";
import { availableTargets, upscaleKey, upscaleSize } from "./upscale";

describe("upscaleSize (mirrors backend output_size)", () => {
  it("fits the box, keeps aspect, multiples of 8", () => {
    expect(upscaleSize(1280, 720, "2160p")).toEqual([3840, 2160]);
    expect(upscaleSize(1280, 704, "2160p")).toEqual([3840, 2112]);
    expect(upscaleSize(832, 480, "1080p")).toEqual([1872, 1080]);
    expect(upscaleSize(1280, 720, "1440p")).toEqual([2560, 1440]);
  });
  it("refuses targets that do not enlarge", () => {
    expect(upscaleSize(1920, 1080, "1080p")).toBeNull();
    expect(availableTargets([1920, 1080])).toEqual(["1440p", "2160p"]);
    expect(availableTargets([640, 360])).toEqual(["1080p", "1440p", "2160p"]);
  });
  it("keys variants like the backend", () => {
    expect(upscaleKey("2160p", "seedvr2_3b")).toBe("2160p_seedvr2_3b");
  });
});
