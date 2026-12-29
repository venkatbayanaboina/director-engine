import { describe, expect, it } from "vitest";
import { MAX_GLB_BYTES, MAX_REFERENCE_BYTES, needsAttribution, validateGlbUpload, validateReferenceImage } from "./validation";

const glb = (name = "taxi.glb", size = 1024) => ({ name, size });

describe("glb upload validation", () => {
  it("accepts a CC0 .glb without attribution", () => {
    expect(validateGlbUpload({ file: glb(), license: "CC0-1.0", author: "", sourceUrl: "" })).toEqual([]);
    expect(validateGlbUpload({ file: glb("TAXI.GLB"), license: "own-work", author: "", sourceUrl: "" })).toEqual([]);
  });

  it("rejects missing, wrong-type, empty and oversized files", () => {
    expect(validateGlbUpload({ file: null, license: "CC0-1.0", author: "", sourceUrl: "" })[0]).toMatch(/Choose a \.glb/);
    expect(validateGlbUpload({ file: glb("taxi.gltf"), license: "CC0-1.0", author: "", sourceUrl: "" })[0]).toMatch(/not a \.glb/);
    expect(validateGlbUpload({ file: glb("taxi.glb", 0), license: "CC0-1.0", author: "", sourceUrl: "" })[0]).toMatch(/empty/);
    expect(validateGlbUpload({ file: glb("taxi.glb", MAX_GLB_BYTES), license: "CC0-1.0", author: "", sourceUrl: "" })).toEqual([]);
    expect(validateGlbUpload({ file: glb("taxi.glb", MAX_GLB_BYTES + 1), license: "CC0-1.0", author: "", sourceUrl: "" })[0]).toMatch(/50 MB/);
  });

  it("requires author and source URL for attribution licenses", () => {
    expect(needsAttribution("CC-BY-4.0")).toBe(true);
    expect(needsAttribution("CC0-1.0")).toBe(false);
    const errs = validateGlbUpload({ file: glb(), license: "CC-BY-4.0", author: " ", sourceUrl: "" });
    expect(errs).toHaveLength(2);
    expect(errs.join(" ")).toMatch(/author/);
    expect(errs.join(" ")).toMatch(/source URL/);
    expect(validateGlbUpload({ file: glb(), license: "CC-BY-4.0", author: "Jane", sourceUrl: "https://example.org/taxi" })).toEqual([]);
  });

  it("rejects licenses outside the allow-list and non-http source URLs", () => {
    expect(validateGlbUpload({ file: glb(), license: "CC-BY-NC-4.0", author: "a", sourceUrl: "https://x.org" })[0]).toMatch(/license/);
    expect(validateGlbUpload({ file: glb(), license: "CC0-1.0", author: "", sourceUrl: "ftp://x.org/a.glb" })[0]).toMatch(/http/);
  });
});

describe("reference image validation", () => {
  it("accepts PNG and JPEG up to 10 MB", () => {
    expect(validateReferenceImage({ name: "det.png", size: 1000, type: "image/png" })).toBeNull();
    expect(validateReferenceImage({ name: "det.JPG", size: MAX_REFERENCE_BYTES, type: "image/jpeg" })).toBeNull();
    expect(validateReferenceImage({ name: "det.jpeg", size: 10, type: "" })).toBeNull(); // no MIME type: extension decides
  });

  it("rejects other types, empty and oversized files", () => {
    expect(validateReferenceImage({ name: "det.webp", size: 10, type: "image/webp" })).toMatch(/PNG or JPEG/);
    expect(validateReferenceImage({ name: "det.png", size: 10, type: "image/gif" })).toMatch(/PNG or JPEG/);
    expect(validateReferenceImage({ name: "det.png", size: 0, type: "image/png" })).toMatch(/empty/);
    expect(validateReferenceImage({ name: "det.png", size: MAX_REFERENCE_BYTES + 1, type: "image/png" })).toMatch(/10 MB/);
  });
});
