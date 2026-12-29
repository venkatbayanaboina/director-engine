/** Loads backend/tests/golden/camera_vectors.json for the camera golden tests (test-only module). */
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
export const GOLDEN_PATH = resolve(here, "../../../backend/tests/golden/camera_vectors.json");

export function loadGolden<T>(): T {
  return JSON.parse(readFileSync(GOLDEN_PATH, "utf8")) as T;
}

export function maxAbsDiff(a: unknown, b: unknown, path = "$"): { diff: number; path: string } {
  if (typeof a === "number" && typeof b === "number") {
    if (Number.isNaN(a) && Number.isNaN(b)) return { diff: 0, path };
    return { diff: Math.abs(a - b), path };
  }
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) return { diff: Infinity, path: `${path} (length ${a.length} vs ${b.length})` };
    let worst = { diff: 0, path };
    a.forEach((x, i) => {
      const d = maxAbsDiff(x, b[i], `${path}[${i}]`);
      if (d.diff > worst.diff) worst = d;
    });
    return worst;
  }
  if (a !== null && b !== null && typeof a === "object" && typeof b === "object") {
    let worst = { diff: 0, path };
    const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
    for (const k of keys) {
      const d = maxAbsDiff((a as Record<string, unknown>)[k], (b as Record<string, unknown>)[k], `${path}.${k}`);
      if (d.diff > worst.diff) worst = d;
    }
    return worst;
  }
  return { diff: a === b ? 0 : Infinity, path: `${path} (${JSON.stringify(a)} vs ${JSON.stringify(b)})` };
}
