/** Loads JSON fixtures that live next to the tests (test-only module). */
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));

export function loadFixture<T>(relativeToSrc: string): T {
  return JSON.parse(readFileSync(resolve(here, "..", relativeToSrc), "utf8")) as T;
}
