/**
 * Regression test for the production-only crash "TypeError: m is not a function" (React
 * safelyCallDestroy): ChatLog's effect was `() => el.scrollIntoView(...)`, and Chromium's
 * scrollIntoView() returns a Promise, which React then tried to call as the cleanup.
 * Every effect in src/ must have a block body (or directly return a cleanup arrow).
 */
import { readFileSync, readdirSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const srcDir = resolve(dirname(fileURLToPath(import.meta.url)), "..");

function sources(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) return name === "schema-types" ? [] : sources(p);
    return /\.tsx?$/.test(name) && !name.endsWith(".test.ts") ? [p] : [];
  });
}

describe("React effects never return non-function values", () => {
  it("no expression-bodied useEffect/useLayoutEffect callbacks", () => {
    const offenders: string[] = [];
    for (const file of sources(srcDir)) {
      readFileSync(file, "utf8")
        .split("\n")
        .forEach((line, i) => {
          if (/use(Layout|Insertion)?Effect\(\s*\(\)\s*=>\s*(?![{\s]|\(\)\s*=>)/.test(line)) offenders.push(`${file}:${i + 1}: ${line.trim()}`);
        });
    }
    expect(offenders).toEqual([]);
  });

  it("the ChatLog scroll effect is block-bodied", () => {
    const chat = readFileSync(join(srcDir, "components/ChatPanel.tsx"), "utf8");
    expect(chat).toMatch(/useEffect\(\(\) => \{\s*\n(\s*\/\/.*\n)*\s*end\.current\?\.scrollIntoView/);
  });
});
