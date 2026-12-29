/**
 * Minimal ambient declarations for the Node built-ins used by tests (golden-vector loading).
 * @types/node is not installed (no new packages allowed); vitest runs the tests under Node.
 */
declare module "node:fs" {
  export function readFileSync(path: string, encoding: "utf8"): string;
  export function readdirSync(path: string): string[];
  export function statSync(path: string): { isDirectory(): boolean };
}
declare module "node:path" {
  export function resolve(...segments: string[]): string;
  export function dirname(path: string): string;
  export function join(...segments: string[]): string;
}
declare module "node:url" {
  export function fileURLToPath(url: string | URL): string;
}
