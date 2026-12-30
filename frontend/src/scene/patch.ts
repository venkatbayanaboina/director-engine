/**
 * Client-side patch application (docs/05 §9). Used for optimistic updates (gizmo drags, panel edits)
 * and for offline demo mode. The server's patch engine + validator remain authoritative: whatever
 * the server returns replaces the optimistic result.
 */
import { presetKeyframes } from "../camera/camera";
import * as mu from "../camera/math";
import type * as G from "../schema-types/scene";
import { normalizeEnvironment, normalizeLight, normalizeObject, normalizeShot } from "./normalize";
import type { NodeTarget, ObjectTrack, PatchOp, Scene, SceneObject } from "./types";

export class LocalPatchError extends Error {
  constructor(
    public code: "invalid_patch" | "object_locked",
    message: string,
  ) {
    super(message);
  }
}

const ID_RE = /^[a-z][a-z0-9_]{1,47}$/;

function listFor(scene: Scene, target: NodeTarget): { id: string }[] {
  return target === "object" ? scene.objects : target === "light" ? scene.lights : scene.shots;
}

function allIds(scene: Scene): Set<string> {
  return new Set([...scene.objects, ...scene.lights, ...scene.shots].map((n) => n.id));
}

function normalizeNode(target: NodeTarget, value: Record<string, unknown>): SceneObject | Scene["lights"][number] | Scene["shots"][number] {
  if (target === "object") return normalizeObject(value as unknown as G.SceneObject);
  if (target === "light") return normalizeLight(value as unknown as G.Light);
  return normalizeShot(value as unknown as G.Shot);
}

/** Apply ops atomically to a deep copy. Throws LocalPatchError on the first failing op. */
export function applyPatchLocal(scene: Scene, ops: readonly PatchOp[]): Scene {
  const next: Scene = structuredClone(scene);
  for (const op of ops) {
    switch (op.op) {
      case "add": {
        const id = String(op.value.id ?? "");
        if (!ID_RE.test(id)) throw new LocalPatchError("invalid_patch", `"${id}" is not a valid ID.`);
        if (allIds(next).has(id)) throw new LocalPatchError("invalid_patch", `ID "${id}" already exists.`);
        const node = normalizeNode(op.target, op.value);
        (listFor(next, op.target) as unknown[]).push(node);
        break;
      }
      case "update": {
        const list = listFor(next, op.target) as Record<string, unknown>[];
        const idx = list.findIndex((n) => n.id === op.id);
        const cur = list[idx];
        if (cur === undefined) throw new LocalPatchError("invalid_patch", `No ${op.target} with ID "${op.id}".`);
        const onlyLockFlag = Object.keys(op.set).every((k) => k === "locked");
        if (op.target === "object" && cur.locked === true && !onlyLockFlag) {
          throw new LocalPatchError("object_locked", `"${op.id}" is locked. Unlock it first, then edit.`);
        }
        if ("id" in op.set && op.set.id !== op.id) throw new LocalPatchError("invalid_patch", "IDs cannot change.");
        const merged: Record<string, unknown> = { ...cur, ...op.set };
        if (op.target === "shot" && "duration_s" in op.set && !("object_motion" in op.set)) {
          // object motion follows a duration change (as the server's patch engine)
          const old = Number(cur.duration_s);
          const dur = Number(op.set.duration_s);
          const k = old > 0 ? dur / old : 1;
          merged.object_motion = ((cur.object_motion as ObjectTrack[] | undefined) ?? []).map((tr) => ({
            ...tr,
            keyframes: tr.keyframes.map((kf) => ({ ...kf, t: Math.min(mu.pyRound(kf.t * k, 6), dur) })),
          }));
        }
        list[idx] = normalizeNode(op.target, merged) as unknown as Record<string, unknown>;
        break;
      }
      case "remove": {
        const list = listFor(next, op.target) as Record<string, unknown>[];
        const idx = list.findIndex((n) => n.id === op.id);
        const cur = list[idx];
        if (cur === undefined) throw new LocalPatchError("invalid_patch", `No ${op.target} with ID "${op.id}".`);
        if (op.target === "object" && cur.locked === true) {
          throw new LocalPatchError("object_locked", `"${op.id}" is locked. Unlock it first, then delete.`);
        }
        list.splice(idx, 1);
        if (op.target === "object") {
          next.lights = next.lights.filter((l) => l.attached_to !== op.id);
          for (const sh of next.shots) sh.object_motion = sh.object_motion.filter((tr) => tr.object_id !== op.id);
          for (const o of next.objects) {
            if (o.parent_id === op.id) o.parent_id = null;
            if (o.supported_by === op.id) {
              o.supported_by = null;
              if (o.support === "on_object") o.support = "grounded";
            }
          }
        }
        break;
      }
      case "set_environment":
        next.environment = normalizeEnvironment({ ...next.environment, ...op.set } as G.Environment);
        break;
      case "set_style":
        next.style = { ...next.style, ...(op.set as Partial<Scene["style"]>) };
        break;
      case "apply_preset": {
        const shot = next.shots.find((s) => s.id === op.shot_id);
        if (!shot) throw new LocalPatchError("invalid_patch", `No shot with ID "${op.shot_id}".`);
        try {
          shot.keyframes = presetKeyframes(next, op.preset, shot.focus_target, shot.duration_s, op.preset_params ?? null, shot);
        } catch (e) {
          throw new LocalPatchError("invalid_patch", e instanceof Error ? e.message : String(e));
        }
        shot.preset = op.preset;
        shot.preset_params = op.preset_params ?? null;
        break;
      }
    }
  }
  for (const s of next.shots) {
    if (!next.objects.some((o) => o.id === s.focus_target)) {
      throw new LocalPatchError(
        "invalid_patch",
        `Shot "${s.id}" is focused on "${s.focus_target}", which no longer exists. Retarget the shot first.`,
      );
    }
  }
  next.shots.sort((a, b) => a.order - b.order);
  return next;
}

/** A new unique ID derived from `base` (e.g. car_1 → car_2). */
export function uniqueId(scene: Scene, base: string): string {
  const ids = allIds(scene);
  const stem = base.replace(/_\d+$/, "").replace(/[^a-z0-9_]/g, "_").replace(/^[^a-z]+/, "") || "obj";
  const clipped = stem.slice(0, 40);
  for (let i = 1; i < 10000; i++) {
    const id = `${clipped}_${i}`;
    if (!ids.has(id)) return id;
  }
  return `${clipped}_${Date.now() % 100000}`;
}

/** Round to 4 decimals like the server's canonical form, to keep patches tidy. */
export function r4(x: number): number {
  return mu.pyRound(x, 4);
}

export function r4v<T extends number[]>(v: T): T {
  return v.map(r4) as T;
}
