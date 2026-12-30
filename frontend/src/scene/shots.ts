/**
 * Multi-shot helpers (FR-CAM-05): timeline order, patch building for add / duplicate / delete /
 * reorder, and the sequence time map used by "Sequence" playback (FR-VID-13 order = shot `order`).
 * Pure functions — no store access — so they are unit-tested directly.
 */
import { frameCount, presetKeyframes } from "../camera/camera";
import { r4, uniqueId } from "./patch";
import type { PatchOp, Preset, Scene, Shot } from "./types";

export const MAX_SHOTS = 48; // backend schema MAX_SHOTS
export const DEFAULT_SHOT_DURATION = 5;

/** Shots in timeline order (order, then id — the backend's tie-break). */
export function sortedShots<T extends Pick<Shot, "id" | "order">>(shots: readonly T[]): T[] {
  return [...shots].sort((a, b) => a.order - b.order || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
}

/** Update ops that give `ids` (in this order) orders 0..n-1, only for shots whose order changes. */
function orderOps(scene: Pick<Scene, "shots">, ids: readonly string[], skip?: string): PatchOp[] {
  const ops: PatchOp[] = [];
  ids.forEach((id, i) => {
    if (id === skip) return;
    const cur = scene.shots.find((s) => s.id === id);
    if (cur && cur.order !== i) ops.push({ op: "update", target: "shot", id, set: { order: i } });
  });
  return ops;
}

/**
 * Move shot `shotId` to position `toIndex` (0-based, in the order *after* removing it from the list).
 * Returns the patch ops (empty when nothing changes).
 */
export function buildReorderOps(scene: Pick<Scene, "shots">, shotId: string, toIndex: number): PatchOp[] {
  const ids = sortedShots(scene.shots).map((s) => s.id);
  const from = ids.indexOf(shotId);
  if (from < 0) return [];
  ids.splice(from, 1);
  const to = Math.max(0, Math.min(ids.length, Math.round(toIndex)));
  ids.splice(to, 0, shotId);
  return orderOps(scene, ids);
}

export interface NewShotOptions {
  preset: Exclude<Preset, "custom">;
  focusTarget: string;
  name?: string;
  durationS?: number;
}

/** Add a shot at the end of the timeline with preset keyframes around the focus target. */
export function buildAddShotOps(scene: Scene, opts: NewShotOptions): { id: string; ops: PatchOp[] } | { error: string } {
  if (scene.shots.length >= MAX_SHOTS) return { error: `A scene can hold at most ${MAX_SHOTS} shots.` };
  if (!scene.objects.some((o) => o.id === opts.focusTarget)) return { error: `Focus target "${opts.focusTarget}" does not exist.` };
  const id = uniqueId(scene, "shot");
  const duration = opts.durationS ?? DEFAULT_SHOT_DURATION;
  let keyframes;
  try {
    keyframes = presetKeyframes(scene, opts.preset, opts.focusTarget, duration, null);
  } catch (e) {
    return { error: e instanceof Error ? e.message : String(e) };
  }
  const order = scene.shots.length ? Math.max(...scene.shots.map((s) => s.order)) + 1 : 0;
  const focus = scene.objects.find((o) => o.id === opts.focusTarget);
  const name = (opts.name?.trim() || `${opts.preset.replace("_", " ")} on ${focus?.name ?? opts.focusTarget}`).slice(0, 120);
  const value: Record<string, unknown> = {
    id,
    name,
    order: Math.min(1000, order),
    duration_s: duration,
    preset: opts.preset,
    preset_params: null,
    focus_target: opts.focusTarget,
    keyframes,
    shot_prompt: "",
  };
  return { id, ops: [{ op: "add", target: "shot", value }] };
}

/** Copy a shot right after the original; later shots move one place down. */
export function buildDuplicateShotOps(scene: Scene, shotId: string): { id: string; ops: PatchOp[] } | { error: string } {
  if (scene.shots.length >= MAX_SHOTS) return { error: `A scene can hold at most ${MAX_SHOTS} shots.` };
  const src = scene.shots.find((s) => s.id === shotId);
  if (!src) return { error: `No shot "${shotId}".` };
  const id = uniqueId(scene, src.id);
  const ids = sortedShots(scene.shots).map((s) => s.id);
  ids.splice(ids.indexOf(src.id) + 1, 0, id);
  const value: Record<string, unknown> = {
    ...structuredClone(src),
    id,
    name: `${src.name || src.id} copy`.slice(0, 120),
    order: ids.indexOf(id),
  };
  return { id, ops: [{ op: "add", target: "shot", value }, ...orderOps(scene, ids, id)] };
}

/** Remove a shot; null when it is the last one (a scene needs ≥ 1 shot). */
export function buildDeleteShotOps(scene: Pick<Scene, "shots">, shotId: string): PatchOp[] | null {
  if (scene.shots.length <= 1 || !scene.shots.some((s) => s.id === shotId)) return null;
  return [{ op: "remove", target: "shot", id: shotId }];
}

// ---------------------------------------------------------------- sequence time map
export interface SequenceSegment {
  shotId: string;
  /** first global frame of the shot */
  start: number;
  /** frames the shot occupies in the sequence = round(duration · fps) (its end frame is the next cut) */
  frames: number;
  startS: number;
  durationS: number;
}

export interface SequenceLayout {
  fps: number;
  segments: SequenceSegment[];
  /** global frames 0..totalFrames-1; the last one is the final frame of the last shot */
  totalFrames: number;
  durationS: number;
}

export function sequenceLayout(shots: readonly Pick<Shot, "id" | "order" | "duration_s">[], fps: number): SequenceLayout {
  const segments: SequenceSegment[] = [];
  let start = 0;
  let startS = 0;
  for (const s of sortedShots(shots)) {
    const frames = Math.max(1, Math.round(s.duration_s * fps));
    segments.push({ shotId: s.id, start, frames, startS: r4(startS), durationS: s.duration_s });
    start += frames;
    startS += s.duration_s;
  }
  return { fps, segments, totalFrames: segments.length ? start + 1 : 0, durationS: r4(startS) };
}

export interface SequenceLocation {
  index: number;
  shotId: string;
  /** frame inside the shot (0..frameCount(duration)-1) */
  localFrame: number;
  /** seconds inside the shot */
  localT: number;
}

/** Global sequence frame → (shot, local frame). Clamped to the sequence. */
export function locateSequenceFrame(layout: SequenceLayout, globalFrame: number): SequenceLocation | null {
  const segs = layout.segments;
  if (!segs.length) return null;
  const g = Math.max(0, Math.min(layout.totalFrames - 1, Math.floor(globalFrame)));
  let i = segs.length - 1;
  for (let k = 0; k < segs.length; k++) {
    const seg = segs[k] as SequenceSegment;
    if (g < seg.start + seg.frames) {
      i = k;
      break;
    }
  }
  const seg = segs[i] as SequenceSegment;
  const maxLocal = frameCount(seg.durationS, layout.fps) - 1;
  const localFrame = Math.min(maxLocal, g - seg.start);
  return { index: i, shotId: seg.shotId, localFrame, localT: localFrame / layout.fps };
}

/** (shot, local frame) → global sequence frame. */
export function sequenceFrameOf(layout: SequenceLayout, shotId: string, localFrame: number): number {
  const seg = layout.segments.find((s) => s.shotId === shotId);
  if (!seg) return 0;
  const isLast = layout.segments.at(-1) === seg;
  return seg.start + Math.max(0, Math.min(isLast ? seg.frames : seg.frames - 1, Math.round(localFrame)));
}
