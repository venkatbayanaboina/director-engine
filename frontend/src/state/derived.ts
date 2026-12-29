/** Memoized derived data (per immutable scene/shot object). */
import { type FrameSample, sampleShot } from "../camera/camera";
import type { Scene, Shot } from "../scene/types";
import { useStore } from "./store";

const sampleCache = new WeakMap<Shot, Map<number, FrameSample[]>>();

/** Per-frame camera samples for a shot at the scene fps (sample_shot; ADR-012). */
export function samplesFor(shot: Shot, fps: number): FrameSample[] {
  let byFps = sampleCache.get(shot);
  if (!byFps) {
    byFps = new Map();
    sampleCache.set(shot, byFps);
  }
  let s = byFps.get(fps);
  if (!s) {
    s = sampleShot(shot, fps);
    byFps.set(fps, s);
  }
  return s;
}

export function activeShot(scene: Scene | null, activeShotId: string | null): Shot | null {
  if (!scene) return null;
  return scene.shots.find((s) => s.id === activeShotId) ?? scene.shots[0] ?? null;
}

export function useActiveShot(): Shot | null {
  const scene = useStore((s) => s.scene);
  const id = useStore((s) => s.activeShotId);
  return activeShot(scene, id);
}

export function useSamples(): FrameSample[] {
  const shot = useActiveShot();
  const fps = useStore((s) => s.scene?.render.fps ?? 24);
  return shot ? samplesFor(shot, fps) : [];
}
