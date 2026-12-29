/** Upscale targets (ADR-018). Mirrors backend/app/video/upscale.py `output_size` exactly. */
export type UpscaleTarget = "1080p" | "1440p" | "2160p";

export const UPSCALE_TARGETS: { id: UpscaleTarget; label: string; box: [number, number] }[] = [
  { id: "1080p", label: "1080p · Full HD", box: [1920, 1080] },
  { id: "1440p", label: "1440p · QHD", box: [2560, 1440] },
  { id: "2160p", label: "4K UHD (2160p)", box: [3840, 2160] },
];

/** Largest size inside the target box with the source aspect ratio, in multiples of 8; null when not larger. */
export function upscaleSize(width: number, height: number, target: UpscaleTarget): [number, number] | null {
  const t = UPSCALE_TARGETS.find((x) => x.id === target);
  if (!t || width <= 0 || height <= 0) return null;
  const scale = Math.min(t.box[0] / width, t.box[1] / height);
  const w = Math.floor(Math.floor(width * scale) / 8) * 8;
  const h = Math.floor(Math.floor(height * scale) / 8) * 8;
  return w > width && h > height ? [w, h] : null;
}

/** Targets that would actually enlarge a render of this size. */
export function availableTargets(resolution: [number, number] | undefined): UpscaleTarget[] {
  if (!resolution) return UPSCALE_TARGETS.map((t) => t.id);
  return UPSCALE_TARGETS.filter((t) => upscaleSize(resolution[0], resolution[1], t.id) !== null).map((t) => t.id);
}

export function upscaleKey(target: UpscaleTarget, model: string): string {
  return `${target}_${model}`;
}
