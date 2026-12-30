/** Fill schema defaults (docs/05 §4) so the client always works with a fully-resolved Scene. */
import type * as G from "../schema-types/scene";
import type {
  CameraKeyframe,
  Environment,
  Light,
  Scene,
  SceneObject,
  Shot,
  ValidationReport,
  Vec2,
  Vec3,
} from "./types";

type Loose<T> = { [K in keyof T]?: T[K] | null };

function vec3(v: unknown, d: Vec3): Vec3 {
  if (
    Array.isArray(v) &&
    v.length === 3 &&
    v.every((x) => typeof x === "number")
  ) {
    return [v[0] as number, v[1] as number, v[2] as number];
  }
  return [...d];
}

function vec3OrNull(v: unknown): Vec3 | null {
  if (
    Array.isArray(v) &&
    v.length === 3 &&
    v.every((x) => typeof x === "number")
  ) {
    return [v[0] as number, v[1] as number, v[2] as number];
  }
  return null;
}

function vec2(v: unknown, d: Vec2): Vec2 {
  if (
    Array.isArray(v) &&
    v.length === 2 &&
    v.every((x) => typeof x === "number")
  ) {
    return [v[0] as number, v[1] as number];
  }
  return [...d];
}

export function normalizeEnvironment(
  e: Loose<G.Environment> | undefined | null,
): Environment {
  const env = e ?? {};
  const ground = env.ground ?? {};
  const sky = env.sky ?? {};
  return {
    floor_y: env.floor_y ?? 0.0,
    ground: {
      kind: ground.kind ?? "plane",
      size: vec2(ground.size, [50, 50]),
      color: ground.color ?? "#808080",
      material_hint: ground.material_hint ?? "",
    },
    sky: {
      kind: sky.kind ?? "gradient",
      top: sky.top ?? "#87a9d6",
      bottom: sky.bottom ?? "#dfe8f2",
    },
    time_of_day: env.time_of_day ?? "day",
    weather: env.weather ?? "clear",
    bounds: vec3(env.bounds, [100, 100, 100]),
  };
}

export function normalizeObject(o: G.SceneObject): SceneObject {
  return {
    id: o.id,
    name: o.name,
    category: o.category,
    asset:
      o.asset.kind === undefined || o.asset.kind === "primitive"
        ? { kind: "primitive", shape: (o.asset as G.PrimitiveAsset).shape }
        : { kind: o.asset.kind, asset_id: (o.asset as G.RefAsset).asset_id },
    shape_params: o.shape_params ?? null,
    position: vec3(o.position, [0, 0, 0]),
    rotation_deg: vec3(o.rotation_deg, [0, 0, 0]),
    dimensions: vec3(o.dimensions, [1, 1, 1]),
    scale: vec3(o.scale, [1, 1, 1]),
    color: o.color ?? null,
    material_hint: o.material_hint ?? "",
    emissive: o.emissive ?? false,
    emission_strength: o.emission_strength ?? 1,
    layer: o.layer ?? "scene",
    scatter: o.scatter
      ? {
          count: o.scatter.count,
          region: o.scatter.region ?? "box",
          region_size: vec3(o.scatter.region_size, [10, 10, 10]),
          inner_ratio: o.scatter.inner_ratio ?? 0,
          seed: o.scatter.seed ?? 0,
          scale_jitter: o.scatter.scale_jitter ?? 0,
          rotation_jitter_deg: o.scatter.rotation_jitter_deg ?? 0,
        }
      : null,
    support: o.support ?? "grounded",
    supported_by: o.supported_by ?? null,
    parent_id: o.parent_id ?? null,
    solid: o.solid ?? true,
    locked: o.locked ?? false,
    visible: o.visible ?? true,
    tags: o.tags ?? [],
    references: o.references ?? null,
  };
}

export function normalizeLight(l: G.Light): Light {
  return {
    id: l.id,
    type: l.type,
    color: l.color ?? "#ffffff",
    intensity: l.intensity,
    position: vec3OrNull(l.position),
    direction: vec3OrNull(l.direction),
    size: Array.isArray(l.size) ? vec2(l.size, [1, 1]) : null,
    spot_angle_deg: l.spot_angle_deg ?? null,
    cast_shadows: l.cast_shadows ?? true,
    attached_to: l.attached_to ?? null,
  };
}

export function normalizeKeyframe(k: G.CameraKeyframe): CameraKeyframe {
  return {
    t: k.t,
    position: vec3(k.position, [0, 0, 0]),
    look_at: vec3(k.look_at, [0, 0, -1]),
    focal_length_mm: k.focal_length_mm ?? 35.0,
    roll_deg: k.roll_deg ?? 0.0,
    interp: k.interp ?? "ease_in_out",
  };
}

export function normalizeShot(s: G.Shot): Shot {
  return {
    id: s.id,
    name: s.name ?? "",
    order: s.order,
    duration_s: s.duration_s,
    preset: s.preset,
    preset_params: s.preset_params ?? null,
    focus_target: s.focus_target,
    keyframes: s.keyframes.map(normalizeKeyframe),
    shot_prompt: s.shot_prompt ?? "",
    object_motion: (s.object_motion ?? []).map((tr) => ({
      object_id: tr.object_id,
      keyframes: tr.keyframes.map((k) => ({
        t: k.t,
        position: [k.position[0], k.position[1], k.position[2]] as Vec3,
        rotation_deg: k.rotation_deg ? ([k.rotation_deg[0], k.rotation_deg[1], k.rotation_deg[2]] as Vec3) : null,
        scale: k.scale ? ([k.scale[0], k.scale[1], k.scale[2]] as Vec3) : null,
        interp: k.interp ?? "ease_in_out",
      })),
    })),
  };
}

export function normalizeScene(raw: G.SceneGraph | Scene): Scene {
  const g = raw as G.SceneGraph;
  const style = g.style ?? {};
  const render = g.render ?? {};
  return {
    schema_version: "1.1",
    scene_id: g.scene_id ?? "scn_draft",
    title: g.title ?? "Untitled scene",
    prompt: g.prompt ?? "",
    style: {
      look: style.look ?? "cinematic photoreal",
      mood: style.mood ?? "",
      notes: style.notes ?? "",
      palette: style.palette ?? "",
    },
    environment: normalizeEnvironment(g.environment),
    render: {
      fps: render.fps ?? 24,
      resolution: vec2(render.resolution, [1280, 720]),
    },
    objects: (g.objects ?? []).map(normalizeObject),
    lights: (g.lights ?? []).map(normalizeLight),
    shots: [...(g.shots ?? [])]
      .map(normalizeShot)
      .sort((a, b) => a.order - b.order),
  };
}

export function normalizeReport(r: unknown): ValidationReport {
  const rep = (r ?? {}) as Partial<ValidationReport>;
  return {
    fixes: Array.isArray(rep.fixes) ? rep.fixes : [],
    warnings: Array.isArray(rep.warnings) ? rep.warnings : [],
    errors: Array.isArray(rep.errors) ? rep.errors : [],
    advice: Array.isArray(rep.advice) ? rep.advice : [],
  };
}

const FIX_NAMES: Record<string, string> = {
  V2: "snapped to ground",
  V3: "placed on support",
  V4: "overlap resolved",
  V5: "clamped into bounds",
  V6: "camera moved for line of sight",
  V7: "camera moved out of object",
  normalize: "defaults filled",
};

/** Same wording as ValidationReport.summary() in backend/app/schemas/report.py. */
export function reportSummary(report: ValidationReport): string {
  const counts = new Map<string, number>();
  for (const f of report.fixes)
    counts.set(f.rule, (counts.get(f.rule) ?? 0) + 1);
  const parts = [...counts.entries()]
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    .filter(([rule]) => rule !== "normalize")
    .map(([rule, n]) => `${n} ${FIX_NAMES[rule] ?? rule}`);
  if (report.warnings.length)
    parts.push(`${report.warnings.length} warning(s)`);
  return parts.length ? parts.join(", ") : "no fixes needed";
}
