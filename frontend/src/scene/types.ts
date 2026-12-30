/**
 * Resolved scene-graph types: the generated schema types (src/schema-types, GENERATED from the
 * Pydantic models) with every defaulted field filled in. `normalizeScene` turns a raw SceneGraph
 * (e.g. from the API or an import) into this shape, so UI code never has to re-apply defaults.
 */
import type * as G from "../schema-types/scene";

export type Vec3 = [number, number, number];
export type Vec2 = [number, number];

export type Shape = G.Shape;
export type Preset = G.Preset;
export type Interp = G.Interp;
export type Support = G.Support;
export type LightType = G.Type;
export type TimeOfDay = G.TimeOfDay;
export type Weather = G.Weather;
export type Asset = { kind: "primitive"; shape: Shape } | { kind: G.Kind3; asset_id: string };

export interface Environment {
  floor_y: number;
  ground: { kind: G.Kind; size: Vec2; color: string; material_hint: string };
  sky: { kind: G.Kind1; top: string; bottom: string };
  time_of_day: TimeOfDay;
  weather: Weather;
  bounds: Vec3;
}

export type Layer = "scene" | "backdrop";
export type ScatterRegion = "box" | "ring" | "shell";

export interface Scatter {
  count: number;
  region: ScatterRegion;
  region_size: Vec3;
  inner_ratio: number;
  seed: number;
  scale_jitter: number;
  rotation_jitter_deg: number;
}

export interface SceneObject {
  id: string;
  name: string;
  category: string;
  asset: Asset;
  shape_params: Record<string, unknown> | null;
  position: Vec3;
  rotation_deg: Vec3;
  dimensions: Vec3;
  scale: Vec3;
  color: string | null;
  material_hint: string;
  emissive: boolean;
  emission_strength: number;
  layer: Layer;
  scatter: Scatter | null;
  support: Support;
  supported_by: string | null;
  parent_id: string | null;
  solid: boolean;
  locked: boolean;
  visible: boolean;
  tags: string[];
  references: G.References | null;
}

export interface Light {
  id: string;
  type: LightType;
  color: string;
  intensity: number;
  position: Vec3 | null;
  direction: Vec3 | null;
  size: Vec2 | null;
  spot_angle_deg: number | null;
  cast_shadows: boolean;
  attached_to: string | null;
}

export interface CameraKeyframe {
  t: number;
  position: Vec3;
  look_at: Vec3;
  focal_length_mm: number;
  roll_deg: number;
  interp: Interp;
}

/** A moving object's local transform at shot time t (schema 1.1, motion mot-1). */
export interface ObjectKeyframe {
  t: number;
  position: Vec3;
  /** null: the object's own rotation */
  rotation_deg: Vec3 | null;
  /** null: the object's own scale */
  scale: Vec3 | null;
  interp: Interp;
}

export interface ObjectTrack {
  object_id: string;
  keyframes: ObjectKeyframe[];
}

export interface Shot {
  id: string;
  name: string;
  order: number;
  duration_s: number;
  preset: Preset;
  preset_params: Record<string, number> | null;
  focus_target: string;
  keyframes: CameraKeyframe[];
  shot_prompt: string;
  object_motion: ObjectTrack[];
}

export interface Scene {
  schema_version: "1.0" | "1.1";
  scene_id: string;
  title: string;
  prompt: string;
  style: { look: string; mood: string; notes: string; palette: string };
  environment: Environment;
  render: { fps: number; resolution: Vec2 };
  objects: SceneObject[];
  lights: Light[];
  shots: Shot[];
}

export type NodeTarget = "object" | "light" | "shot";

/** Patch operations (docs/05 §9); mirrors src/schema-types/patch.ts with `op` required. */
export type PatchOp =
  | { op: "add"; target: NodeTarget; value: Record<string, unknown> }
  | { op: "update"; target: NodeTarget; id: string; set: Record<string, unknown> }
  | { op: "remove"; target: NodeTarget; id: string }
  | { op: "set_environment"; set: Record<string, unknown> }
  | { op: "set_style"; set: Record<string, unknown> }
  | { op: "apply_preset"; shot_id: string; preset: Preset; preset_params?: Record<string, number> | null };

export interface Fix {
  rule: string;
  id: string;
  field?: string;
  before?: unknown;
  after?: unknown;
  message?: string;
}

export interface Issue {
  rule: string;
  id?: string | null;
  path?: string | null;
  message: string;
}

export interface ValidationReport {
  fixes: Fix[];
  warnings: Issue[];
  errors: Issue[];
  /** Look advice for the video model (L1–L3); shown quietly, never auto-fixed. */
  advice: Issue[];
}
