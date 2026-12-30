/* eslint-disable */
/**
 * GENERATED — do not edit. Source: backend/app/schemas/generated/scene.schema.json
 * Regenerate with `npm run gen:types` (from frontend/).
 */

/**
 * @minItems 3
 * @maxItems 3
 */
export type Bounds = [number, number, number];
export type FloorY = number;
export type Color = string;
export type Kind = "plane" | "none";
export type MaterialHint = string;
/**
 * @minItems 2
 * @maxItems 2
 */
export type Size = [number, number];
export type Bottom = string;
export type Kind1 = "color" | "gradient";
export type Top = string;
export type TimeOfDay = "dawn" | "day" | "golden_hour" | "dusk" | "night";
export type Weather = "clear" | "overcast" | "rain" | "snow" | "fog";
export type AttachedTo = string | null;
export type CastShadows = boolean;
export type Color1 = string;
export type Direction = [number, number, number] | null;
export type Id = string;
export type Intensity = number;
export type Position = [number, number, number] | null;
export type Size1 = [number, number] | null;
export type SpotAngleDeg = number | null;
export type Type = "sun" | "point" | "spot" | "area";
/**
 * @maxItems 64
 */
export type Lights = Light[];
/**
 * @minItems 1
 * @maxItems 500
 */
export type Objects = [SceneObject, ...SceneObject[]];
export type Asset = PrimitiveAsset | RefAsset;
export type Kind2 = "primitive";
export type Shape = "box" | "plane" | "cylinder" | "sphere" | "cone" | "room_shell" | "stairs";
export type AssetId = string;
export type Kind3 = "library" | "generated" | "upload";
export type Category = string;
export type Color2 = string | null;
/**
 * @minItems 3
 * @maxItems 3
 */
export type Dimensions = [number, number, number];
export type EmissionStrength = number;
export type Emissive = boolean;
export type Id1 = string;
export type Layer = "scene" | "backdrop";
export type Locked = boolean;
export type MaterialHint1 = string;
export type Name = string;
export type ParentId = string | null;
/**
 * @minItems 3
 * @maxItems 3
 */
export type Position1 = [number, number, number];
/**
 * @maxItems 8
 */
export type ImageIds = string[];
/**
 * @minItems 3
 * @maxItems 3
 */
export type RotationDeg = [number, number, number];
/**
 * @minItems 3
 * @maxItems 3
 */
export type Scale = [number, number, number];
export type Count = number;
export type InnerRatio = number;
export type Region = "box" | "ring" | "shell";
/**
 * @minItems 3
 * @maxItems 3
 */
export type RegionSize = [number, number, number];
export type RotationJitterDeg = number;
export type ScaleJitter = number;
export type Seed = number;
export type ShapeParams = {
  [k: string]: unknown;
} | null;
export type Solid = boolean;
export type Support = "grounded" | "on_object" | "hanging" | "flying";
export type SupportedBy = string | null;
/**
 * @maxItems 32
 */
export type Tags = string[];
export type Visible = boolean;
export type Prompt = string;
export type Fps = number;
/**
 * @minItems 2
 * @maxItems 2
 */
export type Resolution = [number, number];
export type SceneId = string;
export type SchemaVersion = "1.0" | "1.1";
/**
 * @minItems 1
 * @maxItems 48
 */
export type Shots = [Shot, ...Shot[]];
export type DurationS = number;
export type FocusTarget = string;
export type Id2 = string;
/**
 * @minItems 2
 * @maxItems 64
 */
export type Keyframes = [CameraKeyframe, CameraKeyframe, ...CameraKeyframe[]];
export type FocalLengthMm = number;
export type Interp = "linear" | "ease_in_out";
/**
 * @minItems 3
 * @maxItems 3
 */
export type LookAt = [number, number, number];
/**
 * @minItems 3
 * @maxItems 3
 */
export type Position2 = [number, number, number];
export type RollDeg = number;
export type T = number;
export type Name1 = string;
/**
 * @minItems 1
 * @maxItems 64
 */
export type Keyframes1 = [ObjectKeyframe, ...ObjectKeyframe[]];
export type Interp1 = "linear" | "ease_in_out";
/**
 * @minItems 3
 * @maxItems 3
 */
export type Position3 = [number, number, number];
export type RotationDeg1 = [number, number, number] | null;
export type Scale1 = [number, number, number] | null;
export type T1 = number;
export type ObjectId = string;
/**
 * @maxItems 64
 */
export type ObjectMotion = ObjectTrack[];
export type Order = number;
export type Preset =
  | "static"
  | "orbit"
  | "dolly_in"
  | "dolly_out"
  | "pan"
  | "tilt"
  | "truck"
  | "crane"
  | "flythrough"
  | "custom";
export type PresetParams = {
  [k: string]: number;
} | null;
export type ShotPrompt = string;
export type Look = string;
export type Mood = string;
export type Notes = string;
export type Palette = string;
export type Title = string;

export interface SceneGraph {
  environment?: Environment;
  lights?: Lights;
  objects: Objects;
  prompt?: Prompt;
  render?: RenderSettings;
  scene_id?: SceneId;
  schema_version?: SchemaVersion;
  shots: Shots;
  style?: Style;
  title?: Title;
}
/**
 * This interface was referenced by `SceneGraph`'s JSON-Schema
 * via the `definition` "Environment".
 */
export interface Environment {
  bounds?: Bounds;
  floor_y?: FloorY;
  ground?: Ground;
  sky?: Sky;
  time_of_day?: TimeOfDay;
  weather?: Weather;
}
/**
 * This interface was referenced by `SceneGraph`'s JSON-Schema
 * via the `definition` "Ground".
 */
export interface Ground {
  color?: Color;
  kind?: Kind;
  material_hint?: MaterialHint;
  size?: Size;
}
/**
 * This interface was referenced by `SceneGraph`'s JSON-Schema
 * via the `definition` "Sky".
 */
export interface Sky {
  bottom?: Bottom;
  kind?: Kind1;
  top?: Top;
}
/**
 * This interface was referenced by `SceneGraph`'s JSON-Schema
 * via the `definition` "Light".
 */
export interface Light {
  attached_to?: AttachedTo;
  cast_shadows?: CastShadows;
  color?: Color1;
  direction?: Direction;
  id: Id;
  intensity: Intensity;
  position?: Position;
  size?: Size1;
  spot_angle_deg?: SpotAngleDeg;
  type: Type;
}
/**
 * This interface was referenced by `SceneGraph`'s JSON-Schema
 * via the `definition` "SceneObject".
 */
export interface SceneObject {
  asset: Asset;
  category: Category;
  color?: Color2;
  dimensions: Dimensions;
  emission_strength?: EmissionStrength;
  emissive?: Emissive;
  id: Id1;
  layer?: Layer;
  locked?: Locked;
  material_hint?: MaterialHint1;
  name: Name;
  parent_id?: ParentId;
  position: Position1;
  references?: References | null;
  rotation_deg?: RotationDeg;
  scale?: Scale;
  scatter?: Scatter | null;
  shape_params?: ShapeParams;
  solid?: Solid;
  support?: Support;
  supported_by?: SupportedBy;
  tags?: Tags;
  visible?: Visible;
}
/**
 * This interface was referenced by `SceneGraph`'s JSON-Schema
 * via the `definition` "PrimitiveAsset".
 */
export interface PrimitiveAsset {
  kind?: Kind2;
  shape: Shape;
}
/**
 * This interface was referenced by `SceneGraph`'s JSON-Schema
 * via the `definition` "RefAsset".
 */
export interface RefAsset {
  asset_id: AssetId;
  kind: Kind3;
}
/**
 * This interface was referenced by `SceneGraph`'s JSON-Schema
 * via the `definition` "References".
 */
export interface References {
  image_ids?: ImageIds;
}
/**
 * A group of `count` copies of the object (asteroids, a crowd, a forest), one scene-graph entry.
 *
 * Instances are placed deterministically from `seed` (app/scene/scatter.py, mirrored in the frontend)
 * inside a region centred on the object's position, in the object's local frame (so the object's
 * rotation and scale apply to the whole group). `region_size` is the region's full extent [x, y, z]:
 * box = a box; ring = a flat elliptical ring (y = thickness), hole = `inner_ratio` of the radius;
 * shell = an ellipsoid shell, hole = `inner_ratio`. A grounded group keeps every instance on the
 * ground (no vertical spread, yaw-only rotation jitter). Each instance is `dimensions` big times
 * 1 ± `scale_jitter`.
 *
 * This interface was referenced by `SceneGraph`'s JSON-Schema
 * via the `definition` "Scatter".
 */
export interface Scatter {
  count: Count;
  inner_ratio?: InnerRatio;
  region?: Region;
  region_size: RegionSize;
  rotation_jitter_deg?: RotationJitterDeg;
  scale_jitter?: ScaleJitter;
  seed?: Seed;
}
/**
 * This interface was referenced by `SceneGraph`'s JSON-Schema
 * via the `definition` "RenderSettings".
 */
export interface RenderSettings {
  fps?: Fps;
  resolution?: Resolution;
}
/**
 * This interface was referenced by `SceneGraph`'s JSON-Schema
 * via the `definition` "Shot".
 */
export interface Shot {
  duration_s: DurationS;
  focus_target: FocusTarget;
  id: Id2;
  keyframes: Keyframes;
  name?: Name1;
  object_motion?: ObjectMotion;
  order: Order;
  preset: Preset;
  preset_params?: PresetParams;
  shot_prompt?: ShotPrompt;
}
/**
 * This interface was referenced by `SceneGraph`'s JSON-Schema
 * via the `definition` "CameraKeyframe".
 */
export interface CameraKeyframe {
  focal_length_mm?: FocalLengthMm;
  interp?: Interp;
  look_at: LookAt;
  position: Position2;
  roll_deg?: RollDeg;
  t: T;
}
/**
 * Motion of one object (and its children, and lights attached to it) during a shot.
 *
 * This interface was referenced by `SceneGraph`'s JSON-Schema
 * via the `definition` "ObjectTrack".
 */
export interface ObjectTrack {
  keyframes: Keyframes1;
  object_id: ObjectId;
}
/**
 * A moving object's local transform at shot time t (same space as the object's own position).
 *
 * This interface was referenced by `SceneGraph`'s JSON-Schema
 * via the `definition` "ObjectKeyframe".
 */
export interface ObjectKeyframe {
  interp?: Interp1;
  position: Position3;
  rotation_deg?: RotationDeg1;
  scale?: Scale1;
  t: T1;
}
/**
 * This interface was referenced by `SceneGraph`'s JSON-Schema
 * via the `definition` "Style".
 */
export interface Style {
  look?: Look;
  mood?: Mood;
  notes?: Notes;
  palette?: Palette;
}
