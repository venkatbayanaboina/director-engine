/* eslint-disable */
/**
 * GENERATED — do not edit. Source: backend/app/schemas/generated/chat_edit_result.schema.json
 * Regenerate with `npm run gen:types` (from frontend/).
 */

export type AssistantMessage = string;
/**
 * @minItems 1
 * @maxItems 50
 */
export type Ops = [
  AddOp | UpdateOp | RemoveOp | SetEnvironmentOp | SetStyleOp | ApplyPresetOp,
  ...(AddOp | UpdateOp | RemoveOp | SetEnvironmentOp | SetStyleOp | ApplyPresetOp)[]
];
export type Op = "add";
export type Target = "object" | "light" | "shot";
export type Id = string;
export type Op1 = "update";
export type Target1 = "object" | "light" | "shot";
export type Id1 = string;
export type Op2 = "remove";
export type Target2 = "object" | "light" | "shot";
export type Op3 = "set_environment";
export type Op4 = "set_style";
export type Op5 = "apply_preset";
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
export type ShotId = string;

/**
 * What the LLM returns for a chat edit: ops plus a short message for the user.
 */
export interface ChatEditResult {
  assistant_message?: AssistantMessage;
  ops: Ops;
}
/**
 * This interface was referenced by `ChatEditResult`'s JSON-Schema
 * via the `definition` "AddOp".
 */
export interface AddOp {
  op?: Op;
  target: Target;
  value: Value;
}
export interface Value {
  [k: string]: unknown;
}
/**
 * This interface was referenced by `ChatEditResult`'s JSON-Schema
 * via the `definition` "UpdateOp".
 */
export interface UpdateOp {
  id: Id;
  op?: Op1;
  set: Set;
  target: Target1;
}
export interface Set {
  [k: string]: unknown;
}
/**
 * This interface was referenced by `ChatEditResult`'s JSON-Schema
 * via the `definition` "RemoveOp".
 */
export interface RemoveOp {
  id: Id1;
  op?: Op2;
  target: Target2;
}
/**
 * This interface was referenced by `ChatEditResult`'s JSON-Schema
 * via the `definition` "SetEnvironmentOp".
 */
export interface SetEnvironmentOp {
  op?: Op3;
  set: Set1;
}
export interface Set1 {
  [k: string]: unknown;
}
/**
 * Shallow merge into `style` (look, mood, notes, palette) — schema 1.1.
 *
 * This interface was referenced by `ChatEditResult`'s JSON-Schema
 * via the `definition` "SetStyleOp".
 */
export interface SetStyleOp {
  op?: Op4;
  set: Set2;
}
export interface Set2 {
  [k: string]: unknown;
}
/**
 * This interface was referenced by `ChatEditResult`'s JSON-Schema
 * via the `definition` "ApplyPresetOp".
 */
export interface ApplyPresetOp {
  op?: Op5;
  preset: Preset;
  preset_params?: PresetParams;
  shot_id: ShotId;
}
