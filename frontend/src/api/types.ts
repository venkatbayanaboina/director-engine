/** API resource types (docs/06). Scene payloads use the generated schema types. */
import type { SceneGraph } from "../schema-types/scene";
import type { PatchOp, ValidationReport } from "../scene/types";

export interface ApiErrorBody {
  error: { code: string; message: string; details?: unknown; request_id?: string };
}

export interface SceneSummary {
  scene_id: string;
  title?: string;
  current_version?: number;
  version?: number;
  created_at?: string;
  updated_at?: string;
}

export interface Project {
  id: string;
  name: string;
  created_at?: string;
  scenes?: SceneSummary[];
}

export interface Paged<T> {
  items: T[];
  next_cursor?: string | null;
}

export interface SceneResponse {
  scene_id?: string;
  version: number;
  scene: SceneGraph;
  validation_report?: ValidationReport;
}

export interface GenerateRequest {
  prompt: string;
  style?: string;
  camera_preset?: string;
  options?: { llm_provider?: string };
}

export interface GenerateResponse {
  scene_id: string;
  version: number;
  scene: SceneGraph;
  validation_report: ValidationReport;
  timings_ms?: Record<string, number>;
}

export interface PatchResponse {
  version: number;
  scene: SceneGraph;
  validation_report: ValidationReport;
}

export interface ChatEditResponse extends PatchResponse {
  ops: PatchOp[];
  assistant_message: string;
}

export interface VersionInfo {
  version: number;
  source: string;
  parent_version: number | null;
  created_at: string;
  summary: string;
}

export interface Lock {
  lock_id: string;
  scene_id: string;
  version: number;
  scene_hash: string;
  created_at?: string;
  scene?: SceneGraph;
}

export type PassName = "depth" | "normal" | "edge" | "clay" | "seg";

export interface PassesRequest {
  passes: PassName[];
  resolution: [number, number];
  preview_mp4: boolean;
}

export interface PassSetResult {
  pass_set_id: string;
  cached: boolean;
  lock_id?: string;
  shot_id?: string;
  passes?: PassName[];
  frame_count: number;
  fps: number;
  urls: Partial<Record<PassName | "camera" | "preview_mp4" | "zip", string | null>>;
}

/** The parts of camera.json the UI reads (pass-set contract; `segmentation` from FR-PAS-09). */
export interface CameraJson {
  version?: string;
  fps?: number;
  frame_count?: number;
  width?: number;
  height?: number;
  segmentation?: Record<string, string>;
}

export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";
export type JobType = "passes" | "render" | "score" | "asset" | "sequence" | "upscale" | "look";

export interface Job {
  id: string;
  type: JobType;
  status: JobStatus;
  progress: number;
  stage?: string;
  created_at?: string;
  started_at?: string | null;
  finished_at?: string | null;
  result?: unknown;
  error?: { code?: string; message?: string } | string | null;
}

export type Tier = "draft" | "standard" | "high";

export interface RenderRequest {
  backend: string;
  tier: Tier;
  controls: string[];
  seed?: number | null;
  shot_prompt_override?: string | null;
  auto_retry?: { enabled: boolean; max_retries: number };
  side_by_side?: boolean;
  first_frame_anchor?: FirstFrameAnchor | null;
  upscale?: UpscaleOptions | null;
  /** Q6: start from the shot's picked look (default true on the server). */
  use_look?: boolean;
}

/** Q6: one look draft = the shot's first frame rendered with one seed. */
export interface LookDraft {
  seed: number;
  image: string;
  url: string;
  resolution?: [number, number];
  gpu_seconds?: number;
  cost_estimate_usd?: number;
}

/** f0-1: what the shot's first frame shows (from the seg pass); drafts leave the rest out. */
export interface FirstFrameObject {
  id: string;
  name: string;
  category: string;
  coverage: number;
  enters_later?: boolean;
}

export interface FirstFrameView {
  version: string;
  visible: FirstFrameObject[];
  not_in_view: FirstFrameObject[];
  negative_terms: string[];
}

export interface LookDraftSet {
  draft_set_id: string;
  shot_id: string;
  backend: string;
  tier?: string;
  prompt?: string;
  first_frame?: FirstFrameView | null;
  drafts: LookDraft[];
  cost_estimate_usd?: number;
  created_at?: string;
}

/** Q6: the picked look of a shot; renders of that shot start from it (frame 0). */
export interface Look {
  sha256: string;
  seed: number;
  draft_set_id: string;
  url: string;
  backend?: string;
  resolution?: [number, number];
  picked_at?: string;
}

export interface LookDraftsRequest {
  backend: string;
  tier?: Tier;
  controls?: string[];
  count?: number;
  seed?: number | null;
}

/** ADR-018: upscale the scored take as the last render stage. */
export interface UpscaleOptions {
  target: "1080p" | "1440p" | "2160p";
  model: string;
  only_if_passed?: boolean;
}

export interface UpscaleVariant {
  key: string;
  target: string;
  model: string;
  simulated: boolean;
  resolution: [number, number];
  source_resolution: [number, number];
  frames: number;
  fps: number;
  url: string;
  gpu?: { type?: string; seconds?: number; cost_estimate_usd?: number; projected_cost_usd?: number };
  provenance?: { c2pa?: boolean; c2pa_status?: string; watermark?: string | null } | null;
  extra?: { watermark?: { method?: string; confidence?: number } };
}

export interface UpscalerInfo {
  id: string;
  display_name: string;
  license: string;
  remote: boolean;
  available: boolean;
  simulated: boolean;
  targets: string[];
  notes?: string;
}

export type AnchorModel = "qwen_image_controlnet" | "flux2_klein" | "sdxl_controlnet";

export interface FirstFrameAnchor {
  enabled: boolean;
  model: AnchorModel | string;
}

export interface CameraLockScore {
  score: number;
  formula_version: string;
  edge_f1: number;
  depth_absrel: number;
  rot_err_deg: number;
  trans_err: number;
  passed: boolean;
}

export interface Render {
  render_id: string;
  lock_id: string;
  shot_id: string;
  backend: string;
  model_versions?: Record<string, string>;
  tier: Tier;
  seed: number;
  prompt?: string;
  template_version?: string;
  input_hash?: string;
  frames?: number;
  fps?: number;
  resolution?: [number, number];
  urls: { video?: string; side_by_side?: string; upscaled?: Record<string, string> };
  gpu?: { type?: string; seconds?: number; cost_estimate_usd?: number; cold_start_s?: number };
  camera_lock?: CameraLockScore | null;
  created_at?: string;
  job_id?: string;
  first_frame_anchor?: FirstFrameAnchor | null;
  look?: { sha256: string; seed?: number; draft_set_id?: string; url?: string } | null;
  segments?: { frames: [number, number]; gpu_seconds?: number; continued?: boolean }[];
  identity?: Record<string, unknown> | null;
  upscales?: UpscaleVariant[];
}

export interface SequenceShot {
  shot_id: string;
  render_id: string;
  duration_s: number;
  frames?: number;
  source_fps?: number;
}

export interface Sequence {
  sequence_id: string;
  lock_id: string;
  url: string;
  duration_s: number;
  fps: number;
  frames: number;
  resolution?: [number, number];
  shots: SequenceShot[];
  job_id?: string;
  created_at?: string;
}

export interface RerenderResponse {
  lock_id: string;
  base_lock_id: string;
  changed: string[];
  unchanged: string[];
  hashes: Record<string, string>;
  jobs: { shot_id: string; job_id: string; seed?: number; status?: string }[];
}

export interface ReferenceImage {
  image_id: string;
  project_id?: string;
  url: string;
  width?: number;
  height?: number;
  format?: string;
  bytes?: number;
  created_at?: string;
}

export interface AssetGenerateRequest {
  object_name: string;
  category: string;
  dimensions: [number, number, number];
  image_ref?: string | null;
  scene_id?: string;
  object_id?: string;
}

export interface AssetGenerateResponse {
  job_id: string;
  cached: boolean;
  status: JobStatus;
  result?: { asset_id: string; cached: boolean; asset?: AssetInfo };
}

export interface AssetUploadMeta {
  license: string;
  author: string;
  source_url: string;
  name?: string;
  category?: string;
  project_id?: string;
}

export interface BackendInfo {
  id: string;
  name?: string;
  fps?: number;
  frame_rule?: string;
  tiers?: string[];
  controls?: string[][] | string[];
  available?: boolean;
  [k: string]: unknown;
}

export interface AssetInfo {
  asset_id: string;
  name?: string;
  category?: string;
  license?: string;
  author?: string;
  source_url?: string;
  glb_url: string;
  tags?: string[];
  kind?: "library" | "generated" | "upload" | string;
  checked_on?: string;
  bytes?: number;
  dimensions?: number[];
  meta?: Record<string, unknown>;
  deduplicated?: boolean;
}

export type WsEvent =
  | { type: "job.progress"; job_id: string; progress: number; stage?: string }
  | { type: "job.completed"; job_id: string; status: JobStatus; result?: unknown; error?: Job["error"] }
  | { type: "scene.updated"; scene_id: string; version: number; source?: string };
