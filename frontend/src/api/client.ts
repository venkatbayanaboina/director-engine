/**
 * Typed client for the Director Engine API v1 (docs/06). All paths are relative so the Vite dev
 * proxy (or the FastAPI static mount in production) serves them from the same origin.
 */
import type { SceneGraph } from "../schema-types/scene";
import type { PatchOp } from "../scene/types";
import type {
  ApiErrorBody,
  Look,
  LookDraftSet,
  LookDraftsRequest,
  AssetGenerateRequest,
  AssetGenerateResponse,
  AssetInfo,
  AssetUploadMeta,
  BackendInfo,
  ChatEditResponse,
  GenerateRequest,
  GenerateResponse,
  Job,
  JobStatus,
  Lock,
  PassSetResult,
  PassesRequest,
  PatchResponse,
  Project,
  ReferenceImage,
  Render,
  RenderRequest,
  RerenderResponse,
  SceneResponse,
  Sequence,
  VersionInfo,
  UpscalerInfo,
  UpscaleVariant,
} from "./types";

export const API_BASE = "/api/v1";
export const OFFLINE_MESSAGE = "API offline — start the backend with `make dev`, then press Retry.";

/** What to do next, per error code (NFR-USE-02). Appended when the server message has no advice. */
const NEXT_STEP: Record<string, string> = {
  api_offline: "Start the backend with `make dev`, then press Retry.",
  network_error: "Check that the backend is running (`make dev`) and try again.",
  bad_request: "Check the values you entered and try again.",
  validation_failed: "Fix the highlighted values and try again.",
  validation_error: "Fix the highlighted values and try again.",
  invalid_patch: "The edit could not be applied. Undo or adjust it and try again.",
  not_found: "It may have been deleted. Refresh the project list.",
  version_conflict: "The scene changed elsewhere. The latest version was loaded — repeat your edit if needed.",
  object_locked: "Unlock the object in the outliner, then try again.",
  lock_immutable: "Locks cannot be changed. Create a new lock from the current version.",
  llm_output_invalid: "The model could not produce a valid scene. Rephrase the prompt and try again.",
  unsupported_backend_params: "Pick different render settings (tier, controls or duration) for this backend.",
  llm_unavailable: "The language model is unreachable. Check DE_LLM_PROVIDER and your API key, then retry.",
  gpu_unavailable: "No GPU worker is available right now. Try again in a few minutes.",
  rate_limited: "Too many requests. Wait a moment and try again.",
  quota_exceeded: "Your quota is used up for this period.",
  payload_too_large: "Choose a smaller file.",
  unsupported_media_type: "Choose a file of the supported type.",
  license_not_allowed: "Pick a license from the allowed list.",
  external_reference: "Pack all textures and buffers into the .glb (no external files), then upload again.",
  glb_too_complex: "Simplify the model (fewer triangles, smaller textures), then upload again.",
  invalid_glb: "Re-export the model as a valid binary glTF (.glb), then upload again.",
  no_render: "Render the missing shots (and make sure they pass the Camera Lock check), or pick renders explicitly.",
  internal_error: "Something went wrong on the server. Check the backend logs and try again.",
};

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: unknown;
  readonly requestId: string | undefined;

  constructor(status: number, code: string, message: string, details?: unknown, requestId?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
    this.requestId = requestId;
  }

  /** Message for the user: what happened + what to do next. */
  get userMessage(): string {
    const next = NEXT_STEP[this.code];
    const base = this.message.trim().replace(/\s+$/, "");
    if (!next || base.includes(next)) return base;
    return `${base.replace(/\.?$/, ".")} ${next}`;
  }

  get offline(): boolean {
    return this.code === "api_offline" || this.code === "network_error";
  }
}

/** Human message for any thrown value. */
export function errorMessage(e: unknown): string {
  if (e instanceof ApiError) return e.userMessage;
  if (e instanceof Error) return e.message;
  return String(e);
}

function isErrorBody(x: unknown): x is ApiErrorBody {
  return (
    typeof x === "object" &&
    x !== null &&
    "error" in x &&
    typeof (x as ApiErrorBody).error === "object" &&
    typeof (x as ApiErrorBody).error?.message === "string"
  );
}

export interface RequestOptions {
  method?: string;
  body?: unknown;
  query?: Record<string, string | number | undefined>;
  signal?: AbortSignal;
}

export async function request<T>(path: string, opts: RequestOptions = {}): Promise<T> {
  const qs = opts.query
    ? Object.entries(opts.query)
        .filter(([, v]) => v !== undefined)
        .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(String(v))}`)
        .join("&")
    : "";
  const url = `${API_BASE}${path}${qs ? `?${qs}` : ""}`;
  return send<T>(url, {
    method: opts.method ?? "GET",
    headers: opts.body !== undefined ? { "Content-Type": "application/json" } : undefined,
    body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
    signal: opts.signal,
  });
}

/** multipart/form-data POST (uploads). The browser sets the boundary header itself. */
export async function requestForm<T>(path: string, form: FormData, signal?: AbortSignal): Promise<T> {
  return send<T>(`${API_BASE}${path}`, { method: "POST", body: form, signal });
}

async function send<T>(url: string, init: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, init);
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new ApiError(0, "api_offline", "API offline — the backend could not be reached.");
  }
  if (res.status === 204) return undefined as T;
  const text = await res.text();
  let data: unknown = undefined;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = undefined;
    }
  }
  if (!res.ok) {
    if (isErrorBody(data)) {
      const err = data.error;
      throw new ApiError(res.status, err.code, err.message, err.details, err.request_id);
    }
    // FastAPI default {"detail": ...} or a proxy error page (backend down → 500/502/503/504 from Vite).
    if (res.status >= 500 && data === undefined) {
      throw new ApiError(res.status, "api_offline", "API offline — the backend did not answer.");
    }
    if (res.status === 413) {
      throw new ApiError(413, "payload_too_large", "The file is too large for the server.");
    }
    const detail = (data as { detail?: unknown } | undefined)?.detail;
    const msg = typeof detail === "string" ? detail : `Request failed (${res.status} ${res.statusText}).`;
    throw new ApiError(res.status, res.status === 404 ? "not_found" : res.status >= 500 ? "internal_error" : "bad_request", msg, detail);
  }
  return data as T;
}

/** Accepts `[...]`, `{items: [...]}` or `{<key>: [...]}` list shapes. */
export function asList<T>(x: unknown, key?: string): T[] {
  if (Array.isArray(x)) return x as T[];
  if (x && typeof x === "object") {
    const o = x as Record<string, unknown>;
    if (Array.isArray(o.items)) return o.items as T[];
    if (key && Array.isArray(o[key])) return o[key] as T[];
  }
  return [];
}

function normalizeProject(p: Project & { project_id?: string }): Project {
  return { ...p, id: p.id ?? p.project_id ?? "" };
}

function normalizeJob(j: Job & { job_id?: string }): Job {
  return { ...j, id: j.id ?? j.job_id ?? "", progress: typeof j.progress === "number" ? j.progress : 0 };
}

const enc = encodeURIComponent;

export const api = {
  // ---------------------------------------------------------------- projects
  listProjects: async (): Promise<Project[]> =>
    asList<Project>(await request<unknown>("/projects"), "projects").map(normalizeProject),
  createProject: async (name: string): Promise<Project> =>
    normalizeProject(await request<Project>("/projects", { method: "POST", body: { name } })),
  getProject: async (id: string): Promise<Project> => normalizeProject(await request<Project>(`/projects/${enc(id)}`)),
  renameProject: async (id: string, name: string): Promise<Project> =>
    normalizeProject(await request<Project>(`/projects/${enc(id)}`, { method: "PATCH", body: { name } })),
  deleteProject: (id: string): Promise<void> => request<void>(`/projects/${enc(id)}`, { method: "DELETE" }),

  // ---------------------------------------------------------------- scenes
  generateScene: (projectId: string, body: GenerateRequest, signal?: AbortSignal): Promise<GenerateResponse> =>
    request<GenerateResponse>(`/projects/${enc(projectId)}/scenes:generate`, { method: "POST", body, signal }),
  importScene: (projectId: string, scene: SceneGraph): Promise<GenerateResponse> =>
    request<GenerateResponse>(`/projects/${enc(projectId)}/scenes:import`, { method: "POST", body: scene }),
  getScene: (sceneId: string, version?: number): Promise<SceneResponse> =>
    request<SceneResponse>(`/scenes/${enc(sceneId)}`, { query: { version } }),
  listVersions: async (sceneId: string): Promise<VersionInfo[]> =>
    asList<VersionInfo>(await request<unknown>(`/scenes/${enc(sceneId)}/versions`), "versions"),
  patchScene: (sceneId: string, baseVersion: number, ops: PatchOp[]): Promise<PatchResponse> =>
    request<PatchResponse>(`/scenes/${enc(sceneId)}/patch`, { method: "POST", body: { base_version: baseVersion, ops } }),
  chatEdit: (sceneId: string, baseVersion: number, instruction: string, signal?: AbortSignal): Promise<ChatEditResponse> =>
    request<ChatEditResponse>(`/scenes/${enc(sceneId)}/chat-edit`, {
      method: "POST",
      body: { base_version: baseVersion, instruction },
      signal,
    }),
  validateScene: (sceneId: string, scene: SceneGraph): Promise<{ scene: SceneGraph; validation_report: PatchResponse["validation_report"] }> =>
    request(`/scenes/${enc(sceneId)}/validate`, { method: "POST", body: { scene } }),
  revertScene: (sceneId: string, toVersion: number): Promise<PatchResponse> =>
    request<PatchResponse>(`/scenes/${enc(sceneId)}/revert`, { method: "POST", body: { to_version: toVersion } }),
  applyShotPreset: (
    sceneId: string,
    shotId: string,
    preset: string,
    presetParams: Record<string, number> | null,
  ): Promise<PatchResponse> =>
    request<PatchResponse>(`/scenes/${enc(sceneId)}/shots/${enc(shotId)}/preset`, {
      method: "POST",
      body: { preset, preset_params: presetParams },
    }),
  exportUrl: (sceneId: string, format: "json" | "glb", version?: number): string =>
    `${API_BASE}/scenes/${enc(sceneId)}/export?${version !== undefined ? `version=${version}&` : ""}format=${format}`,
  deleteScene: (sceneId: string): Promise<void> => request<void>(`/scenes/${enc(sceneId)}`, { method: "DELETE" }),

  // ---------------------------------------------------------------- locks, passes, renders
  createLock: (sceneId: string, version: number): Promise<Lock> =>
    request<Lock>(`/scenes/${enc(sceneId)}/locks`, { method: "POST", body: { version } }),
  getLock: (lockId: string): Promise<Lock> => request<Lock>(`/locks/${enc(lockId)}`),
  listLocks: async (sceneId: string): Promise<Lock[]> =>
    asList<Lock>(await request<unknown>(`/scenes/${enc(sceneId)}/locks`), "locks"),
  getPassSet: (passSetId: string): Promise<PassSetResult> => request<PassSetResult>(`/pass-sets/${enc(passSetId)}`),
  /** 202 → a queued job; 200 → the passes were cached and the job is already `succeeded` with its result. */
  startPasses: (lockId: string, shotId: string, body: PassesRequest): Promise<{ job_id: string; cached?: boolean; status?: JobStatus; result?: PassSetResult }> =>
    request(`/locks/${enc(lockId)}/shots/${enc(shotId)}/passes`, { method: "POST", body }),
  startRender: async (lockId: string, shotId: string, body: RenderRequest): Promise<string> =>
    (await request<{ job_id: string }>(`/locks/${enc(lockId)}/shots/${enc(shotId)}/renders`, { method: "POST", body })).job_id,
  getRender: (renderId: string): Promise<Render> => request<Render>(`/renders/${enc(renderId)}`),
  // Q6: look drafts (first frame only, several seeds) and the picked look of a shot
  startLookDrafts: (lockId: string, shotId: string, body: LookDraftsRequest): Promise<{ job_id: string; seeds: number[]; remote: boolean }> =>
    request(`/locks/${enc(lockId)}/shots/${enc(shotId)}/look-drafts`, { method: "POST", body }),
  getLook: (lockId: string, shotId: string): Promise<{ look: Look | null; draft_sets: LookDraftSet[] }> =>
    request(`/locks/${enc(lockId)}/shots/${enc(shotId)}/look`),
  pickLook: async (lockId: string, shotId: string, draftSetId: string, seed: number): Promise<Look> =>
    (await request<{ look: Look }>(`/locks/${enc(lockId)}/shots/${enc(shotId)}/look`, { method: "PUT", body: { draft_set_id: draftSetId, seed } })).look,
  clearLook: (lockId: string, shotId: string): Promise<void> =>
    request<void>(`/locks/${enc(lockId)}/shots/${enc(shotId)}/look`, { method: "DELETE" }),
  listRenders: async (lockId: string): Promise<Render[]> =>
    asList<Render>(await request<unknown>(`/locks/${enc(lockId)}/renders`), "renders"),
  scoreRender: async (renderId: string): Promise<string> =>
    (await request<{ job_id: string }>(`/renders/${enc(renderId)}/score`, { method: "POST" })).job_id,
  startSequence: async (lockId: string, shotIds: string[], renderIds?: Record<string, string>): Promise<string> =>
    (
      await request<{ job_id: string }>(`/locks/${enc(lockId)}/sequence`, {
        method: "POST",
        body: { shot_ids: shotIds, render_ids: renderIds && Object.keys(renderIds).length ? renderIds : null },
      })
    ).job_id,
  listSequences: async (lockId: string): Promise<Sequence[]> =>
    asList<Sequence>(await request<unknown>(`/locks/${enc(lockId)}/sequences`), "sequences"),
  getSequence: (sequenceId: string): Promise<Sequence> => request<Sequence>(`/sequences/${enc(sequenceId)}`),
  rerender: (lockId: string, baseLockId: string, render?: RenderRequest): Promise<RerenderResponse> =>
    request<RerenderResponse>(`/locks/${enc(lockId)}/rerender`, { method: "POST", body: { base_lock_id: baseLockId, render: render ?? null } }),
  listUpscalers: async (): Promise<UpscalerInfo[]> => asList<UpscalerInfo>(await request<unknown>("/upscalers"), "upscalers"),
  /** 202 → a queued `upscale` job; 200 → the variant already exists (`cached: true`). */
  startUpscale: (renderId: string, target: string, model: string): Promise<{ job_id?: string; cached: boolean; upscale?: UpscaleVariant }> =>
    request(`/renders/${enc(renderId)}/upscale`, { method: "POST", body: { target, model } }),
  listBackends: async (): Promise<BackendInfo[]> =>
    asList<BackendInfo & { name?: string; backend?: string }>(await request<unknown>("/backends"), "backends").map((b) => ({
      ...b,
      id: String(b.id ?? b.backend ?? b.name ?? ""),
    })),

  // ---------------------------------------------------------------- jobs
  getJob: async (jobId: string): Promise<Job> => normalizeJob(await request<Job>(`/jobs/${enc(jobId)}`)),
  listJobs: async (projectId: string, status?: JobStatus): Promise<Job[]> =>
    asList<Job>(await request<unknown>(`/projects/${enc(projectId)}/jobs`, { query: { status } }), "jobs").map(normalizeJob),
  cancelJob: (jobId: string): Promise<void> => request<void>(`/jobs/${enc(jobId)}/cancel`, { method: "POST" }),
  retryJob: async (jobId: string): Promise<string> => {
    const r = await request<{ job_id?: string; id?: string }>(`/jobs/${enc(jobId)}/retry`, { method: "POST" });
    return r.job_id ?? r.id ?? "";
  },

  // ---------------------------------------------------------------- assets
  listAssets: async (query: { category?: string; q?: string } = {}): Promise<AssetInfo[]> =>
    asList<AssetInfo>(await request<unknown>("/assets", { query }), "assets"),
  getAsset: (assetId: string): Promise<AssetInfo> => request<AssetInfo>(`/assets/${enc(assetId)}`),
  generateAsset: (body: AssetGenerateRequest): Promise<AssetGenerateResponse> =>
    request<AssetGenerateResponse>("/assets:generate", { method: "POST", body }),
  uploadAsset: (file: File, meta: AssetUploadMeta): Promise<AssetInfo> => {
    const form = new FormData();
    form.append("file", file, file.name);
    form.append("license", meta.license);
    form.append("author", meta.author);
    form.append("source_url", meta.source_url);
    if (meta.name) form.append("name", meta.name);
    if (meta.category) form.append("category", meta.category);
    if (meta.project_id) form.append("project_id", meta.project_id);
    return requestForm<AssetInfo>("/assets:upload", form);
  },

  // ---------------------------------------------------------------- identity references (FR-VID-11)
  uploadReference: (projectId: string, file: File): Promise<ReferenceImage> => {
    const form = new FormData();
    form.append("file", file, file.name);
    return requestForm<ReferenceImage>(`/projects/${enc(projectId)}/references`, form);
  },
  listReferences: async (projectId: string): Promise<ReferenceImage[]> =>
    asList<ReferenceImage>(await request<unknown>(`/projects/${enc(projectId)}/references`), "references"),
};

export type Api = typeof api;
