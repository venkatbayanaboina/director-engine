/**
 * Application state (Zustand).
 *
 * Undo/redo strategy (FR-EDT-05): every undo entry is a *version transition* {before, after}, where
 * each side is a server version number plus the resolved scene snapshot at that version.
 *   undo → POST /scenes/{id}/revert {to_version: before.version}
 *   redo → POST /scenes/{id}/revert {to_version: after.version}
 * Server history is append-only, so the referenced versions always exist and a revert produces a new
 * version equal to the target (FR-EDT-06). This handles every edit type (gizmo, panel, chat, preset)
 * uniformly, needs no inverse-patch logic, and survives validator auto-fixes. In offline demo mode the
 * same entries are replayed locally from the snapshots. The stack keeps up to UNDO_LIMIT (200) steps.
 *
 * Edits are committed through a single serialized queue so each patch carries the latest base_version.
 * Gizmo/panel patches are applied optimistically with the local patch engine, then replaced by the
 * server's validated scene. On 409 version_conflict the latest version is fetched and the same ops are
 * re-applied once on top of it.
 */
import { create } from "zustand";
import { ApiError, api, errorMessage } from "../api/client";
import type { AssetInfo, AssetUploadMeta, Job, Lock, Project, ReferenceImage, SceneSummary, VersionInfo, WsEvent } from "../api/types";
import { validateGlbUpload, validateReferenceImage } from "../assets/validation";
import { connectProjectSocket, type ProjectSocket } from "../api/ws";
import { demoScene } from "../scene/demo";
import { normalizeReport, normalizeScene, reportSummary } from "../scene/normalize";
import { LocalPatchError, applyPatchLocal } from "../scene/patch";
import { type SequenceLayout, locateSequenceFrame, sequenceFrameOf, sequenceLayout } from "../scene/shots";
import type { PatchOp, Scene, ValidationReport } from "../scene/types";
import type { SceneGraph } from "../schema-types/scene";

export const UNDO_LIMIT = 200;

export type SelectionKind = "object" | "light" | "shot";
export interface Selection {
  kind: SelectionKind;
  id: string;
}

export interface Snapshot {
  version: number;
  scene: Scene;
}

export interface UndoEntry {
  label: string;
  before: Snapshot;
  after: Snapshot;
}

export interface Toast {
  id: number;
  kind: "info" | "success" | "warning" | "error";
  text: string;
  detail?: string[];
  /** Validation-report toasts replace each other instead of stacking. */
  report?: boolean;
}

export interface ChatEntry {
  id: number;
  role: "user" | "assistant" | "error";
  text: string;
  ops?: PatchOp[];
  summary?: string;
}

export interface TrackedJob extends Job {
  label: string;
  lockId?: string;
  shotId?: string;
  sceneId?: string;
  objectId?: string;
}

export type ViewMode = "orbit" | "shot";
export type GizmoMode = "translate" | "rotate" | "scale";

export interface ViewToggles {
  grid: boolean;
  labels: boolean;
  bboxes: boolean;
  depth: boolean;
  thirds: boolean;
  path: boolean;
}

export interface OrbitView {
  position: [number, number, number];
  target: [number, number, number];
  hfovDeg: number;
}

export interface Busy {
  kind: "generate" | "chat" | "commit" | "revert" | "load";
  label: string;
  startedAt: number;
}

const VIEW_KEY = "de.view.v1";
const PROJECT_KEY = "de.project.v1";

function loadToggles(): ViewToggles {
  const dflt: ViewToggles = { grid: true, labels: true, bboxes: false, depth: false, thirds: false, path: true };
  try {
    const raw = sessionStorage.getItem(VIEW_KEY);
    if (raw) return { ...dflt, ...(JSON.parse(raw) as Partial<ViewToggles>) };
  } catch {
    /* sessionStorage unavailable */
  }
  return dflt;
}

function saveToggles(t: ViewToggles): void {
  try {
    sessionStorage.setItem(VIEW_KEY, JSON.stringify(t));
  } catch {
    /* ignore */
  }
}

function rememberProject(id: string | null): void {
  try {
    if (id) localStorage.setItem(PROJECT_KEY, id);
    else localStorage.removeItem(PROJECT_KEY);
  } catch {
    /* ignore */
  }
}

// Chat history is per scene and survives reloads (localStorage; newest scenes and entries kept).
const CHAT_KEY = "de.chat.v1";
const CHAT_MAX_SCENES = 40;
const CHAT_MAX_ENTRIES = 60;

function readChats(): Record<string, Omit<ChatEntry, "id">[]> {
  try {
    const raw = localStorage.getItem(CHAT_KEY);
    const parsed: unknown = raw ? JSON.parse(raw) : {};
    return parsed && typeof parsed === "object" ? (parsed as Record<string, Omit<ChatEntry, "id">[]>) : {};
  } catch {
    return {};
  }
}

function loadChat(sceneId: string | null): ChatEntry[] {
  const entries = sceneId ? readChats()[sceneId] : undefined;
  return Array.isArray(entries) ? entries.map((e) => ({ ...e, id: chatSeq++ })) : [];
}

function saveChat(sceneId: string | null, chat: ChatEntry[]): void {
  if (!sceneId) return;
  try {
    const all = readChats();
    delete all[sceneId]; // re-insert last: object key order doubles as recency
    all[sceneId] = chat.slice(-CHAT_MAX_ENTRIES).map(({ id: _id, ...rest }) => rest);
    const keys = Object.keys(all);
    for (const k of keys.slice(0, Math.max(0, keys.length - CHAT_MAX_SCENES))) delete all[k];
    localStorage.setItem(CHAT_KEY, JSON.stringify(all));
  } catch {
    /* storage full or unavailable: history just stays in memory */
  }
}

function lastProject(): string | null {
  try {
    return localStorage.getItem(PROJECT_KEY);
  } catch {
    return null;
  }
}

export interface AppState {
  apiStatus: "unknown" | "online" | "offline";
  wsConnected: boolean;
  demo: boolean;

  projects: Project[];
  projectId: string | null;
  projectScenes: SceneSummary[];

  sceneId: string | null;
  version: number;
  scene: Scene | null;
  report: ValidationReport | null;
  versions: VersionInfo[];
  busy: Busy | null;
  pendingCommits: number;

  selection: Selection | null;
  selectedKeyframe: number | null;
  activeShotId: string | null;

  frame: number;
  playing: boolean;
  /** "Sequence" playback: all shots back-to-back in timeline order (FR-CAM-05). */
  sequenceMode: boolean;
  /** global sequence frame while sequenceMode is on */
  seqFrame: number;

  viewMode: ViewMode;
  toggles: ViewToggles;
  gizmoMode: GizmoMode;
  frameRequest: number;
  orbitView: OrbitView | null;

  undoStack: UndoEntry[];
  redoStack: UndoEntry[];

  jobs: Record<string, TrackedJob>;
  locks: Lock[];
  activeLockId: string | null;
  drawerOpen: boolean;
  historyOpen: boolean;
  /** Layout (UI-01): collapsible left sidebar and the tabs of both side columns. */
  sidebarOpen: boolean;
  leftTab: "scenes" | "objects";
  rightTab: "director" | "inspect";

  chat: ChatEntry[];
  toasts: Toast[];
}

const initial: AppState = {
  apiStatus: "unknown",
  wsConnected: false,
  demo: false,
  projects: [],
  projectId: null,
  projectScenes: [],
  sceneId: null,
  version: 0,
  scene: null,
  report: null,
  versions: [],
  busy: null,
  pendingCommits: 0,
  selection: null,
  selectedKeyframe: null,
  activeShotId: null,
  frame: 0,
  playing: false,
  sequenceMode: false,
  seqFrame: 0,
  viewMode: "orbit",
  toggles: loadToggles(),
  gizmoMode: "translate",
  frameRequest: 0,
  orbitView: null,
  undoStack: [],
  redoStack: [],
  jobs: {},
  locks: [],
  activeLockId: null,
  drawerOpen: false,
  historyOpen: false,
  sidebarOpen: typeof window === "undefined" || window.innerWidth > 960,
  leftTab: "objects",
  rightTab: "director",
  chat: [],
  toasts: [],
};

export const useStore = create<AppState>()(() => ({ ...initial }));

const set = useStore.setState;
const get = useStore.getState;

let toastSeq = 1;
let chatSeq = 1;
let socket: ProjectSocket | null = null;
/** Serializes every server mutation so base_version is always current. */
let queue: Promise<unknown> = Promise.resolve();

function enqueue<T>(fn: () => Promise<T>): Promise<T> {
  const run = queue.then(fn, fn);
  queue = run.catch(() => undefined);
  return run;
}

// ---------------------------------------------------------------- toasts & chat
const pinnedToasts = new Set<number>();
const TOAST_MS: Record<Toast["kind"], number | null> = { info: 6000, success: 6000, warning: 12000, error: null };

export function pushToast(kind: Toast["kind"], text: string, detail?: string[], report = false): number {
  const id = toastSeq++;
  set((s) => ({
    toasts: [...s.toasts.filter((t) => !(report && t.report)).slice(-4), { id, kind, text, detail, report }],
  }));
  const ms = TOAST_MS[kind];
  if (ms !== null) {
    setTimeout(() => {
      if (!pinnedToasts.has(id)) dismissToast(id);
    }, ms);
  }
  return id;
}

/** A toast the user is reading (details open) is not auto-dismissed. */
export function pinToast(id: number): void {
  pinnedToasts.add(id);
}

export function dismissToast(id: number): void {
  pinnedToasts.delete(id);
  set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) }));
}

function pushChat(entry: Omit<ChatEntry, "id">): void {
  set((s) => ({ chat: [...s.chat.slice(-100), { ...entry, id: chatSeq++ }] }));
  const s = get();
  if (!s.demo) saveChat(s.sceneId, s.chat);
}

function showError(e: unknown, prefix?: string): void {
  const msg = errorMessage(e);
  pushToast("error", prefix ? `${prefix}: ${msg}` : msg);
  if (e instanceof ApiError && e.offline) markOffline();
}

/** Validation-report toast (UI-03): dismissible summary with per-fix details. */
function showReport(report: ValidationReport): void {
  const fixes = report.fixes.filter((f) => f.rule !== "normalize");
  if (!fixes.length && !report.warnings.length && !report.errors.length) return;
  const detail = [
    ...fixes.map((f) => `${f.id.replace(/_\d+$/, "").replace(/_/g, " ")}: ${f.message || `${f.field ?? "position"} adjusted`}`),
    ...report.warnings.map((w) => `⚠ ${w.id ? `${w.id.replace(/_\d+$/, "").replace(/_/g, " ")}: ` : ""}${w.message}`),
    ...report.errors.map((w) => `✖ ${w.path ?? w.id ?? ""} ${w.message}`),
  ];
  pushToast(report.errors.length ? "error" : report.warnings.length ? "warning" : "info", `Auto-fixed: ${reportSummary(report)}`, detail, true);
}

// ---------------------------------------------------------------- connection
function markOffline(): void {
  if (get().apiStatus !== "offline") set({ apiStatus: "offline" });
}

export async function initApp(): Promise<void> {
  try {
    const projects = await api.listProjects();
    set({ apiStatus: "online", projects, demo: false });
    const remembered = lastProject();
    const target = projects.find((p) => p.id === remembered) ?? projects[0];
    if (target) await selectProject(target.id);
    else loadDemoIfEmpty();
  } catch (e) {
    set({ apiStatus: "offline" });
    if (!(e instanceof ApiError && e.offline)) showError(e, "Could not load projects");
    loadDemoIfEmpty();
  }
}

function loadDemoIfEmpty(): void {
  if (!get().scene) loadDemo();
}

export async function retryConnection(): Promise<void> {
  try {
    const projects = await api.listProjects();
    const wasDemo = get().demo;
    set({ apiStatus: "online", projects });
    pushToast("success", "Connected to the API.");
    if (wasDemo) {
      const target = projects.find((p) => p.id === lastProject()) ?? projects[0];
      if (target) await selectProject(target.id);
    } else if (get().projectId) {
      await refreshProject();
    }
  } catch (e) {
    set({ apiStatus: "offline" });
    if (!(e instanceof ApiError && e.offline)) showError(e);
  }
}

export function loadDemo(): void {
  const scene = demoScene();
  set({
    demo: true,
    projectId: null,
    projectScenes: [],
    sceneId: scene.scene_id,
    version: 1,
    scene,
    report: { fixes: [], warnings: [], errors: [], advice: [] },
    versions: [{ version: 1, source: "demo", parent_version: null, created_at: new Date().toISOString(), summary: "Built-in demo scene" }],
    undoStack: [],
    redoStack: [],
    selection: null,
    selectedKeyframe: null,
    activeShotId: scene.shots[0]?.id ?? null,
    frame: 0,
    playing: false,
  });
}

// ---------------------------------------------------------------- projects
export async function refreshProjects(): Promise<void> {
  try {
    set({ projects: await api.listProjects(), apiStatus: "online" });
  } catch (e) {
    showError(e, "Could not list projects");
  }
}

async function refreshProject(): Promise<void> {
  const pid = get().projectId;
  if (!pid) return;
  try {
    const p = await api.getProject(pid);
    set({ projectScenes: p.scenes ?? [] });
  } catch (e) {
    showError(e, "Could not load the project");
  }
}

function onWsEvent(e: WsEvent): void {
  if (e.type === "job.progress") {
    const j = get().jobs[e.job_id];
    if (j) updateJob({ ...j, status: "running", progress: e.progress, stage: e.stage });
  } else if (e.type === "job.completed") {
    const j = get().jobs[e.job_id];
    if (j) updateJob({ ...j, status: e.status, progress: e.status === "succeeded" ? 100 : j.progress, result: e.result, error: e.error ?? null });
  } else if (e.type === "scene.updated") {
    const s = get();
    if (e.scene_id === s.sceneId && e.version > s.version && s.pendingCommits === 0 && !s.busy) {
      void openScene(e.scene_id, undefined, { keepUndo: true, quiet: true });
    }
    if (e.scene_id && !s.projectScenes.some((x) => x.scene_id === e.scene_id)) void refreshProject();
  }
}

let selectSeq = 0;

export async function selectProject(projectId: string): Promise<void> {
  // Only the latest call may open a socket: overlapping calls (React StrictMode double init, fast
  // project switching) used to leak a socket per call that kept reconnecting forever.
  const seq = ++selectSeq;
  socket?.close();
  socket = null;
  set({ busy: { kind: "load", label: "Opening project…", startedAt: Date.now() } });
  try {
    const p = await api.getProject(projectId);
    if (seq !== selectSeq) return;
    rememberProject(projectId);
    set({ projectId, projectScenes: p.scenes ?? [], demo: false, locks: [], activeLockId: null, jobs: {} });
    (socket as ProjectSocket | null)?.close(); // an older call may have opened one meanwhile
    socket = connectProjectSocket(projectId, onWsEvent, (connected) => set({ wsConnected: connected }));
    const scenes = [...(p.scenes ?? [])];
    const latest = scenes.sort((a, b) => String(b.updated_at ?? b.created_at ?? "").localeCompare(String(a.updated_at ?? a.created_at ?? "")))[0];
    set({ busy: null });
    if (latest) await openScene(latest.scene_id);
    else
      set({
        sceneId: null,
        scene: null,
        version: 0,
        report: null,
        versions: [],
        undoStack: [],
        redoStack: [],
        selection: null,
        activeShotId: null,
      });
  } catch (e) {
    set({ busy: null });
    showError(e, "Could not open the project");
  }
}

export async function createProject(name: string): Promise<string | null> {
  try {
    const p = await api.createProject(name.trim() || "Untitled project");
    set((s) => ({ projects: [...s.projects, p] }));
    await selectProject(p.id);
    return p.id;
  } catch (e) {
    showError(e, "Could not create the project");
    return null;
  }
}

export async function renameProject(projectId: string, name: string): Promise<void> {
  try {
    const p = await api.renameProject(projectId, name);
    set((s) => ({ projects: s.projects.map((x) => (x.id === projectId ? { ...x, name: p.name } : x)) }));
  } catch (e) {
    showError(e, "Could not rename the project");
  }
}

export async function deleteProject(projectId: string): Promise<void> {
  try {
    await api.deleteProject(projectId);
    const remaining = get().projects.filter((p) => p.id !== projectId);
    set({ projects: remaining });
    if (get().projectId === projectId) {
      rememberProject(null);
      socket?.close();
      socket = null;
      set({ projectId: null, projectScenes: [], sceneId: null, scene: null, version: 0, undoStack: [], redoStack: [] });
      if (remaining[0]) await selectProject(remaining[0].id);
      else loadDemo();
    }
    pushToast("success", "Project deleted.");
  } catch (e) {
    showError(e, "Could not delete the project");
  }
}

async function ensureProject(): Promise<string | null> {
  const pid = get().projectId;
  if (pid) return pid;
  return createProject("My first project");
}

// ---------------------------------------------------------------- scenes
function setScene(sceneId: string, version: number, raw: SceneGraph | Scene, report: unknown): Scene {
  const scene = normalizeScene(raw);
  const s = get();
  const activeShotId = scene.shots.some((x) => x.id === s.activeShotId) ? s.activeShotId : (scene.shots[0]?.id ?? null);
  const selection =
    s.selection &&
    (s.selection.kind === "object"
      ? scene.objects.some((o) => o.id === s.selection?.id)
      : s.selection.kind === "light"
        ? scene.lights.some((o) => o.id === s.selection?.id)
        : scene.shots.some((o) => o.id === s.selection?.id))
      ? s.selection
      : null;
  const chat = sceneId === s.sceneId ? s.chat : loadChat(sceneId);
  set({ sceneId, version, scene, report: report === undefined ? s.report : normalizeReport(report), activeShotId, selection, chat });
  return scene;
}

export async function openScene(
  sceneId: string,
  version?: number,
  opts: { keepUndo?: boolean; quiet?: boolean } = {},
): Promise<void> {
  try {
    const res = await api.getScene(sceneId, version);
    const switching = sceneId !== get().sceneId;
    setScene(sceneId, res.version, res.scene, res.validation_report);
    if (switching || !opts.keepUndo) set({ undoStack: [], redoStack: [], frame: 0, playing: false, selectedKeyframe: null });
    if (switching) set({ selection: null, locks: [], activeLockId: null, sequenceMode: false, seqFrame: 0 });
    set({ demo: false });
    void loadVersions();
  } catch (e) {
    if (!opts.quiet) showError(e, "Could not open the scene");
  }
}

export async function loadVersions(): Promise<void> {
  const { sceneId, demo } = get();
  if (!sceneId || demo) return;
  try {
    set({ versions: await api.listVersions(sceneId) });
  } catch {
    /* non-critical */
  }
}

export async function generateScene(prompt: string, style?: string, cameraPreset?: string): Promise<boolean> {
  const text = prompt.trim();
  if (!text) return false;
  if (text.length > 2000) {
    pushToast("error", "The prompt is longer than 2,000 characters. Shorten it and try again.");
    return false;
  }
  if (get().apiStatus !== "online") {
    pushToast("error", "Scene generation needs the backend. Start it with `make dev`, then press Retry in the banner.");
    return false;
  }
  const pid = await ensureProject();
  if (!pid) return false;
  set({ busy: { kind: "generate", label: "Planning the scene…", startedAt: Date.now() } });
  // The request belongs to the new scene's history, so it is recorded once that scene exists.
  const request: Omit<ChatEntry, "id"> = { role: "user", text: `Generate: ${text}` };
  try {
    const res = await api.generateScene(pid, { prompt: text, style: style || undefined, camera_preset: cameraPreset || undefined });
    setScene(res.scene_id, res.version, res.scene, res.validation_report);
    pushChat(request);
    set({ undoStack: [], redoStack: [], selection: null, selectedKeyframe: null, frame: 0, playing: true, viewMode: "shot", locks: [], activeLockId: null, sequenceMode: false, seqFrame: 0 });
    const report = normalizeReport(res.validation_report);
    pushChat({ role: "assistant", text: `Created “${normalizeScene(res.scene).title}” (version ${res.version}).`, summary: reportSummary(report) });
    showReport(report);
    void refreshProject();
    void loadVersions();
    return true;
  } catch (e) {
    pushChat(request);
    pushChat({ role: "error", text: errorMessage(e) });
    showError(e, "Generation failed");
    return false;
  } finally {
    set({ busy: null });
  }
}

export async function importSceneJson(json: string): Promise<void> {
  let raw: SceneGraph;
  try {
    raw = JSON.parse(json) as SceneGraph;
  } catch {
    pushToast("error", "That file is not valid JSON. Export a scene as JSON and import that file.");
    return;
  }
  if (get().apiStatus !== "online") {
    try {
      const scene = normalizeScene(raw);
      set({ demo: true, sceneId: scene.scene_id, version: 1, scene, undoStack: [], redoStack: [], activeShotId: scene.shots[0]?.id ?? null, selection: null });
      pushToast("info", "Imported locally (API offline). Changes are not saved until the backend runs.");
    } catch (e) {
      showError(e, "Import failed");
    }
    return;
  }
  const pid = await ensureProject();
  if (!pid) return;
  try {
    const res = await api.importScene(pid, raw);
    setScene(res.scene_id, res.version, res.scene, res.validation_report);
    set({ undoStack: [], redoStack: [], selection: null });
    showReport(normalizeReport(res.validation_report));
    void refreshProject();
    void loadVersions();
    pushToast("success", "Scene imported.");
  } catch (e) {
    showError(e, "Import failed");
  }
}

export async function deleteCurrentScene(): Promise<void> {
  const { sceneId, demo } = get();
  if (!sceneId || demo) return;
  try {
    await api.deleteScene(sceneId);
    set({ sceneId: null, scene: null, version: 0, versions: [], undoStack: [], redoStack: [], selection: null, report: null });
    await refreshProject();
    const next = get().projectScenes[0];
    if (next) await openScene(next.scene_id);
    pushToast("success", "Scene deleted.");
  } catch (e) {
    showError(e, "Could not delete the scene");
  }
}

function pushUndo(entry: UndoEntry): void {
  set((s) => ({ undoStack: [...s.undoStack, entry].slice(-UNDO_LIMIT), redoStack: [] }));
}

/**
 * Commit a patch (gizmo, panel, timeline, outliner). Applies optimistically, then reconciles with the
 * server. Returns true when the change was stored.
 */
export function commit(ops: PatchOp[], label: string): Promise<boolean> {
  if (!ops.length) return Promise.resolve(true);
  const s0 = get();
  if (!s0.scene) return Promise.resolve(false);
  // optimistic local apply (also catches locked objects before a round trip)
  let optimistic: Scene;
  try {
    optimistic = applyPatchLocal(s0.scene, ops);
  } catch (e) {
    pushToast("error", e instanceof LocalPatchError ? e.message : errorMessage(e));
    return Promise.resolve(false);
  }
  if (s0.demo || s0.apiStatus !== "online" || !s0.sceneId) {
    const before: Snapshot = { version: s0.version, scene: s0.scene };
    const after: Snapshot = { version: s0.version + 1, scene: optimistic };
    set({ scene: optimistic, version: after.version });
    pushUndo({ label, before, after });
    return Promise.resolve(true);
  }
  set((s) => ({ scene: optimistic, pendingCommits: s.pendingCommits + 1 }));
  return enqueue(async () => {
    const s = get();
    const sceneId = s.sceneId as string;
    // the snapshot before this edit = last confirmed server state, tracked by the top undo entry or a refetch
    const before = await confirmedSnapshot();
    try {
      let res;
      try {
        res = await api.patchScene(sceneId, before.version, ops);
      } catch (e) {
        if (e instanceof ApiError && e.code === "version_conflict") {
          const latest = await api.getScene(sceneId);
          const latestScene = normalizeScene(latest.scene);
          before.version = latest.version;
          before.scene = latestScene;
          res = await api.patchScene(sceneId, latest.version, ops);
          pushToast("info", "The scene had changed elsewhere; your edit was re-applied on the latest version.");
        } else {
          throw e;
        }
      }
      const scene = setScene(sceneId, res.version, res.scene, res.validation_report);
      confirmed = { version: res.version, scene };
      pushUndo({ label, before, after: { version: res.version, scene } });
      showReport(normalizeReport(res.validation_report));
      void loadVersions();
      return true;
    } catch (e) {
      // roll back to the last confirmed server state
      set({ scene: before.scene, version: before.version });
      showError(e, `Could not apply “${label}”`);
      if (e instanceof ApiError && e.code === "version_conflict") void openScene(sceneId, undefined, { keepUndo: true });
      return false;
    } finally {
      set((st) => ({ pendingCommits: Math.max(0, st.pendingCommits - 1) }));
    }
  });
}

/** Last server-confirmed {version, scene}; kept in sync by commit/revert/open. */
let confirmed: Snapshot | null = null;
useStore.subscribe((s, prev) => {
  // Any time the version changes with no commit in flight, the visible scene is the confirmed one.
  if (s.pendingCommits === 0 && s.scene && (s.version !== prev.version || s.sceneId !== prev.sceneId || !confirmed)) {
    confirmed = { version: s.version, scene: s.scene };
  }
});

async function confirmedSnapshot(): Promise<Snapshot> {
  const s = get();
  if (confirmed && confirmed.version === s.version) return { ...confirmed };
  if (confirmed) return { ...confirmed };
  const res = await api.getScene(s.sceneId as string);
  return { version: res.version, scene: normalizeScene(res.scene) };
}

async function revertTo(toVersion: number, toScene: Scene | null): Promise<Snapshot | null> {
  const s = get();
  if (!s.sceneId) return null;
  if (s.demo || s.apiStatus !== "online") {
    if (!toScene) return null;
    const snap = { version: s.version + 1, scene: toScene };
    set({ scene: toScene, version: snap.version });
    return snap;
  }
  set({ busy: { kind: "revert", label: `Reverting to v${toVersion}…`, startedAt: Date.now() } });
  try {
    const res = await api.revertScene(s.sceneId, toVersion);
    const scene = setScene(s.sceneId, res.version, res.scene, res.validation_report);
    confirmed = { version: res.version, scene };
    void loadVersions();
    return { version: res.version, scene };
  } catch (e) {
    showError(e, "Revert failed");
    return null;
  } finally {
    set({ busy: null });
  }
}

export function undo(): Promise<void> {
  return enqueue(async () => {
    const entry = get().undoStack.at(-1);
    if (!entry) return;
    const snap = await revertTo(entry.before.version, entry.before.scene);
    if (!snap) return;
    set((s) => ({ undoStack: s.undoStack.slice(0, -1), redoStack: [...s.redoStack, entry] }));
    pushToast("info", `Undid “${entry.label}”.`);
  });
}

export function redo(): Promise<void> {
  return enqueue(async () => {
    const entry = get().redoStack.at(-1);
    if (!entry) return;
    const snap = await revertTo(entry.after.version, entry.after.scene);
    if (!snap) return;
    set((s) => ({ redoStack: s.redoStack.slice(0, -1), undoStack: [...s.undoStack, entry] }));
    pushToast("info", `Redid “${entry.label}”.`);
  });
}

/** Revert to any version from the history panel (FR-EDT-06); undoable. */
export function revertToVersion(version: number): Promise<void> {
  return enqueue(async () => {
    const s = get();
    if (!s.scene) return;
    const before: Snapshot = { version: s.version, scene: s.scene };
    const snap = await revertTo(version, null);
    if (!snap) return;
    pushUndo({ label: `Revert to v${version}`, before, after: snap });
    pushToast("success", `Reverted to version ${version} (now v${snap.version}).`);
  });
}

export async function chatEdit(instruction: string): Promise<void> {
  const text = instruction.trim();
  const s = get();
  if (!text || !s.scene) return;
  if (s.demo || s.apiStatus !== "online" || !s.sceneId) {
    pushToast("error", "Chat edits need the backend. Start it with `make dev`, then press Retry in the banner.");
    return;
  }
  pushChat({ role: "user", text });
  set({ busy: { kind: "chat", label: "Editing the scene…", startedAt: Date.now() } });
  await enqueue(async () => {
    const before = await confirmedSnapshot();
    try {
      let res;
      try {
        res = await api.chatEdit(s.sceneId as string, before.version, text);
      } catch (e) {
        if (e instanceof ApiError && e.code === "version_conflict") {
          const latest = await api.getScene(s.sceneId as string);
          before.version = latest.version;
          before.scene = normalizeScene(latest.scene);
          res = await api.chatEdit(s.sceneId as string, latest.version, text);
        } else throw e;
      }
      const scene = setScene(s.sceneId as string, res.version, res.scene, res.validation_report);
      confirmed = { version: res.version, scene };
      pushUndo({ label: `Chat: ${text.slice(0, 40)}`, before, after: { version: res.version, scene } });
      const report = normalizeReport(res.validation_report);
      pushChat({ role: "assistant", text: res.assistant_message || "Done.", ops: res.ops, summary: reportSummary(report) });
      showReport(report);
      void loadVersions();
    } catch (e) {
      pushChat({ role: "error", text: errorMessage(e) });
      showError(e, "Chat edit failed");
    } finally {
      set({ busy: null });
    }
  });
}

// ---------------------------------------------------------------- selection, playback, view
export function select(sel: Selection | null): void {
  const switching = sel?.kind === "shot" && sel.id !== get().activeShotId;
  set((s) => ({
    selection: sel,
    selectedKeyframe: sel?.kind === "shot" && !switching ? s.selectedKeyframe : null,
    activeShotId: sel?.kind === "shot" ? sel.id : s.activeShotId,
    frame: switching ? 0 : s.frame,
  }));
  if (switching) syncSeqFrame();
}

export function selectKeyframe(index: number | null): void {
  const shotId = get().activeShotId;
  set({ selectedKeyframe: index, selection: shotId && index !== null ? { kind: "shot", id: shotId } : get().selection });
}

export function setFrame(frame: number): void {
  set({ frame });
  syncSeqFrame();
}

// ---------------------------------------------------------------- sequence playback (FR-CAM-05)
const layoutCache = new WeakMap<Scene["shots"], Map<number, SequenceLayout>>();

/** Sequence layout of the current scene (memoized per shots array and fps). */
export function currentSequenceLayout(): SequenceLayout | null {
  const scene = get().scene;
  if (!scene) return null;
  let byFps = layoutCache.get(scene.shots);
  if (!byFps) {
    byFps = new Map();
    layoutCache.set(scene.shots, byFps);
  }
  const fps = scene.render.fps;
  let layout = byFps.get(fps);
  if (!layout) {
    layout = sequenceLayout(scene.shots, fps);
    byFps.set(fps, layout);
  }
  return layout;
}

function syncSeqFrame(): void {
  const s = get();
  if (!s.sequenceMode || !s.activeShotId) return;
  const layout = currentSequenceLayout();
  if (!layout) return;
  const g = sequenceFrameOf(layout, s.activeShotId, s.frame);
  if (g !== s.seqFrame) set({ seqFrame: g });
}

/** Jump to a global sequence frame: switches the active shot (camera cut) and its local frame. */
export function setSequenceFrame(globalFrame: number): void {
  const layout = currentSequenceLayout();
  if (!layout) return;
  const loc = locateSequenceFrame(layout, globalFrame);
  if (!loc) return;
  const s = get();
  const g = Math.max(0, Math.min(layout.totalFrames - 1, Math.floor(globalFrame)));
  if (s.seqFrame === g && s.activeShotId === loc.shotId && s.frame === loc.localFrame) return;
  set({
    seqFrame: g,
    activeShotId: loc.shotId,
    frame: loc.localFrame,
    selectedKeyframe: s.activeShotId === loc.shotId ? s.selectedKeyframe : null,
    selection: s.selection?.kind === "shot" && s.selection.id !== loc.shotId ? { kind: "shot", id: loc.shotId } : s.selection,
  });
}

export function setSequenceMode(on: boolean): void {
  if (!on) {
    set({ sequenceMode: false });
    return;
  }
  set({ sequenceMode: true, viewMode: "shot" });
  const s = get();
  const layout = currentSequenceLayout();
  if (layout && s.activeShotId) set({ seqFrame: sequenceFrameOf(layout, s.activeShotId, s.frame) });
}

export function togglePlay(): void {
  set((s) => ({ playing: !s.playing }));
}

export function setPlaying(playing: boolean): void {
  set({ playing });
}

export function setViewMode(viewMode: ViewMode): void {
  set({ viewMode });
}

export function toggle(key: keyof ViewToggles): void {
  const toggles = { ...get().toggles, [key]: !get().toggles[key] };
  saveToggles(toggles);
  set({ toggles });
}

export function setGizmoMode(gizmoMode: GizmoMode): void {
  set({ gizmoMode });
}

export function requestFrameSelection(): void {
  set((s) => ({ frameRequest: s.frameRequest + 1 }));
}

export function setOrbitView(orbitView: OrbitView): void {
  set({ orbitView });
}

export function setDrawer(open: boolean): void {
  set({ drawerOpen: open });
}

export function setSidebar(open: boolean): void {
  set({ sidebarOpen: open });
}

export function setLeftTab(tab: AppState["leftTab"]): void {
  set({ leftTab: tab });
}

export function setRightTab(tab: AppState["rightTab"]): void {
  set({ rightTab: tab });
}

export function setHistory(open: boolean): void {
  set({ historyOpen: open });
  if (open) void loadVersions();
}

// ---------------------------------------------------------------- jobs, locks
export function trackJob(jobId: string, label: string, extra: Partial<TrackedJob> = {}): void {
  const job: TrackedJob = { id: jobId, type: "passes", status: "queued", progress: 0, label, ...extra };
  set((s) => ({ jobs: { ...s.jobs, [jobId]: job } }));
}

export function updateJob(job: TrackedJob): void {
  const prev = get().jobs[job.id];
  set((s) => ({ jobs: { ...s.jobs, [job.id]: job } }));
  if (prev && prev.status !== job.status) {
    if (job.status === "succeeded") pushToast("success", `${job.label} finished.`);
    if (job.status === "succeeded" && job.type === "asset") onAssetJobDone(job);
    if (job.status === "failed") {
      const err = typeof job.error === "string" ? job.error : (job.error?.message ?? "unknown error");
      pushToast("error", `${job.label} failed: ${err}. Press Retry on the job to run it again.`);
    }
  }
}

export async function pollJobs(): Promise<void> {
  const active = Object.values(get().jobs).filter((j) => j.status === "queued" || j.status === "running");
  for (const j of active) {
    try {
      const fresh = await api.getJob(j.id);
      updateJob({ ...j, ...fresh, label: j.label, lockId: j.lockId, shotId: j.shotId });
    } catch (e) {
      if (e instanceof ApiError && e.offline) {
        markOffline();
        return;
      }
    }
  }
}

export async function cancelJob(jobId: string): Promise<void> {
  try {
    await api.cancelJob(jobId);
    const j = get().jobs[jobId];
    if (j) updateJob({ ...j, status: "cancelled" });
  } catch (e) {
    showError(e, "Could not cancel the job");
  }
}

export async function retryJob(jobId: string): Promise<void> {
  try {
    const j = get().jobs[jobId];
    const newId = await api.retryJob(jobId);
    if (j && newId) trackJob(newId, j.label, { type: j.type, lockId: j.lockId, shotId: j.shotId });
  } catch (e) {
    showError(e, "Could not retry the job");
  }
}

export async function createLock(): Promise<Lock | null> {
  const s = get();
  if (!s.sceneId || s.demo) {
    pushToast("error", "Locking needs a saved scene. Start the backend (`make dev`) and generate or import a scene.");
    return null;
  }
  try {
    const lock = await api.createLock(s.sceneId, s.version);
    set((st) => ({ locks: [lock, ...st.locks.filter((l) => l.lock_id !== lock.lock_id)], activeLockId: lock.lock_id }));
    pushToast("success", `Locked version ${lock.version}.`);
    return lock;
  } catch (e) {
    showError(e, "Could not lock the scene");
    return null;
  }
}

export function setActiveLock(lockId: string | null): void {
  set({ activeLockId: lockId });
}

/** Load every lock of the current scene (GET /scenes/{id}/locks), newest first. */
export async function loadLocks(): Promise<void> {
  const { sceneId, demo } = get();
  if (!sceneId || demo) return;
  try {
    const fetched = await api.listLocks(sceneId);
    if (get().sceneId !== sceneId) return;
    const byId = new Map<string, Lock>();
    for (const l of [...get().locks, ...fetched]) byId.set(l.lock_id, { ...byId.get(l.lock_id), ...l });
    const locks = [...byId.values()].sort((a, b) => String(b.created_at ?? "").localeCompare(String(a.created_at ?? "")) || b.version - a.version);
    set((s) => ({ locks, activeLockId: s.activeLockId ?? locks[0]?.lock_id ?? null }));
  } catch {
    /* non-critical: the drawer still works with locks created in this session */
  }
}

// ---------------------------------------------------------------- assets (FR-AST-05..07)
function needsBackend(what: string): boolean {
  const s = get();
  if (s.demo || s.apiStatus !== "online" || !s.sceneId) {
    pushToast("error", `${what} needs the backend and a saved scene. Start it with \`make dev\`, then generate or import a scene.`);
    return true;
  }
  return false;
}

/** Start a hero-asset job for an object; on success the backend swaps the asset in a new version. */
export async function generateHeroAsset(objectId: string, imageRef?: string | null): Promise<string | null> {
  if (needsBackend("Generating an asset")) return null;
  const { scene, sceneId } = get();
  const obj = scene?.objects.find((o) => o.id === objectId);
  if (!obj || !sceneId) return null;
  try {
    const res = await api.generateAsset({
      object_name: obj.name,
      category: obj.category,
      dimensions: [obj.dimensions[0], obj.dimensions[1], obj.dimensions[2]],
      image_ref: imageRef ?? null,
      scene_id: sceneId,
      object_id: obj.id,
    });
    trackJob(res.job_id, `Hero asset · ${obj.name}`, { type: "asset", sceneId, objectId: obj.id, status: res.status });
    if (res.status === "succeeded") {
      const j = get().jobs[res.job_id];
      if (j) onAssetJobDone({ ...j, result: res.result });
    }
    return res.job_id;
  } catch (e) {
    showError(e, "Could not start asset generation");
    return null;
  }
}

function onAssetJobDone(job: TrackedJob): void {
  const s = get();
  if (!job.sceneId || job.sceneId !== s.sceneId) return;
  const r = job.result as { scene_version?: number } | undefined;
  if (r?.scene_version !== undefined && r.scene_version <= s.version) return; // already reloaded via WS
  void enqueue(() => openScene(job.sceneId as string, undefined, { keepUndo: true, quiet: true }));
}

/** Upload a .glb and swap it into the object (undoable patch). Returns the asset or null. */
export async function uploadObjectAsset(objectId: string, file: File, meta: Omit<AssetUploadMeta, "project_id" | "category" | "name">): Promise<AssetInfo | null> {
  if (needsBackend("Uploading an asset")) return null;
  const errors = validateGlbUpload({ file, license: meta.license, author: meta.author, sourceUrl: meta.source_url });
  if (errors.length) throw new Error(errors.join(" "));
  const obj = get().scene?.objects.find((o) => o.id === objectId);
  if (!obj) return null;
  const asset = await api.uploadAsset(file, {
    ...meta,
    name: obj.name,
    category: obj.category,
    project_id: get().projectId ?? undefined,
  });
  const ok = await commit([{ op: "update", target: "object", id: obj.id, set: { asset: { kind: "upload", asset_id: asset.asset_id } } }], `Upload asset for ${obj.name}`);
  if (ok) pushToast("success", asset.deduplicated ? `This file was uploaded before; reusing ${asset.asset_id}.` : `Uploaded ${asset.asset_id} (${asset.license}).`);
  return ok ? asset : null;
}

// ---------------------------------------------------------------- identity references (FR-VID-11)
export async function listReferences(): Promise<ReferenceImage[]> {
  const pid = get().projectId;
  if (!pid || get().demo) return [];
  return api.listReferences(pid);
}

/** Upload images and attach them to the object. Invalid files are skipped with a message. */
export async function uploadReferences(objectId: string, files: File[]): Promise<{ uploaded: ReferenceImage[]; errors: string[] }> {
  const errors: string[] = [];
  const uploaded: ReferenceImage[] = [];
  if (needsBackend("Uploading reference images")) return { uploaded, errors };
  const pid = get().projectId as string;
  for (const f of files) {
    const problem = validateReferenceImage(f);
    if (problem) {
      errors.push(problem);
      continue;
    }
    try {
      uploaded.push(await api.uploadReference(pid, f));
    } catch (e) {
      errors.push(`${f.name}: ${errorMessage(e)}`);
    }
  }
  if (uploaded.length) {
    const obj = get().scene?.objects.find((o) => o.id === objectId);
    if (obj) {
      const ids = [...(obj.references?.image_ids ?? []), ...uploaded.map((u) => u.image_id)];
      await setObjectReferences(objectId, ids);
    }
  }
  return { uploaded, errors };
}

export const MAX_REFERENCES = 8;

/** Patch `references.image_ids` of an object (deduplicated, ≤ 8). */
export function setObjectReferences(objectId: string, imageIds: string[]): Promise<boolean> {
  const unique = [...new Set(imageIds)];
  if (unique.length > MAX_REFERENCES) {
    pushToast("error", `An object can have at most ${MAX_REFERENCES} reference images. Detach some first.`);
    return Promise.resolve(false);
  }
  return commit(
    [{ op: "update", target: "object", id: objectId, set: { references: unique.length ? { image_ids: unique } : null } }],
    `References of ${objectId}`,
  );
}

export { errorMessage };
