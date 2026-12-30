/** Editor layout (UI-01): scenes/objects sidebar | viewport + timeline | director (prompt & chat) / inspector;
 * a drawer for Lock & Render. Narrow windows stack the columns and turn the sidebar into an overlay. */
import { type ReactNode, useEffect } from "react";
import { frameCount } from "./camera/camera";
import { ChatPanel } from "./components/ChatPanel";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { LockRenderDrawer } from "./components/LockRenderDrawer";
import { Outliner, deleteSelection } from "./components/Outliner";
import { ProjectPanel } from "./components/ProjectPanel";
import { Properties } from "./components/Properties";
import { Timeline } from "./components/Timeline";
import { Toasts } from "./components/Toasts";
import { OfflineBanner, TopBar } from "./components/TopBar";
import { VersionHistory } from "./components/VersionHistory";
import { ViewportToolbar } from "./components/ViewportToolbar";
import { activeShot } from "./state/derived";
import {
  currentSequenceLayout,
  initApp,
  pollJobs,
  redo,
  requestFrameSelection,
  retryConnection,
  setFrame,
  setGizmoMode,
  setLeftTab,
  setRightTab,
  setSequenceFrame,
  setSidebar,
  setViewMode,
  togglePlay,
  undo,
  useStore,
} from "./state/store";
import { Viewport } from "./viewport/Viewport";

function isTyping(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  if (!el) return false;
  const tag = el.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el.isContentEditable;
}

/** Keyboard shortcuts (UI-05). */
function useShortcuts(): void {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTyping(e.target)) return;
      const mod = e.metaKey || e.ctrlKey;
      const k = e.key.toLowerCase();
      if (mod && k === "z") {
        e.preventDefault();
        void (e.shiftKey ? redo() : undo());
        return;
      }
      if (mod && k === "y") {
        e.preventDefault();
        void redo();
        return;
      }
      if (mod || e.altKey) return;
      if (e.code === "Space") {
        e.preventDefault();
        togglePlay();
      } else if (k === "w") setGizmoMode("translate");
      else if (k === "e") setGizmoMode("rotate");
      else if (k === "r") setGizmoMode("scale");
      else if (k === "f") {
        if (useStore.getState().viewMode !== "orbit") setViewMode("orbit");
        requestFrameSelection();
      } else if (e.key === "Delete" || e.key === "Backspace") {
        e.preventDefault();
        deleteSelection();
      } else if (e.key === "Escape") {
        useStore.setState({ selection: null, selectedKeyframe: null });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
}

/** Advances the frame at the scene fps while playing (loops). */
function usePlayback(): void {
  const playing = useStore((s) => s.playing);
  const scene = useStore((s) => s.scene);
  const activeShotId = useStore((s) => s.activeShotId);
  const sequenceMode = useStore((s) => s.sequenceMode);
  // Sequence mode: one clock over all shots; the active shot (and so the shot camera) switches at cuts.
  useEffect(() => {
    if (!playing || !scene || !sequenceMode) return;
    const layout = currentSequenceLayout();
    if (!layout || layout.totalFrames < 1) return;
    const fps = layout.fps;
    const n = layout.totalFrames;
    const g0 = useStore.getState().seqFrame;
    const start = performance.now() - (g0 >= n - 1 ? 0 : (g0 / fps) * 1000);
    let raf = 0;
    const tick = (now: number) => {
      setSequenceFrame(Math.floor(((now - start) * fps) / 1000) % n);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, scene, sequenceMode]);
  useEffect(() => {
    const shot = activeShot(scene, activeShotId);
    if (!playing || !scene || !shot || sequenceMode) return;
    const fps = scene.render.fps;
    const n = frameCount(shot.duration_s, fps);
    let start = performance.now() - (Math.min(useStore.getState().frame, n - 1) / fps) * 1000;
    if (useStore.getState().frame >= n - 1) start = performance.now();
    let raf = 0;
    const tick = (now: number) => {
      const f = Math.floor(((now - start) * fps) / 1000) % n;
      if (f !== useStore.getState().frame) setFrame(f);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, scene, activeShotId, sequenceMode]);
}

/** Job polling fallback (docs/06 §8): fast while the WebSocket is down, slow while it is up. */
function useJobPolling(): void {
  const ws = useStore((s) => s.wsConnected);
  const hasActive = useStore((s) => Object.values(s.jobs).some((j) => j.status === "queued" || j.status === "running"));
  useEffect(() => {
    if (!hasActive) return;
    const t = setInterval(() => void pollJobs(), ws ? 5000 : 1500);
    return () => clearInterval(t);
  }, [ws, hasActive]);
}

/** Re-check the API every 15 s while offline. */
function useReconnect(): void {
  const status = useStore((s) => s.apiStatus);
  useEffect(() => {
    if (status !== "offline") return;
    const t = setInterval(() => void retryConnection(), 15000);
    return () => clearInterval(t);
  }, [status]);
}

function Tabs<T extends string>({ value, options, onChange }: { value: T; options: [T, ReactNode][]; onChange: (v: T) => void }) {
  return (
    <div className="col-tabs" role="tablist">
      {options.map(([key, label]) => (
        <button key={key} role="tab" aria-selected={value === key} className={value === key ? "active" : ""} onClick={() => onChange(key)}>
          {label}
        </button>
      ))}
    </div>
  );
}

/** Selecting something opens the inspector; clearing the selection goes back to the director. */
function useInspectorFollowsSelection(): void {
  const selection = useStore((s) => s.selection);
  const key = selection ? `${selection.kind}:${selection.id}` : "";
  useEffect(() => {
    setRightTab(key ? "inspect" : "director");
  }, [key]);
}

export function App() {
  const sceneId = useStore((s) => s.sceneId);
  const sidebarOpen = useStore((s) => s.sidebarOpen);
  const leftTab = useStore((s) => s.leftTab);
  const rightTab = useStore((s) => s.rightTab);
  const objectCount = useStore((s) => (s.scene ? s.scene.objects.length + s.scene.lights.length + s.scene.shots.length : 0));
  useEffect(() => {
    void initApp();
  }, []);
  useShortcuts();
  usePlayback();
  useJobPolling();
  useReconnect();
  useInspectorFollowsSelection();
  return (
    <div className="app">
      <TopBar />
      <OfflineBanner />
      <div className={`main${sidebarOpen ? "" : " no-left"}`}>
        {sidebarOpen && <div className="scrim" onClick={() => setSidebar(false)} />}
        <aside className="left" hidden={!sidebarOpen}>
          <Tabs
            value={leftTab}
            onChange={setLeftTab}
            options={[
              ["scenes", "Scenes"],
              ["objects", <>In this scene{objectCount > 0 && <span className="count">{objectCount}</span>}</>],
            ]}
          />
          <div className="col-body">
            {leftTab === "scenes" ? (
              <ProjectPanel />
            ) : (
              <ErrorBoundary title="Outliner">
                <Outliner />
              </ErrorBoundary>
            )}
          </div>
        </aside>
        <main className="center">
          <ViewportToolbar />
          <ErrorBoundary title="3D view" resetKey={sceneId ?? ""}>
            <Viewport />
          </ErrorBoundary>
          <ErrorBoundary title="Timeline">
            <Timeline />
          </ErrorBoundary>
        </main>
        <aside className="right">
          <Tabs
            value={rightTab}
            onChange={setRightTab}
            options={[
              ["director", <><span className="spark">✦</span> Director</>],
              ["inspect", "Inspect"],
            ]}
          />
          <div className="col-body">
            {rightTab === "director" ? (
              <ErrorBoundary title="Chat panel">
                <ChatPanel />
              </ErrorBoundary>
            ) : (
              <ErrorBoundary title="Properties" resetKey={sceneId ?? ""}>
                <Properties />
              </ErrorBoundary>
            )}
          </div>
        </aside>
      </div>
      <ErrorBoundary title="Lock & Render">
        <LockRenderDrawer />
      </ErrorBoundary>
      <VersionHistory />
      <Toasts />
    </div>
  );
}
