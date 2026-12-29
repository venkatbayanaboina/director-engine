/** Five-area editor layout (UI-01): projects+outliner | viewport+timeline | properties+chat; drawer for Lock & Render. */
import { useEffect } from "react";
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
  setSequenceFrame,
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

export function App() {
  const sceneId = useStore((s) => s.sceneId);
  useEffect(() => {
    void initApp();
  }, []);
  useShortcuts();
  usePlayback();
  useJobPolling();
  useReconnect();
  return (
    <div className="app">
      <TopBar />
      <OfflineBanner />
      <div className="main">
        <aside className="left">
          <section className="panel projects-panel">
            <h2 className="panel-head">Projects</h2>
            <ProjectPanel />
          </section>
          <section className="panel outliner-panel">
            <h2 className="panel-head">Outliner</h2>
            <ErrorBoundary title="Outliner">
              <Outliner />
            </ErrorBoundary>
          </section>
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
          <section className="panel props-panel">
            <h2 className="panel-head">Properties</h2>
            <ErrorBoundary title="Properties" resetKey={sceneId ?? ""}>
              <Properties />
            </ErrorBoundary>
          </section>
          <section className="panel chat-panel">
            <h2 className="panel-head">Prompt &amp; chat</h2>
            <ErrorBoundary title="Chat panel">
              <ChatPanel />
            </ErrorBoundary>
          </section>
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
