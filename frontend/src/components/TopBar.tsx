/** Top bar: title, connection status, undo/redo, history and the Lock & Render drawer toggle. */
import { redo, retryConnection, setDrawer, setHistory, setLeftTab, setSidebar, undo, useStore } from "../state/store";

export function OfflineBanner() {
  const status = useStore((s) => s.apiStatus);
  const demo = useStore((s) => s.demo);
  if (status !== "offline") return null;
  return (
    <div className="banner" role="alert">
      <span>
        <b>API offline</b> — start the backend with <code>make dev</code>.{" "}
        {demo ? "You are editing the built-in demo scene; changes stay in this tab." : "Changes cannot be saved until it is back."}
      </span>
      <button className="btn small" onClick={() => void retryConnection()}>
        Retry
      </button>
    </div>
  );
}

export function TopBar() {
  const scene = useStore((s) => s.scene);
  const version = useStore((s) => s.version);
  const status = useStore((s) => s.apiStatus);
  const ws = useStore((s) => s.wsConnected);
  const demo = useStore((s) => s.demo);
  const undoStack = useStore((s) => s.undoStack);
  const redoStack = useStore((s) => s.redoStack);
  const pending = useStore((s) => s.pendingCommits);
  const busy = useStore((s) => s.busy);
  const drawer = useStore((s) => s.drawerOpen);
  const history = useStore((s) => s.historyOpen);
  const sidebar = useStore((s) => s.sidebarOpen);
  const project = useStore((s) => s.projects.find((p) => p.id === s.projectId));
  const lastUndo = undoStack.at(-1);
  const lastRedo = redoStack.at(-1);
  return (
    <header className="topbar">
      <button className={`btn ghost icon-btn${sidebar ? " active" : ""}`} title={sidebar ? "Hide sidebar" : "Show sidebar"} aria-label="Toggle sidebar" onClick={() => setSidebar(!sidebar)}>
        ☰
      </button>
      <div className="brand">
        <span className="logo">◩</span> <span className="brand-name">Director</span>
      </div>
      <div className="scene-title">
        {project && (
          <button
            className="crumb"
            title="Switch project or scene"
            onClick={() => {
              setLeftTab("scenes");
              setSidebar(true);
            }}
          >
            {project.name} <span className="muted">/</span>
          </button>
        )}
        {scene ? (
          <>
            <b>{scene.title}</b> <span className="ver">v{version}{demo ? " · demo" : ""}</span>
            {(pending > 0 || busy?.kind === "commit" || busy?.kind === "revert") && <span className="saving">saving…</span>}
          </>
        ) : (
          <span className="muted">No scene</span>
        )}
      </div>
      <div className="row gap top-actions">
        <button className="btn small ghost" disabled={!lastUndo} title={lastUndo ? `Undo “${lastUndo.label}” (Ctrl/Cmd+Z)` : "Nothing to undo"} onClick={() => void undo()}>
          ↶<span className="lbl"> Undo</span>
        </button>
        <button className="btn small ghost" disabled={!lastRedo} title={lastRedo ? `Redo “${lastRedo.label}” (Shift+Ctrl/Cmd+Z)` : "Nothing to redo"} onClick={() => void redo()}>
          ↷<span className="lbl"> Redo</span>
        </button>
        <button className={`btn small ghost${history ? " active" : ""}`} disabled={!scene} onClick={() => setHistory(!history)}>
          History
        </button>
        <button className={`btn small primary${drawer ? " active" : ""}`} disabled={!scene} title="Lock & Render: freeze this version, make control passes and render video" onClick={() => setDrawer(!drawer)}>
          ▶ Render
        </button>
        <span className={`status ${status}`} title={status === "online" ? (ws ? "API online · live updates" : "API online · polling (WebSocket down)") : status === "offline" ? "API offline" : "Connecting"}>
          ●<span className="lbl"> {status === "online" ? (ws ? "live" : "online") : status}</span>
        </span>
      </div>
    </header>
  );
}
