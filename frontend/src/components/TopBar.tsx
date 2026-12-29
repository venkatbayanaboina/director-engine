/** Top bar: title, connection status, undo/redo, history and the Lock & Render drawer toggle. */
import { redo, retryConnection, setDrawer, setHistory, undo, useStore } from "../state/store";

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
  const lastUndo = undoStack.at(-1);
  const lastRedo = redoStack.at(-1);
  return (
    <header className="topbar">
      <div className="brand">
        <span className="logo">◩</span> Director Engine
      </div>
      <div className="scene-title">
        {scene ? (
          <>
            <b>{scene.title}</b> <span className="muted">v{version}{demo ? " · demo" : ""}</span>
            {(pending > 0 || busy?.kind === "commit" || busy?.kind === "revert") && <span className="saving">saving…</span>}
          </>
        ) : (
          <span className="muted">No scene</span>
        )}
      </div>
      <div className="row gap">
        <button className="btn small" disabled={!lastUndo} title={lastUndo ? `Undo “${lastUndo.label}” (Ctrl/Cmd+Z)` : "Nothing to undo"} onClick={() => void undo()}>
          ↶ Undo
        </button>
        <button className="btn small" disabled={!lastRedo} title={lastRedo ? `Redo “${lastRedo.label}” (Shift+Ctrl/Cmd+Z)` : "Nothing to redo"} onClick={() => void redo()}>
          ↷ Redo
        </button>
        <button className={`btn small${history ? " active" : ""}`} disabled={!scene} onClick={() => setHistory(!history)}>
          History
        </button>
        <button className={`btn small primary${drawer ? " active" : ""}`} disabled={!scene} onClick={() => setDrawer(!drawer)}>
          Lock &amp; Render
        </button>
        <span className={`status ${status}`} title={status === "online" ? (ws ? "API online · live updates" : "API online · polling (WebSocket down)") : status === "offline" ? "API offline" : "Connecting"}>
          ● {status === "online" ? (ws ? "live" : "online") : status}
        </span>
      </div>
    </header>
  );
}
