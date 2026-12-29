/** Version history with revert (FR-EDT-06). Reverting creates a new version equal to the target; it is undoable. */
import { revertToVersion, setHistory, useStore } from "../state/store";

export function VersionHistory() {
  const open = useStore((s) => s.historyOpen);
  const versions = useStore((s) => s.versions);
  const current = useStore((s) => s.version);
  const demo = useStore((s) => s.demo);
  const undoStack = useStore((s) => s.undoStack);
  if (!open) return null;
  const sorted = [...versions].sort((a, b) => b.version - a.version);
  return (
    <div className="popover history" role="dialog" aria-label="Version history">
      <div className="drawer-head">
        <h3>Version history</h3>
        <button className="btn small" onClick={() => setHistory(false)}>
          Close
        </button>
      </div>
      {demo ? (
        <>
          <p className="hint">Demo mode keeps edits in this tab only. Undo steps this session:</p>
          <ol className="versions">
            {[...undoStack].reverse().map((u, i) => (
              <li key={i}>
                <span className="grow">{u.label}</span>
                <span className="muted small">v{u.before.version} → v{u.after.version}</span>
              </li>
            ))}
          </ol>
        </>
      ) : (
        <ol className="versions">
          {sorted.map((v) => (
            <li key={v.version} className={v.version === current ? "current" : ""}>
              <div className="grow">
                <b>v{v.version}</b> <span className="muted small">{v.source}</span>
                <div className="small">{v.summary}</div>
                <div className="muted small">{v.created_at ? new Date(v.created_at).toLocaleString() : ""}</div>
              </div>
              {v.version !== current && (
                <button className="btn small" onClick={() => void revertToVersion(v.version)}>
                  Revert
                </button>
              )}
            </li>
          ))}
          {sorted.length === 0 && <li className="muted small">No versions loaded.</li>}
        </ol>
      )}
    </div>
  );
}
