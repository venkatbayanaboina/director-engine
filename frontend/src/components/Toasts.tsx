/** Dismissible notifications: validation summaries (UI-03), errors with next steps (NFR-USE-02). */
import { useState } from "react";
import { type Toast, dismissToast, pinToast, useStore } from "../state/store";

function ToastItem({ t }: { t: Toast }) {
  const [open, setOpen] = useState(false);
  return (
    <div className={`toast ${t.kind}`} role={t.kind === "error" ? "alert" : "status"}>
      <div className="row gap">
        <span className="grow">{t.text}</span>
        {t.detail && t.detail.length > 0 && (
          <button
            className="link"
            onClick={() => {
              pinToast(t.id);
              setOpen((o) => !o);
            }}
          >
            {open ? "Hide" : "Details"}
          </button>
        )}
        <button className="icon" aria-label="Dismiss" onClick={() => dismissToast(t.id)}>
          ✕
        </button>
      </div>
      {open && t.detail && (
        <ul className="toast-detail">
          {t.detail.map((d, i) => (
            <li key={i}>{d}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function Toasts() {
  const toasts = useStore((s) => s.toasts);
  return (
    <div className="toasts">
      {toasts.map((t) => (
        <ToastItem key={t.id} t={t} />
      ))}
    </div>
  );
}
