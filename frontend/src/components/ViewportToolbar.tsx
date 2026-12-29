/** Viewport toolbar: orbit/shot toggle, gizmo mode, overlay toggles (FR-VWR-03/04/07, FR-CAM-04). */
import { type GizmoMode, type ViewToggles, requestFrameSelection, setGizmoMode, setViewMode, toggle, useStore } from "../state/store";

const TOGGLES: { key: keyof ViewToggles; label: string; title: string }[] = [
  { key: "grid", label: "Grid", title: "Floor grid" },
  { key: "labels", label: "Labels", title: "Object labels" },
  { key: "bboxes", label: "BBoxes", title: "World bounding boxes (what the validator sees)" },
  { key: "path", label: "Path", title: "Camera path, keyframes and frustum" },
  { key: "depth", label: "Depth", title: "Depth preview approximating the Blender depth pass" },
  { key: "thirds", label: "Thirds", title: "Rule-of-thirds overlay" },
];

const GIZMOS: { mode: GizmoMode; label: string; key: string }[] = [
  { mode: "translate", label: "Move", key: "W" },
  { mode: "rotate", label: "Rotate", key: "E" },
  { mode: "scale", label: "Scale", key: "R" },
];

export function ViewportToolbar() {
  const viewMode = useStore((s) => s.viewMode);
  const toggles = useStore((s) => s.toggles);
  const gizmo = useStore((s) => s.gizmoMode);
  return (
    <div className="vp-toolbar">
      <div className="seg">
        <button className={viewMode === "orbit" ? "active" : ""} onClick={() => setViewMode("orbit")} title="Free orbit navigation">
          Orbit
        </button>
        <button className={viewMode === "shot" ? "active" : ""} onClick={() => setViewMode("shot")} title="Look through the shot camera (letterboxed to the render resolution)">
          Shot cam
        </button>
      </div>
      <div className="seg">
        {GIZMOS.map((g) => (
          <button key={g.mode} className={gizmo === g.mode ? "active" : ""} onClick={() => setGizmoMode(g.mode)} title={`${g.label} (${g.key})`}>
            {g.label}
          </button>
        ))}
      </div>
      <button className="btn small" onClick={requestFrameSelection} title="Frame selection (F)">
        Frame
      </button>
      <span className="grow" />
      <div className="seg">
        {TOGGLES.map((t) => (
          <button key={t.key} className={toggles[t.key] ? "active" : ""} onClick={() => toggle(t.key)} title={t.title}>
            {t.label}
          </button>
        ))}
      </div>
    </div>
  );
}
