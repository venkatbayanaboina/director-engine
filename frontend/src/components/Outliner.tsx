/** Outliner (UI-01c): objects, lights and shots (ShotList, FR-CAM-05); select, lock, hide, add, duplicate, delete (FR-EDT-07/09). */
import { useState } from "react";
import { defaultColor, typicalDimensions } from "../scene/categories";
import { r4, r4v, uniqueId } from "../scene/patch";
import type { Scene, SceneObject, Shape, Vec3 } from "../scene/types";
import { commit, select, useStore } from "../state/store";
import { ErrorBoundary } from "./ErrorBoundary";
import { ShotList } from "./ShotList";

const SHAPES: { shape: Shape; category: string; dims?: Vec3 }[] = [
  { shape: "box", category: "prop.box" },
  { shape: "cylinder", category: "structure.column" },
  { shape: "sphere", category: "misc.other", dims: [1, 1, 1] },
  { shape: "cone", category: "misc.other", dims: [1, 1.5, 1] },
  { shape: "plane", category: "structure.floor", dims: [4, 0.05, 4] },
  { shape: "room_shell", category: "structure.room" },
  { shape: "stairs", category: "structure.stairs" },
];

export function addPrimitive(scene: Scene, shape: Shape, category: string, dims?: Vec3): void {
  const d = dims ?? typicalDimensions(category);
  const target = useStore.getState().orbitView?.target ?? [0, 0, 0];
  const floor = scene.environment.floor_y;
  const id = uniqueId(scene, shape);
  void commit(
    [
      {
        op: "add",
        target: "object",
        value: {
          id,
          name: shape.replace("_", " "),
          category,
          asset: { kind: "primitive", shape },
          position: r4v([target[0], floor + d[1] / 2, target[2]]),
          dimensions: d,
        },
      },
    ],
    `Add ${shape}`,
  ).then((ok) => ok && select({ kind: "object", id }));
}

export function duplicateObject(scene: Scene, obj: SceneObject): void {
  const id = uniqueId(scene, obj.id);
  const value: Record<string, unknown> = {
    ...structuredClone(obj),
    id,
    name: `${obj.name} copy`.slice(0, 120),
    locked: false,
    position: [r4(obj.position[0] + obj.dimensions[0] + 0.2), obj.position[1], obj.position[2]],
  };
  void commit([{ op: "add", target: "object", value }], `Duplicate ${obj.name}`).then((ok) => ok && select({ kind: "object", id }));
}

export function deleteSelection(): void {
  const { scene, selection } = useStore.getState();
  if (!scene || !selection) return;
  if (selection.kind === "object") {
    const obj = scene.objects.find((o) => o.id === selection.id);
    if (!obj) return;
    if (scene.shots.some((s) => s.focus_target === obj.id)) {
      const other = scene.objects.find((o) => o.id !== obj.id);
      if (!other) return;
      // retarget shots focused on it in the same patch (docs/05 §9 remove rule)
      void commit(
        [
          ...scene.shots
            .filter((s) => s.focus_target === obj.id)
            .map((s) => ({ op: "update" as const, target: "shot" as const, id: s.id, set: { focus_target: other.id } })),
          { op: "remove", target: "object", id: obj.id },
        ],
        `Delete ${obj.name}`,
      ).then((ok) => ok && select(null));
      return;
    }
    void commit([{ op: "remove", target: "object", id: obj.id }], `Delete ${obj.name}`).then((ok) => ok && select(null));
  } else if (selection.kind === "light") {
    void commit([{ op: "remove", target: "light", id: selection.id }], `Delete light ${selection.id}`).then((ok) => ok && select(null));
  }
}

function addLight(scene: Scene): void {
  const id = uniqueId(scene, "light");
  void commit(
    [{ op: "add", target: "light", value: { id, type: "point", color: "#ffffff", intensity: 2, position: [0, 3, 0] } }],
    "Add light",
  ).then((ok) => ok && select({ kind: "light", id }));
}

export function Outliner() {
  const scene = useStore((s) => s.scene);
  const selection = useStore((s) => s.selection);
  const [menu, setMenu] = useState(false);
  const [filter, setFilter] = useState("");
  if (!scene) return <div className="panel-body muted">No scene.</div>;
  const q = filter.trim().toLowerCase();
  const objects = scene.objects.filter((o) => !q || o.name.toLowerCase().includes(q) || o.id.includes(q) || o.category.includes(q));
  const isSel = (kind: string, id: string) => selection?.kind === kind && selection.id === id;
  const toggleFlag = (o: SceneObject, key: "locked" | "visible") =>
    void commit([{ op: "update", target: "object", id: o.id, set: { [key]: !o[key] } }], `${key === "locked" ? (o.locked ? "Unlock" : "Lock") : o.visible ? "Hide" : "Show"} ${o.name}`);

  return (
    <div className="panel-body outliner">
      <div className="outliner-head">
        <input className="filter" placeholder="Filter objects…" value={filter} onChange={(e) => setFilter(e.target.value)} />
        <div className="menu-wrap">
          <button className="btn small" onClick={() => setMenu((m) => !m)} title="Add a primitive object">
            + Add
          </button>
          {menu && (
            <div className="menu" onMouseLeave={() => setMenu(false)}>
              {SHAPES.map((s) => (
                <button
                  key={s.shape}
                  onClick={() => {
                    setMenu(false);
                    addPrimitive(scene, s.shape, s.category, s.dims);
                  }}
                >
                  {s.shape.replace("_", " ")}
                </button>
              ))}
              <hr />
              <button
                onClick={() => {
                  setMenu(false);
                  addLight(scene);
                }}
              >
                point light
              </button>
            </div>
          )}
        </div>
      </div>

      <div className="tree-section">Objects ({scene.objects.length})</div>
      <ul className="tree">
        {objects.map((o) => (
          <li key={o.id} className={isSel("object", o.id) ? "selected" : ""} onClick={() => select({ kind: "object", id: o.id })}>
            <span className={`swatch`} style={{ background: o.color ?? defaultColor(o.category) }} />
            <span className={`tree-name${o.visible ? "" : " hidden-obj"}`} title={`${o.id} · ${o.category}${o.layer === "backdrop" ? " · backdrop" : ""}`}>
              {o.name}
              {o.scatter && <span className="muted"> ×{o.scatter.count}</span>}
            </span>
            <span className="tree-actions" onClick={(e) => e.stopPropagation()}>
              <button className={`icon${o.visible ? "" : " off"}`} title={o.visible ? "Hide" : "Show"} onClick={() => toggleFlag(o, "visible")}>
                {o.visible ? "👁" : "◌"}
              </button>
              <button className={`icon${o.locked ? " on" : ""}`} title={o.locked ? "Unlock" : "Lock (validator and edits won't move it)"} onClick={() => toggleFlag(o, "locked")}>
                {o.locked ? "🔒" : "🔓"}
              </button>
              <button className="icon" title="Duplicate" onClick={() => duplicateObject(scene, o)}>
                ⧉
              </button>
            </span>
          </li>
        ))}
      </ul>

      <div className="tree-section">Lights ({scene.lights.length})</div>
      <ul className="tree">
        {scene.lights.map((l) => (
          <li key={l.id} className={isSel("light", l.id) ? "selected" : ""} onClick={() => select({ kind: "light", id: l.id })}>
            <span className="swatch round" style={{ background: l.color }} />
            <span className="tree-name">{l.id}</span>
            <span className="muted small">{l.type}</span>
          </li>
        ))}
      </ul>

      <ErrorBoundary title="Shot list">
        <ShotList scene={scene} />
      </ErrorBoundary>
      {selection && selection.kind !== "shot" && (
        <div className="outliner-foot">
          <button className="btn small danger" onClick={deleteSelection} title="Delete (Del)">
            Delete selected
          </button>
        </div>
      )}
    </div>
  );
}
