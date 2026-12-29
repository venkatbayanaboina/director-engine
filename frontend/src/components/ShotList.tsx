/**
 * Shot list (FR-CAM-05): shots in timeline order with name, preset and duration; add (preset + focus
 * target), duplicate, delete (never the last shot), rename (double-click) and drag to reorder. Every
 * change is one undoable patch.
 */
import { type DragEvent, useState } from "react";
import { MAX_SHOTS, buildAddShotOps, buildDeleteShotOps, buildDuplicateShotOps, buildReorderOps, sortedShots } from "../scene/shots";
import type { Preset, Scene, Shot } from "../scene/types";
import { commit, pushToast, select, useStore } from "../state/store";
import { PRESETS } from "./Properties";

const ADD_PRESETS = PRESETS.filter((p): p is Exclude<Preset, "custom"> => p !== "custom");

function AddShotForm({ scene, onDone }: { scene: Scene; onDone: () => void }) {
  const selection = useStore((s) => s.selection);
  const [preset, setPreset] = useState<Exclude<Preset, "custom">>("static");
  const [focus, setFocus] = useState(
    (selection?.kind === "object" && scene.objects.some((o) => o.id === selection.id) ? selection.id : scene.objects[0]?.id) ?? "",
  );
  const [name, setName] = useState("");
  const add = () => {
    const built = buildAddShotOps(scene, { preset, focusTarget: focus, name });
    if ("error" in built) {
      pushToast("error", built.error);
      return;
    }
    void commit(built.ops, "Add shot").then((ok) => {
      if (ok) {
        select({ kind: "shot", id: built.id });
        onDone();
      }
    });
  };
  return (
    <div className="shot-add">
      <label>
        Preset
        <select value={preset} onChange={(e) => setPreset(e.target.value as Exclude<Preset, "custom">)}>
          {ADD_PRESETS.map((p) => (
            <option key={p} value={p}>
              {p}
            </option>
          ))}
        </select>
      </label>
      <label>
        Focus
        <select value={focus} onChange={(e) => setFocus(e.target.value)}>
          {scene.objects.map((o) => (
            <option key={o.id} value={o.id}>
              {o.name}
            </option>
          ))}
        </select>
      </label>
      <input placeholder="Name (optional)" value={name} maxLength={120} onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === "Enter" && add()} />
      <div className="row gap">
        <button className="btn small primary" disabled={!focus} onClick={add}>
          Add shot
        </button>
        <button className="btn small" onClick={onDone}>
          Cancel
        </button>
      </div>
    </div>
  );
}

function RenameInput({ shot, onDone }: { shot: Shot; onDone: () => void }) {
  const [v, setV] = useState(shot.name);
  const finish = (save: boolean) => {
    onDone();
    const name = v.trim().slice(0, 120);
    if (save && name !== shot.name) void commit([{ op: "update", target: "shot", id: shot.id, set: { name } }], `Rename ${shot.id}`);
  };
  return (
    <input
      className="tree-rename"
      autoFocus
      value={v}
      maxLength={120}
      aria-label={`Rename ${shot.id}`}
      onClick={(e) => e.stopPropagation()}
      onChange={(e) => setV(e.target.value)}
      onBlur={() => finish(true)}
      onKeyDown={(e) => {
        e.stopPropagation();
        if (e.key === "Enter") finish(true);
        else if (e.key === "Escape") finish(false);
      }}
    />
  );
}

export function ShotList({ scene }: { scene: Scene }) {
  const selection = useStore((s) => s.selection);
  const activeShotId = useStore((s) => s.activeShotId);
  const [adding, setAdding] = useState(false);
  const [renaming, setRenaming] = useState<string | null>(null);
  const [dragId, setDragId] = useState<string | null>(null);
  const [dropIndex, setDropIndex] = useState<number | null>(null);
  const shots = sortedShots(scene.shots);
  const full = shots.length >= MAX_SHOTS;

  const onDragOver = (e: DragEvent<HTMLLIElement>, i: number) => {
    if (!dragId) return;
    e.preventDefault();
    const r = e.currentTarget.getBoundingClientRect();
    setDropIndex(e.clientY < r.top + r.height / 2 ? i : i + 1);
  };
  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    const id = dragId;
    const slot = dropIndex;
    setDragId(null);
    setDropIndex(null);
    if (!id || slot === null) return;
    const from = shots.findIndex((s) => s.id === id);
    const to = slot > from ? slot - 1 : slot; // index after removing the dragged shot
    const ops = buildReorderOps(scene, id, to);
    if (ops.length) void commit(ops, `Reorder ${id}`);
  };
  const duplicate = (shot: Shot) => {
    const built = buildDuplicateShotOps(scene, shot.id);
    if ("error" in built) pushToast("error", built.error);
    else void commit(built.ops, `Duplicate ${shot.name || shot.id}`).then((ok) => ok && select({ kind: "shot", id: built.id }));
  };
  const remove = (shot: Shot) => {
    const ops = buildDeleteShotOps(scene, shot.id);
    if (!ops) return;
    const next = shots.find((s) => s.id !== shot.id);
    void commit(ops, `Delete ${shot.name || shot.id}`).then((ok) => ok && next && select({ kind: "shot", id: next.id }));
  };

  return (
    <>
      <div className="tree-section row">
        <span className="grow">
          Shots ({shots.length}/{MAX_SHOTS})
        </span>
        <button
          className="btn small"
          disabled={full}
          title={full ? `At most ${MAX_SHOTS} shots` : "Add a shot at the end of the timeline"}
          onClick={() => setAdding((a) => !a)}
        >
          + Shot
        </button>
      </div>
      {adding && <AddShotForm scene={scene} onDone={() => setAdding(false)} />}
      <ul className="tree shots" onDragLeave={(e) => e.currentTarget === e.target && setDropIndex(null)}>
        {shots.map((s, i) => (
          <li
            key={s.id}
            className={`${selection?.kind === "shot" && selection.id === s.id ? "selected" : !selection && s.id === activeShotId ? "selected" : ""}${s.id === activeShotId ? " active-shot" : ""}${dropIndex === i ? " drop-before" : ""}${dropIndex === i + 1 && i === shots.length - 1 ? " drop-after" : ""}${dragId === s.id ? " dragging" : ""}`}
            draggable={renaming !== s.id}
            onDragStart={(e) => {
              setDragId(s.id);
              e.dataTransfer.effectAllowed = "move";
              e.dataTransfer.setData("text/plain", s.id);
            }}
            onDragEnd={() => {
              setDragId(null);
              setDropIndex(null);
            }}
            onDragOver={(e) => onDragOver(e, i)}
            onDrop={onDrop}
            onClick={() => select({ kind: "shot", id: s.id })}
            onDoubleClick={() => setRenaming(s.id)}
            title={`${s.id} · order ${s.order} · drag to reorder · double-click to rename`}
          >
            <span className="drag-handle" aria-hidden>
              ⋮⋮
            </span>
            <span className="shot-num">{i + 1}</span>
            {renaming === s.id ? (
              <RenameInput shot={s} onDone={() => setRenaming(null)} />
            ) : (
              <span className="tree-name">{s.name || s.id}</span>
            )}
            <span className="muted small shot-meta">
              {s.preset} · {s.duration_s}s
            </span>
            <span className="tree-actions" onClick={(e) => e.stopPropagation()}>
              <button className="icon" title="Rename" onClick={() => setRenaming(s.id)}>
                ✎
              </button>
              <button className="icon" title={full ? `At most ${MAX_SHOTS} shots` : "Duplicate"} disabled={full} onClick={() => duplicate(s)}>
                ⧉
              </button>
              <button
                className="icon"
                title={shots.length <= 1 ? "A scene needs at least one shot" : "Delete shot"}
                disabled={shots.length <= 1}
                onClick={() => remove(s)}
              >
                ✕
              </button>
            </span>
          </li>
        ))}
      </ul>
    </>
  );
}
