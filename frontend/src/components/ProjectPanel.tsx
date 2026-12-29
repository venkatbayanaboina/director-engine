/** Projects (FR-PRJ-01): list, create, rename, delete; scenes in the project; import/export (FR-PRJ-02/03). */
import { useRef, useState } from "react";
import { api } from "../api/client";
import {
  createProject,
  deleteCurrentScene,
  deleteProject,
  importSceneJson,
  loadDemo,
  openScene,
  renameProject,
  selectProject,
  useStore,
} from "../state/store";

export function ProjectPanel() {
  const projects = useStore((s) => s.projects);
  const projectId = useStore((s) => s.projectId);
  const scenes = useStore((s) => s.projectScenes);
  const sceneId = useStore((s) => s.sceneId);
  const version = useStore((s) => s.version);
  const online = useStore((s) => s.apiStatus === "online");
  const demo = useStore((s) => s.demo);
  const scene = useStore((s) => s.scene);
  const [renaming, setRenaming] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const current = projects.find((p) => p.id === projectId);

  const downloadLocalJson = () => {
    if (!scene) return;
    const blob = new Blob([JSON.stringify(scene, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${scene.scene_id}_v${version}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };

  return (
    <div className="panel-body projects">
      <div className="row gap">
        <select
          className="grow"
          value={projectId ?? ""}
          disabled={!online || projects.length === 0}
          onChange={(e) => e.target.value && void selectProject(e.target.value)}
          aria-label="Project"
        >
          {!projectId && <option value="">{demo ? "Demo (offline)" : "No project"}</option>}
          {projects.map((p) => (
            <option key={p.id} value={p.id}>
              {p.name}
            </option>
          ))}
        </select>
        <button className="btn small" disabled={!online} title="New project" onClick={() => void createProject(`Project ${projects.length + 1}`)}>
          +
        </button>
      </div>
      {current && (
        <div className="row gap small">
          {renaming !== null ? (
            <input
              autoFocus
              className="grow"
              value={renaming}
              onChange={(e) => setRenaming(e.target.value)}
              onBlur={() => {
                if (renaming.trim() && renaming !== current.name) void renameProject(current.id, renaming.trim());
                setRenaming(null);
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter") (e.target as HTMLInputElement).blur();
                if (e.key === "Escape") setRenaming(null);
              }}
            />
          ) : (
            <>
              <button className="link" onClick={() => setRenaming(current.name)}>
                Rename
              </button>
              <button
                className="link danger"
                onClick={() => {
                  if (window.confirm(`Delete project “${current.name}” with all its scenes, locks and renders? This cannot be undone.`))
                    void deleteProject(current.id);
                }}
              >
                Delete
              </button>
            </>
          )}
        </div>
      )}

      <div className="tree-section">Scenes</div>
      <ul className="tree scenes">
        {demo && (
          <li className="selected" title="Built-in demo scene">
            <span className="tree-name">{scene?.title ?? "Demo"} (demo)</span>
          </li>
        )}
        {scenes.map((s) => (
          <li key={s.scene_id} className={s.scene_id === sceneId ? "selected" : ""} onClick={() => void openScene(s.scene_id)}>
            <span className="tree-name">{s.title || s.scene_id}</span>
            <span className="muted small">v{s.current_version ?? s.version ?? "?"}</span>
          </li>
        ))}
        {!demo && scenes.length === 0 && <li className="muted small">No scenes — generate one from a prompt.</li>}
      </ul>
      <div className="row gap wrap small">
        {sceneId && !demo && (
          <>
            <a className="link" href={api.exportUrl(sceneId, "json", version)} download>
              Export JSON
            </a>
            <a className="link" href={api.exportUrl(sceneId, "glb", version)} download>
              Export .glb
            </a>
          </>
        )}
        {demo && scene && (
          <button className="link" onClick={downloadLocalJson}>
            Export JSON
          </button>
        )}
        <button className="link" onClick={() => fileRef.current?.click()}>
          Import…
        </button>
        {sceneId && !demo && (
          <button
            className="link danger"
            onClick={() => window.confirm("Delete this scene and all its versions? This cannot be undone.") && void deleteCurrentScene()}
          >
            Delete scene
          </button>
        )}
        {!demo && !online && (
          <button className="link" onClick={loadDemo}>
            Open demo
          </button>
        )}
      </div>
      <input
        ref={fileRef}
        type="file"
        accept="application/json,.json"
        hidden
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void f.text().then(importSceneJson);
          e.target.value = "";
        }}
      />
    </div>
  );
}
