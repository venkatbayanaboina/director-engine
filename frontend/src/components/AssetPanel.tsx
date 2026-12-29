/**
 * Object asset tools in the properties panel:
 * - source / license line of the current asset (FR-AST-04),
 * - "Generate hero asset" (FR-AST-05/06): an `asset` job; the backend swaps the asset in a new version,
 * - "Upload .glb" with a declared license (FR-AST-07),
 * - identity reference images for `character.*` objects (FR-VID-11).
 */
import { useCallback, useEffect, useState } from "react";
import { ApiError, api, errorMessage } from "../api/client";
import type { AssetInfo, ReferenceImage } from "../api/types";
import { MAX_GLB_BYTES, UPLOAD_LICENSES, needsAttribution, validateGlbUpload } from "../assets/validation";
import type { SceneObject } from "../scene/types";
import {
  MAX_REFERENCES,
  generateHeroAsset,
  listReferences,
  setObjectReferences,
  uploadObjectAsset,
  uploadReferences,
  useStore,
} from "../state/store";
import { JobRow } from "./JobRow";

/** Server error text including per-field details (e.g. `license: not_allowed`). */
function describeError(e: unknown): string {
  const base = errorMessage(e);
  if (e instanceof ApiError && Array.isArray(e.details) && e.details.length) {
    const parts = (e.details as { path?: string; issue?: string }[]).map((d) => [d.path, d.issue].filter(Boolean).join(": ")).filter(Boolean);
    if (parts.length) return `${base} (${parts.join("; ")})`;
  }
  return base;
}

function AssetSourceLine({ obj }: { obj: SceneObject }) {
  const online = useStore((s) => s.apiStatus === "online");
  const assetId = obj.asset.kind === "primitive" ? null : obj.asset.asset_id;
  const [info, setInfo] = useState<AssetInfo | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    let alive = true;
    setInfo(null);
    setErr(null);
    if (!assetId || !online) return;
    api
      .getAsset(assetId)
      .then((a) => {
        if (alive) setInfo(a);
      })
      .catch((e: unknown) => {
        if (alive) setErr(errorMessage(e));
      });
    return () => {
      alive = false;
    };
  }, [assetId, online]);
  if (obj.asset.kind === "primitive") return <span className="muted small">Built-in primitive ({obj.asset.shape}) · no license needed</span>;
  if (err) return <span className="error small">Asset {assetId}: {err}</span>;
  if (!info) return <span className="muted small">{online ? "Loading asset metadata…" : "Asset metadata needs the backend."}</span>;
  const src = info.source_url && /^https?:\/\//.test(info.source_url) ? info.source_url : null;
  return (
    <span className="small asset-line" title={`${info.asset_id}${info.checked_on ? ` · checked ${info.checked_on}` : ""}`}>
      <b>{info.kind ?? obj.asset.kind}</b> · {info.name ?? info.asset_id} · <span className="license">{info.license ?? "license unknown"}</span>
      {info.author ? ` · by ${info.author}` : ""}
      {src ? (
        <>
          {" · "}
          <a className="link" href={src} target="_blank" rel="noreferrer noopener">
            source
          </a>
        </>
      ) : info.source_url ? ` · ${info.source_url}` : ""}
    </span>
  );
}

function UploadForm({ obj, onDone }: { obj: SceneObject; onDone: () => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [license, setLicense] = useState("CC0-1.0");
  const [author, setAuthor] = useState("");
  const [sourceUrl, setSourceUrl] = useState("");
  const [errors, setErrors] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const attribution = needsAttribution(license);
  const submit = async () => {
    const problems = validateGlbUpload({ file, license, author, sourceUrl });
    setErrors(problems);
    if (problems.length || !file) return;
    setBusy(true);
    try {
      const asset = await uploadObjectAsset(obj.id, file, { license, author: author.trim(), source_url: sourceUrl.trim() });
      if (asset) onDone();
    } catch (e) {
      setErrors([describeError(e)]);
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="upload-form">
      <input
        type="file"
        accept=".glb,model/gltf-binary"
        aria-label="GLB file"
        onChange={(e) => {
          setFile(e.target.files?.[0] ?? null);
          setErrors([]);
        }}
      />
      <span className="muted small">Binary glTF (.glb) ≤ {MAX_GLB_BYTES / 1024 / 1024} MB, textures embedded. It is scaled to the object's size.</span>
      <label>
        License
        <select value={license} onChange={(e) => setLicense(e.target.value)}>
          {UPLOAD_LICENSES.map((l) => (
            <option key={l.id} value={l.id}>
              {l.label}
            </option>
          ))}
        </select>
      </label>
      <input placeholder={attribution ? "Author (required)" : "Author (optional)"} value={author} maxLength={200} onChange={(e) => setAuthor(e.target.value)} />
      <input
        placeholder={attribution ? "Source URL (required)" : "Source URL (optional)"}
        value={sourceUrl}
        maxLength={500}
        onChange={(e) => setSourceUrl(e.target.value)}
      />
      {errors.length > 0 && (
        <ul className="error small form-errors" role="alert">
          {errors.map((er) => (
            <li key={er}>{er}</li>
          ))}
        </ul>
      )}
      <div className="row gap">
        <button className="btn small primary" disabled={busy} onClick={() => void submit()}>
          {busy ? "Uploading…" : "Upload & use"}
        </button>
        <button className="btn small" disabled={busy} onClick={onDone}>
          Cancel
        </button>
      </div>
    </div>
  );
}

export function AssetSection({ obj }: { obj: SceneObject }) {
  const online = useStore((s) => s.apiStatus === "online" && !s.demo && !!s.sceneId);
  const job = useStore((s) => {
    const all = Object.values(s.jobs).filter((j) => j.type === "asset" && j.objectId === obj.id);
    return all.at(-1) ?? null;
  });
  const [uploading, setUploading] = useState(false);
  const running = job?.status === "queued" || job?.status === "running";
  const firstRef = obj.category.startsWith("character.") ? (obj.references?.image_ids?.[0] ?? null) : null;
  return (
    <div className="asset-section">
      <AssetSourceLine obj={obj} />
      <div className="row gap wrap">
        <button
          className="btn small"
          disabled={!online || running || obj.locked}
          title={
            !online
              ? "Needs the backend and a saved scene"
              : obj.locked
                ? "Unlock the object first"
                : `Generate a .glb for “${obj.name}” (${obj.category}, ${obj.dimensions.join(" × ")} m); the transform is kept`
          }
          onClick={() => void generateHeroAsset(obj.id, firstRef)}
        >
          {running ? "Generating…" : "Generate hero asset"}
        </button>
        <button className="btn small" disabled={!online || obj.locked} onClick={() => setUploading((u) => !u)}>
          Upload .glb
        </button>
      </div>
      {job && <JobRow job={job} />}
      {uploading && <UploadForm obj={obj} onDone={() => setUploading(false)} />}
    </div>
  );
}

export function ReferencesSection({ obj }: { obj: SceneObject }) {
  const online = useStore((s) => s.apiStatus === "online" && !s.demo && !!s.projectId);
  const projectId = useStore((s) => s.projectId);
  const [refs, setRefs] = useState<ReferenceImage[]>([]);
  const [errors, setErrors] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const attached = obj.references?.image_ids ?? [];

  const reload = useCallback(() => {
    if (!online) return;
    listReferences()
      .then(setRefs)
      .catch((e: unknown) => setErrors([`Could not list reference images: ${errorMessage(e)}`]));
  }, [online]);
  useEffect(() => {
    reload();
  }, [reload, projectId]);

  const onFiles = async (files: FileList | null) => {
    if (!files?.length) return;
    if (attached.length + files.length > MAX_REFERENCES) {
      setErrors([`An object can have at most ${MAX_REFERENCES} reference images (${attached.length} attached).`]);
      return;
    }
    setBusy(true);
    const res = await uploadReferences(obj.id, [...files]);
    setBusy(false);
    setErrors(res.errors);
    if (res.uploaded.length) reload();
  };
  const toggle = (id: string) => {
    const next = attached.includes(id) ? attached.filter((x) => x !== id) : [...attached, id];
    void setObjectReferences(obj.id, next);
  };
  const byId = new Map(refs.map((r) => [r.image_id, r]));
  const missing = attached.filter((id) => !byId.has(id));
  return (
    <div className="refs-section">
      <p className="muted small">
        Identity references keep this character consistent across shots on backends that support it (PNG/JPEG ≤ 10 MB, up to {MAX_REFERENCES}).
      </p>
      {!online ? (
        <p className="hint">Reference images need the backend and a saved project.</p>
      ) : (
        <>
          <label className={`btn small${busy || obj.locked ? " disabled" : ""}`}>
            {busy ? "Uploading…" : "Upload image(s)"}
            <input
              type="file"
              accept="image/png,image/jpeg"
              multiple
              hidden
              disabled={busy || obj.locked}
              onChange={(e) => {
                void onFiles(e.target.files);
                e.target.value = "";
              }}
            />
          </label>
          {errors.length > 0 && (
            <ul className="error small form-errors" role="alert">
              {errors.map((er) => (
                <li key={er}>{er}</li>
              ))}
            </ul>
          )}
          <div className="ref-grid">
            {refs.map((r) => {
              const on = attached.includes(r.image_id);
              return (
                <button
                  key={r.image_id}
                  className={`ref-thumb${on ? " on" : ""}`}
                  disabled={obj.locked}
                  title={`${r.image_id}${r.width ? ` · ${r.width}×${r.height}` : ""} — click to ${on ? "detach from" : "attach to"} ${obj.name}`}
                  onClick={() => toggle(r.image_id)}
                >
                  <img src={r.url} alt={r.image_id} loading="lazy" />
                  <span>{on ? "✓ attached" : "attach"}</span>
                </button>
              );
            })}
          </div>
          {refs.length === 0 && <p className="muted small">No reference images in this project yet.</p>}
          {missing.length > 0 && (
            <p className="error small">
              Attached but not found in this project: {missing.join(", ")}.{" "}
              <button className="link" onClick={() => void setObjectReferences(obj.id, attached.filter((x) => !missing.includes(x)))}>
                Detach them
              </button>
            </p>
          )}
        </>
      )}
    </div>
  );
}
