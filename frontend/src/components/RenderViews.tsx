/** Pass viewer (incl. the object-ID `seg` pass with a legend, FR-PAS-09) and render cards with the Camera Lock Score. */
import { useEffect, useState } from "react";
import type { CameraJson, PassName, PassSetResult, Render } from "../api/types";
import { useStore } from "../state/store";

export const PASSES: PassName[] = ["depth", "normal", "edge", "clay", "seg"];
export const CLS_THRESHOLD = 70; // provisional reject threshold (docs/08)

function dirUrl(u: string): string {
  return u.endsWith("/") ? u : `${u}/`;
}

/** camera.json `segmentation` {object_id: "#rrggbb"}, fetched once per URL. */
function useSegmentation(cameraUrl: string | null | undefined, enabled: boolean): { colors: Record<string, string> | null; error: string | null } {
  const [state, setState] = useState<{ url: string; colors: Record<string, string> | null; error: string | null } | null>(null);
  useEffect(() => {
    if (!enabled || !cameraUrl) return;
    let alive = true;
    fetch(cameraUrl)
      .then(async (r) => {
        if (!r.ok) throw new Error(`camera.json: HTTP ${r.status}`);
        const cam = (await r.json()) as CameraJson;
        if (alive) setState({ url: cameraUrl, colors: cam.segmentation ?? {}, error: null });
      })
      .catch((e: unknown) => {
        if (alive) setState({ url: cameraUrl, colors: null, error: e instanceof Error ? e.message : String(e) });
      });
    return () => {
      alive = false;
    };
  }, [cameraUrl, enabled]);
  if (!state || state.url !== cameraUrl) return { colors: null, error: null };
  return { colors: state.colors, error: state.error };
}

function SegLegend({ cameraUrl }: { cameraUrl: string | null | undefined }) {
  const scene = useStore((s) => s.scene);
  const { colors, error } = useSegmentation(cameraUrl, true);
  if (error) return <p className="error small">Could not read the segmentation colors: {error}</p>;
  if (!colors) return <p className="muted small">Loading segmentation legend…</p>;
  const entries = Object.entries(colors);
  if (!entries.length) return <p className="muted small">camera.json lists no segmentation colors.</p>;
  const names = new Map(scene?.objects.map((o) => [o.id, o.name]) ?? []);
  return (
    <ul className="seg-legend" aria-label="Segmentation legend">
      {entries.map(([id, color]) => (
        <li key={id} title={`${id} · ${color}`}>
          <span className="swatch" style={{ background: color }} />
          {names.get(id) ?? id}
        </li>
      ))}
    </ul>
  );
}

export function PassViewer({ result }: { result: PassSetResult }) {
  const available = PASSES.filter((p) => result.urls[p]);
  const [pass, setPass] = useState<PassName>(available[0] ?? "depth");
  const [frame, setFrame] = useState(1);
  const [broken, setBroken] = useState(false);
  const current = available.includes(pass) ? pass : (available[0] ?? "depth");
  const base = result.urls[current];
  const src = base ? `${dirUrl(base)}frame_${String(frame).padStart(4, "0")}.png` : "";
  useEffect(() => {
    setBroken(false);
  }, [src]);
  return (
    <div className="pass-viewer">
      <div className="row gap">
        <div className="seg">
          {available.map((p) => (
            <button key={p} className={p === current ? "active" : ""} onClick={() => setPass(p)} title={p === "seg" ? "Object-ID segmentation (flat colors)" : undefined}>
              {p}
            </button>
          ))}
        </div>
        <span className="muted small">
          {result.frame_count} frames @ {result.fps} fps{result.cached ? " · cached" : ""}
        </span>
      </div>
      <div className={`pass-img${current === "seg" ? " flat" : ""}`}>
        {src && !broken ? (
          <img src={src} alt={`${current} pass frame ${frame}`} onError={() => setBroken(true)} />
        ) : (
          <div className="muted small">Frame image not available ({src || "no URL"}). Check that the backend serves pass files.</div>
        )}
      </div>
      {current === "seg" && <SegLegend cameraUrl={result.urls.camera} />}
      <input type="range" min={1} max={Math.max(1, result.frame_count)} value={frame} onChange={(e) => setFrame(Number(e.target.value))} aria-label="Pass frame" />
      <div className="row gap wrap small">
        <span>
          frame {frame}/{result.frame_count}
        </span>
        {result.urls.preview_mp4 && (
          <a className="link" href={result.urls.preview_mp4} target="_blank" rel="noreferrer">
            Preview MP4
          </a>
        )}
        {result.urls.camera && (
          <a className="link" href={result.urls.camera} target="_blank" rel="noreferrer">
            camera.json
          </a>
        )}
        {result.urls.zip && (
          <a className="link" href={result.urls.zip} download>
            Download passes (.zip)
          </a>
        )}
      </div>
    </div>
  );
}

function Metric({ label, value, unit, good }: { label: string; value: number | undefined; unit?: string; good?: boolean }) {
  return (
    <div className={`metric${good === undefined ? "" : good ? " good" : " bad"}`}>
      <span className="muted small">{label}</span>
      <b>{value === undefined || value === null ? "—" : `${Number(value).toFixed(value > 10 ? 1 : 3)}${unit ?? ""}`}</b>
    </div>
  );
}

export function RenderCard({ r, onScore }: { r: Render; onScore: (id: string) => void }) {
  const [sbs, setSbs] = useState(false);
  const cls = r.camera_lock;
  const video = sbs && r.urls.side_by_side ? r.urls.side_by_side : r.urls.video;
  return (
    <div className="render-card">
      {video ? <video src={video} controls loop muted playsInline preload="metadata" /> : <div className="muted small">No video URL.</div>}
      <div className="row gap wrap small">
        <b>{r.backend}</b>
        <span className="muted">
          {r.tier} · seed {r.seed}
          {r.frames ? ` · ${r.frames} f @ ${r.fps} fps` : ""}
        </span>
        {r.gpu?.cost_estimate_usd !== undefined && r.gpu.cost_estimate_usd !== null && <span className="muted">≈ ${r.gpu.cost_estimate_usd.toFixed(3)}</span>}
        {r.first_frame_anchor?.enabled && <span className="tag">anchor · {r.first_frame_anchor.model}</span>}
        {r.identity && <span className="tag">identity refs</span>}
      </div>
      {cls ? (
        <div className="cls">
          <div className={`cls-score ${cls.passed ? "pass" : "fail"}`} title={`Camera Lock Score (${cls.formula_version}); reject threshold ${CLS_THRESHOLD}`}>
            <span>{cls.score.toFixed(1)}</span>
            <small>{cls.passed ? "passed" : "below threshold"}</small>
          </div>
          <div className="metrics">
            <Metric label="edge F1" value={cls.edge_f1} />
            <Metric label="depth AbsRel" value={cls.depth_absrel} />
            <Metric label="rot err" value={cls.rot_err_deg} unit="°" />
            <Metric label="trans err" value={cls.trans_err} />
          </div>
          <span className="muted small">formula {cls.formula_version}</span>
        </div>
      ) : (
        <div className="row gap small">
          <span className="muted">Camera Lock Score not computed yet.</span>
          <button className="btn small" onClick={() => onScore(r.render_id)}>
            Score
          </button>
        </div>
      )}
      <div className="row gap wrap small">
        {r.urls.side_by_side && (
          <button className="link" onClick={() => setSbs((v) => !v)}>
            {sbs ? "Show render" : "Show side-by-side"}
          </button>
        )}
        {r.urls.video && (
          <a className="link" href={r.urls.video} download>
            Download MP4
          </a>
        )}
        {r.urls.side_by_side && (
          <a className="link" href={r.urls.side_by_side} download>
            Download side-by-side
          </a>
        )}
      </div>
    </div>
  );
}
