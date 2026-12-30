/** Pass viewer (incl. the object-ID `seg` pass with a legend, FR-PAS-09) and render cards with the Camera Lock Score. */
import { useEffect, useState } from "react";
import type { CameraJson, PassName, PassSetResult, Render, UpscalerInfo } from "../api/types";
import { availableTargets, UPSCALE_TARGETS, upscaleKey, type UpscaleTarget } from "../render/upscale";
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

export function RenderCard({
  r,
  onScore,
  upscalers = [],
  onUpscale,
  upscaleBusy = false,
}: {
  r: Render;
  onScore: (id: string) => void;
  upscalers?: UpscalerInfo[];
  onUpscale?: (renderId: string, target: UpscaleTarget, model: string) => void;
  upscaleBusy?: boolean;
}) {
  const [sbs, setSbs] = useState(false);
  const [variant, setVariant] = useState<string | null>(null);
  const targets = availableTargets(r.resolution);
  const [target, setTarget] = useState<UpscaleTarget>(targets.includes("2160p") ? "2160p" : (targets[0] ?? "2160p"));
  const [model, setModel] = useState("seedvr2_3b");
  const cls = r.camera_lock;
  const variants = r.upscales ?? [];
  const chosen = variants.find((v) => v.key === variant);
  const video = chosen ? chosen.url : sbs && r.urls.side_by_side ? r.urls.side_by_side : r.urls.video;
  const exists = variants.some((v) => v.key === upscaleKey(target, model));
  const info = upscalers.find((u) => u.id === model);
  return (
    <div className="render-card">
      {video ? <video src={video} controls loop muted playsInline preload="metadata" /> : <div className="muted small">No video URL.</div>}
      <div
        className="row gap wrap small"
        title={`${r.backend} · seed ${r.seed}${r.frames ? ` · ${r.frames} frames @ ${r.fps} fps` : ""}`}
      >
        <b>{r.tier}</b>
        {r.gpu?.cost_estimate_usd ? <span className="muted">≈ ${r.gpu.cost_estimate_usd.toFixed(2)}</span> : null}
        {r.first_frame_anchor?.enabled && <span className="tag">anchor · {r.first_frame_anchor.model}</span>}
        {r.look && <span className="tag" title={`Started from the picked look (seed ${r.look.seed ?? "?"})`}>look</span>}
        {r.segments && r.segments.length > 1 && (
          <span className="tag" title="A long shot rendered as chained clips that share one frame">{r.segments.length} clips</span>
        )}
        {r.identity && <span className="tag">identity refs</span>}
      </div>
      {cls ? (
        <div className="cls">
          <div className={`cls-score ${cls.passed ? "pass" : "fail"}`} title={`Camera Lock Score (${cls.formula_version}); reject threshold ${CLS_THRESHOLD}`}>
            <span>{cls.score.toFixed(1)}</span>
            <small>{cls.passed ? "passed" : "below threshold"}</small>
          </div>
          <details className="metrics-wrap">
            <summary className="muted small">Camera match details</summary>
            <div className="metrics">
              <Metric label="edge F1" value={cls.edge_f1} />
              <Metric label="depth AbsRel" value={cls.depth_absrel} />
              <Metric label="rot err" value={cls.rot_err_deg} unit="°" />
              <Metric label="trans err" value={cls.trans_err} />
            </div>
          </details>
        </div>
      ) : (
        <div className="row gap small">
          <span className="muted">Not scored yet.</span>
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
      {variants.length > 0 && (
        <div className="upscales small">
          {variants.map((v) => (
            <div key={v.key} className="row gap wrap">
              <span className="tag" title={`${v.source_resolution.join("×")} → ${v.resolution.join("×")}`}>
                {v.resolution[1] >= 2000 ? "4K" : `${v.resolution[1]}p`} · {v.model}
                {v.simulated ? " (simulated)" : ""}
              </span>
              <span className="muted">
                {v.resolution.join("×")}
                {v.provenance?.c2pa ? " · C2PA ✓" : ""}
                {v.gpu?.projected_cost_usd ? ` · GPU ≈ $${v.gpu.projected_cost_usd.toFixed(2)}` : ""}
              </span>
              <button className="link" onClick={() => setVariant((cur) => (cur === v.key ? null : v.key))}>
                {variant === v.key ? "Show original" : "Play"}
              </button>
              <a className="link" href={v.url} download>
                Download
              </a>
            </div>
          ))}
        </div>
      )}
      {onUpscale && targets.length > 0 && (
        <div className="row gap wrap small upscale-form">
          <select value={target} onChange={(e) => setTarget(e.target.value as UpscaleTarget)} aria-label="Upscale target">
            {UPSCALE_TARGETS.filter((t) => targets.includes(t.id)).map((t) => (
              <option key={t.id} value={t.id}>
                {t.label}
              </option>
            ))}
          </select>
          <select value={model} onChange={(e) => setModel(e.target.value)} aria-label="Upscaler model">
            {(upscalers.length ? upscalers : [{ id: "seedvr2_3b", display_name: "SeedVR2 3B" }, { id: "lanczos", display_name: "Lanczos resize" }]).map((u) => (
              <option key={u.id} value={u.id}>
                {u.display_name}
              </option>
            ))}
          </select>
          <button
            className="btn small"
            disabled={upscaleBusy || (info !== undefined && !info.available && !info.simulated)}
            title={info ? `${info.license}${info.simulated ? " · simulated locally until Modal is configured" : ""}${info.notes ? ` · ${info.notes}` : ""}` : undefined}
            onClick={() => (exists ? setVariant(upscaleKey(target, model)) : onUpscale(r.render_id, target, model))}
          >
            {exists ? "Play" : upscaleBusy ? "Upscaling…" : "Upscale"}
          </button>
        </div>
      )}
    </div>
  );
}
