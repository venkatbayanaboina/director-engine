/**
 * Lock & Render drawer (P3–P6, UI-04, FR-LCK-05): lock a version, see pass/render status for every shot,
 * run Blender passes, inspect passes (incl. `seg`), start renders (one shot or all), browse the gallery
 * with the Camera Lock Score, stitch a sequence (FR-VID-13) and re-render only changed shots (FR-VID-12).
 */
import { useCallback, useEffect, useMemo, useState } from "react";
import { api, errorMessage } from "../api/client";
import type { AnchorModel, BackendInfo, PassName, PassSetResult, Render, RenderRequest, Tier, UpscalerInfo } from "../api/types";
import { UPSCALE_TARGETS, type UpscaleTarget } from "../render/upscale";
import { normalizeScene } from "../scene/normalize";
import type { Shot } from "../scene/types";
import { useActiveShot } from "../state/derived";
import { createLock, loadLocks, pushToast, setActiveLock, setDrawer, trackJob, useStore } from "../state/store";
import { ErrorBoundary } from "./ErrorBoundary";
import { JobRow } from "./JobRow";
import { CLS_THRESHOLD, PASSES, PassViewer, RenderCard } from "./RenderViews";
import { RerenderPanel, SequencePanel, ShotsStatusTable } from "./SequencePanels";

export { CLS_THRESHOLD };

const ANCHOR_MODELS: { id: AnchorModel; label: string }[] = [
  { id: "qwen_image_controlnet", label: "Qwen-Image + ControlNet Union" },
  { id: "flux2_klein", label: "FLUX.2 klein" },
  { id: "sdxl_controlnet", label: "SDXL + ControlNet" },
];

export function LockRenderDrawer() {
  const open = useStore((s) => s.drawerOpen);
  const scene = useStore((s) => s.scene);
  const sceneId = useStore((s) => s.sceneId);
  const version = useStore((s) => s.version);
  const demo = useStore((s) => s.demo);
  const online = useStore((s) => s.apiStatus === "online");
  const locks = useStore((s) => s.locks);
  const activeLockId = useStore((s) => s.activeLockId);
  const jobs = useStore((s) => s.jobs);
  const shot = useActiveShot();
  const [passes, setPasses] = useState<PassName[]>(["depth", "normal", "edge", "clay"]);
  const [backends, setBackends] = useState<BackendInfo[] | null>(null);
  const [backendsError, setBackendsError] = useState<string | null>(null);
  const [backend, setBackend] = useState("");
  const [tier, setTier] = useState<Tier>("draft");
  const [controls, setControls] = useState("depth");
  const [seed, setSeed] = useState("");
  const [autoRetry, setAutoRetry] = useState(true);
  const [sideBySide, setSideBySide] = useState(true);
  const [promptOverride, setPromptOverride] = useState("");
  const [anchorOn, setAnchorOn] = useState(false);
  const [anchorModel, setAnchorModel] = useState<AnchorModel>("qwen_image_controlnet");
  const [advanced, setAdvanced] = useState(false);
  const [upscaleAfter, setUpscaleAfter] = useState<UpscaleTarget | "off">("off");
  const [upscaleModel, setUpscaleModel] = useState("seedvr2_3b");
  const [upscalers, setUpscalers] = useState<UpscalerInfo[]>([]);
  const [renders, setRenders] = useState<Render[]>([]);
  const [rendersError, setRendersError] = useState<string | null>(null);
  const activeLock = locks.find((l) => l.lock_id === activeLockId) ?? null;
  const lockJobs = useMemo(
    () => Object.values(jobs).filter((j) => j.lockId === activeLockId).reverse(),
    [jobs, activeLockId],
  );
  const lastPasses = lockJobs.find((j) => j.type === "passes" && j.status === "succeeded" && j.shotId === shot?.id && j.result);
  const passResult = lastPasses?.result as PassSetResult | undefined;

  useEffect(() => {
    if (!open || !online || backends) return;
    api
      .listBackends()
      .then((b) => {
        setBackends(b);
        setBackendsError(null);
        const first = b.find((x) => x.available !== false) ?? b[0];
        if (first) setBackend((cur) => cur || first.id);
      })
      .catch((e: unknown) => setBackendsError(errorMessage(e)));
  }, [open, online, backends]);

  useEffect(() => {
    if (!open || !online || upscalers.length) return;
    api
      .listUpscalers()
      .then(setUpscalers)
      .catch(() => {
        /* upscaling is optional; the card falls back to a default list */
      });
  }, [open, online, upscalers.length]);

  const loadRenders = useCallback(() => {
    if (!activeLockId) return;
    api
      .listRenders(activeLockId)
      .then((r) => {
        setRenders(r);
        setRendersError(null);
      })
      .catch((e: unknown) => setRendersError(errorMessage(e)));
  }, [activeLockId]);

  useEffect(() => {
    if (open) loadRenders();
  }, [open, loadRenders]);

  useEffect(() => {
    if (open && online && sceneId && !demo) void loadLocks();
  }, [open, online, sceneId, demo]);

  const [lockScene, setLockScene] = useState<{ lockId: string; shots: Shot[] } | null>(null);
  useEffect(() => {
    if (!open || !online || !activeLockId) return;
    let alive = true;
    api
      .getLock(activeLockId)
      .then((l) => {
        if (alive && l.scene) setLockScene({ lockId: activeLockId, shots: normalizeScene(l.scene).shots });
      })
      .catch(() => {
        /* fall back to the current scene's shots */
      });
    return () => {
      alive = false;
    };
  }, [open, online, activeLockId]);

  // refresh the gallery whenever a render/score job finishes
  const finishedKey = lockJobs.filter((j) => (j.type === "render" || j.type === "score" || j.type === "upscale") && j.status === "succeeded").length;
  useEffect(() => {
    if (finishedKey > 0) loadRenders();
  }, [finishedKey, loadRenders]);

  if (!open) return null;

  const startPassesFor = async (shotIds: string[]) => {
    if (!activeLock || !scene) return;
    for (const id of shotIds) {
      try {
        const res = await api.startPasses(activeLock.lock_id, id, { passes, resolution: scene.render.resolution, preview_mp4: true });
        const done = res.status === "succeeded";
        trackJob(res.job_id, `Passes · ${id}`, {
          type: "passes",
          lockId: activeLock.lock_id,
          shotId: id,
          ...(done ? { status: "succeeded" as const, progress: 100, result: res.result } : {}),
        });
      } catch (e) {
        pushToast("error", `Could not start passes for ${id}: ${errorMessage(e)}`);
        return;
      }
    }
  };

  /** Render request from the settings form, or null (with a message) when a value is invalid. */
  const renderBody = (): RenderRequest | null => {
    const s = seed.trim() === "" ? null : Number(seed);
    if (s !== null && (!Number.isInteger(s) || s < 0)) {
      pushToast("error", "Seed must be a whole number ≥ 0, or empty for a random seed.");
      return null;
    }
    return {
      backend,
      tier,
      controls: controls.split("+"),
      seed: s,
      shot_prompt_override: promptOverride.trim() || null,
      auto_retry: { enabled: autoRetry, max_retries: 2 },
      side_by_side: sideBySide,
      ...(anchorOn ? { first_frame_anchor: { enabled: true, model: anchorModel } } : {}),
      ...(upscaleAfter !== "off" ? { upscale: { target: upscaleAfter, model: upscaleModel, only_if_passed: true } } : {}),
    };
  };

  const startRenderFor = async (shotIds: string[]) => {
    if (!activeLock) return;
    const body = renderBody();
    if (!body) return;
    for (const id of shotIds) {
      try {
        const jobId = await api.startRender(activeLock.lock_id, id, body);
        trackJob(jobId, `Render · ${id} · ${backend} · ${tier}`, { type: "render", lockId: activeLock.lock_id, shotId: id });
      } catch (e) {
        pushToast("error", `Could not start the render of ${id}: ${errorMessage(e)}`);
        return;
      }
    }
  };

  const upscale = async (renderId: string, target: UpscaleTarget, model: string) => {
    try {
      const res = await api.startUpscale(renderId, target, model);
      if (res.cached || !res.job_id) {
        loadRenders();
        return;
      }
      trackJob(res.job_id, `Upscale · ${renderId} → ${target}`, { type: "upscale", lockId: activeLockId ?? undefined, shotId: shot?.id });
    } catch (e) {
      pushToast("error", `Could not start the upscale: ${errorMessage(e)}`);
    }
  };
  const upscaleBusy = (renderId: string) =>
    lockJobs.some((j) => j.type === "upscale" && (j.status === "queued" || j.status === "running") && j.label.includes(renderId));

  const score = async (renderId: string) => {
    try {
      const jobId = await api.scoreRender(renderId);
      trackJob(jobId, `Score · ${renderId}`, { type: "score", lockId: activeLockId ?? undefined, shotId: shot?.id });
    } catch (e) {
      pushToast("error", `Could not start scoring: ${errorMessage(e)}`);
    }
  };

  const disabledReason = demo || !sceneId ? "Lock & Render needs a saved scene: start the backend (`make dev`) and generate or import a scene." : !online ? "API offline — start the backend with `make dev`." : null;
  const backendInfo = backends?.find((b) => b.id === backend);
  const shotRenders = renders.filter((r) => !shot || r.shot_id === shot.id);
  // shots as locked (the lock's snapshot), falling back to the current scene until it has loaded
  const lockShots = (lockScene?.lockId === activeLockId ? lockScene?.shots : null) ?? scene?.shots ?? [];
  const anchorSupported = backendInfo?.supports_reference_image !== false;
  const renderDisabled = !backend ? "Pick a backend first." : anchorOn && !anchorSupported ? "This backend cannot start from a first-frame anchor; disable it or pick another backend." : null;

  return (
    <aside className="drawer" aria-label="Lock and render">
      <div className="drawer-head">
        <h2>Lock &amp; Render</h2>
        <button className="btn small" onClick={() => setDrawer(false)}>
          Close
        </button>
      </div>
      {disabledReason ? (
        <p className="hint">{disabledReason}</p>
      ) : (
        <div className="drawer-body">
          <section>
            <h3>1 · Lock</h3>
            <p className="muted small">A lock freezes a scene version so passes and renders are reproducible.</p>
            <div className="row gap">
              <button className="btn primary" onClick={() => void createLock()}>
                Lock version {version}
              </button>
              {locks.length > 0 && (
                <select value={activeLockId ?? ""} onChange={(e) => setActiveLock(e.target.value || null)}>
                  {locks.map((l) => (
                    <option key={l.lock_id} value={l.lock_id}>
                      {l.lock_id} · v{l.version}
                    </option>
                  ))}
                </select>
              )}
            </div>
            {activeLock && (
              <p className="muted small">
                Active: <code>{activeLock.lock_id}</code> · v{activeLock.version} · <code title={activeLock.scene_hash}>{activeLock.scene_hash.slice(0, 18)}…</code>
                {activeLock.version !== version && " · the scene has changed since this lock"}
              </p>
            )}
          </section>

          {activeLock && (
            <section>
              <h3>2 · Shots ({lockShots.length})</h3>
              <ErrorBoundary title="Shot status">
                <ShotsStatusTable
                  shots={lockShots}
                  renders={renders}
                  jobs={lockJobs}
                  activeShotId={shot?.id ?? null}
                  onPasses={(ids) => void startPassesFor(ids)}
                  onRender={(ids) => void startRenderFor(ids)}
                  renderDisabled={renderDisabled}
                />
              </ErrorBoundary>
            </section>
          )}

          {activeLock && shot && (
            <>
              <section>
                <h3>3 · Control passes · {shot.name || shot.id}</h3>
                <div className="row gap wrap">
                  {PASSES.map((p) => (
                    <label key={p} className="check" title={p === "seg" ? "Object-ID segmentation pass (optional, FR-PAS-09)" : undefined}>
                      <input
                        type="checkbox"
                        checked={passes.includes(p)}
                        onChange={(e) => setPasses((cur) => (e.target.checked ? [...cur, p] : cur.filter((x) => x !== p)))}
                      />{" "}
                      {p}
                    </label>
                  ))}
                  <button className="btn" disabled={!passes.length} onClick={() => void startPassesFor([shot.id])}>
                    Run passes for {shot.id}
                  </button>
                </div>
                {lockJobs
                  .filter((j) => j.type === "passes" && j.shotId === shot.id)
                  .slice(0, 2)
                  .map((j) => (
                    <JobRow key={j.id} job={j} />
                  ))}
                {passResult && (
                  <ErrorBoundary title="Pass viewer" resetKey={passResult.pass_set_id}>
                    <PassViewer key={passResult.pass_set_id} result={passResult} />
                  </ErrorBoundary>
                )}
              </section>

              <section>
                <h3>4 · Render settings</h3>
                {backendsError && <p className="error small">Could not load backends: {backendsError}</p>}
                <div className="form-grid">
                  <label>
                    Backend
                    <select value={backend} onChange={(e) => setBackend(e.target.value)}>
                      {(backends ?? []).map((b) => (
                        <option key={b.id} value={b.id} disabled={b.available === false}>
                          {b.name ?? b.id}
                          {b.available === false ? " (unavailable)" : ""}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label>
                    Tier
                    <select value={tier} onChange={(e) => setTier(e.target.value as Tier)}>
                      {(backendInfo?.tiers ?? ["draft", "standard", "high"]).map((t) => (
                        <option key={t} value={t}>
                          {t}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label>
                    Controls
                    <select value={controls} onChange={(e) => setControls(e.target.value)}>
                      <option value="depth">depth</option>
                      <option value="depth+edge">depth + edge</option>
                    </select>
                  </label>
                  <label>
                    Seed
                    <input value={seed} placeholder="random" inputMode="numeric" onChange={(e) => setSeed(e.target.value)} />
                  </label>
                </div>
                {backendInfo && (
                  <p className="muted small">
                    {backendInfo.fps ? `${backendInfo.fps} fps` : ""}
                    {backendInfo.frame_rule ? ` · frames ${backendInfo.frame_rule}` : ""}
                  </p>
                )}
                <input className="full" placeholder="Shot prompt override (optional)" value={promptOverride} onChange={(e) => setPromptOverride(e.target.value)} />
                <button className="link small" onClick={() => setAdvanced((a) => !a)} aria-expanded={advanced}>
                  {advanced ? "▾" : "▸"} Advanced
                </button>
                {advanced && (
                  <div className="advanced">
                    <label className="check" title="FR-VID-10: generate a styled first frame from the passes and start the video from it">
                      <input type="checkbox" checked={anchorOn} onChange={(e) => setAnchorOn(e.target.checked)} /> first-frame anchor
                    </label>
                    <select value={anchorModel} disabled={!anchorOn} onChange={(e) => setAnchorModel(e.target.value as AnchorModel)} aria-label="Anchor image model">
                      {ANCHOR_MODELS.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.label}
                        </option>
                      ))}
                    </select>
                    {anchorOn && !anchorSupported && <p className="error small">{backendInfo?.name ?? backend} cannot start from a reference image.</p>}
                    <label className="check" title="ADR-018: after scoring, upscale takes that pass Camera Lock to a higher resolution (the score is measured at render resolution)">
                      upscale after render
                      <select value={upscaleAfter} onChange={(e) => setUpscaleAfter(e.target.value as UpscaleTarget | "off")} aria-label="Upscale after render">
                        <option value="off">off</option>
                        {UPSCALE_TARGETS.map((u) => (
                          <option key={u.id} value={u.id}>
                            {u.label}
                          </option>
                        ))}
                      </select>
                    </label>
                    <select value={upscaleModel} disabled={upscaleAfter === "off"} onChange={(e) => setUpscaleModel(e.target.value)} aria-label="Upscaler model">
                      {(upscalers.length ? upscalers : [{ id: "seedvr2_3b", display_name: "SeedVR2 3B" }, { id: "lanczos", display_name: "Lanczos resize" }]).map((u) => (
                        <option key={u.id} value={u.id}>
                          {u.display_name}
                        </option>
                      ))}
                    </select>
                    {upscaleAfter !== "off" && upscalers.find((u) => u.id === upscaleModel)?.simulated && (
                      <p className="muted small">Simulated locally (Lanczos) until Modal is configured.</p>
                    )}
                  </div>
                )}
                <div className="row gap wrap">
                  <label className="check">
                    <input type="checkbox" checked={autoRetry} onChange={(e) => setAutoRetry(e.target.checked)} /> auto-retry below CLS {CLS_THRESHOLD}
                  </label>
                  <label className="check">
                    <input type="checkbox" checked={sideBySide} onChange={(e) => setSideBySide(e.target.checked)} /> side-by-side video
                  </label>
                  <button className="btn primary" disabled={!!renderDisabled} title={renderDisabled ?? undefined} onClick={() => void startRenderFor([shot.id])}>
                    Render {shot.id}
                  </button>
                </div>
                {lockJobs
                  .filter((j) => (j.type === "render" || j.type === "score") && j.shotId === shot.id)
                  .slice(0, 3)
                  .map((j) => (
                    <JobRow key={j.id} job={j} />
                  ))}
              </section>

              <section>
                <div className="row gap">
                  <h3 className="grow">5 · Gallery · {shot.name || shot.id}</h3>
                  <button className="btn small" onClick={loadRenders}>
                    Refresh
                  </button>
                </div>
                {rendersError && <p className="error small">Could not load renders: {rendersError}</p>}
                {shotRenders.length === 0 && !rendersError && <p className="muted small">No renders for this lock and shot yet.</p>}
                <div className="gallery">
                  {shotRenders.map((r) => (
                    <RenderCard
                      key={r.render_id}
                      r={r}
                      onScore={(id) => void score(id)}
                      upscalers={upscalers}
                      onUpscale={(id, target, model) => void upscale(id, target, model)}
                      upscaleBusy={upscaleBusy(r.render_id)}
                    />
                  ))}
                </div>
              </section>

              <section>
                <h3>6 · Sequence</h3>
                <ErrorBoundary title="Sequence">
                  <SequencePanel lock={activeLock} shots={lockShots} renders={renders} jobs={lockJobs} />
                </ErrorBoundary>
              </section>

              <section>
                <h3>7 · Re-render changed shots</h3>
                <ErrorBoundary title="Re-render">
                  <RerenderPanel lock={activeLock} renderBody={renderBody} renderDisabled={renderDisabled} />
                </ErrorBoundary>
              </section>
            </>
          )}
        </div>
      )}
    </aside>
  );
}
