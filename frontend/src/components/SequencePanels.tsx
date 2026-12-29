/**
 * Multi-shot parts of the Lock & Render drawer:
 * - per-shot pass / render status for every shot of the lock (FR-CAM-05),
 * - "Stitch sequence" from one passed render per shot (FR-VID-13),
 * - "Re-render changed shots" against an earlier lock (FR-VID-12).
 */
import { useCallback, useEffect, useState } from "react";
import { api, errorMessage } from "../api/client";
import type { Lock, Render, RenderRequest, RerenderResponse, Sequence } from "../api/types";
import { sortedShots } from "../scene/shots";
import type { Shot } from "../scene/types";
import { type TrackedJob, pushToast, select, trackJob, useStore } from "../state/store";
import { JobRow } from "./JobRow";

const isActive = (j: TrackedJob | undefined) => j?.status === "queued" || j?.status === "running";

function JobCell({ job, fallback }: { job: TrackedJob | undefined; fallback: string }) {
  if (!job) return <span className="muted">{fallback}</span>;
  if (isActive(job))
    return (
      <span className="status running" title={job.stage}>
        {job.status === "queued" ? "queued" : `${Math.round(job.progress)}%`}
      </span>
    );
  if (job.status === "succeeded") return <span className="status ok">✓</span>;
  const err = typeof job.error === "string" ? job.error : job.error?.message;
  return (
    <span className="status fail" title={err ?? job.status}>
      {job.status}
    </span>
  );
}

export function bestRender(renders: Render[], shotId: string): Render | undefined {
  const mine = renders.filter((r) => r.shot_id === shotId && r.camera_lock);
  return mine.sort((a, b) => (b.camera_lock?.score ?? 0) - (a.camera_lock?.score ?? 0))[0];
}

export function ShotsStatusTable({
  shots,
  renders,
  jobs,
  activeShotId,
  onPasses,
  onRender,
  renderDisabled,
}: {
  shots: Shot[];
  renders: Render[];
  jobs: TrackedJob[];
  activeShotId: string | null;
  onPasses: (shotIds: string[]) => void;
  onRender: (shotIds: string[]) => void;
  renderDisabled: string | null;
}) {
  const ordered = sortedShots(shots);
  const ids = ordered.map((s) => s.id);
  return (
    <>
      <table className="shot-table">
        <thead>
          <tr>
            <th>#</th>
            <th>Shot</th>
            <th>Passes</th>
            <th>Render</th>
            <th title="Best Camera Lock Score">CLS</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {ordered.map((s, i) => {
            const passJob = jobs.find((j) => j.type === "passes" && j.shotId === s.id);
            const renderJob = jobs.find((j) => j.type === "render" && j.shotId === s.id);
            const mine = renders.filter((r) => r.shot_id === s.id);
            const best = bestRender(renders, s.id);
            const passed = mine.some((r) => r.camera_lock?.passed);
            return (
              <tr key={s.id} className={s.id === activeShotId ? "active" : ""} onClick={() => select({ kind: "shot", id: s.id })}>
                <td>{i + 1}</td>
                <td className="name" title={`${s.id} · ${s.preset} · ${s.duration_s}s`}>
                  {s.name || s.id}
                  <span className="muted small"> · {s.duration_s}s</span>
                </td>
                <td>
                  <JobCell job={passJob} fallback={mine.length ? "✓ (render)" : "—"} />
                </td>
                <td>
                  {isActive(renderJob) ? (
                    <JobCell job={renderJob} fallback="" />
                  ) : renderJob?.status === "failed" ? (
                    <JobCell job={renderJob} fallback="" />
                  ) : (
                    <span className={mine.length ? "" : "muted"}>{mine.length ? `${mine.length} render${mine.length > 1 ? "s" : ""}` : "—"}</span>
                  )}
                </td>
                <td>
                  {best?.camera_lock ? (
                    <span className={`status ${passed ? "ok" : "fail"}`}>
                      {best.camera_lock.score.toFixed(1)}
                      {passed ? " ✓" : ""}
                    </span>
                  ) : (
                    <span className="muted">—</span>
                  )}
                </td>
                <td className="actions" onClick={(e) => e.stopPropagation()}>
                  <button className="btn small" disabled={isActive(passJob)} onClick={() => onPasses([s.id])}>
                    Passes
                  </button>
                  <button className="btn small" disabled={!!renderDisabled || isActive(renderJob)} title={renderDisabled ?? undefined} onClick={() => onRender([s.id])}>
                    Render
                  </button>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <div className="row gap wrap">
        <button className="btn" onClick={() => onPasses(ids)}>
          Run passes for all shots
        </button>
        <button className="btn primary" disabled={!!renderDisabled} title={renderDisabled ?? "Uses the render settings below"} onClick={() => onRender(ids)}>
          Render all shots ({ids.length})
        </button>
      </div>
    </>
  );
}

export function SequencePanel({ lock, shots, renders, jobs }: { lock: Lock; shots: Shot[]; renders: Render[]; jobs: TrackedJob[] }) {
  const ordered = sortedShots(shots);
  const [choice, setChoice] = useState<Record<string, string>>({});
  const [sequences, setSequences] = useState<Sequence[]>([]);
  const [err, setErr] = useState<string | null>(null);
  const seqJobs = jobs.filter((j) => j.type === "sequence");
  const latestJob = seqJobs[0];
  const load = useCallback(() => {
    api
      .listSequences(lock.lock_id)
      .then((s) => {
        setSequences(s);
        setErr(null);
      })
      .catch((e: unknown) => setErr(errorMessage(e)));
  }, [lock.lock_id]);
  useEffect(() => {
    load();
  }, [load]);
  const doneKey = seqJobs.filter((j) => j.status === "succeeded").length;
  useEffect(() => {
    if (doneKey > 0) load();
  }, [doneKey, load]);

  const fromJob = latestJob?.status === "succeeded" ? (latestJob.result as Sequence | undefined) : undefined;
  const latest = fromJob?.url ? fromJob : sequences[0];
  const missing = ordered.filter((s) => !choice[s.id] && !renders.some((r) => r.shot_id === s.id && r.camera_lock?.passed));

  const stitch = async () => {
    const renderIds: Record<string, string> = {};
    for (const s of ordered) if (choice[s.id]) renderIds[s.id] = choice[s.id] as string;
    try {
      const jobId = await api.startSequence(
        lock.lock_id,
        ordered.map((s) => s.id),
        renderIds,
      );
      trackJob(jobId, `Sequence · ${ordered.length} shots`, { type: "sequence", lockId: lock.lock_id });
    } catch (e) {
      pushToast("error", `Could not start stitching: ${errorMessage(e)}`);
    }
  };

  return (
    <>
      <p className="muted small">One render per shot, stitched in timeline order. “Auto” uses the latest render that passed the Camera Lock check.</p>
      <div className="seq-picks">
        {ordered.map((s, i) => {
          const mine = renders.filter((r) => r.shot_id === s.id);
          return (
            <label key={s.id}>
              <span>
                {i + 1}. {s.name || s.id}
              </span>
              <select value={choice[s.id] ?? ""} onChange={(e) => setChoice((c) => ({ ...c, [s.id]: e.target.value }))}>
                <option value="">auto (latest passed)</option>
                {mine.map((r) => (
                  <option key={r.render_id} value={r.render_id}>
                    {r.render_id} · {r.backend}
                    {r.camera_lock ? ` · CLS ${r.camera_lock.score.toFixed(1)}${r.camera_lock.passed ? " ✓" : " ✗"}` : " · unscored"}
                  </option>
                ))}
              </select>
            </label>
          );
        })}
      </div>
      {missing.length > 0 && (
        <p className="hint">No passed render yet for: {missing.map((s) => s.name || s.id).join(", ")}. Render them first or pick a render explicitly.</p>
      )}
      <div className="row gap">
        <button className="btn primary" disabled={isActive(latestJob)} onClick={() => void stitch()}>
          Stitch sequence
        </button>
        <button className="btn small" onClick={load}>
          Refresh
        </button>
      </div>
      {seqJobs.slice(0, 2).map((j) => (
        <JobRow key={j.id} job={j} />
      ))}
      {err && <p className="error small">Could not load sequences: {err}</p>}
      {latest && (
        <div className="render-card">
          <video src={latest.url} controls loop muted playsInline preload="metadata" />
          <div className="row gap wrap small">
            <b>{latest.sequence_id}</b>
            <span className="muted">
              {latest.duration_s.toFixed(2)} s · {latest.frames} f @ {latest.fps} fps · {latest.shots.length} shots
            </span>
            <a className="link" href={latest.url} download>
              Download MP4
            </a>
          </div>
          <ol className="small seq-shots">
            {latest.shots.map((s) => (
              <li key={s.shot_id}>
                {s.shot_id} · <code>{s.render_id}</code> · {s.duration_s}s
              </li>
            ))}
          </ol>
        </div>
      )}
      {sequences.length > 1 && <p className="muted small">{sequences.length} sequences stitched for this lock; the newest is shown.</p>}
    </>
  );
}

export function RerenderPanel({ lock, renderBody, renderDisabled }: { lock: Lock; renderBody: () => RenderRequest | null; renderDisabled: string | null }) {
  const locks = useStore((s) => s.locks);
  const others = locks.filter((l) => l.lock_id !== lock.lock_id && l.scene_id === lock.scene_id);
  const [base, setBase] = useState("");
  const [res, setRes] = useState<RerenderResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const baseId = others.some((l) => l.lock_id === base) ? base : (others[0]?.lock_id ?? "");
  useEffect(() => {
    setRes(null);
  }, [baseId, lock.lock_id]);
  const run = async (start: boolean) => {
    if (!baseId) return;
    const body = start ? renderBody() : null;
    if (start && !body) return;
    setBusy(true);
    try {
      const r = await api.rerender(lock.lock_id, baseId, body ?? undefined);
      setRes(r);
      setErr(null);
      for (const j of r.jobs) trackJob(j.job_id, `Re-render · ${j.shot_id}`, { type: "render", lockId: lock.lock_id, shotId: j.shot_id });
      if (start) pushToast(r.jobs.length ? "success" : "info", r.jobs.length ? `Started ${r.jobs.length} render(s) for changed shots.` : "No shot changed; nothing to re-render.");
    } catch (e) {
      setErr(errorMessage(e));
    } finally {
      setBusy(false);
    }
  };
  if (!others.length) return <p className="muted small">Lock another version of this scene to compare it with the active lock; only shots whose inputs changed are re-rendered.</p>;
  return (
    <>
      <div className="row gap wrap">
        <label className="row gap small">
          Base lock
          <select value={baseId} onChange={(e) => setBase(e.target.value)}>
            {others.map((l) => (
              <option key={l.lock_id} value={l.lock_id}>
                {l.lock_id} · v{l.version}
              </option>
            ))}
          </select>
        </label>
        <button className="btn small" disabled={busy} onClick={() => void run(false)}>
          Compare
        </button>
        <button
          className="btn small primary"
          disabled={busy || !!renderDisabled || (res !== null && res.changed.length === 0)}
          title={renderDisabled ?? "Starts renders (settings below) only for shots whose input hash changed"}
          onClick={() => void run(true)}
        >
          Re-render changed shots{res ? ` (${res.changed.length})` : ""}
        </button>
      </div>
      {err && <p className="error small">{err}</p>}
      {res && (
        <div className="small rerender-result">
          <div>
            <b>Changed ({res.changed.length}):</b> {res.changed.join(", ") || "none"}
          </div>
          <div className="muted">
            <b>Unchanged ({res.unchanged.length}):</b> {res.unchanged.join(", ") || "none"}
          </div>
        </div>
      )}
    </>
  );
}
