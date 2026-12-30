/**
 * Q6 — pick the look first: render only the shot's first frame with a few seeds (cheap), pick one,
 * and every render of that shot (same lock) starts from it. The server keeps the picked image as
 * frame 0 of the video model's clip (the same path as the first-frame anchor).
 */
import { useCallback, useEffect, useState } from "react";
import { api, errorMessage } from "../api/client";
import type { BackendInfo, Look, LookDraftSet, Tier } from "../api/types";
import { pushToast, trackJob, useStore } from "../state/store";

const DRAFTS = 4;

export function LookPanel({
  lockId,
  shotId,
  backend,
  backendInfo,
  controls,
}: {
  lockId: string;
  shotId: string;
  backend: string;
  backendInfo: BackendInfo | undefined;
  controls: string[];
}) {
  const [look, setLook] = useState<Look | null>(null);
  const [sets, setSets] = useState<LookDraftSet[]>([]);
  const [jobId, setJobId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const job = useStore((s) => (jobId ? s.jobs[jobId] : undefined));

  const load = useCallback(() => {
    api
      .getLook(lockId, shotId)
      .then((r) => {
        setLook(r.look);
        setSets(r.draft_sets);
        setError(null);
      })
      .catch((e: unknown) => setError(errorMessage(e)));
  }, [lockId, shotId]);

  useEffect(() => {
    setJobId(null);
    load();
  }, [load]);

  const jobError = typeof job?.error === "string" ? job.error : job?.error?.message;
  useEffect(() => {
    if (job?.status === "succeeded") load();
    if (job?.status === "failed") pushToast("error", `Look drafts failed: ${jobError ?? "unknown error"}`);
  }, [job?.status, jobError, load]);

  const supported = backendInfo?.supports_reference_image === true;
  const needsLook = backendInfo?.requires_reference_image === true;
  const remote = backendInfo?.remote === true && backendInfo?.simulated !== true;
  const busy = job?.status === "queued" || job?.status === "running";
  const latest = sets[0];

  const makeDrafts = async () => {
    try {
      const tier: Tier = "draft";
      const res = await api.startLookDrafts(lockId, shotId, { backend, tier, controls, count: DRAFTS });
      trackJob(res.job_id, `Look drafts · ${shotId} · ${backend}`, { type: "look", lockId, shotId });
      setJobId(res.job_id);
    } catch (e) {
      pushToast("error", `Could not start look drafts: ${errorMessage(e)}`);
    }
  };

  const pick = async (set: LookDraftSet, seed: number) => {
    try {
      setLook(await api.pickLook(lockId, shotId, set.draft_set_id, seed));
    } catch (e) {
      pushToast("error", `Could not pick this look: ${errorMessage(e)}`);
    }
  };

  const clear = async () => {
    try {
      await api.clearLook(lockId, shotId);
      setLook(null);
    } catch (e) {
      pushToast("error", `Could not clear the look: ${errorMessage(e)}`);
    }
  };

  return (
    <div className="look-panel">
      <p className="hint">
        Render only the first frame with {DRAFTS} seeds, pick the one you like, and the render starts from it.
        {remote ? " Runs on the GPU: about $0.10 for all four at 480p." : " Free with this backend."}
      </p>
      {error && <p className="error small">{error}</p>}
      {look ? (
        <div className="look-current">
          <img src={look.url} alt="Picked look" />
          <div className="look-current-side">
            <span className="small">
              Renders of this shot start from this look (seed {look.seed}).
            </span>
            <button className="btn small" onClick={() => void clear()}>
              Clear look
            </button>
          </div>
        </div>
      ) : (
        <p className={needsLook ? "error small" : "muted small"}>
          {needsLook
            ? "This backend follows only the camera and starts from a picked look: pick one before rendering."
            : "No look picked: renders start from the controls alone."}
        </p>
      )}
      <div className="row gap">
        <button
          className="btn"
          disabled={!supported || busy}
          title={supported ? undefined : "This backend cannot start from a picked frame. Pick Wan VACE or the fake backend."}
          onClick={() => void makeDrafts()}
        >
          {busy ? `Making drafts… ${Math.round(job?.progress ?? 0)}%` : `Make ${DRAFTS} look drafts`}
        </button>
      </div>
      {latest && <FirstFrameNote view={latest.first_frame} />}
      {latest && latest.drafts.length > 0 && (
        <div className="look-grid" role="list" aria-label="Look drafts">
          {latest.drafts.map((d) => {
            const picked = look?.draft_set_id === latest.draft_set_id && look.seed === d.seed;
            return (
              <button
                key={d.seed}
                role="listitem"
                className={`look-draft${picked ? " picked" : ""}`}
                title={picked ? "The picked look" : `Use this look (seed ${d.seed})`}
                aria-pressed={picked}
                onClick={() => void pick(latest, d.seed)}
              >
                <img src={d.url} alt={`Look draft, seed ${d.seed}`} />
                <span className="small">{picked ? "✓ picked" : `seed ${d.seed}`}</span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

/** Objects of the scene that the first frame does not show: the drafts leave them out (the render
 * starts from the draft, so a draft that invents them would contradict the 3D scene). */
function FirstFrameNote({ view }: { view: LookDraftSet["first_frame"] }) {
  const hidden = view?.not_in_view ?? [];
  if (hidden.length === 0) return null;
  const later = hidden.filter((o) => o.enters_later);
  const never = hidden.filter((o) => !o.enters_later);
  const names = (list: typeof hidden) => [...new Set(list.map((o) => o.name))].join(", ");
  return (
    <p className="muted small look-first-frame">
      Not in view at the first frame, so left out of the drafts:{" "}
      {later.length > 0 && <>{names(later)} (comes into view later)</>}
      {later.length > 0 && never.length > 0 && "; "}
      {never.length > 0 && <>{names(never)} (not in view in this shot)</>}.
    </p>
  );
}
