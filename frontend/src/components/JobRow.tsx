/** One tracked job: label, status/stage, progress bar, Cancel / Retry. */
import { type TrackedJob, cancelJob, retryJob } from "../state/store";

export function JobRow({ job }: { job: TrackedJob }) {
  const active = job.status === "queued" || job.status === "running";
  const err = typeof job.error === "string" ? job.error : job.error?.message;
  return (
    <div className={`job ${job.status}`}>
      <div className="row gap">
        <span className="grow">
          {job.label} <span className="muted small">· {job.status}{job.stage ? ` · ${job.stage}` : ""}</span>
        </span>
        {active && (
          <button className="btn small" onClick={() => void cancelJob(job.id)}>
            Cancel
          </button>
        )}
        {job.status === "failed" && (
          <button className="btn small" onClick={() => void retryJob(job.id)}>
            Retry
          </button>
        )}
      </div>
      {(active || job.status === "succeeded") && (
        <div className="progress">
          <div style={{ width: `${Math.min(100, Math.max(0, job.progress))}%` }} />
        </div>
      )}
      {err && <div className="error small">{err}</div>}
    </div>
  );
}
