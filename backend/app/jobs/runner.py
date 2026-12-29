"""In-process job runner (FR-PLT-01, P4; docs/04 §5 C11).

- `submit(job_type, payload)` stores a `queued` job and runs its handler on a thread pool: `passes`
  jobs on the Blender pool (default 1 worker: 8 GB laptop), everything else on the general pool (2).
- States: queued → running → succeeded / failed / cancelled. Progress 0–100 plus a stage string.
- `cancel()` sets a `threading.Event` handed to the handler (a queued job is cancelled at once).
- NFR-REL-01: errors marked as infrastructure errors (`retryable`) are retried once automatically;
  model / validation errors are reported, never retried silently.
- NFR-REL-02: handlers write their outputs to storage and return the result; only then is the job
  marked `succeeded`.
- NFR-OBS-02: per-job gpu_type, gpu_seconds, cost_estimate and cold_start, filled by handlers.
- Every state change / progress step is broadcast as `job.progress` / `job.completed` events.
- On start-up, jobs a previous process left `queued`/`running` are marked failed ("server restarted").
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass, field
from typing import Any

from app.jobs.events import EventBus
from app.logging_setup import job_id_var, redact
from app.store.db import utc_now
from app.store.repo import TERMINAL, JobRec, NotFound, Store

log = logging.getLogger("app.jobs")

JOB_TYPES = frozenset({"passes", "render", "score", "asset", "sequence"})
BLENDER_JOB_TYPES = frozenset({"passes"})
INFRA_CODES = frozenset({"blender_failed", "infrastructure_error", "timeout"})
PROGRESS_MIN_STEP = 1.0
PROGRESS_MIN_INTERVAL_S = 0.5


class JobCancelled(Exception):
    """Raised by handlers (via `JobContext.check_cancelled`) when the job was cancelled."""


class JobError(Exception):
    """A handler failure with an API error code and a user-facing message (NFR-USE-02)."""

    def __init__(
        self, code: str, message: str, *, details: list[dict[str, Any]] | None = None, retryable: bool = False
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or []
        self.retryable = retryable


@dataclass
class JobContext:
    job_id: str
    job_type: str
    project_id: str | None
    payload: dict[str, Any]
    cancel: threading.Event
    attempt: int = 1
    gpu_type: str | None = None
    gpu_seconds: float = 0.0
    cost_estimate: float = 0.0
    cold_start_s: float = 0.0
    _report: Callable[[float, str], None] | None = field(default=None, repr=False)

    def progress(self, pct: float, stage: str) -> None:
        if self._report is not None:
            self._report(pct, stage)

    def check_cancelled(self) -> None:
        if self.cancel.is_set():
            raise JobCancelled("The job was cancelled.")

    def add_gpu(self, gpu_type: str, seconds: float, cost_usd: float, cold_start_s: float = 0.0) -> None:
        self.gpu_type = gpu_type if self.gpu_type in (None, gpu_type) else f"{self.gpu_type}+{gpu_type}"
        self.gpu_seconds = round(self.gpu_seconds + seconds, 3)
        self.cost_estimate = round(self.cost_estimate + cost_usd, 6)
        self.cold_start_s = round(self.cold_start_s + cold_start_s, 3)


Handler = Callable[[JobContext], dict[str, Any]]


@dataclass
class _ProgressState:
    pct: float = -100.0
    stage: str = ""
    t: float = 0.0


@dataclass
class _Failure:
    code: str
    message: str
    details: list[dict[str, Any]]
    retryable: bool
    cancelled: bool


def classify(exc: BaseException, cancel: threading.Event) -> _Failure:
    code = getattr(exc, "code", None)
    message = getattr(exc, "message", None) or str(exc) or type(exc).__name__
    details = getattr(exc, "details", None)
    if (
        isinstance(exc, JobCancelled)
        or code == "cancelled"
        or (cancel.is_set() and not isinstance(exc, JobError))
    ):
        return _Failure("cancelled", "The job was cancelled.", [], False, True)
    retryable_attr = getattr(exc, "retryable", None)
    if isinstance(code, str):
        retryable = bool(retryable_attr) if retryable_attr is not None else code in INFRA_CODES
        return _Failure(
            code, redact(str(message)), details if isinstance(details, list) else [], retryable, False
        )
    retryable = isinstance(exc, TimeoutError | ConnectionError)
    return _Failure(
        "infrastructure_error" if retryable else "job_failed",
        redact(
            f"The job failed unexpectedly ({type(exc).__name__}: {message}). "
            "Retry the job; if it fails again, check the server log."
        ),
        [],
        retryable,
        False,
    )


class JobRunner:
    def __init__(
        self,
        store: Store,
        events: EventBus,
        handlers: dict[str, Handler] | None = None,
        *,
        max_blender: int = 1,
        max_other: int = 2,
    ) -> None:
        self.store = store
        self.events = events
        self.handlers: dict[str, Handler] = dict(handlers or {})
        self._pools = {
            "blender": ThreadPoolExecutor(max_workers=max_blender, thread_name_prefix="de-blender"),
            "default": ThreadPoolExecutor(max_workers=max_other, thread_name_prefix="de-job"),
        }
        self._lock = threading.Lock()
        self._cancel: dict[str, threading.Event] = {}
        self._futures: dict[str, Future[None]] = {}
        self._closed = False
        n = store.fail_interrupted_jobs()
        if n:
            log.warning("marked %d interrupted job(s) as failed after restart", n)

    # ------------------------------------------------------------ public API
    def register(self, job_type: str, handler: Handler) -> None:
        self.handlers[job_type] = handler

    def submit(
        self,
        job_type: str,
        payload: dict[str, Any],
        *,
        project_id: str | None = None,
        retry_of: str | None = None,
    ) -> str:
        if job_type not in self.handlers:
            raise ValueError(f"no handler for job type '{job_type}'")
        if self._closed:
            raise RuntimeError("the job runner is shut down")
        rec = self.store.create_job(job_type, payload, project_id=project_id, retry_of=retry_of)
        cancel = threading.Event()
        with self._lock:
            self._cancel[rec.id] = cancel
        pool = self._pools["blender" if job_type in BLENDER_JOB_TYPES else "default"]
        fut = pool.submit(self._run, rec.id)
        with self._lock:
            self._futures[rec.id] = fut
        log.info("job queued", extra={"job": rec.id, "job_type": job_type, "project_id": project_id})
        return rec.id

    def record_completed(
        self, job_type: str, payload: dict[str, Any], result: dict[str, Any], *, project_id: str | None
    ) -> JobRec:
        """Store an already-finished job (e.g. a pass-set cache hit) and announce it."""
        rec = self.store.create_job(job_type, payload, project_id=project_id, status="succeeded")
        now = utc_now()
        self.store.update_job(
            rec.id, progress=100.0, stage="cached", result=result, started_at=now, finished_at=now
        )
        self._completed(rec.id, project_id, "succeeded", result, None)
        return self.store.get_job(rec.id)

    def status(self, job_id: str) -> JobRec:
        return self.store.get_job(job_id)

    def cancel(self, job_id: str) -> JobRec:
        rec = self.store.get_job(job_id)
        if rec.status in TERMINAL:
            return rec
        with self._lock:
            ev = self._cancel.get(job_id)
        if ev is not None:
            ev.set()
        if rec.status == "queued" or ev is None:
            n = self.store.db.execute(
                "UPDATE jobs SET status = 'cancelled', stage = 'cancelled', finished_at = ? "
                "WHERE id = ? AND status IN ('queued', 'running')",
                (utc_now(), job_id),
            )
            if n:
                self._completed(job_id, rec.project_id, "cancelled", None, None)
        log.info("job cancel requested", extra={"job": job_id})
        return self.store.get_job(job_id)

    def cancel_project(self, project_id: str) -> None:
        jobs, _ = self.store.list_jobs(project_id, limit=10_000)
        for j in jobs:
            if j.status not in TERMINAL:
                self.cancel(j.id)

    def retry(self, job_id: str) -> str:
        rec = self.store.get_job(job_id)
        if rec.status not in ("failed", "cancelled"):
            raise ValueError(rec.status)
        return self.submit(rec.type, rec.params, project_id=rec.project_id, retry_of=rec.id)

    def wait(self, job_id: str, timeout: float | None = None) -> JobRec:
        with self._lock:
            fut = self._futures.get(job_id)
        if fut is not None:
            wait_futures([fut], timeout=timeout)
        return self.store.get_job(job_id)

    def shutdown(self, wait: bool = False) -> None:
        self._closed = True
        with self._lock:
            events = list(self._cancel.values())
        for ev in events:
            ev.set()
        for pool in self._pools.values():
            pool.shutdown(wait=wait, cancel_futures=True)

    # ------------------------------------------------------------ internals
    def _progress_reporter(self, rec: JobRec) -> Callable[[float, str], None]:
        state = _ProgressState()

        def report(pct: float, stage: str) -> None:
            pct = round(min(max(float(pct), 0.0), 100.0), 1)
            now = time.monotonic()
            if (
                stage == state.stage
                and abs(pct - state.pct) < PROGRESS_MIN_STEP
                and now - state.t < PROGRESS_MIN_INTERVAL_S
            ):
                return
            state.pct, state.stage, state.t = pct, stage, now
            self.store.update_job(rec.id, progress=pct, stage=stage[:200])
            self.events.publish(
                rec.project_id, {"type": "job.progress", "job_id": rec.id, "progress": pct, "stage": stage}
            )

        return report

    def _completed(
        self,
        job_id: str,
        project_id: str | None,
        status: str,
        result: dict[str, Any] | None,
        error: dict[str, Any] | None,
    ) -> None:
        event: dict[str, Any] = {
            "type": "job.completed",
            "job_id": job_id,
            "status": status,
            "result": result,
        }
        if error is not None:
            event["error"] = error
        self.events.publish(project_id, event)

    def _run(self, job_id: str) -> None:
        token = job_id_var.set(job_id)
        try:
            self._run_inner(job_id)
        except Exception:  # pragma: no cover - last-resort guard: never kill a pool thread silently
            log.exception("job runner crashed")
        finally:
            with self._lock:
                self._cancel.pop(job_id, None)
            job_id_var.reset(token)

    def _run_inner(self, job_id: str) -> None:
        try:
            rec = self.store.get_job(job_id)
        except NotFound:
            return
        if rec.status != "queued":
            return
        with self._lock:
            cancel = self._cancel.get(job_id) or threading.Event()
        handler = self.handlers[rec.type]
        ctx = JobContext(
            job_id=rec.id, job_type=rec.type, project_id=rec.project_id, payload=rec.params, cancel=cancel
        )
        ctx._report = self._progress_reporter(rec)
        n = self.store.db.execute(
            "UPDATE jobs SET status = 'running', started_at = ?, attempts = 1, stage = 'started' "
            "WHERE id = ? AND status = 'queued'",
            (utc_now(), job_id),
        )
        if n == 0:
            return
        log.info("job started", extra={"job_type": rec.type})
        self.events.publish(
            rec.project_id, {"type": "job.progress", "job_id": job_id, "progress": 0, "stage": "started"}
        )
        t0 = time.perf_counter()
        while True:
            try:
                result = handler(ctx)
            except Exception as exc:
                f = classify(exc, cancel)
                if f.retryable and ctx.attempt < 2 and not cancel.is_set():
                    log.warning(
                        "infrastructure error; retrying once", extra={"code": f.code, "error": f.message}
                    )
                    ctx.attempt += 1
                    self.store.update_job(
                        job_id, attempts=ctx.attempt, stage="retrying after an infrastructure error"
                    )
                    continue
                self._finish(ctx, "cancelled" if f.cancelled else "failed", None, f, t0)
                return
            self._finish(ctx, "succeeded", result, None, t0)
            return

    def _finish(
        self, ctx: JobContext, status: str, result: dict[str, Any] | None, failure: _Failure | None, t0: float
    ) -> None:
        error = None
        if failure is not None and status == "failed":
            error = {"code": failure.code, "message": failure.message, "details": failure.details}
        fields: dict[str, Any] = {
            "status": status,
            "result": result,
            "error": error,
            "finished_at": utc_now(),
            "gpu_type": ctx.gpu_type,
            "gpu_seconds": ctx.gpu_seconds,
            "cost_estimate": ctx.cost_estimate,
            "cold_start_s": ctx.cold_start_s,
            "stage": {"succeeded": "done", "cancelled": "cancelled"}.get(status, "failed"),
        }
        if status == "succeeded":
            fields["progress"] = 100.0
        self.store.update_job(ctx.job_id, **fields)
        level = logging.INFO if status != "failed" else logging.WARNING
        log.log(
            level,
            "job %s",
            status,
            extra={
                "job_type": ctx.job_type,
                "status": status,
                "duration_s": round(time.perf_counter() - t0, 3),
                "attempts": ctx.attempt,
                "gpu_type": ctx.gpu_type,
                "gpu_seconds": ctx.gpu_seconds,
                "cost_estimate_usd": ctx.cost_estimate,
                "error_code": error["code"] if error else None,
            },
        )
        self._completed(ctx.job_id, ctx.project_id, status, result, error)
