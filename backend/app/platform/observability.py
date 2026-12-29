"""Metrics, traces and the admin summary (FR-PLT-08, FR-PLT-09, NFR-OBS).

- `Metrics`: a tiny thread-safe Prometheus registry (counters + one latency histogram) fed by the
  platform middleware; `render_prometheus()` adds store-derived series at scrape time (jobs by
  type/status, GPU seconds, cost estimates, approved shots, cost per approved shot).
- `Tracer`: span interface. `NoopTracer` (default) and `LogTracer` (`DE_TRACING=log`: one JSON log
  line per span with the request id as trace id). OpenTelemetry export is PENDING (collector +
  backend choice); `opentelemetry-api` would plug in behind the same interface.
- `admin_summary()`: users, jobs, failures, costs for `GET /admin/summary`.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Final, Protocol

from app.platform.db import platform_schema_version
from app.platform.metering import current_period
from app.store.db import Database

LATENCY_BUCKETS: Final = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
_ID_SEG_RE: Final = re.compile(r"(?<=/)[a-z]{3}_[0-9a-z]{26}(?=/|$|:)")
_NUM_SEG_RE: Final = re.compile(r"(?<=/)\d+(?=/|$)")
log = logging.getLogger("app.platform.trace")


def route_label(path: str, template: str | None) -> str:
    if template:
        if path.startswith("/api/v1/") and not template.startswith("/api/v1"):
            return "/api/v1" + template  # routers included with a prefix report the inner path
        return template
    if path.startswith("/files/"):
        return "/files/{path}"
    if not path.startswith(("/api/", "/ws/", "/metrics")):
        return "static"
    return _NUM_SEG_RE.sub("{n}", _ID_SEG_RE.sub("{id}", path))


def _esc(v: str) -> str:
    return v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _labels(d: dict[str, str]) -> str:
    return "{" + ",".join(f'{k}="{_esc(v)}"' for k, v in sorted(d.items())) + "}" if d else ""


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: dict[tuple[str, str, str], int] = {}
        self.hist: dict[tuple[str, str], list[float]] = {}  # bucket counts + [sum, count]
        self.events: dict[tuple[str, str], int] = {}  # (name, label) -> count, e.g. rate_limited

    def observe_request(self, method: str, route: str, status: int, seconds: float) -> None:
        with self._lock:
            key = (method, route, str(status))
            self.requests[key] = self.requests.get(key, 0) + 1
            h = self.hist.setdefault((method, route), [0.0] * (len(LATENCY_BUCKETS) + 2))
            for i, b in enumerate(LATENCY_BUCKETS):
                if seconds <= b:
                    h[i] += 1
            h[-2] += seconds
            h[-1] += 1

    def inc(self, name: str, label: str = "") -> None:
        with self._lock:
            self.events[(name, label)] = self.events.get((name, label), 0) + 1

    def render(self) -> list[str]:
        out = [
            "# HELP de_http_requests_total HTTP requests by method, route template and status.",
            "# TYPE de_http_requests_total counter",
        ]
        with self._lock:
            for (m, r, s), n in sorted(self.requests.items()):
                out.append(f"de_http_requests_total{_labels({'method': m, 'route': r, 'status': s})} {n}")
            out += [
                "# HELP de_http_request_duration_seconds Request latency.",
                "# TYPE de_http_request_duration_seconds histogram",
            ]
            for (m, r), h in sorted(self.hist.items()):
                base = {"method": m, "route": r}
                name = "de_http_request_duration_seconds_bucket"
                for i, b in enumerate(LATENCY_BUCKETS):
                    out.append(f"{name}{_labels({**base, 'le': str(b)})} {int(h[i])}")
                out.append(
                    f"de_http_request_duration_seconds_bucket{_labels({**base, 'le': '+Inf'})} {int(h[-1])}"
                )
                out.append(f"de_http_request_duration_seconds_sum{_labels(base)} {h[-2]:.6f}")
                out.append(f"de_http_request_duration_seconds_count{_labels(base)} {int(h[-1])}")
            out += [
                "# HELP de_platform_events_total Platform decisions.",
                "# TYPE de_platform_events_total counter",
            ]
            for (name, label), n in sorted(self.events.items()):
                out.append(f"de_platform_events_total{_labels({'event': name, 'reason': label})} {n}")
        return out


# ---------------------------------------------------------------- store-derived series
def cost_stats(db: Database, period: str | None = None) -> dict[str, Any]:
    """Totals from job records (NFR-OBS-02) and cost per approved shot (docs/08 §1, §3).

    Approved shot = distinct (lock, shot) with at least one render whose score passed the Camera Lock
    threshold (the explicit user "keep" action is not stored yet)."""
    where = "WHERE substr(created_at, 1, 7) = ?" if period else ""
    params: tuple[Any, ...] = (period,) if period else ()
    row = db.one(
        f"SELECT COALESCE(SUM(gpu_seconds), 0) AS gs, COALESCE(SUM(cost_estimate), 0) AS cost, COUNT(*) AS n "
        f"FROM jobs {where}",
        params,
    )
    rwhere = "AND substr(r.created_at, 1, 7) = ?" if period else ""
    approved = db.one(
        "SELECT COUNT(*) AS n FROM (SELECT DISTINCT r.lock_id, r.shot_id FROM renders r "
        f"JOIN scores s ON s.render_id = r.id WHERE s.passed = 1 {rwhere})",
        params,
    )
    renders = db.one(f"SELECT COUNT(*) AS n FROM renders r WHERE 1 = 1 {rwhere}", params)
    gpu_s = float(row["gs"]) if row else 0.0
    cost = float(row["cost"]) if row else 0.0
    n_approved = int(approved["n"]) if approved else 0
    return {
        "jobs": int(row["n"]) if row else 0,
        "gpu_seconds": round(gpu_s, 3),
        "cost_estimate_usd": round(cost, 6),
        "renders": int(renders["n"]) if renders else 0,
        "approved_shots": n_approved,
        "cost_per_approved_shot_usd": round(cost / n_approved, 6) if n_approved else None,
    }


def render_prometheus(metrics: Metrics, db: Database) -> str:
    lines = metrics.render()
    lines += ["# HELP de_jobs Jobs by type and status.", "# TYPE de_jobs gauge"]
    for r in db.all(
        "SELECT type, status, COUNT(*) AS n FROM jobs GROUP BY type, status ORDER BY type, status"
    ):
        lines.append(f"de_jobs{_labels({'type': str(r['type']), 'status': str(r['status'])})} {int(r['n'])}")
    lines += [
        "# HELP de_job_gpu_seconds_total GPU seconds by job type.",
        "# TYPE de_job_gpu_seconds_total counter",
    ]
    lines += [
        "# HELP de_job_cost_estimate_usd_total Cost estimate by job type.",
        "# TYPE de_job_cost_estimate_usd_total counter",
    ]
    for r in db.all(
        "SELECT type, COALESCE(SUM(gpu_seconds), 0) AS gs, COALESCE(SUM(cost_estimate), 0) AS c FROM jobs "
        "GROUP BY type ORDER BY type"
    ):
        lines.append(f"de_job_gpu_seconds_total{_labels({'type': str(r['type'])})} {float(r['gs']):.3f}")
        lines.append(f"de_job_cost_estimate_usd_total{_labels({'type': str(r['type'])})} {float(r['c']):.6f}")
    stats = cost_stats(db)
    cpas = stats["cost_per_approved_shot_usd"]
    lines += [
        "# HELP de_renders_total Stored renders.",
        "# TYPE de_renders_total gauge",
        f"de_renders_total {stats['renders']}",
        "# HELP de_approved_shots Shots with a passing Camera Lock Score.",
        "# TYPE de_approved_shots gauge",
        f"de_approved_shots {stats['approved_shots']}",
        "# HELP de_cost_per_approved_shot_usd Total cost estimate / approved shots (NaN when none).",
        "# TYPE de_cost_per_approved_shot_usd gauge",
        f"de_cost_per_approved_shot_usd {'NaN' if cpas is None else cpas}",
    ]
    users = db.one("SELECT COUNT(*) AS n FROM platform_users")
    blocks = db.one("SELECT COUNT(*) AS n FROM platform_moderation_log WHERE decision = 'block'")
    lines += [
        "# HELP de_users_total Registered users.",
        "# TYPE de_users_total gauge",
        f"de_users_total {int(users['n']) if users else 0}",
        "# HELP de_moderation_blocks_total Blocked requests (content policy).",
        "# TYPE de_moderation_blocks_total counter",
        f"de_moderation_blocks_total {int(blocks['n']) if blocks else 0}",
    ]
    return "\n".join(lines) + "\n"


def admin_summary(db: Database) -> dict[str, Any]:
    period = current_period()
    jobs_by_status = {
        str(r["status"]): int(r["n"])
        for r in db.all("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status")
    }
    jobs_by_type = {
        str(r["type"]): int(r["n"]) for r in db.all("SELECT type, COUNT(*) AS n FROM jobs GROUP BY type")
    }
    failures = [
        {
            "job_id": r["id"],
            "type": r["type"],
            "project_id": r["project_id"],
            "error": r["error"],
            "finished_at": r["finished_at"],
        }
        for r in db.all(
            "SELECT id, type, project_id, json_extract(error, '$.code') AS error, finished_at FROM jobs "
            "WHERE status = 'failed' ORDER BY id DESC LIMIT 20"
        )
    ]
    failure_codes = {
        str(r["code"]): int(r["n"])
        for r in db.all(
            "SELECT COALESCE(json_extract(error, '$.code'), 'unknown') AS code, COUNT(*) AS n FROM jobs "
            "WHERE status = 'failed' GROUP BY code"
        )
    }
    users = db.one("SELECT COUNT(*) AS n, SUM(is_admin) AS admins FROM platform_users")
    plans = {
        str(r["plan"]): int(r["n"])
        for r in db.all("SELECT plan, COUNT(*) AS n FROM platform_subscriptions GROUP BY plan")
    }
    moderation = {
        str(r["decision"]): int(r["n"])
        for r in db.all("SELECT decision, COUNT(*) AS n FROM platform_moderation_log GROUP BY decision")
    }
    projects = db.one("SELECT COUNT(*) AS n FROM projects")
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "users": {
            "total": int(users["n"]) if users else 0,
            "admins": int(users["admins"] or 0) if users else 0,
            "by_plan": plans,
        },
        "projects": int(projects["n"]) if projects else 0,
        "jobs": {"by_status": jobs_by_status, "by_type": jobs_by_type},
        "failures": {"by_code": failure_codes, "recent": failures},
        "costs": {"all_time": cost_stats(db), "this_period": {"period": period, **cost_stats(db, period)}},
        "moderation": moderation,
        "platform_schema_version": platform_schema_version(db),
    }


# ---------------------------------------------------------------- traces
class Span(Protocol):
    def set_attribute(self, key: str, value: Any) -> None: ...


class Tracer(Protocol):
    def span(self, name: str, **attributes: Any) -> Any: ...


class _NoopSpan:
    def set_attribute(self, key: str, value: Any) -> None:
        return None


class NoopTracer:
    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[_NoopSpan]:
        yield _NoopSpan()


class _LogSpan:
    def __init__(self) -> None:
        self.attributes: dict[str, Any] = {}

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value


class LogTracer:
    """One structured log line per span (`span`, `duration_ms`, attributes); the request id already
    in every log record acts as the trace id."""

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[_LogSpan]:
        sp = _LogSpan()
        sp.attributes.update(attributes)
        t0 = time.perf_counter()
        try:
            yield sp
        finally:
            log.info(
                "span",
                extra={
                    "span": name,
                    "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                    **sp.attributes,
                },
            )


def make_tracer(kind: str) -> NoopTracer | LogTracer:
    if kind == "log":
        return LogTracer()
    return NoopTracer()  # "otel" is PENDING: falls back to no-op
