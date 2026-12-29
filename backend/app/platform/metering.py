"""Usage metering (FR-PLT-03): output seconds per tier class and credits, from render records.

Seconds of a render = `frames / fps` of the stored render record (the delivered clip). Every render is
copied into `platform_usage_ledger` (idempotent, keyed by render id) so usage survives project
deletion (billing records are kept; they hold no personal data). Workspace attribution comes from
the project's ownership row; without auth everything is metered to the local workspace.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any, Final

from app.platform.db import LOCAL_WORKSPACE
from app.platform.plans import CREDITS_PER_SECOND, Plan, get_plan, tier_class
from app.store.db import Database

PERIOD_RE: Final = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")


class PeriodError(ValueError):
    pass


def current_period(now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    return f"{now.year:04d}-{now.month:02d}"


def validate_period(period: str | None) -> str:
    if period is None or period == "":
        return current_period()
    if not PERIOD_RE.match(period):
        raise PeriodError("period must look like YYYY-MM (for example 2027-03).")
    return period


def seconds_until_next_period(now: datetime | None = None) -> int:
    now = now or datetime.now(UTC)
    year, month = (now.year + 1, 1) if now.month == 12 else (now.year, now.month + 1)
    nxt = datetime(year, month, 1, tzinfo=UTC)
    return max(1, int((nxt - now).total_seconds()))


def render_seconds(frames: int, fps: int) -> float:
    return float(frames) / float(fps) if fps > 0 else 0.0


def sync_ledger(db: Database, project_id: str | None = None) -> int:
    """Copy renders that are not yet in the ledger. Returns the number of new rows."""
    rows = db.all(
        "SELECT r.id, r.project_id, r.tier, r.frames, r.fps, r.gpu, r.created_at, o.workspace_id "
        "FROM renders r LEFT JOIN platform_resource_owner o ON o.resource_id = r.project_id "
        "WHERE r.id NOT IN (SELECT render_id FROM platform_usage_ledger) AND (? IS NULL OR r.project_id = ?)",
        (project_id, project_id),
    )
    if not rows:
        return 0
    with db.tx() as c:
        for r in rows:
            secs = render_seconds(int(r["frames"]), int(r["fps"]))
            cls = tier_class(str(r["tier"]))
            try:
                cost = float((json.loads(r["gpu"]) or {}).get("cost_estimate_usd") or 0.0)
            except (ValueError, TypeError, AttributeError):
                cost = 0.0
            c.execute(
                "INSERT OR IGNORE INTO platform_usage_ledger(render_id, workspace_id, project_id, tier, "
                "tier_class, seconds, credits, cost_usd, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    r["id"],
                    r["workspace_id"] or LOCAL_WORKSPACE,
                    r["project_id"],
                    r["tier"],
                    cls,
                    secs,
                    secs * CREDITS_PER_SECOND[cls],
                    cost,
                    r["created_at"],
                ),
            )
    return len(rows)


def reattribute_ledger(db: Database, project_id: str, workspace_id: str) -> None:
    db.execute(
        "UPDATE platform_usage_ledger SET workspace_id = ? WHERE project_id = ?", (workspace_id, project_id)
    )


def workspace_plan(db: Database, workspace_id: str) -> Plan:
    row = db.one("SELECT plan FROM platform_subscriptions WHERE workspace_id = ?", (workspace_id,))
    return get_plan(row["plan"] if row else None)


def usage(db: Database, workspace_id: str | None, period: str, *, sync: bool = True) -> dict[str, Any]:
    """Usage of one workspace (None = all workspaces) in a `YYYY-MM` period."""
    if sync:
        sync_ledger(db)
    rows = db.all(
        "SELECT tier, tier_class, COUNT(*) AS n, SUM(seconds) AS s, SUM(credits) AS c, SUM(cost_usd) AS cost "
        "FROM platform_usage_ledger WHERE (? IS NULL OR workspace_id = ?) AND substr(created_at, 1, 7) = ? "
        "GROUP BY tier, tier_class",
        (workspace_id, workspace_id, period),
    )
    by_tier = {"draft": 0.0, "standard": 0.0, "high": 0.0}
    by_class = {"fast": 0.0, "hq": 0.0}
    credits = cost = 0.0
    renders = 0
    for r in rows:
        by_tier[str(r["tier"])] = by_tier.get(str(r["tier"]), 0.0) + float(r["s"] or 0.0)
        by_class[str(r["tier_class"])] = by_class.get(str(r["tier_class"]), 0.0) + float(r["s"] or 0.0)
        credits += float(r["c"] or 0.0)
        cost += float(r["cost"] or 0.0)
        renders += int(r["n"])
    out: dict[str, Any] = {
        "period": period,
        "workspace_id": workspace_id,
        "renders": renders,
        "output_seconds": {k: round(v, 3) for k, v in by_class.items()},
        "output_seconds_by_tier": {k: round(v, 3) for k, v in by_tier.items()},
        "credits": round(credits, 3),
        "compute_cost_estimate_usd": round(cost, 6),
    }
    if workspace_id is not None:
        plan = workspace_plan(db, workspace_id)
        quota: dict[str, Any] = {}
        for cls, used in by_class.items():
            limit = plan.quota(cls)
            quota[cls] = {
                "included_seconds": None if limit == float("inf") else limit,
                "used_seconds": round(used, 3),
                "remaining_seconds": None if limit == float("inf") else round(max(0.0, limit - used), 3),
            }
        out["plan"] = plan.id
        out["quota"] = quota
        out["metered_charges_usd"] = round(
            sum(by_class[c] * plan.metered_usd_per_second.get(c, 0.0) for c in by_class), 4
        )
    return out


def quota_check(db: Database, workspace_id: str, tier: str) -> tuple[bool, str]:
    """(allowed, message) for starting a render of `tier` in the current period."""
    plan = workspace_plan(db, workspace_id)
    if tier not in plan.allowed_tiers:
        return False, (
            f"The {plan.name} plan does not include '{tier}' renders (allowed: "
            f"{', '.join(plan.allowed_tiers)}). "
            "Choose an allowed tier or upgrade the plan."
        )
    cls = tier_class(tier)
    limit = plan.quota(cls)
    if limit == float("inf"):
        return True, ""
    used = usage(db, workspace_id, current_period())["output_seconds"][cls]
    if used >= limit:
        return False, (
            f"This workspace used {used:.0f} of {limit:.0f} {cls} output seconds included in the {plan.name} "
            "plan this month. Upgrade the plan or wait for the next period."
        )
    return True, ""
