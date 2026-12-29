"""Plans and payments (FR-PLT-04) behind a `BillingProvider` interface.

- `DevBillingProvider` (default, `DE_BILLING_PROVIDER=dev`): local subscription state machine and
  invoices computed from metering. No money moves.
    * upgrade (to a pricier plan): immediate; the invoice gets a prorated line for the rest of the month
    * downgrade: scheduled for the next period (`pending_plan`), applied by `roll_period()`
    * cancel: downgrade to free at the period end
- `StripeBillingProvider`: skeleton only — no SDK, no network calls. PENDING the user's Stripe
  account, products/prices and webhook endpoint secret. Its webhook signature check implements
  Stripe's documented `t=…,v1=HMAC-SHA256("{t}.{payload}")` scheme with the stdlib.
- Webhooks: `POST /billing/webhooks/{provider}`; the signature is verified by the provider, events
  are stored once (idempotent by event id) and applied to the subscription.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from pydantic import BaseModel

from app.platform.db import platform_id, utc_now
from app.platform.metering import current_period, usage
from app.platform.plans import DEFAULT_PLAN, PLAN_ORDER, PLANS, get_plan
from app.store.db import Database

SIGNATURE_TOLERANCE_S = 300


class BillingError(Exception):
    def __init__(self, code: str, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


class Subscription(BaseModel):
    workspace_id: str
    plan: str
    status: str  # active | canceling
    period_start: str
    pending_plan: str | None
    provider: str
    updated_at: str


class Invoice(BaseModel):
    id: str
    workspace_id: str
    period: str
    lines: list[dict[str, Any]]
    total_usd: float
    status: str  # draft | open | paid (dev: always draft until a provider confirms payment)
    created_at: str


@dataclass(frozen=True)
class WebhookEvent:
    id: str
    type: str
    data: dict[str, Any]


class BillingProvider(Protocol):
    name: str

    def get_subscription(self, workspace_id: str) -> Subscription: ...

    def change_plan(self, workspace_id: str, plan_id: str) -> Subscription: ...

    def cancel(self, workspace_id: str) -> Subscription: ...

    def invoice(self, workspace_id: str, period: str) -> Invoice: ...

    def verify_webhook(self, payload: bytes, headers: dict[str, str]) -> WebhookEvent: ...

    def handle_event(self, event: WebhookEvent) -> None: ...


# ---------------------------------------------------------------- signatures
def sign_payload(secret: str, payload: bytes, timestamp: int | None = None) -> str:
    """`t=<unix>,v1=<hex HMAC-SHA256(secret, "<t>.<payload>")>` (Stripe-compatible format)."""
    t = int(time.time()) if timestamp is None else timestamp
    mac = hmac.new(secret.encode(), f"{t}.".encode() + payload, hashlib.sha256).hexdigest()
    return f"t={t},v1={mac}"


def verify_signature(secret: str, payload: bytes, header: str | None, *, now: float | None = None) -> None:
    if not header:
        raise BillingError("unauthorized", "Missing webhook signature header.", 401)
    parts: dict[str, list[str]] = {}
    for item in header.split(","):
        k, _, v = item.strip().partition("=")
        parts.setdefault(k, []).append(v)
    try:
        t = int(parts["t"][0])
    except (KeyError, ValueError, IndexError) as exc:
        raise BillingError("unauthorized", "Malformed webhook signature header.", 401) from exc
    if abs((now if now is not None else time.time()) - t) > SIGNATURE_TOLERANCE_S:
        raise BillingError(
            "unauthorized", "Webhook signature timestamp is outside the tolerance window.", 401
        )
    expected = hmac.new(secret.encode(), f"{t}.".encode() + payload, hashlib.sha256).hexdigest()
    if not any(hmac.compare_digest(expected, sig) for sig in parts.get("v1", [])):
        raise BillingError("unauthorized", "Webhook signature does not match.", 401)


# ---------------------------------------------------------------- dev provider
def _month_fraction_left(now: datetime | None = None) -> float:
    now = now or datetime.now(UTC)
    year, month = (now.year + 1, 1) if now.month == 12 else (now.year, now.month + 1)
    start = datetime(now.year, now.month, 1, tzinfo=UTC)
    end = datetime(year, month, 1, tzinfo=UTC)
    return max(0.0, min(1.0, (end - now).total_seconds() / (end - start).total_seconds()))


class DevBillingProvider:
    name = "dev"

    def __init__(self, db: Database, webhook_secret: str | None = None) -> None:
        self.db = db
        self.webhook_secret = webhook_secret

    # ------------------------------------------------------------ state
    def get_subscription(self, workspace_id: str) -> Subscription:
        row = self.db.one("SELECT * FROM platform_subscriptions WHERE workspace_id = ?", (workspace_id,))
        if row is None:
            now = utc_now()
            return Subscription(
                workspace_id=workspace_id,
                plan=DEFAULT_PLAN,
                status="active",
                period_start=current_period(),
                pending_plan=None,
                provider=self.name,
                updated_at=now,
            )
        return Subscription(**{k: row[k] for k in Subscription.model_fields})

    def _save(self, sub: Subscription) -> Subscription:
        sub = sub.model_copy(update={"updated_at": utc_now()})
        self.db.execute(
            "INSERT INTO platform_subscriptions(workspace_id, plan, status, period_start, "
            "pending_plan, provider, "
            "updated_at) VALUES (?,?,?,?,?,?,?) ON CONFLICT(workspace_id) DO UPDATE SET plan = "
            "excluded.plan, "
            "status = excluded.status, period_start = excluded.period_start, pending_plan = "
            "excluded.pending_plan, "
            "provider = excluded.provider, updated_at = excluded.updated_at",
            (
                sub.workspace_id,
                sub.plan,
                sub.status,
                sub.period_start,
                sub.pending_plan,
                sub.provider,
                sub.updated_at,
            ),
        )
        return sub

    def change_plan(self, workspace_id: str, plan_id: str) -> Subscription:
        if plan_id not in PLANS:
            raise BillingError(
                "validation_failed", f"Unknown plan '{plan_id}'. Plans: {', '.join(PLAN_ORDER)}."
            )
        sub = self.get_subscription(workspace_id)
        current = get_plan(sub.plan)
        target = PLANS[plan_id]
        if plan_id == sub.plan:
            return self._save(sub.model_copy(update={"pending_plan": None, "status": "active"}))
        if target.monthly_price_usd >= current.monthly_price_usd:  # upgrade (or lateral): now
            self._proration(workspace_id, current.id, target.id)
            return self._save(
                sub.model_copy(update={"plan": plan_id, "pending_plan": None, "status": "active"})
            )
        return self._save(
            sub.model_copy(update={"pending_plan": plan_id, "status": "active"})
        )  # downgrade later

    def cancel(self, workspace_id: str) -> Subscription:
        sub = self.get_subscription(workspace_id)
        return self._save(sub.model_copy(update={"pending_plan": DEFAULT_PLAN, "status": "canceling"}))

    def roll_period(self, workspace_id: str, new_period: str | None = None) -> Subscription:
        """Period boundary: apply a scheduled downgrade/cancel (a scheduler job calls this monthly)."""
        sub = self.get_subscription(workspace_id)
        update: dict[str, Any] = {"period_start": new_period or current_period()}
        if sub.pending_plan:
            update.update(plan=sub.pending_plan, pending_plan=None, status="active")
        return self._save(sub.model_copy(update=update))

    def _proration(self, workspace_id: str, old: str, new: str) -> None:
        frac = _month_fraction_left()
        amount = round((get_plan(new).monthly_price_usd - get_plan(old).monthly_price_usd) * frac, 2)
        if amount <= 0:
            return
        line = {
            "kind": "proration",
            "description": f"Upgrade {old} -> {new} ({frac:.0%} of the month)",
            "usd": amount,
        }
        self.db.execute(
            "INSERT INTO platform_invoices(id, workspace_id, period, lines, total_usd, status, created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                platform_id("inv"),
                workspace_id,
                current_period(),
                json.dumps([line]),
                amount,
                "draft",
                utc_now(),
            ),
        )

    # ------------------------------------------------------------ invoices
    def invoice(self, workspace_id: str, period: str) -> Invoice:
        """Invoice preview for a period: base price + metered usage (+ proration lines on record)."""
        sub = self.get_subscription(workspace_id)
        plan = get_plan(sub.plan)
        u = usage(self.db, workspace_id, period)
        lines: list[dict[str, Any]] = [
            {
                "kind": "subscription",
                "description": f"{plan.name} plan ({period})",
                "usd": plan.monthly_price_usd,
            }
        ]
        for cls, secs in u["output_seconds"].items():
            rate = plan.metered_usd_per_second.get(cls, 0.0)
            if rate > 0 and secs > 0:
                lines.append(
                    {
                        "kind": "metered",
                        "description": f"{cls} output seconds",
                        "quantity_s": secs,
                        "unit_usd": rate,
                        "usd": round(secs * rate, 2),
                    }
                )
        for row in self.db.all(
            "SELECT lines FROM platform_invoices WHERE workspace_id = ? AND period = ? ORDER BY id",
            (workspace_id, period),
        ):
            lines.extend(json.loads(row["lines"]))
        total = round(sum(float(line["usd"]) for line in lines), 2)
        return Invoice(
            id=f"inv_preview_{workspace_id}_{period}",
            workspace_id=workspace_id,
            period=period,
            lines=lines,
            total_usd=total,
            status="draft",
            created_at=utc_now(),
        )

    # ------------------------------------------------------------ webhooks
    def verify_webhook(self, payload: bytes, headers: dict[str, str]) -> WebhookEvent:
        if not self.webhook_secret:
            raise BillingError(
                "not_configured", "Set DE_BILLING_WEBHOOK_SECRET to accept billing webhooks.", 503
            )
        verify_signature(self.webhook_secret, payload, headers.get("de-signature"))
        return _parse_event(payload)

    def handle_event(self, event: WebhookEvent) -> None:
        if event.type in ("subscription.updated", "customer.subscription.updated"):
            ws = str(event.data.get("workspace_id", ""))
            plan = str(event.data.get("plan", ""))
            if ws and plan in PLANS:
                sub = self.get_subscription(ws)
                self._save(sub.model_copy(update={"plan": plan, "pending_plan": None, "status": "active"}))
        elif event.type in ("subscription.canceled", "customer.subscription.deleted"):
            ws = str(event.data.get("workspace_id", ""))
            if ws:
                sub = self.get_subscription(ws)
                self._save(
                    sub.model_copy(update={"plan": DEFAULT_PLAN, "pending_plan": None, "status": "active"})
                )
        # other event types are stored (audit) and ignored


def _parse_event(payload: bytes) -> WebhookEvent:
    try:
        data = json.loads(payload)
        return WebhookEvent(id=str(data["id"]), type=str(data["type"]), data=dict(data.get("data") or {}))
    except (ValueError, KeyError, TypeError) as exc:
        raise BillingError("bad_request", "Webhook body must be JSON with id, type and data.") from exc


def record_event_once(db: Database, provider: str, event: WebhookEvent, payload: bytes) -> bool:
    """Store the event; False when it was already processed (providers retry deliveries)."""
    n = db.execute(
        "INSERT OR IGNORE INTO platform_billing_events(id, provider, type, payload, received_at) "
        "VALUES (?,?,?,?,?)",
        (f"{provider}:{event.id}", provider, event.type, payload.decode("utf-8", "replace"), utc_now()),
    )
    return n > 0


# ---------------------------------------------------------------- Stripe skeleton (PENDING)
class StripeBillingProvider(DevBillingProvider):
    """PENDING the user's Stripe account. Local state is still read from the platform tables, but plan
    changes must go through Stripe Checkout / Billing Portal (not implemented: no SDK, no calls).

    Mapping when implemented: plan id -> Stripe Price id (`DE_STRIPE_PRICE_<PLAN>`), workspace id ->
    Customer metadata, metered API usage -> Billing Meter events from `platform_usage_ledger`,
    webhooks `customer.subscription.updated|deleted`, `invoice.paid`, `invoice.payment_failed`.
    """

    name = "stripe"

    def __init__(self, db: Database, secret_key: str | None, webhook_secret: str | None) -> None:
        super().__init__(db, webhook_secret)
        self.secret_key = secret_key

    def change_plan(self, workspace_id: str, plan_id: str) -> Subscription:
        raise BillingError(
            "not_configured",
            "Payments are not live yet (Stripe account PENDING). Plans can be changed with the dev provider.",
            501,
        )

    def cancel(self, workspace_id: str) -> Subscription:
        return self.change_plan(workspace_id, DEFAULT_PLAN)

    def verify_webhook(self, payload: bytes, headers: dict[str, str]) -> WebhookEvent:
        if not self.webhook_secret:
            raise BillingError("not_configured", "Stripe webhook secret is not configured (PENDING).", 503)
        verify_signature(self.webhook_secret, payload, headers.get("stripe-signature"))
        data = json.loads(payload)
        obj = dict((data.get("data") or {}).get("object") or {})
        meta = dict(obj.get("metadata") or {})
        return WebhookEvent(
            id=str(data.get("id")),
            type=str(data.get("type")),
            data={"workspace_id": meta.get("workspace_id"), "plan": meta.get("plan")},
        )


def make_billing_provider(
    name: str, db: Database, *, webhook_secret: str | None, stripe_secret_key: str | None = None
) -> DevBillingProvider:
    if name == "stripe":
        return StripeBillingProvider(db, stripe_secret_key, webhook_secret)
    return DevBillingProvider(db, webhook_secret)
