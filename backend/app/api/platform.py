"""Platform API (P8): accounts, sessions, API keys, workspaces, usage, plans, billing, provenance,
GDPR export/deletion, admin summary (docs/06 §9; FR-PLT-02..09/12, NFR-PRIV-01/02).

The caller is resolved by `app.platform.middleware.PlatformMiddleware` into `request.state.principal`.
"""

from __future__ import annotations

import json
import re
import secrets
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from app.api.deps import Ctx
from app.api.errors import ApiError, not_found
from app.platform.auth import AuthError, Principal
from app.platform.billing import BillingError, record_event_once
from app.platform.closed_api_tier import ClosedApiTier, DbCostMeter
from app.platform.context import PlatformContext
from app.platform.db import LOCAL_WORKSPACE
from app.platform.gdpr import delete_user, export_user
from app.platform.metering import PeriodError, reattribute_ledger, sync_ledger, usage, validate_period
from app.platform.observability import admin_summary
from app.platform.plans import PLAN_ORDER, PLAN_TABLE_VERSION, PLANS
from app.platform.provenance import DISCLOSURE_TEXT, DISCLOSURE_TEXT_LONG, verify_output

router = APIRouter()


# ---------------------------------------------------------------- dependencies
def get_platform(request: Request) -> PlatformContext:
    p: PlatformContext = request.app.state.platform
    return p


def principal_optional(request: Request) -> Principal | None:
    p: Principal | None = getattr(request.state, "principal", None)
    return p


def principal_required(request: Request) -> Principal:
    p = principal_optional(request)
    if p is None:
        raise ApiError(
            401,
            "unauthorized",
            "Sign in first: send 'Authorization: Bearer <session token or API key>' "
            "(POST /api/v1/auth/login returns a session token).",
        )
    return p


Platform = Annotated[PlatformContext, Depends(get_platform)]
MaybeUser = Annotated[Principal | None, Depends(principal_optional)]
User = Annotated[Principal, Depends(principal_required)]


def _api(exc: AuthError | BillingError) -> ApiError:
    return ApiError(exc.status, exc.code, exc.message)


def _require_admin(p: PlatformContext, principal: Principal | None) -> None:
    if not p.settings.auth_enabled:
        return  # single-user local mode: the local user is the admin
    if principal is None:
        raise ApiError(401, "unauthorized", "Sign in with an admin account.")
    if not principal.is_admin:
        raise ApiError(403, "forbidden", "This needs an admin account (DE_ADMIN_EMAILS).")


def _workspace(p: PlatformContext, principal: Principal | None, workspace_id: str | None, need: str) -> str:
    if principal is None:
        if workspace_id not in (None, LOCAL_WORKSPACE):
            raise ApiError(401, "unauthorized", "Sign in to use workspaces.")
        return LOCAL_WORKSPACE
    ws = workspace_id or principal.workspace_id
    try:
        p.accounts.require_role(principal.user_id, ws, need)  # type: ignore[arg-type]
    except AuthError as exc:
        raise _api(exc) from exc
    return ws


# ---------------------------------------------------------------- bodies
class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SignupBody(_Body):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=256)
    display_name: str = Field(default="", max_length=100)


class LoginBody(_Body):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=256)


class MeBody(_Body):
    training_opt_in: bool | None = None


class KeyBody(_Body):
    name: str = Field(default="API key", max_length=100)
    mode: Literal["live", "test"] = "live"
    workspace_id: str | None = None


class WorkspaceBody(_Body):
    name: str = Field(min_length=1, max_length=100)


class MemberBody(_Body):
    email: str = Field(min_length=3, max_length=320)
    role: Literal["owner", "editor", "viewer"] = "viewer"


class PlanBody(_Body):
    plan: str = Field(min_length=1, max_length=32)
    workspace_id: str | None = None


class OwnerBody(_Body):
    workspace_id: str
    owner_id: str | None = None


def _session_json(token: str, expires_at: float) -> dict[str, Any]:
    return {"token": token, "token_type": "bearer", "expires_at": int(expires_at)}


# ---------------------------------------------------------------- public config
@router.get("/platform/config", tags=["platform"])
def platform_config(p: Platform) -> dict[str, Any]:
    st = p.settings
    return {
        "auth_enabled": st.auth_enabled,
        "signup_enabled": st.signup_enabled,
        "signed_media_urls": st.signed_urls_enabled,
        "disclosure": DISCLOSURE_TEXT,
        "disclosure_long": DISCLOSURE_TEXT_LONG,
        "oauth_providers": [{"name": n, "configured": prov.configured} for n, prov in p.oauth.items()],
        "moderation_policy_version": p.moderator.version if st.moderation_enabled else None,
        "billing_provider": p.billing.name,
        "features": {"closed_api_tier": st.feature_closed_api_tier},
    }


@router.get("/plans", tags=["billing"])
def list_plans() -> dict[str, Any]:
    return {"version": PLAN_TABLE_VERSION, "items": [PLANS[k].public() for k in PLAN_ORDER]}


# ---------------------------------------------------------------- auth
@router.post("/auth/signup", status_code=201, tags=["auth"])
def signup(p: Platform, body: SignupBody) -> dict[str, Any]:
    if not p.settings.signup_enabled:
        raise ApiError(403, "forbidden", "Sign-up is closed on this server. Ask an admin for an invitation.")
    try:
        user = p.accounts.create_user(body.email, body.password, body.display_name)
    except AuthError as exc:
        raise _api(exc) from exc
    token, exp = p.accounts.create_session(user.id)
    return {
        "user": user.model_dump(),
        "session": _session_json(token, exp),
        "workspace_id": p.accounts.personal_workspace(user.id),
    }


@router.post("/auth/login", tags=["auth"])
def login(p: Platform, body: LoginBody) -> dict[str, Any]:
    try:
        user = p.accounts.authenticate(body.email, body.password)
    except AuthError as exc:
        raise _api(exc) from exc
    token, exp = p.accounts.create_session(user.id)
    return {"user": user.model_dump(), "session": _session_json(token, exp)}


@router.post("/auth/logout", status_code=204, tags=["auth"])
def logout(p: Platform, request: Request) -> Response:
    auth = request.headers.get("authorization", "")
    token = auth.partition(" ")[2].strip()
    if token:
        p.accounts.revoke_session(token)
    return Response(status_code=204)


@router.get("/auth/oauth/providers", tags=["auth"])
def oauth_list(p: Platform) -> dict[str, Any]:
    return {"items": [{"name": n, "configured": prov.configured} for n, prov in p.oauth.items()]}


@router.get("/auth/oauth/{provider}/start", tags=["auth"])
def oauth_start(p: Platform, provider: str, redirect_uri: str = Query(..., max_length=500)) -> dict[str, Any]:
    prov = p.oauth.get(provider)
    if prov is None:
        raise ApiError(404, "not_found", f"OAuth provider '{provider}' is not enabled (DE_OAUTH_PROVIDERS).")
    state = secrets.token_urlsafe(24)
    try:
        return {"authorize_url": prov.authorize_url(state, redirect_uri), "state": state}
    except AuthError as exc:
        raise _api(exc) from exc


@router.post("/auth/oauth/{provider}/callback", tags=["auth"])
def oauth_callback(
    p: Platform,
    provider: str,
    code: str = Query(..., max_length=2000),
    redirect_uri: str = Query(..., max_length=500),
) -> dict[str, Any]:
    prov = p.oauth.get(provider)
    if prov is None:
        raise ApiError(404, "not_found", f"OAuth provider '{provider}' is not enabled (DE_OAUTH_PROVIDERS).")
    try:
        identity = prov.exchange_code(code, redirect_uri)
        user = p.accounts.login_with_identity(identity)
    except AuthError as exc:
        raise _api(exc) from exc
    token, exp = p.accounts.create_session(user.id)
    return {"user": user.model_dump(), "session": _session_json(token, exp)}


# ---------------------------------------------------------------- me (+ GDPR)
@router.get("/me", tags=["account"])
def me(p: Platform, principal: MaybeUser) -> dict[str, Any]:
    if principal is None:
        return {"auth_enabled": p.settings.auth_enabled, "user": None}
    user = p.accounts.get_user(principal.user_id)
    return {
        "auth_enabled": p.settings.auth_enabled,
        "user": user.model_dump(),
        "auth": {"kind": principal.auth, "key_id": principal.key_id, "key_mode": principal.key_mode},
        "active_workspace_id": principal.workspace_id,
        "workspaces": [w.model_dump() for w in p.accounts.list_workspaces(principal.user_id)],
    }


@router.patch("/me", tags=["account"])
def update_me(p: Platform, principal: User, body: MeBody) -> dict[str, Any]:
    """NFR-PRIV-01: prompts, scenes and media are used for training only with this explicit opt-in."""
    if body.training_opt_in is not None:
        p.accounts.set_training_opt_in(principal.user_id, body.training_opt_in)
    return {"user": p.accounts.get_user(principal.user_id).model_dump()}


@router.get("/me/export", tags=["account"])
def export_me(p: Platform, principal: User, include_media: bool = False) -> Response:
    data = export_user(p.store, p.registry, principal.user_id, include_media=include_media)
    return Response(
        content=data,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="director-engine-export-{principal.user_id}.zip"'
        },
    )


@router.delete("/me", tags=["account"])
def delete_me(ctx: Ctx, p: Platform, principal: User, confirm: bool = False) -> dict[str, Any]:
    if not confirm:
        raise ApiError(
            400,
            "confirmation_required",
            "Deleting the account removes your projects, renders and keys and cannot be undone. "
            "Repeat the request with ?confirm=true.",
        )
    result = delete_user(p.store, p.registry, principal.user_id, cancel_project=ctx.runner.cancel_project)
    return {"deleted": True, **result}


# ---------------------------------------------------------------- API keys
@router.post("/keys", status_code=201, tags=["account"])
def create_key(p: Platform, principal: User, body: KeyBody) -> dict[str, Any]:
    ws = body.workspace_id or principal.workspace_id
    try:
        key, rec = p.accounts.create_api_key(principal.user_id, ws, body.name, body.mode)
    except AuthError as exc:
        raise _api(exc) from exc
    return {**rec.public(), "key": key, "note": "Store this key now; it is shown only once."}


@router.get("/keys", tags=["account"])
def list_keys(p: Platform, principal: User) -> dict[str, Any]:
    return {"items": [k.public() for k in p.accounts.list_api_keys(principal.user_id)], "next_cursor": None}


@router.delete("/keys/{key_id}", status_code=204, tags=["account"])
def delete_key(p: Platform, principal: User, key_id: str) -> Response:
    try:
        p.accounts.revoke_api_key(principal.user_id, key_id)
    except AuthError as exc:
        raise _api(exc) from exc
    return Response(status_code=204)


# ---------------------------------------------------------------- workspaces
@router.get("/workspaces", tags=["workspaces"])
def list_workspaces(p: Platform, principal: User) -> dict[str, Any]:
    return {
        "items": [w.model_dump() for w in p.accounts.list_workspaces(principal.user_id)],
        "next_cursor": None,
    }


@router.post("/workspaces", status_code=201, tags=["workspaces"])
def create_workspace(p: Platform, principal: User, body: WorkspaceBody) -> dict[str, Any]:
    return p.accounts.create_workspace(principal.user_id, body.name).model_dump()


@router.get("/workspaces/{workspace_id}", tags=["workspaces"])
def get_workspace(p: Platform, principal: User, workspace_id: str) -> dict[str, Any]:
    _workspace(p, principal, workspace_id, "viewer")
    ws = p.accounts.get_workspace(workspace_id, principal.user_id)
    return {**ws.model_dump(), "members": p.accounts.members(workspace_id)}


@router.post("/workspaces/{workspace_id}/members", tags=["workspaces"])
def set_member(p: Platform, principal: User, workspace_id: str, body: MemberBody) -> dict[str, Any]:
    try:
        return p.accounts.set_member(principal.user_id, workspace_id, body.email, body.role)
    except AuthError as exc:
        raise _api(exc) from exc


@router.delete("/workspaces/{workspace_id}/members/{user_id}", status_code=204, tags=["workspaces"])
def remove_member(p: Platform, principal: User, workspace_id: str, user_id: str) -> Response:
    try:
        p.accounts.remove_member(principal.user_id, workspace_id, user_id)
    except AuthError as exc:
        raise _api(exc) from exc
    return Response(status_code=204)


# ---------------------------------------------------------------- usage + billing
@router.get("/usage", tags=["billing"])
def get_usage(
    p: Platform,
    principal: MaybeUser,
    period: str | None = Query(None, description="YYYY-MM (default: current month, UTC)"),
    workspace_id: str | None = None,
) -> dict[str, Any]:
    try:
        per = validate_period(period)
    except PeriodError as exc:
        raise ApiError(400, "validation_failed", str(exc), [{"path": "period", "issue": "invalid"}]) from exc
    if principal is None and not p.settings.auth_enabled:
        out = usage(p.db, None, per)
        return {
            **out,
            "workspace_id": LOCAL_WORKSPACE,
            "plan": "local",
            "note": "auth disabled: all local usage",
        }
    ws = _workspace(p, principal, workspace_id, "viewer")
    return usage(p.db, ws, per)


@router.get("/billing/subscription", tags=["billing"])
def get_subscription(p: Platform, principal: MaybeUser, workspace_id: str | None = None) -> dict[str, Any]:
    ws = _workspace(p, principal, workspace_id, "viewer")
    return p.billing.get_subscription(ws).model_dump()


@router.post("/billing/subscription", tags=["billing"])
def change_subscription(p: Platform, principal: MaybeUser, body: PlanBody) -> dict[str, Any]:
    ws = _workspace(p, principal, body.workspace_id, "owner")
    try:
        return p.billing.change_plan(ws, body.plan).model_dump()
    except BillingError as exc:
        raise _api(exc) from exc


@router.post("/billing/subscription:cancel", tags=["billing"])
def cancel_subscription(p: Platform, principal: MaybeUser, workspace_id: str | None = None) -> dict[str, Any]:
    ws = _workspace(p, principal, workspace_id, "owner")
    try:
        return p.billing.cancel(ws).model_dump()
    except BillingError as exc:
        raise _api(exc) from exc


@router.get("/billing/invoice", tags=["billing"])
def invoice_preview(
    p: Platform, principal: MaybeUser, period: str | None = None, workspace_id: str | None = None
) -> dict[str, Any]:
    try:
        per = validate_period(period)
    except PeriodError as exc:
        raise ApiError(400, "validation_failed", str(exc)) from exc
    ws = _workspace(p, principal, workspace_id, "viewer")
    return p.billing.invoice(ws, per).model_dump()


_PROVIDER_RE = re.compile(r"^[a-z]{2,20}$")


@router.post("/billing/webhooks/{provider}", tags=["billing"])
async def billing_webhook(p: Platform, provider: str, request: Request) -> dict[str, Any]:
    if not _PROVIDER_RE.match(provider) or provider != p.billing.name:
        raise ApiError(404, "not_found", f"No billing webhook for provider '{provider}'.")
    payload = await request.body()
    headers = {k.lower(): v for k, v in request.headers.items()}
    try:
        event = p.billing.verify_webhook(payload, headers)
    except BillingError as exc:
        raise _api(exc) from exc
    if not record_event_once(p.db, provider, event, payload):
        return {"received": True, "duplicate": True}
    p.billing.handle_event(event)
    return {"received": True, "duplicate": False, "type": event.type}


# ---------------------------------------------------------------- provenance
@router.get("/renders/{render_id}/provenance", tags=["provenance"])
def render_provenance(ctx: Ctx, p: Platform, render_id: str, upscale: str | None = None) -> dict[str, Any]:
    """Verify the render's C2PA manifest and invisible watermark (FR-PLT-06 verification tool).
    `?upscale=<target>_<model>` verifies an upscaled variant instead (ADR-018)."""
    r = ctx.store.get_render(render_id)
    video = ctx.store.ws.abs(r.video_path)
    label_file = video.parent / "provenance.json"
    if upscale is not None:
        entry = (r.params.get("upscales") or {}).get(upscale)
        if not entry:
            raise not_found("upscale", f"{render_id}/{upscale}")
        video = ctx.store.ws.abs(entry["path"])
        label_file = video.with_name(video.stem + ".provenance.json")
    if not video.is_file():
        raise not_found("render", render_id)
    label = json.loads(label_file.read_text(encoding="utf-8")) if label_file.is_file() else None
    result = verify_output(
        video,
        expected_render_id=render_id,
        settings=p.settings,
        keys_dir=p.settings.keys_dir(ctx.store.ws.root),
    )
    root = str(ctx.store.ws.root)

    def _scrub(v: Any) -> Any:  # never disclose server filesystem paths (workspace-relative instead)
        if isinstance(v, str) and v.startswith(root):
            return v[len(root) :].lstrip("/")
        if isinstance(v, dict):
            return {k: _scrub(x) for k, x in v.items()}
        if isinstance(v, list):
            return [_scrub(x) for x in v]
        return v

    return {
        "render_id": render_id,
        "upscale": upscale,
        "labelled": label is not None,
        "label": _scrub(label),
        "verification": _scrub(result.model_dump()),
        "provenance": {
            "c2pa": bool(result.c2pa.get("present") and result.c2pa.get("valid")),
            "watermark": result.watermark.get("payload") if result.watermark.get("detected") else None,
        },
        "disclosure": DISCLOSURE_TEXT,
    }


# ---------------------------------------------------------------- admin + misc
@router.get("/admin/summary", tags=["admin"])
def get_admin_summary(p: Platform, principal: MaybeUser) -> dict[str, Any]:
    _require_admin(p, principal)
    sync_ledger(p.db)
    return admin_summary(p.db)


@router.post("/admin/projects/{project_id}/owner", tags=["admin"])
def assign_owner(
    ctx: Ctx, p: Platform, principal: MaybeUser, project_id: str, body: OwnerBody
) -> dict[str, Any]:
    """Attach a project created before auth was enabled to a workspace."""
    _require_admin(p, principal)
    ctx.store.get_project(project_id)
    try:
        p.accounts.get_workspace(body.workspace_id)
    except AuthError as exc:
        raise _api(exc) from exc
    owner = body.owner_id or (principal.user_id if principal else "local")
    p.registry.forget(project_id)
    p.registry.record(project_id, "project", owner, body.workspace_id)
    reattribute_ledger(p.db, project_id, body.workspace_id)
    return {"project_id": project_id, "workspace_id": body.workspace_id, "owner_id": owner}


@router.get("/moderation/policy", tags=["platform"])
def moderation_policy(p: Platform) -> dict[str, Any]:
    cats: dict[str, str] = {}
    for rule in p.moderator.rules:
        cats.setdefault(rule.category, rule.action)
    return {
        "version": p.moderator.version,
        "enabled": p.settings.moderation_enabled,
        "categories": [{"id": c, "action": a} for c, a in cats.items()],
        "output_moderation": {"version": p.output_moderator.version, "pending": True},
    }


@router.get("/platform/closed-api-tier", tags=["platform"])
def closed_api_tier(p: Platform) -> dict[str, Any]:
    tier = ClosedApiTier(p.settings.feature_closed_api_tier, DbCostMeter(p.db))
    return {"enabled": tier.enabled, "providers": tier.list()}
