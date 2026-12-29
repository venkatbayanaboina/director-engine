"""GDPR data export and account deletion (NFR-PRIV-02).

Export (`GET /me/export`): a zip with the account, workspaces/memberships, API-key metadata (never the
keys), sessions (metadata), subscriptions, usage ledger and moderation decisions of the user's
workspaces, and — for every project the user owns — the project, all scene versions, locks, jobs,
renders + scores, LLM call log; media files are included with `include_media=true` (size-capped).

Deletion (`DELETE /me?confirm=true`): projects in workspaces where the user is the only owner are
deleted with all their files (after their usage is kept in the billing ledger, which holds no
personal data); projects in shared workspaces stay with the workspace and their owner is set to
`deleted-user`; memberships, sessions, API keys, OAuth links, moderation log rows and the user row
are removed. Backups age out per the retention policy in docs/ops/production.md §GDPR.
"""

from __future__ import annotations

import contextlib
import io
import json
import zipfile
from collections.abc import Callable
from typing import Any, Final

from app.platform.authz import OwnershipRegistry
from app.platform.metering import sync_ledger
from app.store.repo import NotFound, Store

MAX_MEDIA_BYTES: Final = 512 * 1024 * 1024
DELETED_USER: Final = "deleted-user"


def _rows(store: Store, sql: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
    return [dict(r) for r in store.db.all(sql, params)]


def _dump(zf: zipfile.ZipFile, name: str, data: Any) -> None:
    zf.writestr(name, json.dumps(data, indent=2, ensure_ascii=False, default=str))


def export_user(
    store: Store, registry: OwnershipRegistry, user_id: str, *, include_media: bool = False
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        user = _rows(
            store,
            "SELECT id, email, display_name, is_admin, training_opt_in, created_at "
            "FROM platform_users WHERE id = ?",
            (user_id,),
        )
        workspaces = _rows(
            store,
            "SELECT w.*, m.role FROM platform_workspaces w JOIN platform_members m ON m.workspace_id = w.id "
            "WHERE m.user_id = ?",
            (user_id,),
        )
        ws_ids = tuple(w["id"] for w in workspaces)
        marks = ",".join("?" for _ in ws_ids) or "''"
        _dump(zf, "account.json", user[0] if user else {})
        _dump(zf, "workspaces.json", workspaces)
        _dump(
            zf,
            "api_keys.json",
            _rows(
                store,
                "SELECT id, name, mode, last4, workspace_id, created_at, "
                "last_used_at, revoked_at FROM platform_api_keys WHERE user_id = ?",
                (user_id,),
            ),
        )
        _dump(
            zf,
            "sessions.json",
            _rows(
                store,
                "SELECT id, created_at, expires_at, last_used_at FROM platform_sessions WHERE user_id = ?",
                (user_id,),
            ),
        )
        _dump(
            zf,
            "oauth_identities.json",
            _rows(
                store,
                "SELECT provider, subject, created_at FROM platform_oauth_identities WHERE user_id = ?",
                (user_id,),
            ),
        )
        _dump(
            zf,
            "subscriptions.json",
            _rows(store, f"SELECT * FROM platform_subscriptions WHERE workspace_id IN ({marks})", ws_ids),
        )
        _dump(
            zf,
            "usage_ledger.json",
            _rows(store, f"SELECT * FROM platform_usage_ledger WHERE workspace_id IN ({marks})", ws_ids),
        )
        _dump(
            zf,
            "moderation_decisions.json",
            _rows(
                store,
                "SELECT created_at, route, decision, category, rule_id, "
                "policy_version FROM platform_moderation_log WHERE principal = ?",
                (user_id,),
            ),
        )
        media_bytes = 0
        for own in registry.owned_by(user_id):
            pid = own.resource_id
            try:
                project = store.get_project(pid)
            except NotFound:
                continue
            base = f"projects/{pid}/"
            _dump(
                zf,
                base + "project.json",
                {**project.model_dump(mode="json"), "workspace_id": own.workspace_id},
            )
            for scene in store.list_scenes(pid):
                versions, _ = store.list_versions(scene.id, limit=10_000)
                for v in versions:
                    rec = store.get_version(scene.id, v.version)
                    _dump(zf, f"{base}scenes/{scene.id}/v{v.version}.json", rec.model_dump(mode="json"))
                for lock in store.list_locks(scene.id):
                    _dump(zf, f"{base}locks/{lock.id}.json", lock.model_dump(mode="json"))
                    for r in store.list_renders(lock.id):
                        score = store.latest_score(r.id)
                        _dump(
                            zf,
                            f"{base}renders/{r.id}.json",
                            {
                                "render": r.model_dump(mode="json"),
                                "score": score.model_dump(mode="json") if score else None,
                            },
                        )
            jobs = _rows(store, "SELECT * FROM jobs WHERE project_id = ?", (pid,))
            _dump(zf, base + "jobs.json", jobs)
            _dump(
                zf,
                base + "llm_calls.json",
                _rows(store, "SELECT * FROM llm_calls WHERE project_id = ?", (pid,)),
            )
            if include_media:
                pdir = store.ws.project_dir(pid)
                for f in sorted(pdir.rglob("*")):
                    if not f.is_file():
                        continue
                    size = f.stat().st_size
                    if media_bytes + size > MAX_MEDIA_BYTES:
                        zf.writestr(
                            base + "MEDIA_TRUNCATED.txt",
                            "Media exceeded the export size cap; contact support for a full archive.",
                        )
                        break
                    media_bytes += size
                    zf.write(f, base + "files/" + f.relative_to(pdir).as_posix())
        _dump(
            zf,
            "README.json",
            {
                "format": "director-engine-export-1",
                "note": "Personal data export (GDPR Art. 15/20). Passwords, API keys and session "
                "tokens are never "
                "exported (only metadata).",
                "media_included": include_media,
            },
        )
    return buf.getvalue()


def delete_user(
    store: Store,
    registry: OwnershipRegistry,
    user_id: str,
    *,
    cancel_project: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    db = store.db
    deleted_projects: list[str] = []
    kept_projects: list[str] = []
    for own in registry.owned_by(user_id):
        owners = db.all(
            "SELECT user_id FROM platform_members WHERE workspace_id = ? AND role = 'owner' AND user_id != ?",
            (own.workspace_id, user_id),
        )
        if owners:
            kept_projects.append(own.resource_id)
            continue
        sync_ledger(db, own.resource_id)
        if cancel_project is not None:
            cancel_project(own.resource_id)
        with contextlib.suppress(NotFound):
            store.delete_project(own.resource_id)
        registry.forget(own.resource_id)
        deleted_projects.append(own.resource_id)
    registry.reassign_owner(user_id, DELETED_USER)
    sole_ws = [
        r["workspace_id"]
        for r in db.all(
            "SELECT m.workspace_id FROM platform_members m WHERE m.user_id = ? AND NOT EXISTS ("
            "SELECT 1 FROM platform_members o WHERE o.workspace_id = m.workspace_id AND o.user_id != "
            "m.user_id)",
            (user_id,),
        )
    ]
    with db.tx() as c:
        c.execute("DELETE FROM platform_sessions WHERE user_id = ?", (user_id,))
        c.execute("DELETE FROM platform_api_keys WHERE user_id = ?", (user_id,))
        c.execute("DELETE FROM platform_oauth_identities WHERE user_id = ?", (user_id,))
        c.execute("DELETE FROM platform_moderation_log WHERE principal = ?", (user_id,))
        c.execute("DELETE FROM platform_members WHERE user_id = ?", (user_id,))
        for ws in sole_ws:
            c.execute("DELETE FROM platform_subscriptions WHERE workspace_id = ?", (ws,))
            c.execute("DELETE FROM platform_workspaces WHERE id = ?", (ws,))
        c.execute("DELETE FROM platform_users WHERE id = ?", (user_id,))
    return {
        "deleted_projects": deleted_projects,
        "kept_projects_in_shared_workspaces": kept_projects,
        "deleted_workspaces": sole_ws,
    }
