"""Per-resource authorization (FR-PLT-02, FR-PLT-12) without touching the core routers.

Ownership lives in `platform_resource_owner(resource_id, owner_id, workspace_id)`. Projects are the
unit of ownership: the platform middleware records the owner of every project created through
`POST /projects`, and any `prj_/scn_/lck_/rnd_/job_/pas_` id in a request path is resolved to its
project with the core store's read functions, then checked against the caller's workspace role.

Rules: reads need `viewer`, writes need `editor`, `DELETE /projects/{id}` needs `owner`; admins pass.
A caller without access gets 404 (the resource's existence is not revealed); a member whose role is
too low gets 403.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from app.platform.auth import ROLE_RANK, Principal
from app.platform.db import utc_now
from app.store.db import Database
from app.store.repo import NotFound, Store

RESOURCE_ID_RE: Final = re.compile(r"\b((?:prj|scn|lck|rnd|job|pas)_[0-9a-hjkmnp-tv-z]{26})\b")
_READ_METHODS: Final = frozenset({"GET", "HEAD", "OPTIONS"})
_PROJECT_DELETE_RE: Final = re.compile(r"^/api/v1/projects/prj_[0-9a-z]{26}/?$")


@dataclass(frozen=True)
class Ownership:
    resource_id: str
    owner_id: str
    workspace_id: str


@dataclass(frozen=True)
class AccessDecision:
    allowed: bool
    status: int = 200  # 404 (hidden) | 403 (role too low)
    code: str = ""
    message: str = ""


def required_role(method: str, path: str) -> str:
    if method.upper() in _READ_METHODS:
        return "viewer"
    if method.upper() == "DELETE" and _PROJECT_DELETE_RE.match(path):
        return "owner"
    return "editor"


class OwnershipRegistry:
    def __init__(self, db: Database) -> None:
        self.db = db

    def record(self, resource_id: str, resource_type: str, owner_id: str, workspace_id: str) -> None:
        self.db.execute(
            "INSERT OR IGNORE INTO platform_resource_owner(resource_id, resource_type, owner_id, "
            "workspace_id, "
            "created_at) VALUES (?, ?, ?, ?, ?)",
            (resource_id, resource_type, owner_id, workspace_id, utc_now()),
        )

    def get(self, resource_id: str) -> Ownership | None:
        row = self.db.one(
            "SELECT resource_id, owner_id, workspace_id FROM platform_resource_owner WHERE resource_id = ?",
            (resource_id,),
        )
        return None if row is None else Ownership(row["resource_id"], row["owner_id"], row["workspace_id"])

    def projects_in(self, workspace_ids: list[str]) -> set[str]:
        if not workspace_ids:
            return set()
        marks = ",".join("?" for _ in workspace_ids)
        rows = self.db.all(
            f"SELECT resource_id FROM platform_resource_owner WHERE resource_type = 'project' "
            f"AND workspace_id IN ({marks})",
            workspace_ids,
        )
        return {r["resource_id"] for r in rows}

    def owned_by(self, owner_id: str) -> list[Ownership]:
        rows = self.db.all(
            "SELECT resource_id, owner_id, workspace_id FROM platform_resource_owner WHERE owner_id = ? "
            "AND resource_type = 'project' ORDER BY resource_id",
            (owner_id,),
        )
        return [Ownership(r["resource_id"], r["owner_id"], r["workspace_id"]) for r in rows]

    def workspace_of_project(self, project_id: str) -> str | None:
        own = self.get(project_id)
        return own.workspace_id if own else None

    def forget(self, resource_id: str) -> None:
        self.db.execute("DELETE FROM platform_resource_owner WHERE resource_id = ?", (resource_id,))

    def reassign_owner(self, old_owner: str, new_owner: str) -> None:
        self.db.execute(
            "UPDATE platform_resource_owner SET owner_id = ? WHERE owner_id = ?", (new_owner, old_owner)
        )


def resolve_project(store: Store, resource_id: str) -> str | None:
    """Any core resource id -> its project id (None when the resource does not exist)."""
    prefix = resource_id[:3]
    try:
        if prefix == "prj":
            return store.get_project(resource_id).id
        if prefix == "scn":
            return store.get_scene(resource_id).project_id
        if prefix == "lck":
            row = store.db.one("SELECT project_id FROM locks WHERE id = ?", (resource_id,))
            return None if row is None else str(row["project_id"])
        if prefix == "rnd":
            return store.get_render(resource_id).project_id
        if prefix == "job":
            return store.get_job(resource_id).project_id
        if prefix == "pas":
            return store.get_pass_set(resource_id).project_id
    except NotFound:
        return None
    return None


def check_access(
    principal: Principal, registry: OwnershipRegistry, store: Store, method: str, path: str
) -> AccessDecision:
    """Check every resource id in `path` (and the project each belongs to)."""
    need = required_role(method, path)
    for rid in dict.fromkeys(RESOURCE_ID_RE.findall(path)):
        project_id = resolve_project(store, rid)
        if project_id is None:
            direct = registry.get(rid)  # project-less resources (e.g. jobs) are owned directly
            if direct is None:
                continue  # unknown id: the route itself answers 404
            workspace = direct.workspace_id
        else:
            workspace = registry.workspace_of_project(project_id) or ""
        decision = _decide(principal, workspace, need, rid)
        if not decision.allowed:
            return decision
    return AccessDecision(True)


def _decide(principal: Principal, workspace_id: str, need: str, rid: str) -> AccessDecision:
    if principal.is_admin:
        return AccessDecision(True)
    role = principal.role_in(workspace_id) if workspace_id else None
    if role is None:
        kind = {"prj": "project", "scn": "scene", "lck": "lock", "rnd": "render", "job": "job"}.get(
            rid[:3], "resource"
        )
        return AccessDecision(
            False,
            404,
            "not_found",
            f"{kind.capitalize()} '{rid}' was not found. Check the id and your workspace.",
        )
    if ROLE_RANK[role] < ROLE_RANK[need]:
        return AccessDecision(
            False,
            403,
            "forbidden",
            f"Your role in this workspace is {role}; this action needs {need}. Ask a workspace owner "
            "for access.",
        )
    return AccessDecision(True)


def workspace_access(principal: Principal, workspace_id: str, need: str = "viewer") -> AccessDecision:
    return _decide(principal, workspace_id, need, "wsp")
