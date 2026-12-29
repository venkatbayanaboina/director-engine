"""Platform tables, stored in the same SQLite database as the core store (one connection, one lock),
with their own migrations table so the core schema (`app/store/db.py`) is never touched.

All tables are prefixed `platform_`. PostgreSQL migration plan: docs/ops/production.md §2.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Final

from app.ids import new_id
from app.store.db import Database

PLATFORM_MIGRATIONS: Final[list[str]] = [
    # 1: accounts, workspaces, ownership, metering, billing, idempotency, moderation log
    """
    CREATE TABLE platform_users (
        id TEXT PRIMARY KEY,
        email TEXT NOT NULL UNIQUE COLLATE NOCASE,
        password_hash TEXT,
        display_name TEXT NOT NULL DEFAULT '',
        is_admin INTEGER NOT NULL DEFAULT 0,
        training_opt_in INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL
    );
    CREATE TABLE platform_sessions (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL REFERENCES platform_users(id) ON DELETE CASCADE,
        token_hash TEXT NOT NULL UNIQUE,
        created_at TEXT NOT NULL,
        expires_at REAL NOT NULL,
        last_used_at TEXT
    );
    CREATE INDEX platform_sessions_user ON platform_sessions(user_id);
    CREATE TABLE platform_api_keys (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL REFERENCES platform_users(id) ON DELETE CASCADE,
        workspace_id TEXT NOT NULL,
        name TEXT NOT NULL,
        mode TEXT NOT NULL,
        key_hash TEXT NOT NULL UNIQUE,
        last4 TEXT NOT NULL,
        created_at TEXT NOT NULL,
        last_used_at TEXT,
        revoked_at TEXT
    );
    CREATE INDEX platform_api_keys_user ON platform_api_keys(user_id);
    CREATE TABLE platform_oauth_identities (
        provider TEXT NOT NULL,
        subject TEXT NOT NULL,
        user_id TEXT NOT NULL REFERENCES platform_users(id) ON DELETE CASCADE,
        created_at TEXT NOT NULL,
        PRIMARY KEY (provider, subject)
    );
    CREATE TABLE platform_workspaces (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        personal INTEGER NOT NULL DEFAULT 0,
        created_by TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE TABLE platform_members (
        workspace_id TEXT NOT NULL REFERENCES platform_workspaces(id) ON DELETE CASCADE,
        user_id TEXT NOT NULL REFERENCES platform_users(id) ON DELETE CASCADE,
        role TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (workspace_id, user_id)
    );
    CREATE INDEX platform_members_user ON platform_members(user_id);
    CREATE TABLE platform_resource_owner (
        resource_id TEXT PRIMARY KEY,
        resource_type TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        workspace_id TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE INDEX platform_resource_owner_ws ON platform_resource_owner(workspace_id);
    CREATE INDEX platform_resource_owner_owner ON platform_resource_owner(owner_id);
    CREATE TABLE platform_usage_ledger (
        render_id TEXT PRIMARY KEY,
        workspace_id TEXT NOT NULL,
        project_id TEXT NOT NULL,
        tier TEXT NOT NULL,
        tier_class TEXT NOT NULL,
        seconds REAL NOT NULL,
        credits REAL NOT NULL,
        cost_usd REAL NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE INDEX platform_usage_ledger_ws ON platform_usage_ledger(workspace_id, created_at);
    CREATE TABLE platform_subscriptions (
        workspace_id TEXT PRIMARY KEY,
        plan TEXT NOT NULL,
        status TEXT NOT NULL,
        period_start TEXT NOT NULL,
        pending_plan TEXT,
        provider TEXT NOT NULL,
        provider_ref TEXT,
        updated_at TEXT NOT NULL
    );
    CREATE TABLE platform_invoices (
        id TEXT PRIMARY KEY,
        workspace_id TEXT NOT NULL,
        period TEXT NOT NULL,
        lines TEXT NOT NULL,
        total_usd REAL NOT NULL,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE INDEX platform_invoices_ws ON platform_invoices(workspace_id, period);
    CREATE TABLE platform_billing_events (
        id TEXT PRIMARY KEY,
        provider TEXT NOT NULL,
        type TEXT NOT NULL,
        payload TEXT NOT NULL,
        received_at TEXT NOT NULL
    );
    CREATE TABLE platform_idempotency (
        key_hash TEXT PRIMARY KEY,
        request_hash TEXT NOT NULL,
        state TEXT NOT NULL,
        status_code INTEGER,
        content_type TEXT,
        body BLOB,
        created_epoch REAL NOT NULL
    );
    CREATE TABLE platform_moderation_log (
        id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL,
        principal TEXT,
        route TEXT NOT NULL,
        decision TEXT NOT NULL,
        category TEXT,
        rule_id TEXT,
        policy_version TEXT NOT NULL,
        text_sha256 TEXT NOT NULL
    );
    CREATE INDEX platform_moderation_log_principal ON platform_moderation_log(principal);
    CREATE TABLE platform_cost_events (
        id TEXT PRIMARY KEY,
        source TEXT NOT NULL,
        workspace_id TEXT,
        project_id TEXT,
        seconds REAL NOT NULL,
        cost_usd REAL NOT NULL,
        meta TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
]

LOCAL_WORKSPACE: Final = "wsp_local"
"""Workspace id used for metering when auth is disabled (single-user local mode)."""


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def epoch() -> float:
    return time.time()


def platform_id(prefix: str) -> str:
    """Sortable ULID-like id with a platform prefix (`usr_`, `wsp_`, `key_`, …).

    `app.ids` only knows the core prefixes, so the 26-char body comes from a core id."""
    if not prefix.isalpha() or len(prefix) != 3 or not prefix.islower():
        raise ValueError(f"invalid platform id prefix {prefix!r}")
    return prefix + new_id("req")[3:]


def migrate_platform(db: Database) -> None:
    with db.tx() as c:
        c.execute(
            "CREATE TABLE IF NOT EXISTS platform_schema_migrations (version INTEGER PRIMARY KEY, "
            "applied_at TEXT NOT NULL)"
        )
        row = c.execute("SELECT MAX(version) AS v FROM platform_schema_migrations").fetchone()
        current = int(row["v"] or 0)
        for idx, script in enumerate(PLATFORM_MIGRATIONS, start=1):
            if idx <= current:
                continue
            for stmt in (s.strip() for s in script.split(";")):
                if stmt:
                    c.execute(stmt)
            c.execute(
                "INSERT INTO platform_schema_migrations(version, applied_at) VALUES (?, ?)", (idx, utc_now())
            )


def platform_schema_version(db: Database) -> int:
    row = db.one("SELECT MAX(version) AS v FROM platform_schema_migrations")
    return int(row["v"] or 0) if row else 0
