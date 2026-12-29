"""Persistence: SQLite metadata + workspace files (docs/02 §6)."""

from __future__ import annotations

from pathlib import Path

from app.store.db import Database
from app.store.files import UnsafePathError, Workspace
from app.store.repo import NotFound, Store, VersionConflict

__all__ = ["NotFound", "Store", "UnsafePathError", "VersionConflict", "Workspace", "open_store"]


def open_store(workspace_dir: Path) -> Store:
    ws = Workspace(workspace_dir)
    return Store(Database(ws.db_path), ws)
