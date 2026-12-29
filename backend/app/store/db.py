"""SQLite access (stdlib `sqlite3`, WAL) with a schema-migrations table.

One shared connection guarded by a re-entrant lock: the MVP server is a single process with a few job
threads, so serialized access is simple and avoids `database is locked` errors. `tx()` opens an
IMMEDIATE transaction (nested calls join the outer one).
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MIGRATIONS: list[str] = [
    # 1: initial schema (docs/02 §6.1)
    """
    CREATE TABLE projects (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE TABLE scenes (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        title TEXT NOT NULL,
        current_version INTEGER NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE INDEX scenes_project ON scenes(project_id);
    CREATE TABLE scene_versions (
        scene_id TEXT NOT NULL REFERENCES scenes(id) ON DELETE CASCADE,
        version INTEGER NOT NULL,
        scene_json TEXT NOT NULL,
        schema_version TEXT NOT NULL,
        parent_version INTEGER,
        source TEXT NOT NULL,
        validation_report TEXT NOT NULL,
        ops TEXT,
        summary TEXT NOT NULL,
        scene_hash TEXT NOT NULL,
        path TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (scene_id, version)
    );
    CREATE TABLE locks (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        scene_id TEXT NOT NULL,
        version INTEGER NOT NULL,
        scene_hash TEXT NOT NULL,
        scene_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE INDEX locks_scene ON locks(scene_id);
    CREATE TABLE jobs (
        id TEXT PRIMARY KEY,
        project_id TEXT REFERENCES projects(id) ON DELETE CASCADE,
        type TEXT NOT NULL,
        status TEXT NOT NULL,
        progress REAL NOT NULL DEFAULT 0,
        stage TEXT NOT NULL DEFAULT '',
        params TEXT NOT NULL,
        result TEXT,
        error TEXT,
        attempts INTEGER NOT NULL DEFAULT 0,
        retry_of TEXT,
        gpu_type TEXT,
        gpu_seconds REAL NOT NULL DEFAULT 0,
        cost_estimate REAL NOT NULL DEFAULT 0,
        cold_start_s REAL NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        started_at TEXT,
        finished_at TEXT
    );
    CREATE INDEX jobs_project ON jobs(project_id, status);
    CREATE TABLE pass_sets (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        lock_id TEXT NOT NULL,
        shot_id TEXT NOT NULL,
        input_hash TEXT NOT NULL,
        passes TEXT NOT NULL,
        frame_count INTEGER NOT NULL,
        fps INTEGER NOT NULL,
        resolution TEXT NOT NULL,
        dir_path TEXT NOT NULL,
        camera_path TEXT NOT NULL,
        preview_path TEXT,
        zip_path TEXT,
        meta TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE INDEX pass_sets_hash ON pass_sets(input_hash);
    CREATE INDEX pass_sets_dir ON pass_sets(dir_path);
    CREATE TABLE renders (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        lock_id TEXT NOT NULL,
        shot_id TEXT NOT NULL,
        job_id TEXT,
        pass_set_id TEXT,
        backend TEXT NOT NULL,
        model_versions TEXT NOT NULL,
        tier TEXT NOT NULL,
        seed INTEGER NOT NULL,
        prompt TEXT NOT NULL,
        template_version TEXT NOT NULL,
        input_hash TEXT,
        frames INTEGER NOT NULL,
        fps INTEGER NOT NULL,
        resolution TEXT NOT NULL,
        params TEXT NOT NULL,
        video_path TEXT NOT NULL,
        side_by_side_path TEXT,
        gpu TEXT NOT NULL,
        attempts TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE INDEX renders_lock ON renders(lock_id);
    CREATE TABLE scores (
        id TEXT PRIMARY KEY,
        render_id TEXT NOT NULL REFERENCES renders(id) ON DELETE CASCADE,
        formula_version TEXT NOT NULL,
        edge_f1 REAL,
        depth_absrel REAL,
        rot_err_deg REAL,
        trans_err REAL,
        camera_lock_score REAL NOT NULL,
        passed INTEGER NOT NULL,
        pose_status TEXT NOT NULL DEFAULT '',
        detail TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE INDEX scores_render ON scores(render_id);
    CREATE TABLE llm_calls (
        id TEXT PRIMARY KEY,
        project_id TEXT REFERENCES projects(id) ON DELETE CASCADE,
        scene_id TEXT,
        purpose TEXT NOT NULL,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        prompt_version TEXT NOT NULL,
        prompt_hash TEXT NOT NULL,
        attempt INTEGER NOT NULL,
        output TEXT NOT NULL,
        errors TEXT NOT NULL,
        input_tokens INTEGER NOT NULL,
        output_tokens INTEGER NOT NULL,
        latency_ms REAL NOT NULL,
        validation_ok INTEGER NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE INDEX llm_calls_project ON llm_calls(project_id);
    """,
    # 2: P6 — generated/uploaded assets (content-addressed, shared cache), identity reference images,
    #    stitched sequences (FR-AST-05..07, FR-VID-11, FR-VID-13)
    """
    CREATE TABLE assets (
        id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        project_id TEXT,
        name TEXT NOT NULL,
        category TEXT NOT NULL,
        license TEXT NOT NULL,
        author TEXT NOT NULL,
        source_url TEXT NOT NULL,
        content_hash TEXT NOT NULL,
        cache_key TEXT,
        glb_path TEXT NOT NULL,
        bytes INTEGER NOT NULL,
        dimensions TEXT NOT NULL,
        meta TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE INDEX assets_cache ON assets(cache_key);
    CREATE TABLE reference_images (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        path TEXT NOT NULL,
        sha256 TEXT NOT NULL,
        width INTEGER NOT NULL,
        height INTEGER NOT NULL,
        format TEXT NOT NULL,
        bytes INTEGER NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE INDEX reference_images_project ON reference_images(project_id);
    CREATE TABLE sequences (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        lock_id TEXT NOT NULL,
        job_id TEXT,
        shots TEXT NOT NULL,
        video_path TEXT NOT NULL,
        duration_s REAL NOT NULL,
        fps REAL NOT NULL,
        frames INTEGER NOT NULL,
        resolution TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE INDEX sequences_lock ON sequences(lock_id);
    """,
]


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None, timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=10000")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._migrate()

    def _migrate(self) -> None:
        with self._lock:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY "
                "KEY, applied_at TEXT NOT NULL)"
            )
            row = self._conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()
            current = int(row["v"] or 0)
            for idx, script in enumerate(MIGRATIONS, start=1):
                if idx <= current:
                    continue
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    for stmt in (s.strip() for s in script.split(";")):
                        if stmt:
                            self._conn.execute(stmt)
                    self._conn.execute(
                        "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?)", (idx, utc_now())
                    )
                    self._conn.execute("COMMIT")
                except BaseException:
                    self._conn.execute("ROLLBACK")
                    raise

    @property
    def schema_version(self) -> int:
        row = self.one("SELECT MAX(version) AS v FROM schema_migrations")
        return int(row["v"]) if row else 0

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._conn.in_transaction:
                yield self._conn
                return
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        with self._lock:
            cur = self._conn.execute(sql, tuple(params))
            return cur.rowcount

    def all(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, tuple(params)).fetchall())

    def one(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
        with self._lock:
            row: sqlite3.Row | None = self._conn.execute(sql, tuple(params)).fetchone()
            return row

    def close(self) -> None:
        with self._lock:
            self._conn.close()
