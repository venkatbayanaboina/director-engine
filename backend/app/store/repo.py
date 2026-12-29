"""Typed repository over SQLite + workspace files (docs/02 §6).

Scene versions are append-only; each version's scene JSON is stored in the database and written to
`scenes/{scene_id}/versions/{version}.json`. Locks are immutable snapshots. Deleting a project deletes
its rows (FK cascade) and its directory.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.ids import new_id
from app.scene.hashing import scene_hash
from app.schemas.migrate import migrate_scene
from app.schemas.report import ValidationReport
from app.schemas.scene import SceneGraph
from app.store.db import Database, utc_now
from app.store.files import Workspace

JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]
TERMINAL: frozenset[str] = frozenset({"succeeded", "failed", "cancelled"})
SERVER_RESTARTED = "server_restarted"


class NotFound(LookupError):
    def __init__(self, kind: str, ident: str) -> None:
        super().__init__(f"{kind} '{ident}' not found")
        self.kind = kind
        self.ident = ident


class VersionConflict(Exception):
    def __init__(self, scene_id: str, base_version: int | None, latest: int) -> None:
        super().__init__(f"scene {scene_id} is at version {latest}, not {base_version}")
        self.scene_id = scene_id
        self.base_version = base_version
        self.latest = latest


# ---------------------------------------------------------------- records
class ProjectRec(BaseModel):
    id: str
    name: str
    created_at: str
    updated_at: str


class SceneRec(BaseModel):
    id: str
    project_id: str
    title: str
    current_version: int
    created_at: str
    updated_at: str


class VersionInfo(BaseModel):
    scene_id: str
    version: int
    schema_version: str
    parent_version: int | None
    source: str
    summary: str
    scene_hash: str
    path: str
    created_at: str


class VersionRec(VersionInfo):
    scene: SceneGraph
    validation_report: ValidationReport
    ops: list[dict[str, Any]] | None = None


class LockRec(BaseModel):
    id: str
    project_id: str
    scene_id: str
    version: int
    scene_hash: str
    scene: SceneGraph
    created_at: str


class JobRec(BaseModel):
    id: str
    project_id: str | None
    type: str
    status: JobStatus
    progress: float = 0.0
    stage: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    attempts: int = 0
    retry_of: str | None = None
    gpu_type: str | None = None
    gpu_seconds: float = 0.0
    cost_estimate: float = 0.0
    cold_start_s: float = 0.0
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None


class PassSetRec(BaseModel):
    id: str
    project_id: str
    lock_id: str
    shot_id: str
    input_hash: str
    passes: list[str]
    frame_count: int
    fps: int
    resolution: list[int]
    dir_path: str
    camera_path: str
    preview_path: str | None = None
    zip_path: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class RenderRec(BaseModel):
    id: str
    project_id: str
    lock_id: str
    shot_id: str
    job_id: str | None
    pass_set_id: str | None
    backend: str
    model_versions: dict[str, str]
    tier: str
    seed: int
    prompt: str
    template_version: str
    input_hash: str | None
    frames: int
    fps: int
    resolution: list[int]
    params: dict[str, Any]
    video_path: str
    side_by_side_path: str | None
    gpu: dict[str, Any]
    attempts: list[dict[str, Any]]
    created_at: str


class ScoreRec(BaseModel):
    id: str
    render_id: str
    formula_version: str
    edge_f1: float | None
    depth_absrel: float | None
    rot_err_deg: float | None
    trans_err: float | None
    camera_lock_score: float
    passed: bool
    pose_status: str
    detail: dict[str, Any]
    created_at: str


class LLMCallRec(BaseModel):
    id: str
    project_id: str | None
    scene_id: str | None
    purpose: str
    provider: str
    model: str
    prompt_version: str
    prompt_hash: str
    attempt: int
    output: str
    errors: list[str]
    input_tokens: int
    output_tokens: int
    latency_ms: float
    validation_ok: bool
    created_at: str


class AssetRec(BaseModel):
    """A generated or uploaded asset (library assets live in assets_library/index.json)."""

    id: str
    kind: Literal["generated", "upload"]
    project_id: str | None = None
    name: str
    category: str
    license: str
    author: str
    source_url: str
    content_hash: str
    cache_key: str | None = None
    glb_path: str  # workspace-relative
    bytes: int
    dimensions: list[float]  # native bounding-box size [w, h, d]
    meta: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class ReferenceImageRec(BaseModel):
    id: str
    project_id: str
    path: str  # workspace-relative
    sha256: str
    width: int
    height: int
    format: str
    bytes: int
    created_at: str


class SequenceRec(BaseModel):
    id: str
    project_id: str
    lock_id: str
    job_id: str | None
    shots: list[dict[str, Any]]  # [{shot_id, render_id, duration_s, frames, source_fps}]
    video_path: str
    duration_s: float
    fps: float
    frames: int
    resolution: list[int]
    created_at: str


def _j(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _l(text: str | None) -> Any:
    return None if text is None else json.loads(text)


def load_scene(text: str) -> SceneGraph:
    """Stored scene JSON -> SceneGraph (migrated on read, NFR-MNT-03)."""
    return SceneGraph.model_validate(migrate_scene(json.loads(text)))


def _page(items: list[Any], limit: int, key: str) -> tuple[list[Any], str | None]:
    if len(items) > limit:
        items = items[:limit]
        return items, str(getattr(items[-1], key))
    return items, None


class Store:
    def __init__(self, db: Database, ws: Workspace) -> None:
        self.db = db
        self.ws = ws

    # ------------------------------------------------------------ projects
    def create_project(self, name: str) -> ProjectRec:
        now = utc_now()
        rec = ProjectRec(id=new_id("prj"), name=name, created_at=now, updated_at=now)
        self.db.execute(
            "INSERT INTO projects(id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (rec.id, rec.name, rec.created_at, rec.updated_at),
        )
        self.ws.project_dir(rec.id).mkdir(parents=True, exist_ok=True)
        return rec

    def get_project(self, project_id: str) -> ProjectRec:
        row = self.db.one("SELECT * FROM projects WHERE id = ?", (project_id,))
        if row is None:
            raise NotFound("project", project_id)
        return ProjectRec(**dict(row))

    def list_projects(
        self, limit: int = 50, cursor: str | None = None
    ) -> tuple[list[ProjectRec], str | None]:
        rows = self.db.all(
            "SELECT * FROM projects WHERE (? IS NULL OR id < ?) ORDER BY id DESC LIMIT ?",
            (cursor, cursor, limit + 1),
        )
        return _page([ProjectRec(**dict(r)) for r in rows], limit, "id")

    def rename_project(self, project_id: str, name: str) -> ProjectRec:
        n = self.db.execute(
            "UPDATE projects SET name = ?, updated_at = ? WHERE id = ?", (name, utc_now(), project_id)
        )
        if n == 0:
            raise NotFound("project", project_id)
        return self.get_project(project_id)

    def delete_project(self, project_id: str) -> None:
        self.get_project(project_id)
        with self.db.tx() as c:
            render_ids = [
                r["id"] for r in c.execute("SELECT id FROM renders WHERE project_id = ?", (project_id,))
            ]
            for rid in render_ids:
                c.execute("DELETE FROM scores WHERE render_id = ?", (rid,))
            scene_ids = [
                r["id"] for r in c.execute("SELECT id FROM scenes WHERE project_id = ?", (project_id,))
            ]
            for sid in scene_ids:
                c.execute("DELETE FROM scene_versions WHERE scene_id = ?", (sid,))
            for table in (
                "renders",
                "pass_sets",
                "locks",
                "jobs",
                "llm_calls",
                "reference_images",
                "sequences",
                "scenes",
            ):
                c.execute(f"DELETE FROM {table} WHERE project_id = ?", (project_id,))
            c.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        self.ws.remove_tree(self.ws.project_dir(project_id))

    # ------------------------------------------------------------ scenes
    def _version_row(
        self,
        c: sqlite3.Connection,
        project_id: str,
        scene: SceneGraph,
        version: int,
        parent: int | None,
        source: str,
        report: ValidationReport,
        ops: list[dict[str, Any]] | None,
        summary: str,
    ) -> VersionInfo:
        path = self.ws.version_path(project_id, scene.scene_id, version)
        data = scene.model_dump(mode="json")
        info = VersionInfo(
            scene_id=scene.scene_id,
            version=version,
            schema_version=scene.schema_version,
            parent_version=parent,
            source=source,
            summary=summary[:500],
            scene_hash=scene_hash(scene),
            path=self.ws.rel(path),
            created_at=utc_now(),
        )
        c.execute(
            "INSERT INTO scene_versions(scene_id, version, scene_json, "
            "schema_version, parent_version, source, "
            "validation_report, ops, summary, scene_hash, path, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                info.scene_id,
                version,
                _j(data),
                info.schema_version,
                parent,
                source,
                _j(report.model_dump(mode="json")),
                None if ops is None else _j(ops),
                info.summary,
                info.scene_hash,
                info.path,
                info.created_at,
            ),
        )
        self.ws.write_json(path, data)
        return info

    def create_scene(
        self, project_id: str, scene: SceneGraph, report: ValidationReport, *, source: str, summary: str
    ) -> tuple[SceneRec, VersionInfo]:
        self.get_project(project_id)
        now = utc_now()
        with self.db.tx() as c:
            c.execute(
                "INSERT INTO scenes(id, project_id, title, current_version, created_at, updated_at) "
                "VALUES (?, ?, ?, 1, ?, ?)",
                (scene.scene_id, project_id, scene.title, now, now),
            )
            info = self._version_row(c, project_id, scene, 1, None, source, report, None, summary)
            c.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (now, project_id))
        return self.get_scene(scene.scene_id), info

    def append_version(
        self,
        scene_id: str,
        scene: SceneGraph,
        report: ValidationReport,
        *,
        base_version: int | None,
        source: str,
        summary: str,
        ops: list[dict[str, Any]] | None = None,
    ) -> VersionInfo:
        """Append version N+1. Raises VersionConflict when `base_version` is not the latest."""
        with self.db.tx() as c:
            row = c.execute("SELECT * FROM scenes WHERE id = ?", (scene_id,)).fetchone()
            if row is None:
                raise NotFound("scene", scene_id)
            latest = int(row["current_version"])
            if base_version is not None and base_version != latest:
                raise VersionConflict(scene_id, base_version, latest)
            if scene.scene_id != scene_id:
                scene = scene.model_copy(update={"scene_id": scene_id})
            info = self._version_row(
                c, row["project_id"], scene, latest + 1, latest, source, report, ops, summary
            )
            now = utc_now()
            c.execute(
                "UPDATE scenes SET current_version = ?, title = ?, updated_at = ? WHERE id = ?",
                (latest + 1, scene.title, now, scene_id),
            )
            c.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (now, row["project_id"]))
        return info

    def get_scene(self, scene_id: str) -> SceneRec:
        row = self.db.one("SELECT * FROM scenes WHERE id = ?", (scene_id,))
        if row is None:
            raise NotFound("scene", scene_id)
        return SceneRec(**dict(row))

    def list_scenes(self, project_id: str) -> list[SceneRec]:
        rows = self.db.all("SELECT * FROM scenes WHERE project_id = ? ORDER BY id DESC", (project_id,))
        return [SceneRec(**dict(r)) for r in rows]

    def get_version(self, scene_id: str, version: int | None = None) -> VersionRec:
        scene = self.get_scene(scene_id)
        v = scene.current_version if version is None else version
        row = self.db.one("SELECT * FROM scene_versions WHERE scene_id = ? AND version = ?", (scene_id, v))
        if row is None:
            raise NotFound("version", f"{scene_id}@{v}")
        d = dict(row)
        return VersionRec(
            scene_id=d["scene_id"],
            version=d["version"],
            schema_version=d["schema_version"],
            parent_version=d["parent_version"],
            source=d["source"],
            summary=d["summary"],
            scene_hash=d["scene_hash"],
            path=d["path"],
            created_at=d["created_at"],
            scene=load_scene(d["scene_json"]),
            validation_report=ValidationReport.model_validate_json(d["validation_report"]),
            ops=_l(d["ops"]),
        )

    def list_versions(
        self, scene_id: str, limit: int = 200, cursor: str | None = None
    ) -> tuple[list[VersionInfo], str | None]:
        self.get_scene(scene_id)
        after = int(cursor) if cursor else 0
        rows = self.db.all(
            "SELECT scene_id, version, schema_version, parent_version, source, "
            "summary, scene_hash, path, created_at "
            "FROM scene_versions WHERE scene_id = ? AND version > ? ORDER BY version LIMIT ?",
            (scene_id, after, limit + 1),
        )
        return _page([VersionInfo(**dict(r)) for r in rows], limit, "version")

    def delete_scene(self, scene_id: str) -> None:
        scene = self.get_scene(scene_id)
        with self.db.tx() as c:
            c.execute("DELETE FROM scene_versions WHERE scene_id = ?", (scene_id,))
            c.execute("DELETE FROM scenes WHERE id = ?", (scene_id,))
        self.ws.remove_tree(self.ws.scene_dir(scene.project_id, scene_id))

    # ------------------------------------------------------------ locks
    def create_lock(self, scene_id: str, version: int | None) -> LockRec:
        v = self.get_version(scene_id, version)
        scene = self.get_scene(scene_id)
        rec = LockRec(
            id=new_id("lck"),
            project_id=scene.project_id,
            scene_id=scene_id,
            version=v.version,
            scene_hash=scene_hash(v.scene),
            scene=v.scene,
            created_at=utc_now(),
        )
        data = rec.scene.model_dump(mode="json")
        self.db.execute(
            "INSERT INTO locks(id, project_id, scene_id, version, scene_hash, scene_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (rec.id, rec.project_id, scene_id, rec.version, rec.scene_hash, _j(data), rec.created_at),
        )
        self.ws.write_json(self.ws.join(self.ws.lock_dir(rec.project_id, rec.id), "scene.json"), data)
        return rec

    def _lock(self, row: sqlite3.Row) -> LockRec:
        d = dict(row)
        return LockRec(
            id=d["id"],
            project_id=d["project_id"],
            scene_id=d["scene_id"],
            version=d["version"],
            scene_hash=d["scene_hash"],
            scene=load_scene(d["scene_json"]),
            created_at=d["created_at"],
        )

    def get_lock(self, lock_id: str) -> LockRec:
        row = self.db.one("SELECT * FROM locks WHERE id = ?", (lock_id,))
        if row is None:
            raise NotFound("lock", lock_id)
        return self._lock(row)

    def list_locks(self, scene_id: str) -> list[LockRec]:
        rows = self.db.all("SELECT * FROM locks WHERE scene_id = ? ORDER BY id DESC", (scene_id,))
        return [self._lock(r) for r in rows]

    # ------------------------------------------------------------ jobs
    def _job(self, row: sqlite3.Row) -> JobRec:
        d = dict(row)
        for k in ("params", "result", "error"):
            d[k] = _l(d[k])
        return JobRec(**d)

    def create_job(
        self,
        job_type: str,
        params: dict[str, Any],
        *,
        project_id: str | None,
        retry_of: str | None = None,
        status: JobStatus = "queued",
    ) -> JobRec:
        rec = JobRec(
            id=new_id("job"),
            project_id=project_id,
            type=job_type,
            status=status,
            params=params,
            retry_of=retry_of,
            created_at=utc_now(),
        )
        self.db.execute(
            "INSERT INTO jobs(id, project_id, type, status, progress, stage, params, retry_of, created_at) "
            "VALUES (?, ?, ?, ?, 0, '', ?, ?, ?)",
            (rec.id, project_id, job_type, status, _j(params), retry_of, rec.created_at),
        )
        return rec

    def get_job(self, job_id: str) -> JobRec:
        row = self.db.one("SELECT * FROM jobs WHERE id = ?", (job_id,))
        if row is None:
            raise NotFound("job", job_id)
        return self._job(row)

    def list_jobs(
        self, project_id: str, status: str | None = None, limit: int = 50, cursor: str | None = None
    ) -> tuple[list[JobRec], str | None]:
        rows = self.db.all(
            "SELECT * FROM jobs WHERE project_id = ? AND (? IS NULL OR status = ?) AND (? IS NULL OR id < ?) "
            "ORDER BY id DESC LIMIT ?",
            (project_id, status, status, cursor, cursor, limit + 1),
        )
        return _page([self._job(r) for r in rows], limit, "id")

    _JOB_FIELDS = frozenset(
        {
            "status",
            "progress",
            "stage",
            "result",
            "error",
            "attempts",
            "gpu_type",
            "gpu_seconds",
            "cost_estimate",
            "cold_start_s",
            "started_at",
            "finished_at",
        }
    )

    def update_job(self, job_id: str, **fields: Any) -> None:
        bad = set(fields) - self._JOB_FIELDS
        if bad:
            raise ValueError(f"unknown job fields {sorted(bad)}")
        cols = ", ".join(f"{k} = ?" for k in fields)
        values = [_j(v) if k in ("result", "error") and v is not None else v for k, v in fields.items()]
        self.db.execute(f"UPDATE jobs SET {cols} WHERE id = ?", (*values, job_id))

    def fail_interrupted_jobs(self) -> int:
        """Server start: jobs left queued/running by a previous process are marked failed."""
        err = {
            "code": SERVER_RESTARTED,
            "message": "The server restarted while this job was queued or running. "
            "Retry the job to run it again.",
            "details": [],
        }
        return self.db.execute(
            "UPDATE jobs SET status = 'failed', error = ?, finished_at = ? WHERE "
            "status IN ('queued', 'running')",
            (_j(err), utc_now()),
        )

    # ------------------------------------------------------------ pass sets
    def _pass_set(self, row: sqlite3.Row) -> PassSetRec:
        d = dict(row)
        for k in ("passes", "resolution", "meta"):
            d[k] = _l(d[k])
        return PassSetRec(**d)

    def find_pass_set(self, input_hash: str) -> PassSetRec | None:
        rows = self.db.all("SELECT * FROM pass_sets WHERE input_hash = ? ORDER BY id DESC", (input_hash,))
        for row in rows:
            rec = self._pass_set(row)
            if (self.ws.root / rec.camera_path).is_file():
                return rec
        return None

    def get_pass_set(self, pass_set_id: str) -> PassSetRec:
        row = self.db.one("SELECT * FROM pass_sets WHERE id = ?", (pass_set_id,))
        if row is None:
            raise NotFound("pass set", pass_set_id)
        return self._pass_set(row)

    def insert_pass_set(self, rec: PassSetRec) -> PassSetRec:
        """Insert; a previous pass set stored in the same directory is superseded (its row removed)."""
        with self.db.tx() as c:
            c.execute("DELETE FROM pass_sets WHERE dir_path = ?", (rec.dir_path,))
            c.execute(
                "INSERT INTO pass_sets(id, project_id, lock_id, shot_id, input_hash, "
                "passes, frame_count, fps, "
                "resolution, dir_path, camera_path, preview_path, zip_path, meta, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    rec.id,
                    rec.project_id,
                    rec.lock_id,
                    rec.shot_id,
                    rec.input_hash,
                    _j(rec.passes),
                    rec.frame_count,
                    rec.fps,
                    _j(rec.resolution),
                    rec.dir_path,
                    rec.camera_path,
                    rec.preview_path,
                    rec.zip_path,
                    _j(rec.meta),
                    rec.created_at,
                ),
            )
        return rec

    def set_pass_set_zip(self, pass_set_id: str, zip_path: str) -> None:
        self.db.execute("UPDATE pass_sets SET zip_path = ? WHERE id = ?", (zip_path, pass_set_id))

    # ------------------------------------------------------------ renders and scores
    def _render(self, row: sqlite3.Row) -> RenderRec:
        d = dict(row)
        for k in ("model_versions", "resolution", "params", "gpu", "attempts"):
            d[k] = _l(d[k])
        return RenderRec(**d)

    def insert_render(self, rec: RenderRec, score: ScoreRec | None) -> None:
        with self.db.tx() as c:
            c.execute(
                "INSERT INTO renders(id, project_id, lock_id, shot_id, job_id, "
                "pass_set_id, backend, model_versions, "
                "tier, seed, prompt, template_version, input_hash, frames, fps, "
                "resolution, params, video_path, "
                "side_by_side_path, gpu, attempts, created_at) VALUES "
                "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    rec.id,
                    rec.project_id,
                    rec.lock_id,
                    rec.shot_id,
                    rec.job_id,
                    rec.pass_set_id,
                    rec.backend,
                    _j(rec.model_versions),
                    rec.tier,
                    rec.seed,
                    rec.prompt,
                    rec.template_version,
                    rec.input_hash,
                    rec.frames,
                    rec.fps,
                    _j(rec.resolution),
                    _j(rec.params),
                    rec.video_path,
                    rec.side_by_side_path,
                    _j(rec.gpu),
                    _j(rec.attempts),
                    rec.created_at,
                ),
            )
            if score is not None:
                self.insert_score(score)

    def get_render(self, render_id: str) -> RenderRec:
        row = self.db.one("SELECT * FROM renders WHERE id = ?", (render_id,))
        if row is None:
            raise NotFound("render", render_id)
        return self._render(row)

    def update_render_params(self, render_id: str, params: dict[str, Any]) -> None:
        """Replace a render's `params` (used to attach upscaled variants; the render itself is immutable)."""
        n = self.db.execute("UPDATE renders SET params = ? WHERE id = ?", (_j(params), render_id))
        if n == 0:
            raise NotFound("render", render_id)

    def list_renders(self, lock_id: str) -> list[RenderRec]:
        rows = self.db.all("SELECT * FROM renders WHERE lock_id = ? ORDER BY id DESC", (lock_id,))
        return [self._render(r) for r in rows]

    def insert_score(self, rec: ScoreRec) -> None:
        self.db.execute(
            "INSERT INTO scores(id, render_id, formula_version, edge_f1, "
            "depth_absrel, rot_err_deg, trans_err, "
            "camera_lock_score, passed, pose_status, detail, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                rec.id,
                rec.render_id,
                rec.formula_version,
                rec.edge_f1,
                rec.depth_absrel,
                rec.rot_err_deg,
                rec.trans_err,
                rec.camera_lock_score,
                int(rec.passed),
                rec.pose_status,
                _j(rec.detail),
                rec.created_at,
            ),
        )

    def latest_score(self, render_id: str) -> ScoreRec | None:
        row = self.db.one("SELECT * FROM scores WHERE render_id = ? ORDER BY id DESC LIMIT 1", (render_id,))
        if row is None:
            return None
        d = dict(row)
        d["detail"] = _l(d["detail"])
        d["passed"] = bool(d["passed"])
        return ScoreRec(**d)

    # ------------------------------------------------------------ LLM call log (FR-SCN-06)
    def insert_llm_call(self, rec: LLMCallRec) -> None:
        self.db.execute(
            "INSERT INTO llm_calls(id, project_id, scene_id, purpose, provider, "
            "model, prompt_version, prompt_hash, "
            "attempt, output, errors, input_tokens, output_tokens, latency_ms, validation_ok, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                rec.id,
                rec.project_id,
                rec.scene_id,
                rec.purpose,
                rec.provider,
                rec.model,
                rec.prompt_version,
                rec.prompt_hash,
                rec.attempt,
                rec.output,
                _j(rec.errors),
                rec.input_tokens,
                rec.output_tokens,
                rec.latency_ms,
                int(rec.validation_ok),
                rec.created_at,
            ),
        )

    def list_llm_calls(
        self, project_id: str, limit: int = 50, cursor: str | None = None
    ) -> tuple[list[LLMCallRec], str | None]:
        rows = self.db.all(
            "SELECT * FROM llm_calls WHERE project_id = ? AND (? IS NULL OR id < ?) ORDER BY id DESC LIMIT ?",
            (project_id, cursor, cursor, limit + 1),
        )
        out = []
        for r in rows:
            d = dict(r)
            d["errors"] = _l(d["errors"])
            d["validation_ok"] = bool(d["validation_ok"])
            out.append(LLMCallRec(**d))
        return _page(out, limit, "id")

    # ------------------------------------------------------------ assets (P6)
    def _asset(self, row: sqlite3.Row) -> AssetRec:
        d = dict(row)
        d["dimensions"] = _l(d["dimensions"])
        d["meta"] = _l(d["meta"])
        return AssetRec(**d)

    def insert_asset(self, rec: AssetRec) -> AssetRec:
        """Insert (or keep the existing row with the same id: assets are content-addressed)."""
        self.db.execute(
            "INSERT OR IGNORE INTO assets(id, kind, project_id, name, category, license, author, source_url, "
            "content_hash, cache_key, glb_path, bytes, dimensions, meta, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                rec.id,
                rec.kind,
                rec.project_id,
                rec.name,
                rec.category,
                rec.license,
                rec.author,
                rec.source_url,
                rec.content_hash,
                rec.cache_key,
                rec.glb_path,
                rec.bytes,
                _j(rec.dimensions),
                _j(rec.meta),
                rec.created_at,
            ),
        )
        return self.get_asset(rec.id)

    def get_asset(self, asset_id: str) -> AssetRec:
        row = self.db.one("SELECT * FROM assets WHERE id = ?", (asset_id,))
        if row is None:
            raise NotFound("asset", asset_id)
        return self._asset(row)

    def find_asset(self, asset_id: str) -> AssetRec | None:
        row = self.db.one("SELECT * FROM assets WHERE id = ?", (asset_id,))
        return None if row is None else self._asset(row)

    def find_asset_by_cache_key(self, cache_key: str) -> AssetRec | None:
        rows = self.db.all("SELECT * FROM assets WHERE cache_key = ? ORDER BY created_at", (cache_key,))
        for row in rows:
            rec = self._asset(row)
            if (self.ws.root / rec.glb_path).is_file():
                return rec
        return None

    def list_assets(self, kind: str | None = None, category: str | None = None) -> list[AssetRec]:
        rows = self.db.all(
            "SELECT * FROM assets WHERE (? IS NULL OR kind = ?) AND (? IS NULL OR category = ?) "
            "ORDER BY created_at DESC, id",
            (kind, kind, category, category),
        )
        return [self._asset(r) for r in rows]

    # ------------------------------------------------------------ identity reference images (P6)
    def insert_reference_image(self, rec: ReferenceImageRec) -> ReferenceImageRec:
        self.db.execute(
            "INSERT INTO reference_images(id, project_id, path, sha256, width, height, format, bytes, "
            "created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                rec.id,
                rec.project_id,
                rec.path,
                rec.sha256,
                rec.width,
                rec.height,
                rec.format,
                rec.bytes,
                rec.created_at,
            ),
        )
        return rec

    def get_reference_image(self, image_id: str) -> ReferenceImageRec:
        row = self.db.one("SELECT * FROM reference_images WHERE id = ?", (image_id,))
        if row is None:
            raise NotFound("reference image", image_id)
        return ReferenceImageRec(**dict(row))

    def list_reference_images(self, project_id: str) -> list[ReferenceImageRec]:
        rows = self.db.all(
            "SELECT * FROM reference_images WHERE project_id = ? ORDER BY id DESC", (project_id,)
        )
        return [ReferenceImageRec(**dict(r)) for r in rows]

    # ------------------------------------------------------------ sequences (P6)
    def insert_sequence(self, rec: SequenceRec) -> SequenceRec:
        self.db.execute(
            "INSERT INTO sequences(id, project_id, lock_id, job_id, shots, video_path, duration_s, fps, "
            "frames, resolution, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                rec.id,
                rec.project_id,
                rec.lock_id,
                rec.job_id,
                _j(rec.shots),
                rec.video_path,
                rec.duration_s,
                rec.fps,
                rec.frames,
                _j(rec.resolution),
                rec.created_at,
            ),
        )
        return rec

    def _sequence(self, row: sqlite3.Row) -> SequenceRec:
        d = dict(row)
        d["shots"] = _l(d["shots"])
        d["resolution"] = _l(d["resolution"])
        return SequenceRec(**d)

    def get_sequence(self, sequence_id: str) -> SequenceRec:
        row = self.db.one("SELECT * FROM sequences WHERE id = ?", (sequence_id,))
        if row is None:
            raise NotFound("sequence", sequence_id)
        return self._sequence(row)

    def list_sequences(self, lock_id: str) -> list[SequenceRec]:
        rows = self.db.all("SELECT * FROM sequences WHERE lock_id = ? ORDER BY id DESC", (lock_id,))
        return [self._sequence(r) for r in rows]
