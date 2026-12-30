"""Request bodies and response serializers for API v1 (docs/06)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.jobs.handlers import camera_lock_block
from app.schemas.scene import MAX_SHOTS, Preset
from app.store.files import Workspace
from app.store.repo import JobRec, LockRec, ProjectRec, RenderRec, SceneRec, ScoreRec, VersionInfo

PassName = Literal["depth", "normal", "edge", "clay", "seg"]
ControlName = Literal["depth", "edge"]


def _all_passes() -> list[PassName]:
    return ["depth", "normal", "edge", "clay"]


def _depth_only() -> list[ControlName]:
    return ["depth"]


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectBody(_Body):
    name: str = Field(min_length=1, max_length=200)

    @field_validator("name")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("name must not be blank")
        return v


class GenerateOptions(_Body):
    llm_provider: str | None = Field(default=None, max_length=64)


class GenerateBody(_Body):
    prompt: str = Field(min_length=1, max_length=2000)
    style: str | None = Field(default=None, max_length=200)
    camera_preset: Preset | None = None
    options: GenerateOptions = Field(default_factory=GenerateOptions)

    @field_validator("prompt")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("prompt must not be blank")
        return v


class PatchBody(_Body):
    base_version: int = Field(ge=1)
    ops: list[dict[str, Any]] = Field(min_length=1, max_length=200)


class ChatEditBody(_Body):
    base_version: int = Field(ge=1)
    instruction: str = Field(min_length=1, max_length=2000)


class ValidateBody(_Body):
    scene: dict[str, Any]


class RevertBody(_Body):
    to_version: int = Field(ge=1)
    base_version: int | None = Field(default=None, ge=1)


class PresetBody(_Body):
    preset: Preset
    preset_params: dict[str, float] | None = None
    base_version: int | None = Field(default=None, ge=1)


class LockBody(_Body):
    version: int | None = Field(default=None, ge=1)


class PassesBody(_Body):
    passes: list[PassName] = Field(default_factory=_all_passes, min_length=1)
    resolution: tuple[int, int] | None = None
    preview_mp4: bool = True
    frame_step: int = Field(default=1, ge=1, le=12)

    @field_validator("resolution")
    @classmethod
    def _res(cls, v: tuple[int, int] | None) -> tuple[int, int] | None:
        if v is not None and not all(64 <= x <= 4096 for x in v):
            raise ValueError("resolution must be [width, height] with each value between 64 and 4096")
        return v


class AutoRetry(_Body):
    enabled: bool = True
    max_retries: int = Field(default=2, ge=0, le=5)


class FirstFrameAnchor(_Body):
    """FR-VID-10: generate a styled first frame from the clay/depth passes and start the video from it."""

    enabled: bool = False
    model: str = Field(default="qwen_image_controlnet", min_length=1, max_length=80)


class UpscaleOptions(_Body):
    """ADR-018: upscale the scored take to 1080p / 1440p / 4K as the last render stage."""

    target: Literal["1080p", "1440p", "2160p"] = "2160p"
    model: str = Field(default="seedvr2_3b", min_length=1, max_length=40)
    only_if_passed: bool = True  # skip takes that failed Camera Lock (no GPU spent on rejects)


class UpscaleBody(_Body):
    """`POST /renders/{id}/upscale`: upscale an existing render (cached per target + model)."""

    target: Literal["1080p", "1440p", "2160p"] = "2160p"
    model: str = Field(default="seedvr2_3b", min_length=1, max_length=40)


class RenderBody(_Body):
    backend: str = Field(default="fake_local", min_length=1, max_length=64)
    tier: Literal["draft", "standard", "high"] = "standard"
    controls: list[ControlName] = Field(default_factory=_depth_only, min_length=1, max_length=2)
    # Q2: how hard the depth control holds (strict = 1.0 every step; balanced = 0.5 then 0.2;
    # loose = 0.35 then 0.1). conditioning_scale is an expert override of the start strength.
    control_profile: Literal["strict", "balanced", "loose"] = "balanced"
    conditioning_scale: float | None = Field(default=None, ge=0.0, le=2.0)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 2)
    shot_prompt_override: str | None = Field(default=None, max_length=1000)
    auto_retry: AutoRetry = Field(default_factory=AutoRetry)
    side_by_side: bool = True
    first_frame_anchor: FirstFrameAnchor | None = None
    upscale: UpscaleOptions | None = None
    # Q6: start from the shot's picked look (kept as frame 0) when it has one and the backend can.
    # A first-frame anchor, when enabled, wins over the look.
    use_look: bool = True


class LookDraftsBody(_Body):
    """Q6: render only the first frame of a shot, once per seed, to pick the look before a render."""

    backend: str = Field(default="fake_local", min_length=1, max_length=64)
    tier: Literal["draft", "standard", "high"] = "draft"
    controls: list[ControlName] = Field(default_factory=_depth_only, min_length=1, max_length=2)
    control_profile: Literal["strict", "balanced", "loose"] = "balanced"
    conditioning_scale: float | None = Field(default=None, ge=0.0, le=2.0)
    count: int = Field(default=4, ge=1, le=8)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 10)  # first seed; drafts use seed, seed+1, …
    shot_prompt_override: str | None = Field(default=None, max_length=1000)


class LookPickBody(_Body):
    draft_set_id: str = Field(min_length=1, max_length=64)
    seed: int = Field(ge=0, le=2**31 - 1)


class SequenceBody(_Body):
    """FR-VID-13: stitch shot renders of one lock into a sequence (timeline order = shot `order`)."""

    shot_ids: list[str] = Field(min_length=1, max_length=MAX_SHOTS)
    render_ids: dict[str, str] | None = None  # shot id -> render id; default: latest passed render


class RerenderBody(_Body):
    """FR-VID-12: compare a new lock with an earlier one and re-render only shots whose inputs changed."""

    base_lock_id: str = Field(min_length=1, max_length=64)
    render: RenderBody | None = None  # when given, start render jobs for the changed shots


class AssetGenerateBody(_Body):
    """FR-AST-05/06: generate a hero asset fitted to the object's bounding box."""

    object_name: str = Field(min_length=1, max_length=120)
    category: str = Field(min_length=1, max_length=64)
    dimensions: list[float] = Field(min_length=3, max_length=3)
    image_ref: str | None = Field(default=None, max_length=64)  # a reference image id of the project
    scene_id: str | None = Field(default=None, max_length=64)
    object_id: str | None = Field(default=None, max_length=64)
    generator: Literal["procedural", "triposg"] | None = None

    @field_validator("dimensions")
    @classmethod
    def _dims(cls, v: list[float]) -> list[float]:
        if not all(0.01 <= d <= 200.0 for d in v):
            raise ValueError("dimensions must be three sizes in meters between 0.01 and 200")
        return v


# ---------------------------------------------------------------- serializers
def project_json(p: ProjectRec, scenes: list[SceneRec] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"id": p.id, "name": p.name, "created_at": p.created_at, "updated_at": p.updated_at}
    if scenes is not None:
        out["scenes"] = [scene_summary(s) for s in scenes]
    return out


def scene_summary(s: SceneRec) -> dict[str, Any]:
    return {
        "scene_id": s.id,
        "project_id": s.project_id,
        "title": s.title,
        "current_version": s.current_version,
        "created_at": s.created_at,
        "updated_at": s.updated_at,
    }


def version_json(v: VersionInfo) -> dict[str, Any]:
    return {
        "version": v.version,
        "source": v.source,
        "parent_version": v.parent_version,
        "created_at": v.created_at,
        "summary": v.summary,
        "schema_version": v.schema_version,
        "scene_hash": v.scene_hash,
    }


def lock_json(lock: LockRec, *, with_scene: bool) -> dict[str, Any]:
    out: dict[str, Any] = {
        "lock_id": lock.id,
        "project_id": lock.project_id,
        "scene_id": lock.scene_id,
        "version": lock.version,
        "scene_hash": lock.scene_hash,
        "shot_ids": [s.id for s in lock.scene.shots],
        "created_at": lock.created_at,
    }
    if with_scene:
        out["scene"] = lock.scene.model_dump(mode="json")
    return out


def job_json(j: JobRec) -> dict[str, Any]:
    return {
        "id": j.id,
        "type": j.type,
        "status": j.status,
        "progress": j.progress,
        "stage": j.stage,
        "created_at": j.created_at,
        "started_at": j.started_at,
        "finished_at": j.finished_at,
        "result": j.result,
        "error": j.error,
        "project_id": j.project_id,
        "params": j.params,
        "attempts": j.attempts,
        "retry_of": j.retry_of,
        "gpu": {
            "type": j.gpu_type,
            "seconds": j.gpu_seconds,
            "cost_estimate_usd": j.cost_estimate,
            "cold_start_s": j.cold_start_s,
        },
    }


def render_json(r: RenderRec, score: ScoreRec | None, ws: Workspace) -> dict[str, Any]:
    """`GET /renders/{id}` exactly as docs/06 §5.3 (plus created_at, job_id and the retry log)."""
    upscales: dict[str, Any] = dict(r.params.get("upscales") or {})
    return {
        "render_id": r.id,
        "lock_id": r.lock_id,
        "shot_id": r.shot_id,
        "backend": r.backend,
        "model_versions": r.model_versions,
        "tier": r.tier,
        "seed": r.seed,
        "prompt": r.prompt,
        "template_version": r.template_version,
        "input_hash": r.input_hash,
        "frames": r.frames,
        "fps": r.fps,
        "resolution": r.resolution,
        "urls": {
            "video": ws.url(ws.abs(r.video_path)),
            "side_by_side": ws.url(ws.abs(r.side_by_side_path)) if r.side_by_side_path else None,
            "upscaled": {k: ws.url(ws.abs(u["path"])) for k, u in upscales.items()},
        },
        "gpu": {
            "type": r.gpu.get("type"),
            "seconds": r.gpu.get("seconds"),
            "cost_estimate_usd": r.gpu.get("cost_estimate_usd"),
            "cold_start_s": r.gpu.get("cold_start_s"),
        },
        "camera_lock": camera_lock_block(score),
        "attempts": r.attempts,
        "job_id": r.job_id,
        "created_at": r.created_at,
        "first_frame_anchor": r.params.get("first_frame_anchor"),
        "look": r.params.get("look"),
        "segments": r.params.get("segments") or [],
        "identity": r.params.get("identity"),
        "upscales": [{**u, "url": ws.url(ws.abs(u["path"]))} for u in upscales.values()],
        "provenance": r.params.get("provenance"),
        # Q2: how hard the depth control held (None for renders made before control profiles)
        "control": {
            "profile": r.params.get("control_profile"),
            "conditioning_scale": r.params.get("conditioning_scale"),
            "schedule": r.params.get("control_schedule"),
            "controls_version": r.params.get("controls_version"),
        },
    }


def page(items: list[Any], next_cursor: str | None) -> dict[str, Any]:
    return {"items": items, "next_cursor": next_cursor}
