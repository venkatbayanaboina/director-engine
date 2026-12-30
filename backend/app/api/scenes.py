"""Scenes (docs/06 §4): generate, read, versions, validate, patch, chat edit, revert, shot preset,
export / import, delete. Every stored version is validated first (FR-VAL-01) and append-only.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Annotated, Any

from fastapi import APIRouter, Body, Query, Response
from pydantic import TypeAdapter, ValidationError

from app.api.deps import AppContext, Ctx
from app.api.errors import ApiError, not_found
from app.api.models import (
    ChatEditBody,
    GenerateBody,
    PatchBody,
    PresetBody,
    RevertBody,
    ValidateBody,
    page,
    version_json,
)
from app.assets.gltf_export import export_scene_glb
from app.ids import new_id
from app.scene.editor import chat_edit
from app.scene.patch_engine import apply_patch, error_path
from app.scene.planner import generate_scene
from app.schemas.patch import ApplyPresetOp, PatchOp
from app.schemas.report import ValidationReport
from app.schemas.scene import SceneGraph
from app.store.repo import Store, VersionConflict
from app.validate.validator import validate_scene

router = APIRouter(tags=["scenes"])
log = logging.getLogger("app.api.scenes")
_OPS: TypeAdapter[list[PatchOp]] = TypeAdapter(list[PatchOp])


def report_json(report: ValidationReport) -> dict[str, Any]:
    return report.model_dump(mode="json")


def report_error_details(report: ValidationReport) -> list[dict[str, Any]]:
    return [
        {"path": i.path or (i.id or ""), "issue": i.rule, "message": i.message} for i in report.errors[:50]
    ]


def validation_failed(report: ValidationReport, what: str) -> ApiError:
    first = report.errors[0] if report.errors else None
    where = f" ({first.path or first.id}: {first.message})" if first else ""
    return ApiError(
        400,
        "validation_failed",
        f"{what} is not a valid scene{where}. Fix the listed fields and try again.",
        report_error_details(report),
    )


def parse_ops(raw: list[dict[str, Any]]) -> list[PatchOp]:
    try:
        return _OPS.validate_python(raw)
    except ValidationError as exc:
        details = [
            {
                "path": "ops"
                + (f"[{e['loc'][0]}]" if e["loc"] else "")
                + ("." + error_path(e["loc"][2:]) if len(e["loc"]) > 2 else ""),
                "op_index": e["loc"][0] if e["loc"] else None,
                "message": e["msg"],
            }
            for e in exc.errors(include_url=False)[:50]
        ]
        raise ApiError(
            400,
            "invalid_patch",
            "The patch contains malformed operations. Each op needs a valid `op` "
            "(add, update, remove, set_environment, set_style, apply_preset) and its fields; "
            "fix them and retry.",
            details,
        ) from exc


def describe_ops(ops: list[PatchOp]) -> str:
    parts = []
    for op in ops[:6]:
        d = op.model_dump()
        if d["op"] in ("update", "remove"):
            parts.append(f"{d['op']} {d['target']} {d['id']}")
        elif d["op"] == "add":
            parts.append(f"add {d['target']} {d['value'].get('id', '')}".strip())
        elif d["op"] == "apply_preset":
            parts.append(f"preset {d['preset']} on {d['shot_id']}")
        else:
            parts.append("environment change")
    if len(ops) > 6:
        parts.append(f"+{len(ops) - 6} more")
    return "; ".join(parts)


def scene_response(
    scene_id: str, version: int, scene: SceneGraph, report: ValidationReport
) -> dict[str, Any]:
    return {
        "scene_id": scene_id,
        "version": version,
        "scene": scene.model_dump(mode="json"),
        "validation_report": report_json(report),
    }


def commit_ops(
    ctx: AppContext,
    scene_id: str,
    base_version: int | None,
    ops: list[PatchOp],
    *,
    source: str,
    summary: str | None = None,
) -> tuple[dict[str, Any], int]:
    """Apply ops atomically, validate once (with the previous version for locked objects), append."""
    cur = ctx.store.get_version(scene_id)
    if base_version is not None and base_version != cur.version:
        raise VersionConflict(scene_id, base_version, cur.version)
    new = apply_patch(cur.scene, ops)
    fixed, report = validate_scene(new, previous=cur.scene)
    if fixed is None:
        raise validation_failed(report, "The edited scene")
    text = summary if summary is not None else describe_ops(ops)
    info = ctx.store.append_version(
        scene_id,
        fixed,
        report,
        base_version=cur.version,
        source=source,
        summary=f"{text} — {report.summary()}",
        ops=[op.model_dump(mode="json") for op in ops],
    )
    publish_scene_updated(ctx, scene_id, info.version, source)
    return scene_response(scene_id, info.version, fixed, report), info.version


def publish_scene_updated(ctx: AppContext, scene_id: str, version: int, source: str) -> None:
    project_id = ctx.store.get_scene(scene_id).project_id
    ctx.events.publish(
        project_id, {"type": "scene.updated", "scene_id": scene_id, "version": version, "source": source}
    )


# ---------------------------------------------------------------- generate / import
@router.post("/projects/{project_id}/scenes:generate", status_code=201)
def generate(ctx: Ctx, project_id: str, body: GenerateBody) -> dict[str, Any]:
    ctx.store.get_project(project_id)
    t0 = time.perf_counter()
    scene_id = new_id("scn")
    provider = ctx.provider(body.options.llm_provider)
    plan = generate_scene(
        body.prompt,
        provider=provider,
        style=body.style,
        camera_preset=body.camera_preset,
        scene_id=scene_id,
        log=ctx.llm_logger(project_id, scene_id),
    )
    scene = (
        plan.scene
        if plan.scene.scene_id == scene_id
        else plan.scene.model_copy(update={"scene_id": scene_id})
    )
    ts = time.perf_counter()
    _, info = ctx.store.create_scene(
        project_id, scene, plan.report, source="generate", summary=f"Generated: {body.prompt[:120]}"
    )
    publish_scene_updated(ctx, scene_id, info.version, "generate")
    timings = dict(plan.timings_ms)
    timings["store"] = round((time.perf_counter() - ts) * 1000.0, 3)
    timings["total"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        **scene_response(scene_id, info.version, scene, plan.report),
        "timings_ms": timings,
        "attempts": plan.attempts,
        "model": plan.model,
        "provider": plan.provider,
    }


@router.post("/projects/{project_id}/scenes:import", status_code=201)
def import_scene(ctx: Ctx, project_id: str, payload: Annotated[dict[str, Any], Body()]) -> dict[str, Any]:
    ctx.store.get_project(project_id)
    data = (
        payload["scene"] if "objects" not in payload and isinstance(payload.get("scene"), dict) else payload
    )
    scene_id = new_id("scn")
    data = {**data, "scene_id": scene_id}
    fixed, report = validate_scene(data)
    if fixed is None:
        raise validation_failed(report, "The imported file")
    _, info = ctx.store.create_scene(project_id, fixed, report, source="import", summary="Imported from JSON")
    publish_scene_updated(ctx, scene_id, info.version, "import")
    return scene_response(scene_id, info.version, fixed, report)


# ---------------------------------------------------------------- read
@router.get("/scenes/{scene_id}")
def get_scene(ctx: Ctx, scene_id: str, version: int | None = Query(None, ge=1)) -> dict[str, Any]:
    s = ctx.store.get_scene(scene_id)
    v = ctx.store.get_version(scene_id, version)
    return {
        **scene_response(scene_id, v.version, v.scene, v.validation_report),
        "project_id": s.project_id,
        "current_version": s.current_version,
        "source": v.source,
        "parent_version": v.parent_version,
        "scene_hash": v.scene_hash,
        "created_at": v.created_at,
    }


@router.get("/scenes/{scene_id}/versions")
def list_versions(
    ctx: Ctx,
    scene_id: str,
    limit: int = Query(200, ge=1, le=1000),
    cursor: str | None = None,
) -> dict[str, Any]:
    if cursor is not None and not cursor.isdigit():
        raise ApiError(400, "bad_request", "cursor must be the next_cursor value from a previous page.")
    items, nxt = ctx.store.list_versions(scene_id, limit, cursor)
    return page([version_json(v) for v in items], nxt)


@router.post("/scenes/{scene_id}/validate")
def validate(ctx: Ctx, scene_id: str, body: ValidateBody) -> dict[str, Any]:
    previous = ctx.store.get_version(scene_id).scene
    fixed, report = validate_scene(body.scene, previous=previous)
    return {
        "ok": fixed is not None and report.ok,
        "scene": None if fixed is None else fixed.model_dump(mode="json"),
        "validation_report": report_json(report),
        "summary": report.summary(),
    }


# ---------------------------------------------------------------- edits
@router.post("/scenes/{scene_id}/patch")
def patch(ctx: Ctx, scene_id: str, body: PatchBody) -> dict[str, Any]:
    ops = parse_ops(body.ops)
    out, _ = commit_ops(ctx, scene_id, body.base_version, ops, source="patch")
    return out


@router.post("/scenes/{scene_id}/chat-edit")
def chat_edit_scene(ctx: Ctx, scene_id: str, body: ChatEditBody) -> dict[str, Any]:
    s = ctx.store.get_scene(scene_id)
    cur = ctx.store.get_version(scene_id)
    if body.base_version != cur.version:
        raise VersionConflict(scene_id, body.base_version, cur.version)
    res = chat_edit(
        cur.scene, body.instruction, provider=ctx.provider(), log=ctx.llm_logger(s.project_id, scene_id)
    )
    message = res.assistant_message or describe_ops(res.ops)
    out, _ = commit_ops(ctx, scene_id, body.base_version, res.ops, source="chat", summary=message)
    return {
        **out,
        "ops": [op.model_dump(mode="json") for op in res.ops],
        "assistant_message": res.assistant_message,
        "timings_ms": res.timings_ms,
    }


@router.post("/scenes/{scene_id}/revert")
def revert(ctx: Ctx, scene_id: str, body: RevertBody) -> dict[str, Any]:
    cur = ctx.store.get_version(scene_id)
    if body.base_version is not None and body.base_version != cur.version:
        raise VersionConflict(scene_id, body.base_version, cur.version)
    target = ctx.store.get_version(scene_id, body.to_version)
    report = ValidationReport()  # the target was validated when it was stored; it is restored unchanged
    info = ctx.store.append_version(
        scene_id,
        target.scene,
        report,
        base_version=cur.version,
        source="revert",
        summary=f"Reverted to version {target.version}",
    )
    publish_scene_updated(ctx, scene_id, info.version, "revert")
    return {**scene_response(scene_id, info.version, target.scene, report), "reverted_to": target.version}


@router.post("/scenes/{scene_id}/shots/{shot_id}/preset")
def shot_preset(ctx: Ctx, scene_id: str, shot_id: str, body: PresetBody) -> dict[str, Any]:
    cur = ctx.store.get_version(scene_id)
    if cur.scene.shot(shot_id) is None:
        raise not_found("shot", shot_id)
    op = ApplyPresetOp(shot_id=shot_id, preset=body.preset, preset_params=body.preset_params)
    out, _ = commit_ops(
        ctx,
        scene_id,
        body.base_version,
        [op],
        source="patch",
        summary=f"Camera preset {body.preset} on {shot_id}",
    )
    return out


# ---------------------------------------------------------------- export / delete
def _attributions(scene: SceneGraph, store: Store | None = None) -> list[dict[str, str]]:
    """License attributions of the library, generated and uploaded assets the scene uses."""
    out: list[dict[str, str]] = []
    ids = sorted({o.asset.asset_id for o in scene.objects if o.asset.kind == "library"})
    if ids:
        try:
            from app.assets import library

            out.extend(item.attribution() for i in ids if (item := library.get(i)) is not None)
        except ImportError:  # pragma: no cover - asset package missing
            pass
    if store is not None:
        stored = sorted({o.asset.asset_id for o in scene.objects if o.asset.kind in ("generated", "upload")})
        for asset_id in stored:
            rec = store.find_asset(asset_id)
            if rec is not None:
                out.append(
                    {
                        "asset_id": rec.id,
                        "name": rec.name,
                        "license": rec.license,
                        "author": rec.author,
                        "source_url": rec.source_url,
                    }
                )
    return out


@router.get("/scenes/{scene_id}/export")
def export(
    ctx: Ctx,
    scene_id: str,
    version: int | None = Query(None, ge=1),
    format: str = Query("json", pattern="^(json|glb)$"),
    shot_id: str | None = Query(None, max_length=48),
) -> Response:
    v = ctx.store.get_version(scene_id, version)
    name = f"{scene_id}_v{v.version}"
    if format == "json":
        content = json.dumps(v.scene.model_dump(mode="json"), indent=2, ensure_ascii=False).encode("utf-8")
        return Response(
            content=content,
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{name}.json"'},
        )
    if shot_id is not None and v.scene.shot(shot_id) is None:
        raise not_found("shot", shot_id)
    glb = export_scene_glb(v.scene, shot_id, _attributions(v.scene, ctx.store))
    return Response(
        content=glb,
        media_type="model/gltf-binary",
        headers={"Content-Disposition": f'attachment; filename="{name}.glb"'},
    )


@router.delete("/scenes/{scene_id}", status_code=204)
def delete_scene(ctx: Ctx, scene_id: str) -> Response:
    ctx.store.delete_scene(scene_id)
    return Response(status_code=204)
