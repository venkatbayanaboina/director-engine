"""Camera export (FR-PRJ-06): `GET /scenes/{scene_id}/shots/{shot_id}/camera?format=…&version=N`.

Formats: `chan` (Nuke), `usda` (USD ASCII), `fbx_ascii` (FBX 7.4 ASCII), `json`. Conventions and
limitations: `app/platform/camera_export.py` and docs/ops/camera-export.md.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Query, Response

from app.api.deps import Ctx
from app.api.errors import not_found
from app.platform import camera_export as ce
from app.scene.camera import sample_shot

router = APIRouter(tags=["exports"])

NEAR, FAR = 0.1, 200.0  # same clip range as the pass renderer (camera.json)
_MEDIA = {
    "chan": ("text/plain; charset=utf-8", "chan"),
    "usda": ("text/plain; charset=utf-8", "usda"),
    "fbx_ascii": ("application/octet-stream", "fbx"),
    "json": ("application/json", "json"),
}


@router.get(
    "/scenes/{scene_id}/shots/{shot_id}/camera",
    responses={200: {"content": {"text/plain": {}, "application/json": {}, "application/octet-stream": {}}}},
)
def export_camera(
    ctx: Ctx,
    scene_id: str,
    shot_id: str,
    format: Literal["chan", "usda", "fbx_ascii", "json"] = "chan",
    version: int | None = Query(None, ge=1),
    chan_last: Literal["vfov", "focal"] = Query("vfov", description="Nuke .chan 8th column"),
) -> Response:
    """Download a shot's camera animation for Nuke, USD tools or FBX importers (frames numbered from 1)."""
    rec = ctx.store.get_version(scene_id, version)
    scene = rec.scene
    shot = scene.shot(shot_id)
    if shot is None:
        raise not_found("shot", shot_id)
    fps = scene.render.fps
    width, height = int(scene.render.resolution[0]), int(scene.render.resolution[1])
    frames = ce.camera_frames(sample_shot(shot, fps), width, height)
    name = f"{scene_id}_{shot_id}"
    if format == "chan":
        text = ce.export_chan(frames, last=chan_last)
    elif format == "usda":
        text = ce.export_usda(frames, fps=fps, width=width, height=height, name=shot_id, near=NEAR, far=FAR)
    elif format == "fbx_ascii":
        text = ce.export_fbx_ascii(
            frames, fps=fps, width=width, height=height, name=shot_id, near=NEAR, far=FAR
        )
    else:
        text = ce.export_json(
            frames,
            fps=fps,
            width=width,
            height=height,
            meta={"scene_id": scene_id, "shot_id": shot_id, "version": rec.version, "near": NEAR, "far": FAR},
        )
    media, ext = _MEDIA[format]
    return Response(
        content=text,
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="{name}_v{rec.version}.{ext}"'},
    )
