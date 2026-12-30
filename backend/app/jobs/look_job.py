"""Q6 — pick the look first: ``look`` drafts job, and the picked look of a shot.

A look-drafts job renders **only the first frame** of a locked shot with the video backend itself
(no extra model: Wan VACE with ``num_frames=1``, same prompt, controls and depth code as the full
render), once per seed, at the draft tier (480p) by default. The user picks one; it is stored as the
shot's look and every later render of that shot (same lock) starts from it: the worker keeps it as
frame 0 (the same path as the first-frame anchor, FR-VID-10, and the chained segments of Q5).

Files, under the lock directory::

    looks/<shot_id>/drafts/<draft_set_id>/seed_<seed>.png + drafts.json
    looks/<shot_id>/look_<sha12>.png      picked image (content-addressed, never overwritten)
    looks/<shot_id>/look.json             the current pick (removing it clears the look)

A render records the look's sha256 in its input hash, so renders stay reproducible from the lock
plus the recorded look.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from app.ids import new_id
from app.jobs.runner import JobContext, JobError
from app.store.db import utc_now
from app.store.files import Workspace
from app.store.repo import LockRec
from app.video.base import RenderParams, ShotInputs, VideoError

if TYPE_CHECKING:
    from app.jobs.handlers import JobServices

log = logging.getLogger("app.jobs.look")

LOOK_VERSION = "look-2"  # look-2: first-frame check (f0-1) shapes the drafts
DEFAULT_DRAFTS = 4
MAX_DRAFTS = 8


def looks_dir(ws: Workspace, lock: LockRec, shot_id: str) -> Path:
    return ws.join(ws.lock_dir(lock.project_id, lock.id), "looks", shot_id)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.partial")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)


def draft_set(ws: Workspace, lock: LockRec, shot_id: str, draft_set_id: str) -> dict[str, Any]:
    try:
        path = ws.join(looks_dir(ws, lock, shot_id), "drafts", draft_set_id, "drafts.json")
    except Exception as exc:  # unsafe id
        raise JobError("not_found", f"Look draft set '{draft_set_id}' does not exist.") from exc
    if not path.is_file():
        raise JobError("not_found", f"Look draft set '{draft_set_id}' does not exist for shot '{shot_id}'.")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def list_draft_sets(ws: Workspace, lock: LockRec, shot_id: str, limit: int = 5) -> list[dict[str, Any]]:
    root = looks_dir(ws, lock, shot_id) / "drafts"
    if not root.is_dir():
        return []
    sets = []
    for p in root.glob("*/drafts.json"):
        try:
            sets.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    sets.sort(key=lambda d: str(d.get("created_at", "")), reverse=True)
    return [with_urls(ws, d) for d in sets[:limit]]


def with_urls(ws: Workspace, data: dict[str, Any]) -> dict[str, Any]:
    out = dict(data)
    if "drafts" in out:
        out["drafts"] = [{**d, "url": ws.url(ws.abs(d["image"]))} for d in out["drafts"]]
    if "image" in out:
        out["url"] = ws.url(ws.abs(out["image"]))
    return out


def current_look(ws: Workspace, lock: LockRec, shot_id: str) -> dict[str, Any] | None:
    """The shot's picked look (``look.json`` + the image), or None."""
    path = looks_dir(ws, lock, shot_id) / "look.json"
    if not path.is_file():
        return None
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if not ws.abs(data["image"]).is_file():
        return None
    return data


def pick_look(ws: Workspace, lock: LockRec, shot_id: str, draft_set_id: str, seed: int) -> dict[str, Any]:
    ds = draft_set(ws, lock, shot_id, draft_set_id)
    draft = next((d for d in ds.get("drafts", []) if int(d["seed"]) == seed), None)
    if draft is None:
        raise JobError("not_found", f"Draft set '{draft_set_id}' has no draft with seed {seed}.")
    src = ws.abs(draft["image"])
    sha = _sha256(src)
    dst = looks_dir(ws, lock, shot_id) / f"look_{sha[:12]}.png"
    if not dst.is_file():
        shutil.copyfile(src, dst)
    data = {
        "look_version": LOOK_VERSION,
        "shot_id": shot_id,
        "sha256": sha,
        "image": ws.rel(dst),
        "seed": seed,
        "draft_set_id": draft_set_id,
        "backend": ds.get("backend"),
        "tier": ds.get("tier"),
        "resolution": draft.get("resolution"),
        "prompt": ds.get("prompt"),
        "picked_at": utc_now(),
    }
    _write_json(looks_dir(ws, lock, shot_id) / "look.json", data)
    return data


def clear_look(ws: Workspace, lock: LockRec, shot_id: str) -> bool:
    path = looks_dir(ws, lock, shot_id) / "look.json"
    if not path.is_file():
        return False
    path.unlink()
    return True


def look_drafts_handler(services: JobServices) -> Callable[[JobContext], dict[str, Any]]:
    from app.jobs.handlers import _lock_and_shot, default_render_passes, ensure_passes, shot_prompt_for
    from app.media.passes import PassSet
    from app.video.first_frame import draft_negative_prompt, first_frame_view
    from app.video.prompt import NEGATIVE_PROMPT

    def run(ctx: JobContext) -> dict[str, Any]:
        p = ctx.payload
        store, ws = services.store, services.store.ws
        lock, shot_id = _lock_and_shot(store, p)
        try:
            backend = services.backend_factory(str(p["backend"]))
        except VideoError as exc:
            raise JobError(exc.code, exc.message, details=exc.details) from exc
        if not hasattr(backend, "render_still"):
            raise JobError("unsupported_backend_params", f"{p['backend']} cannot make look drafts.")
        pass_rec, _ = ensure_passes(
            services, ctx, lock, shot_id, default_render_passes(lock.scene), band=(0.0, 20.0)
        )
        pass_dir = ws.abs(pass_rec.dir_path)
        ctx.progress(20.0, "shot prompt")
        shot_prompt = shot_prompt_for(services, lock, shot_id, p.get("shot_prompt_override"))
        # f0-1: objects the shot prompt may name that are not in view at frame 0 must not be
        # invented in the draft (the render would contradict its depth control right after it)
        try:
            view = first_frame_view(PassSet(pass_dir), lock.scene)
        except Exception as exc:  # the check is advice; a bad seg pass must not fail the drafts
            log.warning("first-frame check failed", extra={"error": str(exc)})
            view = None
        set_id = new_id("lks")
        out_dir = ws.join(looks_dir(ws, lock, shot_id), "drafts", set_id)
        inputs = ShotInputs(
            pass_dir=pass_dir,
            camera_path=pass_dir / "camera.json",
            prompt=shot_prompt.prompt,
            template_version=shot_prompt.template_version,
            negative_prompt=draft_negative_prompt(NEGATIVE_PROMPT, view),
            weather=lock.scene.environment.weather,
            time_of_day=lock.scene.environment.time_of_day,
            lock_id=lock.id,
            shot_id=shot_id,
        )
        seeds = [int(s) for s in p["seeds"]]
        drafts: list[dict[str, Any]] = []
        total_cost = 0.0
        for i, seed in enumerate(seeds):
            ctx.check_cancelled()
            params = RenderParams(
                tier=p.get("tier", "draft"),
                seed=seed,
                controls=list(p.get("controls") or ["depth"]),
                control_profile=p.get("control_profile", "balanced"),
                conditioning_scale=p.get("conditioning_scale"),
            )
            band0 = 22.0 + 75.0 * i / len(seeds)
            try:
                res = backend.render_still(
                    inputs,
                    params,
                    out_dir / f"seed_{seed}.png",
                    lambda frac, stage, b=band0: ctx.progress(b + 75.0 * frac / len(seeds), stage),
                    ctx.cancel,
                )
            except VideoError as exc:
                raise JobError(exc.code, exc.message, details=exc.details) from exc
            if res.gpu_seconds:
                ctx.add_gpu(res.gpu_type, res.gpu_seconds, res.cost_estimate_usd)
            total_cost += res.cost_estimate_usd
            drafts.append(
                {
                    "seed": seed,
                    "image": ws.rel(res.path),
                    "resolution": list(res.resolution),
                    "gpu_type": res.gpu_type,
                    "gpu_seconds": res.gpu_seconds,
                    "cost_estimate_usd": res.cost_estimate_usd,
                }
            )
        data = {
            "look_version": LOOK_VERSION,
            "draft_set_id": set_id,
            "lock_id": lock.id,
            "shot_id": shot_id,
            "backend": str(p["backend"]),
            "tier": p.get("tier", "draft"),
            "controls": list(p.get("controls") or ["depth"]),
            "control_profile": p.get("control_profile", "balanced"),
            "prompt": shot_prompt.prompt,
            "template_version": shot_prompt.template_version,
            "pass_set_id": pass_rec.id,
            "first_frame": view,
            "drafts": drafts,
            "cost_estimate_usd": round(total_cost, 6),
            "created_at": utc_now(),
        }
        _write_json(out_dir / "drafts.json", data)
        ctx.progress(100.0, "done")
        return with_urls(ws, data)

    return run
