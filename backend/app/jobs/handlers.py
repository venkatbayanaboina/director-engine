"""Job handlers: Blender passes, video renders (+ Camera Lock scoring and auto-retry), re-scoring,
hero-asset generation (P6, FR-AST-05/06) and sequence stitching (P6, FR-VID-13).

Each handler writes every output (files + database rows) before returning its result (NFR-REL-02).
Heavy dependencies (Blender runner, video backends) are injected through `JobServices`, so tests can
replace them with fakes.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from app.assets import store as asset_store
from app.assets.generate import (
    AssetError,
    AssetRequest,
    cache_key,
    default_generator_name,
    get_generator,
)
from app.blender.runner import ALL_PASSES, COMPILER_VERSION, DEFAULT_PASSES, PassSetResult, render_passes
from app.ids import new_id
from app.jobs.look_job import look_drafts_handler
from app.jobs.runner import JobContext, JobError
from app.jobs.upscale_job import perform_upscale, upscale_handler
from app.media.compose import pass_preview_mp4, render_side_by_side_mp4
from app.media.encode import MediaError
from app.media.sequence import SequenceItem, stitch_sequence
from app.scene.hashing import shot_input_hash
from app.scene.patch_engine import PatchError, apply_patch
from app.scene.visibility import visible_object_ids
from app.schemas.patch import UpdateOp
from app.schemas.scene import SceneGraph
from app.scoring.camera_lock import ScoreResult, score_video
from app.scoring.depth_estimator import DepthAnythingV2SmallEstimator, DepthEstimator, PassThroughEstimator
from app.scoring.errors import ScoringError
from app.scoring.pose import OpenCVPoseEstimator
from app.scoring.retry import render_until_pass
from app.settings import Settings
from app.store.db import utc_now
from app.store.repo import (
    AssetRec,
    LockRec,
    NotFound,
    PassSetRec,
    RenderRec,
    ScoreRec,
    SequenceRec,
    Store,
)
from app.validate.validator import validate_scene
from app.video.anchor import AnchorResult, check_anchor_model, get_anchor_generator
from app.video.base import RenderParams, RenderResult, ShotInputs, VideoBackend, VideoError, get_backend
from app.video.prompt import NEGATIVE_PROMPT
from app.video.shot_prompt import ShotPrompt, write_shot_prompt
from app.video.upscale import DEFAULT_UPSCALER

log = logging.getLogger("app.jobs.handlers")

RENDER_HASH_VERSION = "render-2"  # P6: frustum-visibility hashes, identity refs, first-frame anchor
FAKE_GPU_TYPES = frozenset({"cpu-fake"})

ProgressFn = Callable[[float, str], None]


class PassRenderer(Protocol):
    def __call__(
        self,
        scene: SceneGraph,
        shot_id: str,
        out_dir: Path,
        *,
        passes: Sequence[str] = ...,
        resolution: tuple[int, int] | None = ...,
        frame_step: int = ...,
        progress: ProgressFn | None = ...,
        cancel: threading.Event | None = ...,
        blender_bin: str | None = ...,
    ) -> PassSetResult: ...


@dataclass
class JobServices:
    store: Store
    settings: Settings
    pass_renderer: PassRenderer = render_passes
    backend_factory: Callable[[str], VideoBackend] = get_backend
    blender_slot: threading.Semaphore = field(default_factory=lambda: threading.Semaphore(1))
    # optional event bus (app.jobs.events.EventBus) for `scene.updated` after an asset swap
    events: Any | None = None
    # LLM provider for the vp-2 shot prompt writer (None = app.llm.gateway.get_provider())
    llm_factory: Callable[[], Any] | None = None

    def __post_init__(self) -> None:
        asset_store.register_asset_dir(asset_store.asset_dir(self.store.ws.root))


@dataclass(frozen=True)
class PassRequest:
    passes: tuple[str, ...]
    resolution: tuple[int, int]
    preview_mp4: bool = True
    frame_step: int = 1

    def settings(self) -> dict[str, Any]:
        return {
            "passes": list(self.passes),
            "resolution": list(self.resolution),
            "frame_step": self.frame_step,
        }


def normalize_passes(passes: Sequence[str]) -> tuple[str, ...]:
    wanted = set(passes)
    return tuple(p for p in ALL_PASSES if p in wanted)


def pass_input_hash(scene: SceneGraph, shot_id: str, req: PassRequest) -> str:
    return shot_input_hash(scene, shot_id, req.settings(), COMPILER_VERSION)


def pass_set_result(store: Store, rec: PassSetRec, cached: bool) -> dict[str, Any]:
    """Job result of a passes job (docs/06 §5.2). Pass urls are directories ending in `/`."""
    ws = store.ws
    root = ws.abs(rec.dir_path)
    urls: dict[str, str | None] = {p: ws.dir_url(root / p) for p in rec.passes}
    urls["camera"] = ws.url(ws.abs(rec.camera_path))
    urls["preview_mp4"] = ws.url(ws.abs(rec.preview_path)) if rec.preview_path else None
    urls["zip"] = f"/api/v1/pass-sets/{rec.id}/zip"
    return {
        "pass_set_id": rec.id,
        "cached": cached,
        "lock_id": rec.lock_id,
        "shot_id": rec.shot_id,
        "input_hash": rec.input_hash,
        "passes": rec.passes,
        "frame_count": rec.frame_count,
        "fps": rec.fps,
        "resolution": rec.resolution,
        "urls": urls,
    }


def find_cached_pass_set(store: Store, lock: LockRec, shot_id: str, req: PassRequest) -> PassSetRec | None:
    rec = store.find_pass_set(pass_input_hash(lock.scene, shot_id, req))
    if rec is None:
        return None
    if req.preview_mp4 and not (rec.preview_path and store.ws.abs(rec.preview_path).is_file()):
        return None
    return rec


def ensure_passes(
    services: JobServices,
    ctx: JobContext,
    lock: LockRec,
    shot_id: str,
    req: PassRequest,
    band: tuple[float, float] = (0.0, 100.0),
) -> tuple[PassSetRec, bool]:
    """Cached pass set for (lock scene, shot, settings) — or render it with Blender (one at a time)."""
    store = services.store
    cached = find_cached_pass_set(store, lock, shot_id, req)
    if cached is not None:
        ctx.progress(band[1], "passes: cached")
        return cached, True
    ws = store.ws
    lo, hi = band
    span = hi - lo
    out_dir = ws.pass_dir(lock.project_id, lock.id, shot_id)
    ctx.progress(lo, "passes: waiting for Blender")
    with services.blender_slot:
        ctx.check_cancelled()
        res = services.pass_renderer(
            lock.scene,
            shot_id,
            out_dir,
            passes=req.passes,
            resolution=req.resolution,
            frame_step=req.frame_step,
            progress=lambda f, msg: ctx.progress(lo + span * 0.9 * f, f"passes: {msg}"),
            cancel=ctx.cancel,
            blender_bin=services.settings.blender_bin,
        )
    ctx.check_cancelled()
    preview_rel: str | None = None
    if req.preview_mp4 and "depth" in res.passes:
        ctx.progress(lo + span * 0.92, "passes: preview")
        preview = out_dir / "preview.mp4"
        pass_preview_mp4(out_dir, preview)
        preview_rel = ws.rel(preview)
    rec = PassSetRec(
        id=new_id("pas"),
        project_id=lock.project_id,
        lock_id=lock.id,
        shot_id=shot_id,
        input_hash=pass_input_hash(lock.scene, shot_id, req),
        passes=list(res.passes),
        frame_count=res.frame_count,
        fps=res.fps,
        resolution=[res.width, res.height],
        dir_path=ws.rel(out_dir),
        camera_path=ws.rel(out_dir / "camera.json"),
        preview_path=preview_rel,
        meta={
            "scene_hash": res.scene_hash,
            "near": res.near,
            "far": res.far,
            "timings_s": res.timings_s,
            "blender_version": res.blender_version,
            "compiler_version": res.compiler_version,
            "camera_max_abs_error": res.camera_max_abs_error,
            "warnings": res.warnings,
            "settings": req.settings(),
        },
        created_at=utc_now(),
    )
    store.insert_pass_set(rec)
    ctx.progress(hi, "passes: done")
    return rec, False


def _lock_and_shot(store: Store, payload: dict[str, Any]) -> tuple[LockRec, str]:
    lock = store.get_lock(str(payload["lock_id"]))
    shot_id = str(payload["shot_id"])
    if lock.scene.shot(shot_id) is None:
        raise JobError(
            "not_found", f"Shot '{shot_id}' does not exist in lock {lock.id}. Pick a shot of that lock."
        )
    return lock, shot_id


# ---------------------------------------------------------------- passes job
def passes_handler(services: JobServices) -> Callable[[JobContext], dict[str, Any]]:
    def run(ctx: JobContext) -> dict[str, Any]:
        lock, shot_id = _lock_and_shot(services.store, ctx.payload)
        res = ctx.payload["resolution"]
        req = PassRequest(
            passes=normalize_passes(ctx.payload.get("passes") or DEFAULT_PASSES),
            resolution=(int(res[0]), int(res[1])),
            preview_mp4=bool(ctx.payload.get("preview_mp4", True)),
            frame_step=int(ctx.payload.get("frame_step", 1)),
        )
        rec, cached = ensure_passes(services, ctx, lock, shot_id, req)
        ctx.add_gpu("local-cpu", 0.0, 0.0)
        return pass_set_result(services.store, rec, cached)

    return run


# ---------------------------------------------------------------- scoring helpers
def estimators_for(gpu_type: str) -> tuple[DepthEstimator, OpenCVPoseEstimator]:
    """Fake renders carry an encoded depth channel; real renders need Depth Anything V2 (GPU worker)."""
    if gpu_type in FAKE_GPU_TYPES:
        return PassThroughEstimator(), OpenCVPoseEstimator()
    return DepthAnythingV2SmallEstimator(device="cpu"), OpenCVPoseEstimator()


def score_record(render_id: str, score: ScoreResult) -> ScoreRec:
    return ScoreRec(
        id=new_id("scr"),
        render_id=render_id,
        formula_version=score.formula_version,
        edge_f1=score.edge_f1,
        depth_absrel=score.depth_absrel,
        rot_err_deg=score.rot_err_deg,
        trans_err=score.trans_err,
        camera_lock_score=score.camera_lock_score,
        passed=score.passed,
        pose_status=score.pose_status,
        detail=score.model_dump(mode="json", exclude={"per_frame"}),
        created_at=utc_now(),
    )


def camera_lock_block(score: ScoreRec | None) -> dict[str, Any] | None:
    """The `camera_lock` object of `GET /renders/{id}` (docs/06 §5.3), via `ScoreResult.summary()`."""
    if score is None:
        return None
    try:
        return dict(ScoreResult.model_validate(score.detail).summary())
    except ValueError:
        return {
            "score": round(score.camera_lock_score, 1),
            "formula_version": score.formula_version,
            "edge_f1": score.edge_f1,
            "depth_absrel": score.depth_absrel,
            "rot_err_deg": score.rot_err_deg,
            "trans_err": score.trans_err,
            "pose_status": score.pose_status,
            "passed": score.passed,
        }


# ---------------------------------------------------------------- render job
def shot_prompt_for(services: JobServices, lock: LockRec, shot_id: str, override: str | None) -> ShotPrompt:
    """vp-2 prompt (LLM, cached per lock) or the vp-1 template (``DE_SHOT_PROMPTS``, fallbacks)."""
    mode = services.settings.shot_prompts
    provider = None
    if mode == "llm":
        try:
            if services.llm_factory is not None:
                provider = services.llm_factory()
            else:
                from app.llm.gateway import get_provider

                provider = get_provider()
        except Exception as exc:  # a misconfigured provider must not fail the render
            log.warning("shot prompt provider unavailable", extra={"error": str(exc)})
    cache_dir = services.store.ws.join(services.store.ws.lock_dir(lock.project_id, lock.id), "shot_prompts")
    return write_shot_prompt(
        lock.scene, shot_id, override=override, provider=provider, cache_dir=cache_dir, mode=mode
    )


def render_input_hash(scene: SceneGraph, shot_id: str, payload: dict[str, Any], prompt: str) -> str:
    settings = {
        "backend": payload["backend"],
        "tier": payload["tier"],
        "controls": sorted(payload["controls"]),
        "prompt": prompt,
        "first_frame_anchor": payload.get("first_frame_anchor"),
    }
    look = payload.get("look")
    if look:  # Q6: only when set, so renders without a look keep their earlier hashes
        settings["look"] = look.get("sha256")
    return shot_input_hash(scene, shot_id, settings, RENDER_HASH_VERSION)


def default_render_passes(scene: SceneGraph, *, segmentation: bool = False) -> PassRequest:
    """Pass settings a render needs (same as the UI's default passes request, so the cache hits).
    `segmentation` adds the object-id pass (identity references need it, FR-VID-11)."""
    w, h = scene.render.resolution
    passes = normalize_passes([*DEFAULT_PASSES, *(["seg"] if segmentation else [])])
    return PassRequest(passes=passes, resolution=(w, h), preview_mp4=False, frame_step=1)


def identity_references(store: Store, lock: LockRec, shot_id: str) -> dict[str, list[Path]]:
    """object id -> reference image files for `character.*` objects visible in the shot (FR-VID-11)."""
    visible = set(visible_object_ids(lock.scene, shot_id))
    out: dict[str, list[Path]] = {}
    for obj in sorted(lock.scene.objects, key=lambda o: o.id):
        if not obj.category.startswith("character.") or obj.id not in visible or obj.references is None:
            continue
        paths: list[Path] = []
        for image_id in obj.references.image_ids:
            try:
                rec = store.get_reference_image(image_id)
            except NotFound as exc:
                raise JobError(
                    "not_found",
                    f"Reference image '{image_id}' of object '{obj.id}' does not exist. Upload it again "
                    "(POST /projects/{project_id}/references) and update the object's references.",
                ) from exc
            if rec.project_id != lock.project_id:
                raise JobError(
                    "not_found",
                    f"Reference image '{image_id}' belongs to another project; upload it to this one.",
                )
            paths.append(store.ws.abs(rec.path))
        if paths:
            out[obj.id] = paths
    return out


def _video_job_error(exc: VideoError) -> JobError:
    # Infrastructure errors were already retried once inside the video executor (NFR-REL-01).
    return JobError(exc.code, exc.message, details=exc.details, retryable=False)


def _maybe_upscale(
    services: JobServices,
    ctx: JobContext,
    render_id: str,
    opts: dict[str, Any] | None,
    score_rec: Any,
) -> dict[str, Any] | None:
    """Optional last stage of a render (ADR-018): upscale the scored, labelled take. With
    `only_if_passed` (default) a take that failed Camera Lock is not upscaled, so no GPU is spent on it."""
    if not opts:
        return None
    if opts.get("only_if_passed", True) and score_rec is not None and not score_rec.passed:
        return {"skipped": "camera_lock_failed"}
    try:
        record, _cached = perform_upscale(
            services,
            render_id,
            str(opts.get("target", "2160p")),
            str(opts.get("model", DEFAULT_UPSCALER)),
            progress_cb=lambda frac, stage: ctx.progress(97.0 + 2.5 * frac, stage),
            cancel_event=ctx.cancel,
        )
    except VideoError as exc:  # the render itself succeeded; report the upscale problem
        log.warning("upscale after render failed", extra={"error": exc.message})
        return {"error": exc.code, "message": exc.message}
    gpu = record["gpu"]
    ctx.add_gpu(gpu["type"], gpu["seconds"], gpu["cost_estimate_usd"], gpu.get("cold_start_s", 0.0))
    return {"key": record["key"], "resolution": record["resolution"], "path": record["path"]}


def render_handler(services: JobServices) -> Callable[[JobContext], dict[str, Any]]:
    def run(ctx: JobContext) -> dict[str, Any]:
        p = ctx.payload
        store, ws = services.store, services.store.ws
        lock, shot_id = _lock_and_shot(store, p)
        scene = lock.scene
        try:
            backend = services.backend_factory(str(p["backend"]))
        except VideoError as exc:
            raise _video_job_error(exc) from exc
        caps = backend.capabilities()
        refs = identity_references(store, lock, shot_id)
        use_identity = bool(refs) and caps.supports_identity
        pass_rec, _ = ensure_passes(
            services,
            ctx,
            lock,
            shot_id,
            default_render_passes(scene, segmentation=use_identity),
            band=(0.0, 25.0),
        )
        pass_dir = ws.abs(pass_rec.dir_path)
        ctx.check_cancelled()

        ctx.progress(25.0, "shot prompt")
        shot_prompt = shot_prompt_for(services, lock, shot_id, p.get("shot_prompt_override"))
        prompt, template_version = shot_prompt.prompt, shot_prompt.template_version
        render_id = new_id("rnd")
        rdir = ws.render_dir(lock.project_id, lock.id, render_id)
        identity_info: dict[str, Any] | None = None
        if refs:
            identity_info = {
                "objects": {oid: [pp.name for pp in paths] for oid, paths in refs.items()},
                "applied": use_identity,
                "note": None
                if use_identity
                else f"{caps.display_name} does not support identity references; they were ignored.",
            }
        anchor = p.get("first_frame_anchor") or {}
        anchor_res: AnchorResult | None = None
        if anchor.get("enabled"):
            ctx.progress(25.0, "first-frame anchor")
            try:
                gen = get_anchor_generator(services.settings.video_executor, caps.remote)
                anchor_res = gen.generate(
                    pass_dir, prompt, check_anchor_model(str(anchor.get("model", ""))), int(p["seed"]),
                    rdir / "anchor.png", ctx.cancel,
                )  # fmt: skip
            except VideoError as exc:
                raise _video_job_error(exc) from exc
            if anchor_res.gpu_seconds:
                ctx.add_gpu(anchor_res.gpu_type, anchor_res.gpu_seconds, 0.0)
        look = p.get("look") if anchor_res is None else None
        look_path: Path | None = None
        if look:  # Q6: the picked look is kept as frame 0
            look_path = ws.abs(str(look["image"]))
            if (
                not look_path.is_file()
                or hashlib.sha256(look_path.read_bytes()).hexdigest() != look["sha256"]
            ):
                raise JobError(
                    "not_found",
                    "The picked look image is missing or changed. Pick the look again, then render.",
                )
        inputs = ShotInputs(
            pass_dir=pass_dir,
            camera_path=pass_dir / "camera.json",
            prompt=prompt,
            template_version=template_version,
            negative_prompt=NEGATIVE_PROMPT,
            input_hash=render_input_hash(scene, shot_id, p, prompt),
            weather=scene.environment.weather,
            time_of_day=scene.environment.time_of_day,
            lock_id=lock.id,
            shot_id=shot_id,
            reference_image=anchor_res.path if anchor_res is not None else look_path,
            identity_refs=refs if use_identity else {},
        )
        takes_dir = rdir / "takes"
        auto = p.get("auto_retry") or {}
        scorable = p["backend"] == "fake_local" or services.settings.video_executor == "fake"
        use_retry = bool(auto.get("enabled")) and scorable
        n_takes = int(auto.get("max_retries", 2)) + 1 if use_retry else 1
        band = 65.0 / n_takes
        take = {"k": 0}

        def render_fn(seed: int) -> RenderResult:
            k = take["k"]
            take["k"] += 1
            lo = 25.0 + band * k
            label = f"render (take {k + 1}/{n_takes})" if n_takes > 1 else "render"
            ctx.check_cancelled()
            ctx.progress(lo, label)
            params = RenderParams(
                tier=p["tier"],
                seed=seed,
                controls=list(p["controls"]),
                control_profile=p.get("control_profile", "strict"),  # jobs queued before Q2: old behaviour
                conditioning_scale=p.get("conditioning_scale"),
            )
            try:
                result = backend.render(
                    inputs,
                    params,
                    takes_dir / f"take_{k}",
                    lambda f, msg: ctx.progress(lo + band * 0.8 * f, f"{label}: {msg}"),
                    ctx.cancel,
                )
            except VideoError as exc:
                raise _video_job_error(exc) from exc
            ctx.add_gpu(
                result.gpu.type, result.gpu.seconds, result.gpu.cost_estimate_usd, result.gpu.cold_start_s
            )
            ctx.progress(lo + band * 0.8, f"scoring take {k + 1}" if n_takes > 1 else "scoring")
            return result

        def score_fn(result: RenderResult) -> ScoreResult:
            depth_est, pose_est = estimators_for(result.gpu.type)
            score = score_video(result.video_path, pass_dir, depth_est, pose_est)
            if score.gpu_seconds:
                ctx.add_gpu(score.gpu_type, score.gpu_seconds, score.cost_estimate_usd)
            return score

        attempts: list[dict[str, Any]] = []
        scoring_error: str | None = None
        best_score: ScoreResult | None
        seed = int(p["seed"])
        if use_retry:
            outcome, best, best_score = render_until_pass(
                render_fn,
                score_fn,
                seed=seed,
                max_retries=n_takes - 1,
                log=lambda e: log.info("render attempt", extra={"retry": e}),
            )
            for a in outcome.attempts:
                d = a.model_dump(mode="json")
                d.pop("video_path", None)
                d["kept"] = a.attempt == outcome.best_index
                attempts.append(d)
        else:
            best = render_fn(seed)
            try:
                best_score = score_fn(best)
            except (ScoringError, ValueError) as exc:
                best_score = None
                scoring_error = str(getattr(exc, "message", exc))
                log.warning("render scoring unavailable", extra={"error": scoring_error})
            attempts.append(
                {
                    "attempt": 0,
                    "seed": best.seed,
                    "camera_lock_score": None
                    if best_score is None
                    else round(best_score.camera_lock_score, 3),
                    "passed": None if best_score is None else best_score.passed,
                    "render_cost_usd": best.gpu.cost_estimate_usd,
                    "score_cost_usd": 0.0 if best_score is None else best_score.cost_estimate_usd,
                    "gpu_seconds": best.gpu.seconds,
                    "kept": True,
                }
            )
            if auto.get("enabled") and not scorable:
                scoring_error = (
                    ((scoring_error + " ") if scoring_error else "")
                    + "Auto-retry was skipped because Camera Lock scoring of real renders "
                    "runs on the GPU worker."
                )
        ctx.check_cancelled()

        # Keep the best take only; every take stays logged in `attempts` (FR-LCK-04).
        best_dir = best.video_path.parent
        rdir.mkdir(parents=True, exist_ok=True)
        for name in ("video.mp4", "render.json"):
            if (best_dir / name).is_file():
                os.replace(best_dir / name, rdir / name)
        shutil.rmtree(takes_dir, ignore_errors=True)
        video = rdir / "video.mp4"

        sbs_rel: str | None = None
        if p.get("side_by_side", True):
            ctx.progress(92.0, "side-by-side")
            try:
                render_side_by_side_mp4(
                    pass_dir, video, best.control_frames, rdir / "side_by_side.mp4", best.fps
                )
                sbs_rel = ws.rel(rdir / "side_by_side.mp4")
            except Exception as exc:  # the render itself is fine; report and continue
                log.warning("side-by-side failed", extra={"error": str(exc)})
        score_rec = None
        if best_score is not None:
            ws.write_json(rdir / "score.json", best_score.model_dump(mode="json"))
            score_rec = score_record(render_id, best_score)
        rec = RenderRec(
            id=render_id,
            project_id=lock.project_id,
            lock_id=lock.id,
            shot_id=shot_id,
            job_id=ctx.job_id,
            pass_set_id=pass_rec.id,
            backend=best.backend,
            model_versions=best.model_versions,
            tier=str(p["tier"]),
            seed=best.seed,
            prompt=best.prompt,
            template_version=best.template_version,
            input_hash=best.input_hash,
            frames=best.frames,
            fps=best.fps,
            resolution=list(best.resolution),
            params={
                **best.params,
                "segments": best.segments,  # Q5: chained segments of a long shot ([] = one piece)
                "auto_retry": p.get("auto_retry"),
                "scoring_error": scoring_error,
                "prompt_info": shot_prompt.record(),
                "first_frame_anchor": None
                if anchor_res is None
                else anchor_res.record(ws.url(anchor_res.path)),
                "look": None
                if look_path is None or not look
                else {
                    "sha256": look["sha256"],
                    "seed": look.get("seed"),
                    "draft_set_id": look.get("draft_set_id"),
                    "url": ws.url(look_path),
                },
                "identity": None
                if identity_info is None
                else {**identity_info, "backend": best.params.get("identity")},
            },
            video_path=ws.rel(video),
            side_by_side_path=sbs_rel,
            gpu=best.gpu.model_dump(mode="json"),
            attempts=attempts,
            created_at=utc_now(),
        )
        # FR-PLT-06 / CMP-04: watermark + C2PA-label the delivered video after scoring (the score is
        # computed on the unlabelled take). Labelling problems never fail the render.
        ctx.progress(96.0, "provenance")
        try:
            from app.platform.provenance import label_output
            from app.platform.settings import get_platform_settings

            pst = get_platform_settings()
            prov = label_output(video, rec, settings=pst, keys_dir=pst.keys_dir(ws.root))
            rec.params["provenance"] = prov.summary()
        except Exception as exc:
            log.warning("provenance labelling failed", extra={"error": str(exc)})
            rec.params["provenance"] = {"error": str(exc)}
        store.insert_render(rec, score_rec)
        upscale_out = _maybe_upscale(services, ctx, render_id, p.get("upscale"), score_rec)
        return {
            "render_id": render_id,
            "camera_lock": camera_lock_block(score_rec),
            "attempts": len(attempts),
            "scoring_error": scoring_error,
            "upscale": upscale_out,
        }

    return run


# ---------------------------------------------------------------- score job
def score_handler(services: JobServices) -> Callable[[JobContext], dict[str, Any]]:
    def run(ctx: JobContext) -> dict[str, Any]:
        store, ws = services.store, services.store.ws
        render = store.get_render(str(ctx.payload["render_id"]))
        pass_dir: Path | None = None
        if render.pass_set_id:
            try:
                pass_dir = ws.abs(store.get_pass_set(render.pass_set_id).dir_path)
            except LookupError:
                pass_dir = None
        if pass_dir is None or not (pass_dir / "camera.json").is_file():
            raise JobError(
                "passes_missing",
                f"The passes used by render {render.id} are no longer available. Render the passes for "
                f"lock {render.lock_id} shot {render.shot_id} again, then rescore.",
            )
        ctx.progress(5.0, "scoring")
        depth_est, pose_est = estimators_for(str(render.gpu.get("type", "")))
        try:
            score = score_video(ws.abs(render.video_path), pass_dir, depth_est, pose_est)
        except ScoringError as exc:
            raise JobError(exc.code, exc.message) from exc
        ctx.check_cancelled()
        ctx.add_gpu(score.gpu_type, score.gpu_seconds, score.cost_estimate_usd)
        ws.write_json(ws.abs(render.video_path).parent / "score.json", score.model_dump(mode="json"))
        rec = score_record(render.id, score)
        store.insert_score(rec)
        return {"render_id": render.id, "camera_lock": camera_lock_block(rec)}

    return run


# ---------------------------------------------------------------- asset job (FR-AST-05/06)
def asset_rec_json(rec: AssetRec) -> dict[str, Any]:
    """Asset as served by `GET /assets/{id}` (same shape as library items, plus `kind`)."""
    return {
        "asset_id": rec.id,
        "kind": rec.kind,
        "name": rec.name,
        "category": rec.category,
        "tags": [],
        "license": rec.license,
        "author": rec.author,
        "source_url": rec.source_url,
        "checked_on": rec.created_at[:10],
        "content_hash": rec.content_hash,
        "dimensions": rec.dimensions,
        "bytes": rec.bytes,
        "meta": rec.meta,
        "created_at": rec.created_at,
        "glb_url": f"/api/v1/assets/{rec.id}/glb",
    }


def _asset_job_error(exc: AssetError) -> JobError:
    return JobError(exc.code, exc.message, retryable=exc.retryable)


def swap_object_asset(
    services: JobServices, scene_id: str, object_id: str, asset: dict[str, Any], summary: str
) -> int:
    """New scene version (source "patch") whose object uses `asset`; the transform is unchanged."""
    store = services.store
    cur = store.get_version(scene_id)
    try:
        new = apply_patch(cur.scene, [UpdateOp(target="object", id=object_id, set={"asset": asset})])
    except PatchError as exc:
        raise JobError(exc.code, f"Could not swap the asset into the scene: {exc.message}") from exc
    fixed, report = validate_scene(new, previous=cur.scene)
    if fixed is None:
        raise JobError(
            "validation_failed", "The scene with the new asset did not validate: " + report.summary()
        )
    info = store.append_version(
        scene_id,
        fixed,
        report,
        base_version=cur.version,
        source="patch",
        summary=f"{summary} — {report.summary()}",
        ops=[{"op": "update", "target": "object", "id": object_id, "set": {"asset": asset}}],
    )
    if services.events is not None:
        project_id = store.get_scene(scene_id).project_id
        services.events.publish(
            project_id,
            {"type": "scene.updated", "scene_id": scene_id, "version": info.version, "source": "patch"},
        )
    return info.version


def asset_handler(services: JobServices) -> Callable[[JobContext], dict[str, Any]]:
    def run(ctx: JobContext) -> dict[str, Any]:
        p = ctx.payload
        store, ws = services.store, services.store.ws
        name = str(p.get("generator") or default_generator_name(services.settings.video_executor))
        try:
            gen = get_generator(name)
        except AssetError as exc:
            raise _asset_job_error(exc) from exc
        image: bytes | None = None
        image_sha: str | None = None
        if p.get("image_ref"):
            try:
                ref = store.get_reference_image(str(p["image_ref"]))
            except NotFound as exc:
                raise JobError("not_found", f"Reference image '{p['image_ref']}' does not exist.") from exc
            image = ws.abs(ref.path).read_bytes()
            image_sha = ref.sha256
        req = AssetRequest(
            object_name=str(p["object_name"]),
            category=str(p["category"]),
            dimensions=[float(d) for d in p["dimensions"]],
            image_sha256=image_sha,
        )
        key = cache_key(req, gen.version)
        rec = store.find_asset_by_cache_key(key)
        cached = rec is not None
        if rec is None:
            ctx.progress(5.0, f"generating ({gen.name})")
            try:
                out = gen.generate(req, image, ctx.cancel)
            except AssetError as exc:
                raise _asset_job_error(exc) from exc
            ctx.check_cancelled()
            if out.gpu_seconds:
                ctx.add_gpu(out.gpu_type, out.gpu_seconds, 0.0)
            folder = asset_store.asset_dir(ws.root)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{key}.glb"
            tmp = path.with_name(path.name + ".partial")
            tmp.write_bytes(out.glb)
            os.replace(tmp, path)
            rec = store.insert_asset(
                AssetRec(
                    id=asset_store.make_asset_id("generated", key),
                    kind="generated",
                    project_id=ctx.project_id,
                    name=req.object_name,
                    category=req.category,
                    license=out.license,
                    author=out.author,
                    source_url=out.source_url,
                    content_hash="sha256:" + hashlib.sha256(out.glb).hexdigest(),
                    cache_key=key,
                    glb_path=ws.rel(path),
                    bytes=len(out.glb),
                    dimensions=out.native_dimensions,
                    meta={
                        "generator": out.generator,
                        "generator_version": out.generator_version,
                        "model_versions": out.model_versions,
                        "image_ref": p.get("image_ref"),
                        "warnings": out.warnings,
                    },
                    created_at=utc_now(),
                )
            )
        ctx.progress(90.0, "cached" if cached else "stored")
        result: dict[str, Any] = {"asset_id": rec.id, "cached": cached, "asset": asset_rec_json(rec)}
        if p.get("scene_id") and p.get("object_id"):
            version = swap_object_asset(
                services,
                str(p["scene_id"]),
                str(p["object_id"]),
                {"kind": "generated", "asset_id": rec.id},
                f"Generated asset {rec.id} for {p['object_id']}",
            )
            result.update(scene_id=p["scene_id"], object_id=p["object_id"], scene_version=version)
        return result

    return run


# ---------------------------------------------------------------- sequence job (FR-VID-13)
def latest_passed_render(store: Store, lock_id: str, shot_id: str) -> RenderRec | None:
    for r in store.list_renders(lock_id):  # newest first
        if r.shot_id != shot_id:
            continue
        score = store.latest_score(r.id)
        if score is not None and score.passed and store.ws.abs(r.video_path).is_file():
            return r
    return None


def sequence_handler(services: JobServices) -> Callable[[JobContext], dict[str, Any]]:
    def run(ctx: JobContext) -> dict[str, Any]:
        p = ctx.payload
        store, ws = services.store, services.store.ws
        lock = store.get_lock(str(p["lock_id"]))
        chosen: dict[str, str] = dict(p.get("render_ids") or {})
        shots = []
        for sid in dict.fromkeys(str(s) for s in p["shot_ids"]):
            shot = lock.scene.shot(sid)
            if shot is None:
                raise JobError("not_found", f"Shot '{sid}' does not exist in lock {lock.id}.")
            shots.append(shot)
        shots.sort(key=lambda s: (s.order, s.id))  # timeline order
        items: list[SequenceItem] = []
        used: list[tuple[str, RenderRec, float]] = []
        missing: list[str] = []
        for shot in shots:
            if shot.id in chosen:
                try:
                    r = store.get_render(chosen[shot.id])
                except NotFound as exc:
                    raise JobError("not_found", f"Render '{chosen[shot.id]}' does not exist.") from exc
                if r.lock_id != lock.id or r.shot_id != shot.id:
                    raise JobError(
                        "invalid_render",
                        f"Render '{r.id}' is not a render of shot '{shot.id}' in lock {lock.id}.",
                    )
            else:
                found = latest_passed_render(store, lock.id, shot.id)
                if found is None:
                    missing.append(shot.id)
                    continue
                r = found
            items.append(SequenceItem(ws.abs(r.video_path), shot.duration_s, shot.id))
            used.append((shot.id, r, shot.duration_s))
        if missing:
            raise JobError(
                "no_render",
                "No render that passed the Camera Lock check exists for shot(s) "
                f"{', '.join(missing)}. Render them first, or pick renders explicitly with `render_ids`.",
                details=[{"shot_id": m, "issue": "no_passed_render"} for m in missing],
            )
        seq_id = "seq_" + new_id("job")[4:]
        out = ws.join(ws.lock_dir(lock.project_id, lock.id), "sequences", seq_id) / "sequence.mp4"
        ctx.progress(10.0, "stitching")
        try:
            info, spans = stitch_sequence(items, out)
        except MediaError as exc:
            raise JobError("sequence_failed", f"Could not stitch the sequence: {exc.message}") from exc
        ctx.check_cancelled()
        shot_rows = [
            {
                "shot_id": sid,
                "render_id": r.id,
                "duration_s": dur,
                "frames": span.frames,
                "source_fps": span.source_fps,
            }
            for (sid, r, dur), span in zip(used, spans, strict=True)
        ]
        rec = SequenceRec(
            id=seq_id,
            project_id=lock.project_id,
            lock_id=lock.id,
            job_id=ctx.job_id,
            shots=shot_rows,
            video_path=ws.rel(out),
            duration_s=round(info.frames / info.fps, 4),
            fps=info.fps,
            frames=info.frames,
            resolution=[info.width, info.height],
            created_at=utc_now(),
        )
        store.insert_sequence(rec)
        ctx.add_gpu("local-cpu", 0.0, 0.0)
        return sequence_json(rec, store)

    return run


def sequence_json(rec: SequenceRec, store: Store) -> dict[str, Any]:
    return {
        "sequence_id": rec.id,
        "lock_id": rec.lock_id,
        "url": store.ws.url(store.ws.abs(rec.video_path)),
        "duration_s": rec.duration_s,
        "fps": rec.fps,
        "frames": rec.frames,
        "resolution": rec.resolution,
        "shots": rec.shots,
        "job_id": rec.job_id,
        "created_at": rec.created_at,
    }


def build_handlers(services: JobServices) -> dict[str, Callable[[JobContext], dict[str, Any]]]:
    return {
        "passes": passes_handler(services),
        "render": render_handler(services),
        "score": score_handler(services),
        "asset": asset_handler(services),
        "sequence": sequence_handler(services),
        "upscale": upscale_handler(services),
        "look": look_drafts_handler(services),
    }
