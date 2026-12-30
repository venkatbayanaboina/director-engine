"""Scene planner (FR-SCN-01..06): prompt -> LLM -> schema-valid, validated scene graph.

Flow per attempt: build prompt -> provider.generate_json -> parse -> force server fields
(scene_id, prompt, schema_version, ≤ 12 shots renumbered by order, preset override on shot 1,
duration range) -> schema check
-> regenerate shot keyframes from the preset -> validator. Errors are appended to the prompt and the call
is retried (at most 2 retries); then LLMOutputInvalid. LLMUnavailable propagates immediately.
LLM output is untrusted data: it is only parsed and validated, never executed (NFR-SEC-02).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ValidationError

from app.llm.errors import LLMOutputInvalid, LLMUnavailable
from app.llm.gateway import LLMProvider, LLMResult
from app.llm.prompting import (
    PLANNER_PROMPT_VERSION,
    planner_prompt_version,
    planner_system_prompt,
    planner_user_message,
    prompt_hash,
    with_errors,
)
from app.llm.schema_utils import planner_json_schema
from app.scene import camera
from app.scene.patch_engine import error_path
from app.schemas.report import ValidationReport
from app.schemas.scene import (
    MAX_MOVING_OBJECTS,
    MAX_SHOT_DURATION_S,
    MAX_SHOTS,
    MIN_SHOT_DURATION_S,
    SCHEMA_VERSION,
    SceneGraph,
)
from app.validate import validator

PROMPT_VERSION = PLANNER_PROMPT_VERSION
MAX_RETRIES = 2
MAX_TOKENS = 16000
TEMPERATURE = 0.2
DEFAULT_DURATION_S = 5.0
PRESETS: tuple[str, ...] = (
    "static",
    "orbit",
    "dolly_in",
    "dolly_out",
    "pan",
    "tilt",
    "truck",
    "crane",
    "flythrough",
    "custom",
)

LogFn = Callable[[dict[str, Any]], None]


class PlanResult(BaseModel):
    scene: SceneGraph
    report: ValidationReport
    raw_output: str
    attempts: int
    timings_ms: dict[str, float]
    model: str
    provider: str


def format_validation_error(e: ValidationError) -> list[str]:
    return [f"{error_path(err['loc'])}: {err['msg']}" for err in e.errors(include_url=False)[:40]]


def _normalize(
    data: dict[str, Any], *, prompt: str, scene_id: str, camera_preset: str | None
) -> dict[str, Any]:
    """Force server-owned fields and the shot rules on the raw LLM dict (in place, returned).

    Up to MAX_SHOTS shots (FR-CAM-05) are kept, ordered by the model's `order` (then list position) and
    renumbered 1..n; missing/duplicate shot ids become `shot_<n>`. `camera_preset` (a UI override)
    applies to the first shot only.
    """
    data["schema_version"] = SCHEMA_VERSION
    data["scene_id"] = scene_id
    data["prompt"] = prompt[:2000]
    shots = data.get("shots")
    if isinstance(shots, list) and shots:
        raw = [s for s in shots if isinstance(s, dict)][:MAX_SHOTS] or [{}]
        indexed = sorted(
            enumerate(raw),
            key=lambda e: (e[1].get("order") if isinstance(e[1].get("order"), int) else 10**6, e[0]),
        )
        objects = data.get("objects")
        obj_ids = [o.get("id") for o in objects if isinstance(o, dict)] if isinstance(objects, list) else []
        lights = data.get("lights")
        taken = {str(i) for i in obj_ids} | {
            str(lt.get("id")) for lt in (lights if isinstance(lights, list) else []) if isinstance(lt, dict)
        }
        out: list[dict[str, Any]] = []
        for k, (_, shot) in enumerate(indexed):
            sid = shot.get("id")
            if not isinstance(sid, str) or sid in taken:
                n = k + 1
                while f"shot_{n}" in taken:
                    n += 1
                sid = f"shot_{n}"
            shot["id"] = sid
            taken.add(sid)
            shot["order"] = k + 1
            if camera_preset and k == 0:
                shot["preset"] = camera_preset
            if shot.get("preset") not in PRESETS:
                shot["preset"] = "dolly_in"
            dur = shot.get("duration_s")
            ok_dur = isinstance(dur, int | float) and MIN_SHOT_DURATION_S <= float(dur) <= MAX_SHOT_DURATION_S
            if not ok_dur:
                shot["duration_s"] = DEFAULT_DURATION_S
            if shot["preset"] != "custom" or not shot.get("keyframes"):
                # placeholder; regenerated from the preset once the objects are known
                d = float(shot["duration_s"])
                shot["keyframes"] = [
                    {"t": 0.0, "position": [0.0, 1.6, 10.0], "look_at": [0.0, 1.0, 0.0]},
                    {"t": d, "position": [0.0, 1.6, 9.0], "look_at": [0.0, 1.0, 0.0]},
                ]
            if obj_ids and shot.get("focus_target") not in obj_ids:
                shot["focus_target"] = obj_ids[0]
            if "object_motion" in shot:
                shot["object_motion"] = _clean_motion(
                    shot.get("object_motion"), obj_ids, float(shot["duration_s"])
                )
            out.append(shot)
        data["shots"] = out
    return data


def _clean_motion(raw: Any, obj_ids: list[Any], duration: float) -> list[dict[str, Any]]:
    """Lenient repair of LLM object tracks: unknown/duplicate objects dropped, key times clamped
    into [0, duration] and sorted (the schema then checks the rest)."""
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tr in raw:
        if not isinstance(tr, dict):
            continue
        oid = tr.get("object_id")
        if not isinstance(oid, str) or oid not in obj_ids or oid in seen:
            continue
        keys = [
            k
            for k in (tr.get("keyframes") or [])
            if isinstance(k, dict) and isinstance(k.get("t"), int | float)
        ]
        if not keys:
            continue
        for k in keys:
            k["t"] = min(max(float(k["t"]), 0.0), duration)
        keys.sort(key=lambda k: k["t"])
        seen.add(oid)
        out.append({**tr, "keyframes": keys[:64]})
    return out[:MAX_MOVING_OBJECTS]


def _with_preset_keyframes(scene: SceneGraph) -> SceneGraph:
    data = scene.model_dump()
    changed = False
    for k, shot in enumerate(scene.shots):
        if shot.preset == "custom":
            continue
        kfs = camera.preset_keyframes(
            scene, shot.preset, shot.focus_target, shot.duration_s, shot.preset_params, motion_shot=shot
        )
        data["shots"][k]["keyframes"] = [kf.model_dump() for kf in kfs]
        changed = True
    return SceneGraph.model_validate(data) if changed else scene


def generate_scene(
    prompt: str,
    *,
    provider: LLMProvider,
    style: str | None = None,
    camera_preset: str | None = None,
    scene_id: str = "scn_draft",
    log: LogFn | None = None,
) -> PlanResult:
    if camera_preset is not None and camera_preset not in PRESETS:
        raise ValueError(f"unknown camera preset '{camera_preset}'")
    t_total = time.perf_counter()
    timings = {"llm": 0.0, "validate": 0.0, "total": 0.0}
    system = planner_system_prompt()
    base_user = planner_user_message(prompt, style=style, camera_preset=camera_preset)
    user = base_user
    schema = planner_json_schema()
    errors: list[str] = []
    raw = ""
    result: LLMResult | None = None
    for attempt in range(1, MAX_RETRIES + 2):
        if errors:
            user = with_errors(base_user, errors, raw)
        entry: dict[str, Any] = {
            "purpose": "generate_scene",
            "provider": getattr(provider, "name", "unknown"),
            "prompt_version": planner_prompt_version(),
            "prompt_hash": prompt_hash(system, user),
            "attempt": attempt,
            "scene_id": scene_id,
        }
        t0 = time.perf_counter()
        try:
            result = provider.generate_json(
                system, user, schema, schema_name="SceneGraph", max_tokens=MAX_TOKENS, temperature=TEMPERATURE
            )
        except LLMUnavailable as e:
            timings["llm"] += (time.perf_counter() - t0) * 1000.0
            _emit(
                log,
                {
                    **entry,
                    "ok": False,
                    "error": e.code,
                    "errors": [e.message],
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                },
            )
            raise
        except LLMOutputInvalid as e:
            timings["llm"] += (time.perf_counter() - t0) * 1000.0
            raw = e.raw_output
            errors = [e.message]
            _emit(
                log,
                {
                    **entry,
                    "ok": False,
                    "raw_output": raw,
                    "errors": errors,
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                },
            )
            continue
        timings["llm"] += (time.perf_counter() - t0) * 1000.0
        raw = result.text
        entry.update(
            model=result.model,
            provider=result.provider,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            latency_ms=result.latency_ms,
            raw_output=raw,
        )

        tv = time.perf_counter()
        scene, report, errors = _check(result, prompt=prompt, scene_id=scene_id, camera_preset=camera_preset)
        timings["validate"] += (time.perf_counter() - tv) * 1000.0
        _emit(
            log,
            {
                **entry,
                "ok": not errors,
                "errors": errors,
                "report_summary": report.summary() if report is not None else None,
            },
        )
        if not errors and scene is not None and report is not None:
            timings["total"] = (time.perf_counter() - t_total) * 1000.0
            return PlanResult(
                scene=scene,
                report=report,
                raw_output=raw,
                attempts=attempt,
                timings_ms={k: round(v, 3) for k, v in timings.items()},
                model=result.model,
                provider=result.provider,
            )
    raise LLMOutputInvalid(
        f"The model did not produce a valid scene after {MAX_RETRIES + 1} attempts: " + "; ".join(errors[:5]),
        details=[{"message": e} for e in errors[:40]],
        raw_output=raw,
    )


def _check(
    result: LLMResult, *, prompt: str, scene_id: str, camera_preset: str | None
) -> tuple[SceneGraph | None, ValidationReport | None, list[str]]:
    data = result.parsed
    if data is None:
        return None, None, ["output is not a JSON object"]
    data = _normalize(dict(data), prompt=prompt, scene_id=scene_id, camera_preset=camera_preset)
    try:
        scene = SceneGraph.model_validate(data)
    except ValidationError as e:
        return None, None, format_validation_error(e)
    try:
        scene = _with_preset_keyframes(scene)
    except (ValueError, ValidationError) as e:
        return None, None, [f"shots: could not build camera keyframes: {e}"]
    fixed, report = validator.validate_scene(scene)
    if fixed is None or report.errors:
        msgs = [f"{i.path or i.id or i.rule}: {i.message}" for i in report.errors] or ["validation failed"]
        return None, report, msgs
    return fixed, report, []


def _emit(log: LogFn | None, entry: dict[str, Any]) -> None:
    if log is not None:
        log(entry)
