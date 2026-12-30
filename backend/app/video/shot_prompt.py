"""LLM shot prompt writer, template ``vp-2`` (docs/11 Q1).

The vp-1 template (``app/video/prompt.py``) lists objects ("Scene: a gas planet (…), a cruiser (…)"),
which video models render flat and dull. vp-2 asks the configured LLM provider to describe each shot
as a finished film frame: subject and camera move, the key light (its visible source, side and
colour), the palette, materials, glowing accents, atmosphere and lens.

* The LLM sees the scene as data (escaped, inside tags): the original description, style, palette,
  environment, lights placed relative to the camera, and the visible objects with their place in
  the frame (left/centre/right, top/middle/bottom), distance and screen size at mid-shot.
* Written once per (lock, shot, override) and cached as JSON in the lock directory, so renders of a
  lock stay reproducible. The cache key includes provider and model.
* Falls back to vp-1 when ``DE_SHOT_PROMPTS=template``, when the provider is ``mock``, or on any LLM
  error. The result always says which template was used.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.llm.gateway import LLMProvider
from app.llm.prompting import escape_data
from app.scene import camera as cam
from app.scene import mathutil as mu
from app.scene.visibility import visible_object_ids
from app.schemas.scene import SceneGraph, SceneObject, Shot
from app.video.prompt import CAMERA_MOVES, MAX_PROMPT_CHARS, TIME_OF_DAY, WEATHER, clean_text, compose_prompt

SHOT_PROMPT_VERSION = "vp-2"
SYSTEM_PROMPT_FILE = Path(__file__).resolve().parents[1] / "llm" / "prompts" / "shot_prompt_v1.md"
MAX_OBJECTS_IN_BRIEF = 60
MAX_TOKENS = 1200
TEMPERATURE = 0.4
MIN_WORDS = 15

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"prompt": {"type": "string"}},
    "required": ["prompt"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class ShotPrompt:
    prompt: str
    template_version: str  # "vp-2" or the vp-1 template version
    source: str  # "llm" | "cache" | "template"
    provider: str | None = None
    model: str | None = None
    fallback_reason: str | None = None

    def record(self) -> dict[str, Any]:
        return {
            "template_version": self.template_version,
            "source": self.source,
            "provider": self.provider,
            "model": self.model,
            "fallback_reason": self.fallback_reason,
        }


# ---------------------------------------------------------------- frame geometry
@dataclass(frozen=True)
class _CamBasis:
    pos: mu.V3
    fwd: mu.V3
    right: mu.V3
    up: mu.V3
    tan_h: float
    tan_v: float


def _basis(shot: Shot, aspect: float, t: float) -> _CamBasis:
    pos, look, focal, _roll = cam.sample_at(shot.keyframes, t)
    fwd = mu.normalize(mu.sub(look, pos))
    world_up: mu.V3 = (0.0, 1.0, 0.0)
    if abs(mu.dot(fwd, world_up)) > 0.999:
        world_up = (0.0, 0.0, -1.0)
    right = mu.normalize(mu.cross(fwd, world_up))
    up = mu.cross(right, fwd)
    tan_h = math.tan(math.radians(mu.hfov_deg(focal)) / 2.0)
    tan_v = math.tan(math.radians(mu.vfov_deg(focal, aspect)) / 2.0)
    return _CamBasis(pos, fwd, right, up, tan_h, tan_v)


def _place(b: _CamBasis, p: mu.V3) -> tuple[float, float, float]:
    """(x, y, depth): x, y in [-1, 1] across the frame (right / up positive), depth in m."""
    v = mu.sub(p, b.pos)
    z = mu.dot(v, b.fwd)
    if z <= 1e-6:
        return 0.0, 0.0, z
    return mu.dot(v, b.right) / (z * b.tan_h), mu.dot(v, b.up) / (z * b.tan_v), z


def _side(x: float, y: float) -> str:
    h = "left" if x < -0.33 else "right" if x > 0.33 else "centre"
    v = "top" if y > 0.33 else "bottom" if y < -0.33 else "middle"
    return "centre" if (h, v) == ("centre", "middle") else f"{v} {h}" if v != "middle" else h


def _distance(m: float) -> str:
    return f"{m / 1000.0:,.0f} km" if m >= 10000.0 else f"{m:.0f} m"


def _size_word(obj: SceneObject, depth: float, b: _CamBasis) -> str:
    if depth <= 1e-6:
        return "behind the camera"
    extent = max(d * s for d, s in zip(obj.dimensions, obj.scale, strict=True))
    frac = extent / (2.0 * depth * b.tan_h)
    if frac > 0.8:
        return "fills the frame"
    if frac > 0.35:
        return "large"
    if frac > 0.12:
        return "medium"
    if frac > 0.03:
        return "small"
    return "tiny, distant"


def _light_side(b: _CamBasis, direction_to_light: mu.V3) -> str:
    d = mu.normalize(direction_to_light)
    x, y, z = mu.dot(d, b.right), mu.dot(d, b.up), mu.dot(d, b.fwd)
    parts = []
    if z > 0.35:
        parts.append("from behind the subject (backlight)")
    elif z < -0.35:
        parts.append("from behind the camera (front light)")
    if x < -0.3:
        parts.append("from the left")
    elif x > 0.3:
        parts.append("from the right")
    if y > 0.3:
        parts.append("from above")
    elif y < -0.3:
        parts.append("from below")
    return ", ".join(parts) or "from the side"


def _lens_word(focal: float) -> str:
    if focal < 24:
        return "ultra-wide"
    if focal < 35:
        return "wide"
    if focal < 60:
        return "normal"
    if focal < 120:
        return "short telephoto"
    return "long telephoto"


# ---------------------------------------------------------------- brief
def shot_brief(scene: SceneGraph, shot_id: str, override: str | None = None) -> str:
    """The scene/shot description the LLM sees (data only; deterministic)."""
    shot = scene.shot(shot_id)
    if shot is None:
        raise ValueError(f"shot '{shot_id}' does not exist in the scene")
    w, h = scene.render.resolution
    aspect = w / h
    mid = _basis(shot, aspect, shot.duration_s / 2.0)
    style, env = scene.style, scene.environment
    lines: list[str] = []
    if scene.prompt:
        lines.append(f"Original description: {clean_text(scene.prompt, 1500)}")
    lines.append(f"Look: {clean_text(style.look, 200) or 'cinematic photoreal'}")
    if style.mood:
        lines.append(f"Mood: {clean_text(style.mood, 200)}")
    if style.palette:
        lines.append(f"Palette: {clean_text(style.palette, 200)}")
    if style.notes:
        lines.append(f"Style notes: {clean_text(style.notes, 300)}")
    lines.append(f"Time and weather: {TIME_OF_DAY[env.time_of_day]}, {WEATHER[env.weather]}")
    lines.append(f"Sky colours: top {env.sky.top}, horizon {env.sky.bottom}")
    if env.ground.kind != "none":
        ground = clean_text(env.ground.material_hint, 80) or "ground"
        lines.append(f"Ground: {ground} ({env.ground.color})")
    lights = []
    for lt in scene.lights:
        if lt.type == "sun" and lt.direction is not None:
            side = _light_side(mid, mu.mul(mu.v3(lt.direction), -1.0))
        elif lt.position is not None:
            side = _light_side(mid, mu.sub(mu.v3(lt.position), mid.pos))
        else:
            side = "unknown side"
        attached = f", source: {lt.attached_to}" if lt.attached_to else ""
        lights.append(
            f"- {lt.type} light {lt.id}, colour {lt.color}, intensity {lt.intensity:g}, {side}{attached}"
        )
    lines.append("Lights:\n" + ("\n".join(lights) if lights else "- none"))
    visible = set(visible_object_ids(scene, shot_id))
    objs = [o for o in scene.objects if o.visible and o.id in visible]
    objs.sort(key=lambda o: (o.id != shot.focus_target,))
    rows = []
    for o in objs[:MAX_OBJECTS_IN_BRIEF]:
        x, y, depth = _place(mid, cam.object_world_center(scene, o))
        bits = [clean_text(o.name, 80)]
        if o.material_hint:
            bits.append(clean_text(o.material_hint, 120))
        if o.color:
            bits.append(f"colour {o.color}")
        if o.emissive:
            bits.append("GLOWING")
        if o.scatter is not None:
            bits.append(f"a group of {o.scatter.count} spread over {_distance(max(o.scatter.region_size))}")
        if o.layer == "backdrop":
            bits.append("far backdrop")
        where = f"{_side(x, y)}, {_distance(depth)} away, {_size_word(o, depth, mid)}"
        focus = " [main subject]" if o.id == shot.focus_target else ""
        rows.append(f"- {'; '.join(bits)} — {where}{focus}")
    if len(objs) > MAX_OBJECTS_IN_BRIEF:
        rows.append(f"- … and {len(objs) - MAX_OBJECTS_IN_BRIEF} more small objects")
    lines.append("Visible objects at mid-shot:\n" + ("\n".join(rows) if rows else "- none"))
    k0, k1 = shot.keyframes[0], shot.keyframes[-1]
    lines.append(
        f"Camera: {CAMERA_MOVES.get(shot.preset, CAMERA_MOVES['custom'])}, {shot.duration_s:g} s, "
        f"{_lens_word(k0.focal_length_mm)} lens ({k0.focal_length_mm:g} mm → {k1.focal_length_mm:g} mm)"
    )
    shot_text = clean_text(override if override is not None else shot.shot_prompt, 600)
    if shot_text:
        lines.append(f"Shot note: {shot_text}")
    return "\n".join(lines)


def user_message(scene: SceneGraph, shot_id: str, override: str | None = None) -> str:
    return f"<scene>\n{escape_data(shot_brief(scene, shot_id, override))}\n</scene>"


def system_prompt() -> str:
    return SYSTEM_PROMPT_FILE.read_text(encoding="utf-8")


# ---------------------------------------------------------------- writer + cache
def cache_key(shot_id: str, override: str | None, provider: str, model: str) -> str:
    raw = json.dumps([SHOT_PROMPT_VERSION, shot_id, override, provider, model], separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _template(scene: SceneGraph, shot_id: str, override: str | None, reason: str | None) -> ShotPrompt:
    prompt, version = compose_prompt(scene, shot_id, override)
    return ShotPrompt(prompt=prompt, template_version=version, source="template", fallback_reason=reason)


def _clean_output(text: str) -> str:
    out = clean_text(text, MAX_PROMPT_CHARS)
    return out if out.endswith((".", "!")) else out + "."


def write_shot_prompt(
    scene: SceneGraph,
    shot_id: str,
    *,
    override: str | None = None,
    provider: LLMProvider | None,
    cache_dir: Path | None = None,
    mode: str = "llm",
) -> ShotPrompt:
    """vp-2 prompt for one shot (cached in ``cache_dir``), or the vp-1 template as fallback."""
    if scene.shot(shot_id) is None:
        raise ValueError(f"shot '{shot_id}' does not exist in the scene")
    if mode != "llm":
        return _template(scene, shot_id, override, None)
    if provider is None or getattr(provider, "name", "") == "mock":
        return _template(scene, shot_id, override, "no LLM provider configured (mock)")
    pname = str(getattr(provider, "name", "unknown"))
    model = str(getattr(provider, "model", ""))
    path = cache_dir / f"{shot_id}-{cache_key(shot_id, override, pname, model)}.json" if cache_dir else None
    if path is not None and path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return ShotPrompt(
                prompt=str(data["prompt"]),
                template_version=SHOT_PROMPT_VERSION,
                source="cache",
                provider=pname,
                model=model,
            )
        except (OSError, ValueError, KeyError):
            pass  # unreadable cache: write it again
    try:
        result = provider.generate_json(
            system_prompt(),
            user_message(scene, shot_id, override),
            OUTPUT_SCHEMA,
            schema_name="ShotPrompt",
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
        )
        parsed = result.parsed if isinstance(result.parsed, dict) else json.loads(result.text)
        prompt = _clean_output(str(parsed.get("prompt", "")))
    except Exception as exc:  # any LLM failure falls back to the deterministic template
        return _template(scene, shot_id, override, f"LLM shot prompt failed: {type(exc).__name__}")
    if len(prompt.split()) < MIN_WORDS:
        return _template(scene, shot_id, override, "LLM shot prompt too short")
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.partial")
        record = {
            "prompt": prompt,
            "template_version": SHOT_PROMPT_VERSION,
            "provider": pname,
            "model": model,
            "shot_id": shot_id,
            "override": override,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        if path.exists():  # another render of this lock wrote it first: keep theirs
            tmp.unlink(missing_ok=True)
            return write_shot_prompt(
                scene, shot_id, override=override, provider=provider, cache_dir=cache_dir, mode=mode
            )
        os.replace(tmp, path)
    return ShotPrompt(
        prompt=prompt, template_version=SHOT_PROMPT_VERSION, source="llm", provider=pname, model=model
    )
