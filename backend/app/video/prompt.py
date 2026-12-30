"""Video prompt composer (FR-VID-06), template ``vp-1``.

Deterministic: identical (scene, shot, override) → identical prompt string. Layout::

    {look}[, {mood}]. [Color palette: {palette}.] {time-of-day phrase}, {weather phrase}.
    Scene: {objects}. Camera: {move}. [{shot prompt}.] [{style notes}.]

* Objects: visible objects, the shot's focus target first, then scene order; identical
  (name, material) pairs are grouped ("two streetlamps"); at most ``MAX_OBJECTS_IN_PROMPT``.
* Emissive objects are described as glowing ("a glowing beacon (red light)").
* This template is the fallback of the LLM shot prompt writer (``app/video/shot_prompt.py``, vp-2).
* Weather/time of day come from the environment (ADR-013: weather is prompt conditioning, not
  geometry).
* User and LLM text is treated as data: whitespace collapsed, control characters removed,
  total length capped (UMT5/T5 encoders truncate at 512 tokens anyway).
"""

from __future__ import annotations

import re

from app.schemas.scene import SceneGraph, SceneObject, Shot

TEMPLATE_VERSION = "vp-1.1"  # 1.1: palette, glowing objects
MAX_OBJECTS_IN_PROMPT = 12
MAX_PROMPT_CHARS = 1500

NEGATIVE_PROMPT = (
    "blurry, low quality, distorted geometry, warped perspective, flickering, jitter, "
    "text, watermark, subtitles, deformed, extra limbs, duplicated objects, static image"
)

TIME_OF_DAY = {
    "dawn": "at dawn, soft cool early-morning light",
    "day": "in daylight",
    "golden_hour": "at golden hour, warm low sunlight and long shadows",
    "dusk": "at dusk, fading blue-hour light",
    "night": "at night, dark sky with artificial lights",
}
WEATHER = {
    "clear": "clear weather",
    "overcast": "overcast sky, diffuse light",
    "rain": "rain falling, wet reflective surfaces",
    "snow": "snow falling, snow-covered surfaces",
    "fog": "thick fog, hazy atmosphere with reduced visibility",
}
CAMERA_MOVES = {
    "static": "locked-off static camera",
    "orbit": "smooth orbit around the subject",
    "dolly_in": "slow dolly in toward the subject",
    "dolly_out": "slow dolly out away from the subject",
    "pan": "smooth pan",
    "tilt": "smooth tilt",
    "truck": "lateral tracking (truck) move",
    "crane": "rising crane move",
    "flythrough": "smooth fly-through",
    "custom": "smooth camera move",
}
_NUMBERS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
]
_CTRL = re.compile(r"[\x00-\x1f\x7f]")
_WS = re.compile(r"\s+")


def clean_text(text: str, limit: int = 400) -> str:
    t = _WS.sub(" ", _CTRL.sub(" ", text)).strip()
    return t[:limit].rstrip(" ,.;")


def _plural(name: str) -> str:
    if name.endswith(("s", "x", "ch", "sh")):
        return name + "es"
    if name.endswith("y") and len(name) > 1 and name[-2] not in "aeiou":
        return name[:-1] + "ies"
    return name + "s"


def _describe(obj: SceneObject, count: int) -> str:
    name = clean_text(obj.name, 80).lower()
    material = clean_text(obj.material_hint, 80)
    if count > 1:
        if obj.emissive and "glow" not in name:
            name = f"glowing {name}"
        num = _NUMBERS[count] if count < len(_NUMBERS) else str(count)
        phrase = f"{num} {_plural(name)}"
    else:
        if obj.emissive and "glow" not in name:
            name = f"glowing {name}"
        phrase = (
            name if re.match(r"^(a|an|the)\b", name) else (("an " if name[:1] in "aeiou" else "a ") + name)
        )
    return f"{phrase} ({material})" if material else phrase


def _ordered_objects(scene: SceneGraph, shot: Shot) -> list[SceneObject]:
    visible = [o for o in scene.objects if o.visible]
    focus = [o for o in visible if o.id == shot.focus_target]
    rest = [o for o in visible if o.id != shot.focus_target]
    return focus + rest


def object_phrases(scene: SceneGraph, shot: Shot) -> list[str]:
    groups: dict[tuple[str, str], tuple[SceneObject, int]] = {}
    order: list[tuple[str, str]] = []
    for obj in _ordered_objects(scene, shot):
        key = (clean_text(obj.name, 80).lower(), clean_text(obj.material_hint, 80).lower())
        copies = obj.scatter.count if obj.scatter is not None else 1  # a group: "forty asteroids"
        if key in groups:
            first, n = groups[key]
            groups[key] = (first, n + copies)
        else:
            groups[key] = (obj, copies)
            order.append(key)
    return [_describe(*groups[k]) for k in order[:MAX_OBJECTS_IN_PROMPT]]


def compose_prompt(scene: SceneGraph, shot_id: str, override: str | None = None) -> tuple[str, str]:
    """Return ``(prompt, template_version)``. ``override`` replaces the shot's own shot_prompt."""
    shot = next((s for s in scene.shots if s.id == shot_id), None)
    if shot is None:
        raise ValueError(f"shot '{shot_id}' does not exist in the scene")
    style = scene.style
    env = scene.environment
    look = clean_text(style.look, 200) or "cinematic photoreal"
    mood = clean_text(style.mood, 200)
    parts = [f"{look}, {mood}" if mood else look]
    palette = clean_text(style.palette, 200)
    if palette:
        parts.append(f"Color palette: {palette}")
    parts.append(f"{TIME_OF_DAY[env.time_of_day]}, {WEATHER[env.weather]}")
    objs = object_phrases(scene, shot)
    if objs:
        parts.append("Scene: " + ", ".join(objs))
    parts.append("Camera: " + CAMERA_MOVES.get(shot.preset, CAMERA_MOVES["custom"]))
    shot_text = clean_text(override if override is not None else shot.shot_prompt, 600)
    if shot_text:
        parts.append(shot_text)
    notes = clean_text(style.notes, 300)
    if notes:
        parts.append(notes)
    prompt = ". ".join(p[:1].upper() + p[1:] for p in parts if p) + "."
    return prompt[:MAX_PROMPT_CHARS], TEMPLATE_VERSION
