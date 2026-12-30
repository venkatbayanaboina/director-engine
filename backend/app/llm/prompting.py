"""Versioned prompts for the planner and the chat editor.

User text is passed as data inside tags with `<`, `>` and `&` escaped, so it cannot close the tag
(prompt-injection containment, NFR-SEC-03). Prompt templates live in `prompts/*.md`.
"""

from __future__ import annotations

import hashlib
import html
from functools import cache
from pathlib import Path

from app.schemas.categories import CATEGORY_NAMES, typical_dimensions
from app.schemas.scene import Preset

PLANNER_PROMPT_VERSION = "planner-v4"  # v2: 12 shots; v3: on_object / flying; v4: key light, palette, glow
EDITOR_PROMPT_VERSION = "editor-v4"  # v2 (P6): shots; v3: support for new objects; v4: palette, glow
COMPACT_PROMPT_VERSION = "compact-1"  # short rule summaries for fine-tuned adapters (P7)
PROMPT_PROFILES: tuple[str, ...] = ("full", "compact")
_DIR = Path(__file__).resolve().parent / "prompts"
_PRESETS: tuple[str, ...] = Preset.__args__  # type: ignore[attr-defined]

PRESET_HELP: dict[str, str] = {
    "static": "locked-off camera",
    "orbit": "circles the subject; params degrees (default 90), distance, height",
    "dolly_in": "moves toward the subject (default)",
    "dolly_out": "moves away from the subject",
    "pan": "rotates in place left→right; params degrees (default 30)",
    "tilt": "rotates in place bottom→top; params degrees (default 20)",
    "truck": "slides sideways past the subject",
    "crane": "rises vertically; params rise",
    "flythrough": "sweeping fly-past",
    "custom": "hand-edited keyframes (not for generation)",
}


def escape_data(text: str) -> str:
    return html.escape(text, quote=False)


def prompt_hash(*parts: str) -> str:
    return "sha256:" + hashlib.sha256("\n\n".join(parts).encode("utf-8")).hexdigest()


def categories_table() -> str:
    rows = []
    for name in CATEGORY_NAMES:
        w, h, d = typical_dimensions(name)
        rows.append(f"- {name}: [{w:g}, {h:g}, {d:g}]")
    return "\n".join(rows)


def presets_list() -> str:
    return "\n".join(f"- {p}: {PRESET_HELP.get(p, '')}" for p in _PRESETS)


def active_profile(profile: str | None = None) -> str:
    """System-prompt profile: "full" (default) or "compact" (short rule summaries, used by adapters
    fine-tuned on compact prompts — set DE_LLM_PROMPT_PROFILE=compact to serve them; P7)."""
    if profile is None:
        from app.llm.settings import load_settings

        profile = load_settings().prompt_profile
    if profile not in PROMPT_PROFILES:
        raise ValueError(f"Unknown prompt profile {profile!r}; choose from {', '.join(PROMPT_PROFILES)}.")
    return profile


@cache
def _planner_prompt(profile: str) -> str:
    if profile == "compact":
        tpl = (_DIR / "planner_compact.md").read_text(encoding="utf-8").strip()
        return tpl.replace("{{PRESETS}}", ", ".join(_PRESETS))
    tpl = (_DIR / "planner_v4.md").read_text(encoding="utf-8")
    return tpl.replace("{{PRESETS}}", presets_list()).replace("{{CATEGORIES}}", categories_table())


@cache
def _editor_prompt(profile: str) -> str:
    name = "editor_compact.md" if profile == "compact" else "editor_v4.md"
    tpl = (_DIR / name).read_text(encoding="utf-8")
    if profile == "compact":
        tpl = tpl.strip()
    return tpl.replace("{{PRESETS}}", ", ".join(_PRESETS))


def planner_system_prompt(profile: str | None = None) -> str:
    return _planner_prompt(active_profile(profile))


def editor_system_prompt(profile: str | None = None) -> str:
    return _editor_prompt(active_profile(profile))


def planner_prompt_version(profile: str | None = None) -> str:
    p = active_profile(profile)
    return PLANNER_PROMPT_VERSION + ("" if p == "full" else f"+{COMPACT_PROMPT_VERSION}")


def editor_prompt_version(profile: str | None = None) -> str:
    p = active_profile(profile)
    return EDITOR_PROMPT_VERSION + ("" if p == "full" else f"+{COMPACT_PROMPT_VERSION}")


def planner_user_message(prompt: str, *, style: str | None = None, camera_preset: str | None = None) -> str:
    parts = [f"<prompt>{escape_data(prompt)}</prompt>"]
    if style:
        parts.append(f"<style>{escape_data(style)}</style>")
    if camera_preset:
        parts.append(f"<camera_preset>{escape_data(camera_preset)}</camera_preset>")
    parts.append("Return the complete scene graph JSON for this description.")
    return "\n".join(parts)


def editor_user_message(summary_json: str, instruction: str) -> str:
    return (
        f"<scene>{escape_data(summary_json)}</scene>\n"
        f"<instruction>{escape_data(instruction)}</instruction>\n"
        "Return the patch ops JSON for this instruction."
    )


def with_errors(user: str, errors: list[str], previous_output: str) -> str:
    """Retry message: the original request plus the validation errors of the previous attempt."""
    err = "\n".join(f"- {escape_data(e)}" for e in errors[:30])
    prev = escape_data(previous_output[:6000])
    return (
        f"{user}\n\n<previous_output>{prev}</previous_output>\n"
        f"<errors>\n{err}\n</errors>\n"
        "Your previous output was rejected for the errors above. Return the complete corrected JSON."
    )
