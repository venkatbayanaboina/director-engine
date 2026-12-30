"""Multi-shot planning for the offline mock director (FR-CAM-05).

Deterministic rules:
- shot count: "<n> shots" / "<n>-shot" (n = 1..12, digits or words), else the number of shot
  descriptions after "shots:" (when ≥ 2), else 1 (the default single shot);
- shot descriptions: the text after "shots:" (or "shots -"), split on commas / semicolons / "then";
  each description sets its own preset (camera words), focal length ("wide"/"establishing" 24 mm,
  "close-up"/"tight" 70 mm), degrees, duration and focus target (first noun that names an object);
- shots without a description cycle through: wide establishing, dolly in, orbit, truck, close-up, crane;
  their focus targets cycle through the explicitly mentioned objects (main subject first);
- durations: "<n> second sequence" / "<n> seconds total" for several shots is the total, split evenly
  (each clamped to 2–60 s); otherwise each shot uses the prompt's duration (default 5 s).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.llm.providers.mock_lexicon import CAMERA_WORDS, NUMBER_WORDS, match_noun, match_phrase, tokenize
from app.schemas.scene import MAX_SHOTS

WIDE_MM = 24.0
CLOSE_MM = 70.0

_COUNT_RE = re.compile(r"\b(\d{1,2}|[a-z]+)[\s-]+(?:[a-z]+\s+){0,2}?shots?\b")
_LIST_RE = re.compile(r"\bshots?\s*(?::|-|—)\s*(.+)$", re.S)
_SPLIT_RE = re.compile(r"\s*(?:[,;]|\bthen\b|\band finally\b|\bfinally\b)\s*")
_TOTAL_RE = re.compile(r"\b(\d+(?:\.\d+)?)[\s-]*(?:s|sec|secs|second|seconds)\b(?:\s+(?:long|total))?")

DEFAULT_CYCLE: tuple[tuple[str, float | None, str], ...] = (
    ("static", WIDE_MM, "wide establishing"),
    ("dolly_in", None, "dolly in"),
    ("orbit", None, "orbit"),
    ("truck", None, "tracking"),
    ("static", CLOSE_MM, "close-up"),
    ("crane", None, "crane up"),
)


@dataclass
class ShotPlan:
    preset: str
    focus_key: str | None  # noun key named in the description (resolved to an object by the caller)
    focal: float | None
    degrees: float | None
    duration: float | None
    label: str


def _count(text: str) -> int | None:
    for m in _COUNT_RE.finditer(text):
        tok = m.group(1)
        n = int(tok) if tok.isdigit() else NUMBER_WORDS.get(tok)
        if n is not None and tok not in ("a", "an", "row", "line", "group", "some", "many", "lots"):
            return max(1, min(n, MAX_SHOTS))
    return None


def _describe(desc: str) -> ShotPlan:
    tokens = tokenize(desc)
    preset: str | None = None
    focal: float | None = None
    degrees: float | None = None
    duration: float | None = None
    focus: str | None = None
    for i, tok in enumerate(tokens):
        cm = match_phrase(tokens, i, CAMERA_WORDS)
        if cm is not None and preset is None:
            preset = cm[0]
            if tok == "360":
                degrees = 360.0
        if focal is None and tok in ("wide", "wide-angle", "establishing"):
            focal = WIDE_MM
        if focal is None and (
            tok in ("close-up", "closeup", "tight", "telephoto")
            or (tok == "close" and i + 1 < len(tokens) and tokens[i + 1] == "up")
        ):
            focal = CLOSE_MM
        if tok.replace(".", "", 1).isdigit() and i + 1 < len(tokens):
            unit = tokens[i + 1]
            if unit in ("s", "sec", "secs", "second", "seconds"):
                duration = float(tok)
            elif unit in ("degree", "degrees", "deg"):
                degrees = float(tok)
            elif unit == "mm":
                focal = float(tok)
        if focus is None:
            nm = match_noun(tokens, i)
            if nm is not None:
                focus = nm[0]
    label = re.sub(r"^(?:and|then|finally)\s+", "", " ".join(desc.split()), flags=re.I)[:80]
    return ShotPlan(preset or "static", focus, focal, degrees, duration, label)


def plan_shots(prompt: str) -> tuple[list[ShotPlan], float | None]:
    """(per-shot plans, total sequence duration if the prompt gives one). One plan = single shot."""
    text = prompt.lower()
    count = _count(text)
    descs: list[str] = []
    lm = _LIST_RE.search(text)
    if lm is not None:
        body = lm.group(1).split(".")[0]
        descs = [d for d in _SPLIT_RE.split(body) if d and d.strip() and d.strip() != "and"]
    if count is None:
        count = len(descs) if len(descs) >= 2 else 1
    if count <= 1:
        return [], None
    plans = [_describe(d) for d in descs[:count]]
    for k in range(len(plans), count):
        preset, focal, label = DEFAULT_CYCLE[k % len(DEFAULT_CYCLE)]
        plans.append(ShotPlan(preset, None, focal, None, None, label))
    total: float | None = None
    if "sequence" in text or "total" in text or "film" in text or "video" in text:
        tm = _TOTAL_RE.search(text)
        if tm is not None:
            total = float(tm.group(1))
    return plans, total
