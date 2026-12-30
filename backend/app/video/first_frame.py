"""What the shot's first frame actually shows (look drafts, Q6 fix ``f0-1``).

A look draft renders only frame 0, but the shot prompt describes the whole shot. If the prompt
names something that is not in view at frame 0 (a car that enters later), the model invents it in
the draft; a render that starts from that draft then contradicts its own depth control and cuts
away right after frame 0 (2026-12-30 GPU check: frame 0→1 difference 38.7 vs ~9 typical).

This reads the seg pass (one flat colour per object, ``camera.json`` ``segmentation``) and lists
the scene's objects that are in view at frame 0 and those that are not. Look drafts add the
out-of-view ones to the negative prompt, and the UI says which objects enter later.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from app.media.passes import PassSet
from app.schemas.scene import SceneGraph

FIRST_FRAME_VERSION = "f0-1"
MIN_COVERAGE = 0.001  # an object is "in view" at ≥ 0.1 % of the frame's pixels
COLOR_TOLERANCE = 6  # per channel; the seg pass is flat colour, PNG-lossless
LATER_SAMPLES = 8  # frames checked to say whether an out-of-view object appears later


def _coverage(seg: np.ndarray, colors: dict[str, np.ndarray]) -> dict[str, float]:
    px = seg.reshape(-1, 3).astype(np.int16)
    total = float(px.shape[0])
    out: dict[str, float] = {}
    for oid, rgb in colors.items():
        out[oid] = float(np.all(np.abs(px - rgb) <= COLOR_TOLERANCE, axis=1).sum()) / total
    return out


def _leaf(category: str) -> str:
    return category.rsplit(".", 1)[-1].replace("_", " ").strip().lower()


def first_frame_view(ps: PassSet, scene: SceneGraph) -> dict[str, Any] | None:
    """``{"version", "visible": [...], "not_in_view": [...], "negative_terms": [...]}``, or None
    when the pass set has no seg pass / segmentation map (nothing to check)."""
    cam = ps.camera
    if not cam.segmentation or not ps.has("seg"):
        return None
    colors = {
        oid: np.array([int(c[k : k + 2], 16) for k in (1, 3, 5)], dtype=np.int16)
        for oid, c in cam.segmentation.items()
    }
    objects = {o.id: o for o in scene.objects}
    cov0 = _coverage(ps.seg(0), colors)
    visible_ids = [oid for oid, c in cov0.items() if c >= MIN_COVERAGE]
    hidden_ids = [oid for oid in colors if oid not in visible_ids]
    later: set[str] = set()
    if hidden_ids and ps.n_frames > 1:
        sample = np.linspace(1, ps.n_frames - 1, num=min(LATER_SAMPLES, ps.n_frames - 1)).round().astype(int)
        hidden_colors = {oid: colors[oid] for oid in hidden_ids}
        for i in sorted(set(sample.tolist())):
            for oid, c in _coverage(ps.seg(i), hidden_colors).items():
                if c >= MIN_COVERAGE:
                    later.add(oid)

    def entry(oid: str) -> dict[str, Any]:
        o = objects.get(oid)
        return {
            "id": oid,
            "name": o.name if o else oid,
            "category": o.category if o else "",
            "coverage": round(cov0.get(oid, 0.0), 4),
        }

    visible = sorted((entry(o) for o in visible_ids), key=lambda e: -e["coverage"])
    not_in_view = [{**entry(o), "enters_later": o in later} for o in hidden_ids]
    # negative prompt: what the draft must not invent. A name or category leaf that something in
    # view shares is kept out (one of two cars hidden must not remove the visible car).
    seen = {_leaf(e["category"]) for e in visible} | {e["name"].lower() for e in visible}
    terms: list[str] = []
    for e in not_in_view:
        for t in (e["name"].lower(), _leaf(e["category"])):
            if t and t not in seen and t not in terms:
                terms.append(t)
    return {
        "version": FIRST_FRAME_VERSION,
        "visible": visible,
        "not_in_view": not_in_view,
        "negative_terms": terms,
    }


def draft_negative_prompt(base: str, view: dict[str, Any] | None) -> str:
    terms = (view or {}).get("negative_terms") or []
    if not terms:
        return base
    return f"{base}, {', '.join(terms)}" if base else ", ".join(terms)
