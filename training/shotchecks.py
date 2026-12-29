"""Per-shot checks for multi-shot edits (training-local; eval/scorer.py checks only look at the first shot).

Check types (all name shots by id):
  shots_count     {"value": n}                                  number of shots after the edit
  shot_field      {"shot_id", "field", "value", "tol"?}         preset / focus_target / duration_s / name
  shot_focal      {"shot_id", "value", "tol"?}                  every keyframe's focal length
  shot_absent     {"shot_id"}
  shot_sequence   {"ids": [...]}                                timeline order (order, then id)
  shots_untouched {"except": [...], "ignore": [...]?}           other shots unchanged (ignoring fields)
"""

from __future__ import annotations

from typing import Any

from app.schemas.scene import SceneGraph

SHOT_CHECK_TYPES = frozenset(
    {"shots_count", "shot_field", "shot_focal", "shot_absent", "shot_sequence", "shots_untouched"}
)


def timeline(scene: SceneGraph) -> list[str]:
    return [s.id for s in sorted(scene.shots, key=lambda s: (s.order, s.id))]


def evaluate(check: dict[str, Any], before: SceneGraph, after: SceneGraph) -> tuple[bool, str]:
    t = check["type"]
    if t == "shots_count":
        return len(after.shots) == int(check["value"]), f"shots={len(after.shots)}"
    if t == "shot_absent":
        return after.shot(check["shot_id"]) is None, f"ids={timeline(after)}"
    if t == "shot_sequence":
        got = timeline(after)
        return got == list(check["ids"]), f"timeline={got}"
    if t == "shots_untouched":
        skip = set(check.get("except", []))
        ignore = set(check.get("ignore", []))
        bad = []
        for sb in before.shots:
            if sb.id in skip:
                continue
            sa = after.shot(sb.id)
            if sa is None:
                bad.append(f"{sb.id} removed")
                continue
            db, da = sb.model_dump(mode="json"), sa.model_dump(mode="json")
            changed = sorted(k for k in db if k not in ignore and db[k] != da.get(k))
            if changed:
                bad.append(f"{sb.id} changed {changed}")
        return not bad, "; ".join(bad)
    shot = after.shot(check["shot_id"])
    if shot is None:
        return False, f"shot {check['shot_id']} missing"
    if t == "shot_focal":
        fs = [k.focal_length_mm for k in shot.keyframes]
        tol = float(check.get("tol", 2.0))
        return all(abs(f - float(check["value"])) <= tol for f in fs), f"focals={fs}"
    if t == "shot_field":
        got = getattr(shot, check["field"])
        want = check["value"]
        if isinstance(want, int | float) and not isinstance(want, bool) and isinstance(got, int | float):
            return abs(float(got) - float(want)) <= float(check.get("tol", 0.26)), f"{check['field']}={got}"
        return got == want, f"{check['field']}={got}"
    return False, f"unknown shot check '{t}'"
