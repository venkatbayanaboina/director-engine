"""Validator-as-reward (task 7.3, optional preference tuning / RL). Deterministic, no LLM judge.

Scene outputs (planner task):
  schema   1 if the raw output survives the planner path (normalize + pydantic + preset keyframes)
  spatial  1 if that pre-fix scene passes `check_spatial` (no validator help needed, docs/08 §2)
  recall   eval/scorer.py HeuristicJudge recall of the required objects (judge-heuristic-1)
  framing  1 if the validated scene frames the focus target at every keyframe (eval framing check)
  env      fraction of time-of-day / weather / preset expectations met
  total    0 when schema fails, else the weighted sum (weights below, sum 1)
Edit outputs (editor task):
  schema   ops parse as ChatEditResult      applies  apply_patch + validate_scene succeed
  checks   fraction of EV-2-style checks that pass   untouched  no untouched node changed
  negative samples (locked / missing object) score 1 only for an empty ops list.

Uses: rejection sampling (`best_of`), DPO pair building (`preference_pair`), and a GRPO reward
function in TRL's `reward_funcs` signature (`trl_reward`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from collections.abc import Callable, Sequence  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from typing import Any  # noqa: E402

from pydantic import ValidationError  # noqa: E402

from app.scene.patch_engine import PatchError, apply_patch  # noqa: E402
from app.schemas.patch import ChatEditResult  # noqa: E402
from app.schemas.scene import SceneGraph  # noqa: E402
from app.validate import validator  # noqa: E402
from training.common import load_scorer, read_jsonl  # noqa: E402
from training.shotchecks import SHOT_CHECK_TYPES  # noqa: E402
from training.shotchecks import evaluate as evaluate_shot_check  # noqa: E402

REWARD_VERSION = "reward-1"
SCENE_WEIGHTS = {"schema": 0.3, "spatial": 0.2, "recall": 0.25, "framing": 0.15, "env": 0.1}
EDIT_WEIGHTS = {"schema": 0.2, "applies": 0.2, "checks": 0.45, "untouched": 0.15}


@dataclass
class Reward:
    total: float
    components: dict[str, float]
    details: list[str] = field(default_factory=list)


def _total(components: dict[str, float], weights: dict[str, float]) -> float:
    if components.get("schema", 0.0) <= 0.0:
        return 0.0
    return round(sum(weights[k] * components.get(k, 0.0) for k in weights), 6)


def _parse(text: str) -> dict[str, Any] | None:
    parsed: dict[str, Any] | None = load_scorer()._parse_raw(text)
    return parsed


def scene_reward(
    output: str,
    *,
    prompt: str,
    required: Sequence[dict[str, Any]] = (),
    expect: dict[str, Any] | None = None,
    camera_preset: str | None = None,
) -> Reward:
    sc = load_scorer()
    comps = dict.fromkeys(SCENE_WEIGHTS, 0.0)
    pre: SceneGraph | None = sc.prefix_scene(
        output, prompt=prompt, scene_id="scn_reward", camera_preset=camera_preset
    )
    if pre is None:
        return Reward(0.0, comps, ["output is not a schema-valid scene"])
    comps["schema"] = 1.0
    details: list[str] = []
    issues = validator.check_spatial(pre)
    comps["spatial"] = 0.0 if issues else 1.0
    details += [f"{i.rule} {i.id}: {i.message}" for i in issues[:5]]
    fixed, report = validator.validate_scene(pre)
    if fixed is None:
        details.append("validator error: " + "; ".join(i.message for i in report.errors[:3]))
        return Reward(_total(comps, SCENE_WEIGHTS), comps, details)
    rec = sc.HeuristicJudge().judge(prompt, list(required), fixed)
    comps["recall"] = round(rec.recall, 6)
    fr = sc.framing_check(fixed)
    comps["framing"] = 1.0 if fr.ok else 0.0
    if not fr.ok:
        details.append("framing: " + fr.first_failure())
    sat, tot, fails = sc.env_expectations(expect or {}, fixed)
    if expect and "shots" in expect:  # multi-shot sequences: the requested number of shots
        tot += 1
        if len(fixed.shots) == int(expect["shots"]):
            sat += 1
        else:
            fails.append(f"shots: expected {expect['shots']}, got {len(fixed.shots)}")
    comps["env"] = 1.0 if tot == 0 else sat / tot
    details += fails
    return Reward(_total(comps, SCENE_WEIGHTS), comps, details)


def edit_reward(
    output: str,
    *,
    base: SceneGraph,
    checks: Sequence[dict[str, Any]] = (),
    refs: dict[str, list[str]] | None = None,
    targeted: Sequence[str] = (),
    allow: Sequence[str] = (),
    negative: bool = False,
) -> Reward:
    sc = load_scorer()
    comps = dict.fromkeys(EDIT_WEIGHTS, 0.0)
    data = _parse(output)
    if data is None or not isinstance(data.get("ops"), list):
        return Reward(0.0, comps, ["output is not an ops object"])
    if negative or not data["ops"]:
        ok = negative and not data["ops"]
        comps = dict.fromkeys(EDIT_WEIGHTS, 1.0 if ok else 0.0)
        comps["schema"] = 1.0
        msg = (
            "correctly declined"
            if ok
            else ("declined a valid edit" if not negative else "edited a locked/missing object")
        )
        return Reward(1.0 if ok else 0.0, comps, [msg])
    try:
        parsed = ChatEditResult.model_validate(data)
    except ValidationError as e:
        return Reward(0.0, comps, [f"schema: {e.errors(include_url=False)[0]['msg']}"])
    comps["schema"] = 1.0
    try:
        patched = apply_patch(base, parsed.ops)
    except PatchError as e:
        return Reward(_total(comps, EDIT_WEIGHTS), comps, [f"{e.code}: {e.message}"])
    after, report = validator.validate_scene(patched, previous=base)
    if after is None or report.errors:
        return Reward(_total(comps, EDIT_WEIGHTS), comps, ["validator rejected the edited scene"])
    comps["applies"] = 1.0
    results: list[tuple[str, bool, str]] = []
    for c in checks:
        if c["type"] in SHOT_CHECK_TYPES:
            ok, detail = evaluate_shot_check(dict(c), base, after)
        else:
            r = sc.evaluate_check(dict(c), base, after, refs or {}, {})
            ok, detail = r.ok, r.detail
        results.append((str(c["type"]), ok, detail))
    comps["checks"] = 1.0 if not results else sum(1.0 for _, ok, _ in results if ok) / len(results)
    details = [f"check {t}: {detail}" for t, ok, detail in results if not ok]
    violations = sc.untouched_violations(
        base,
        after,
        report,
        targeted=set(targeted),
        allow=set(allow),
        adds_objects=len(after.objects) > len(base.objects),
    )
    comps["untouched"] = 0.0 if violations else 1.0
    details += violations[:5]
    return Reward(_total(comps, EDIT_WEIGHTS), comps, details)


def sample_reward(output: str, meta: dict[str, Any]) -> Reward:
    """Reward of a model output for a dataset sample (held-out rows carry what the edit reward needs)."""
    if meta["task"] == "plan":
        return scene_reward(
            output,
            prompt=meta["prompt"],
            required=meta.get("required_objects", []),
            expect=meta.get("expect"),
            camera_preset=meta.get("camera_preset_tag"),
        )
    if "base_scene" not in meta:
        raise ValueError(f"sample {meta.get('id')} has no base_scene (only held-out rows carry it)")
    return edit_reward(
        output,
        base=SceneGraph.model_validate(meta["base_scene"]),
        checks=meta.get("checks", []),
        refs=meta.get("refs", {}),
        targeted=meta.get("targeted", []),
        allow=meta.get("allow", []),
        negative=bool(meta.get("negative")),
    )


# ---------------------------------------------------------------- uses
def best_of(
    candidates: Sequence[str], score: Callable[[str], Reward], threshold: float = 0.95
) -> tuple[int, Reward] | None:
    """Rejection sampling: index + reward of the best candidate if it reaches `threshold`."""
    best: tuple[int, Reward] | None = None
    for i, c in enumerate(candidates):
        r = score(c)
        if best is None or r.total > best[1].total:
            best = (i, r)
    return best if best is not None and best[1].total >= threshold else None


def preference_pair(
    prompt_messages: list[dict[str, str]],
    candidates: Sequence[str],
    score: Callable[[str], Reward],
    *,
    min_margin: float = 0.2,
) -> dict[str, Any] | None:
    """DPO pair {prompt, chosen, rejected} from scored candidates, or None if the margin is too small."""
    if len(candidates) < 2:
        return None
    scored = sorted(((score(c).total, i) for i, c in enumerate(candidates)), key=lambda t: (-t[0], t[1]))
    (hi, i_hi), (lo, i_lo) = scored[0], scored[-1]
    if hi - lo < min_margin:
        return None
    return {
        "prompt": prompt_messages,
        "chosen": [{"role": "assistant", "content": candidates[i_hi]}],
        "rejected": [{"role": "assistant", "content": candidates[i_lo]}],
        "score_chosen": hi,
        "score_rejected": lo,
    }


def _text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[-1], dict):
        return str(completion[-1].get("content", ""))
    return str(completion)


def trl_reward(prompts: list[Any], completions: list[Any], **columns: Any) -> list[float]:
    """GRPO reward in TRL's `reward_funcs` signature; the dataset must carry a `meta` column."""
    metas: list[Any] = columns.get("meta") or [None] * len(completions)
    out: list[float] = []
    for c, meta in zip(completions, metas, strict=True):
        m = json.loads(meta) if isinstance(meta, str) else meta
        out.append(sample_reward(_text(c), m).total if isinstance(m, dict) else 0.0)
    return out


def reference_rewards(path: Path, limit: int | None = None) -> dict[str, float]:
    """Mean reward of the dataset's own assistant targets (sanity check: should be ~1.0)."""
    totals: dict[str, list[float]] = {"plan": [], "edit": []}
    for n, row in enumerate(read_jsonl(path)):
        if limit is not None and n >= limit:
            break
        meta = row["meta"]
        if meta["task"] == "edit" and "base_scene" not in meta:
            continue
        totals[meta["task"]].append(sample_reward(row["messages"][2]["content"], meta).total)
    return {k: round(sum(v) / len(v), 4) if v else float("nan") for k, v in totals.items()}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Mean validator reward of a dataset's own targets")
    ap.add_argument("path", type=Path)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    print(json.dumps(reference_rewards(a.path, a.limit)))
