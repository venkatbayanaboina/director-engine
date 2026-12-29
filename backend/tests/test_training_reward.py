"""P7 deterministic validator reward (training/reward.py) on hand-made outputs."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.edits import EditSample, make_edits  # noqa: E402
from training.procedural import ProcScene, Rejected, generate  # noqa: E402
from training.reward import (  # noqa: E402
    Reward,
    best_of,
    edit_reward,
    preference_pair,
    sample_reward,
    scene_reward,
    trl_reward,
)
from training.verbalize import required_objects, write_prompts  # noqa: E402


def _scene(start: int = 0) -> ProcScene:
    s = start
    while True:
        try:
            return generate(s)
        except Rejected:
            s += 1


def _plan_meta(sc: ProcScene) -> dict[str, object]:
    return {
        "task": "plan",
        "prompt": write_prompts(sc, seed=sc.seed)[0].text,
        "required_objects": required_objects(sc),
        "expect": {"time_of_day": sc.tod, "weather": sc.weather, "preset": sc.preset},
    }


def test_scene_reward_reference_is_perfect() -> None:
    sc = _scene()
    meta = _plan_meta(sc)
    r = sample_reward(json.dumps(sc.target), meta)
    assert isinstance(r, Reward)
    assert r.total == 1.0, r.details


def test_scene_reward_penalises_bad_outputs() -> None:
    sc = _scene(10)
    meta = _plan_meta(sc)
    assert sample_reward("not json at all", meta).total == 0.0
    assert sample_reward('{"objects": "nope"}', meta).total < 0.2
    # drop every object -> recall and framing collapse, schema may still pass
    empty = copy.deepcopy(sc.target)
    empty["objects"] = [o for o in empty["objects"] if o.get("category", "").startswith("structure")]
    r_empty = scene_reward(json.dumps(empty), prompt=str(meta["prompt"]), required=required_objects(sc))
    assert r_empty.total < 0.8 and r_empty.components["recall"] < 1.0
    # stack two objects inside each other -> spatial component drops
    clash = copy.deepcopy(sc.target)
    objs = [
        o for o in clash["objects"] if o.get("support", "grounded") == "grounded" and o.get("solid", True)
    ]
    if len(objs) >= 2:
        objs[1]["position"] = list(objs[0]["position"])
        objs[1]["dimensions"] = list(objs[0]["dimensions"])
        r_clash = scene_reward(json.dumps(clash), prompt=str(meta["prompt"]), required=required_objects(sc))
        assert r_clash.total < 1.0


def _edit(start: int = 20, negative: bool = False) -> EditSample:
    s = start
    while True:
        sc = _scene(s)
        for e in make_edits(sc, 6, seed=sc.seed)[0]:
            if e.negative == negative:
                return e
        s += 1


def test_edit_reward() -> None:
    e = _edit()

    def score(text: str) -> float:
        return edit_reward(
            text, base=e.base, checks=e.checks, refs=e.refs, targeted=e.targeted, allow=e.allow
        ).total

    assert score(json.dumps(e.assistant_json())) == 1.0
    assert score("{") == 0.0
    assert score(json.dumps({"ops": [], "assistant_message": "no"})) < 0.6
    neg = _edit(negative=True)
    r_neg = edit_reward(json.dumps(neg.assistant_json()), base=neg.base, checks=neg.checks, negative=True)
    assert r_neg.total == 1.0, r_neg.details


def test_best_of_preference_and_trl() -> None:
    sc = _scene(30)
    meta = _plan_meta(sc)
    good, bad = json.dumps(sc.target), "garbage"

    def score(text: str) -> Reward:
        return sample_reward(text, meta)

    assert best_of([bad, good], score) is not None
    assert best_of([bad], score) is None
    pair = preference_pair([{"role": "user", "content": "x"}], [bad, good], score)
    assert pair is not None and pair["chosen"][0]["content"] == good
    assert trl_reward(["p", "p"], [good, bad], meta=[meta, json.dumps(meta)]) == [1.0, 0.0]


def test_shot_edit_reward_and_checks() -> None:
    s = 40
    found: EditSample | None = None
    while found is None:
        try:
            sc = generate(s, multi_shot=True)
        except Rejected:
            s += 1
            continue
        found = next((e for e in make_edits(sc, 8, seed=sc.seed)[0] if e.kind == "shot_reorder"), None)
        s += 1
    e = found

    def score(text: str) -> float:
        return edit_reward(
            text, base=e.base, checks=e.checks, refs=e.refs, targeted=e.targeted, allow=e.allow
        ).total

    assert score(json.dumps(e.assistant_json())) == 1.0
    # renaming instead of reordering applies cleanly but fails the sequence check
    wrong = {"ops": [{"op": "update", "target": "shot", "id": "shot_1", "set": {"name": "x"}}]}
    assert 0.3 < score(json.dumps(wrong)) < 1.0


def test_scene_reward_counts_shots() -> None:
    s = 50
    while True:
        try:
            sc = generate(s, multi_shot=True)
            break
        except Rejected:
            s += 1
    meta = _plan_meta(sc)
    meta["expect"] = {**meta["expect"], "shots": len(sc.scene.shots)}  # type: ignore[dict-item]
    assert sample_reward(json.dumps(sc.target), meta).total == 1.0
    one = dict(sc.target)
    one["shots"] = sc.target["shots"][:1]
    r = sample_reward(json.dumps(one), meta)
    assert r.total < 1.0 and r.components["env"] < 1.0
