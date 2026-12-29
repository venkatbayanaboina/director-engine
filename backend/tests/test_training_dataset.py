"""P7 synthetic data generator: procedural scenes, prompts, edits, dedupe, dataset build (FR-MDL-02)."""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from training.common import article, number_word, plural, read_jsonl  # noqa: E402
from training.dataset_gen import build_dataset, eval_indexes  # noqa: E402
from training.dedupe import NearDupIndex, normalize, similarity  # noqa: E402
from training.edits import make_edits  # noqa: E402
from training.procedural import ProcScene, Rejected, generate, planner_roundtrip  # noqa: E402
from training.profiles import system_prompts  # noqa: E402
from training.verbalize import required_objects, write_prompts  # noqa: E402

from app.schemas.patch import ChatEditResult  # noqa: E402
from app.validate.validator import check_spatial  # noqa: E402


def _scenes(n: int, start: int = 0) -> list[ProcScene]:
    out: list[ProcScene] = []
    s = start
    while len(out) < n:
        with contextlib.suppress(Rejected):
            out.append(generate(s))
        s += 1
    return out


def test_english_helpers() -> None:
    assert plural("bench") == "benches" and plural("person") == "people" and plural("red car") == "red cars"
    assert article("85 mm lens") == "an" and article("35 mm lens") == "a" and article("apple") == "an"
    assert number_word(3) == "three"


def test_generate_is_deterministic_and_valid() -> None:
    first = _scenes(1)[0]
    again = generate(first.seed)
    assert first.scene.model_dump() == again.scene.model_dump()
    for sc in _scenes(12):
        assert check_spatial(sc.scene) == []
        assert sc.initial_fixes <= 4
        rt = planner_roundtrip(sc.target)
        assert rt is not None and check_spatial(rt) == []
        assert "keyframes" not in json.dumps(sc.target), "targets are LLM-form (no server keyframes)"


def test_prompts_mention_required_objects() -> None:
    for sc in _scenes(10, 100):
        variants = write_prompts(sc, seed=sc.seed)
        assert 2 <= len(variants) <= 4
        req = required_objects(sc)
        assert req, "every scene has key objects"
        subject = next(p for p in sc.objects if p.role == "subject")
        nouns = {n.split()[-1] for n in subject.kind.names}
        for v in variants:
            assert 10 <= len(v.text) <= 1500
            low = v.text.lower()
            assert any(n in low for n in nouns), (nouns, v.text)


def test_edits_verify_through_real_patch_engine() -> None:
    kinds: set[str] = set()
    n = 0
    for sc in _scenes(15, 200):
        edits, _rej = make_edits(sc, 3, seed=sc.seed)
        for e in edits:
            n += 1
            kinds.add(e.kind)
            if e.negative:  # the editor's deliberate "cannot map" answer (handled before schema parsing)
                assert e.ops == [] and e.after is None and e.message
            else:
                ChatEditResult.model_validate_json(json.dumps(e.assistant_json()))
                assert e.ops and e.after is not None and check_spatial(e.after) == []
    assert n >= 30 and len(kinds) >= 8


def test_dedupe() -> None:
    assert normalize("Two RED cars, parked!") == normalize("2 red cars parked")
    assert similarity("a red car on a street at night", "a red car on the street at night") > 0.6
    idx = NearDupIndex(["a dark sedan parked in a rainy neon alley at night"])
    assert idx.is_dup("A dark sedan parked in a rainy neon alley at night.")
    assert not idx.is_dup("a cozy kitchen with a wooden table and two chairs")


def test_build_dataset_small(tmp_path: Path) -> None:
    out = tmp_path / "ds"
    man = build_dataset(n_scenes=40, edits_per_scene=2, seed=3, out=out, created_at="2026-01-01T00:00:00Z")
    man2 = build_dataset(
        n_scenes=40, edits_per_scene=2, seed=3, out=tmp_path / "ds2", created_at="2026-01-01T00:00:00Z"
    )
    assert man["data_hash"] == man2["data_hash"], "generation is deterministic"
    train = list(read_jsonl(out / "train.jsonl.gz"))
    held = list(read_jsonl(out / "heldout.jsonl.gz"))
    assert len(train) == man["splits"]["train"]["samples"] and len(train) > 100
    ev1, ev2, ev5 = eval_indexes()
    assert ev5.norms, "EV-5 prompts are part of the contamination guard"
    assert man["system_profile"] == "compact" and 0.1 < man["multi_shot"]["plan_share"] < 0.45
    compact = system_prompts("compact")
    held_scenes = {r["meta"]["provenance"]["seed"] for r in held}
    for r in train:
        m = r["meta"]
        assert [x["role"] for x in r["messages"]] == ["system", "user", "assistant"]
        json.loads(r["messages"][2]["content"])
        assert m["provenance"]["license"] and m["provenance"]["validator"]
        assert m["provenance"]["seed"] not in held_scenes, "held-out scenes never appear in train"
        assert r["messages"][0]["content"] == compact[m["task"]]
        if m["task"] == "plan":
            assert not ev1.is_dup(m["prompt"]) and not ev5.is_dup(m["prompt"])
            target = json.loads(r["messages"][2]["content"])
            assert len(target["shots"]) == m["shots"]
            assert [x["order"] for x in target["shots"]] == list(range(1, m["shots"] + 1))
        else:
            assert not ev2.is_dup(m["instruction"])
    assert any(r["meta"].get("negative") for r in train + held) or len(train) < 200


def _multi_scenes(n: int, start: int = 0) -> list[ProcScene]:
    out: list[ProcScene] = []
    s = start
    while len(out) < n:
        with contextlib.suppress(Rejected):
            out.append(generate(s, multi_shot=True))
        s += 1
    return out


def test_multi_shot_scenes_and_prompts() -> None:
    single = _scenes(1, 500)[0]
    multi = generate(single.seed, multi_shot=True) if _ok_multi(single.seed) else None
    if multi is not None:  # the world is the same; only the shot plan differs
        assert [o.id for o in multi.scene.objects] == [o.id for o in single.scene.objects]
    for sc in _multi_scenes(10, 600):
        n = len(sc.scene.shots)
        assert 2 <= n <= 6 and len(sc.shots) == n
        assert [s.id for s in sc.scene.shots] == [f"shot_{k}" for k in range(1, n + 1)]
        assert sc.target["shots"][0]["focus_target"] == sc.subject.id or sc.shots[0].kind != "wide"
        assert check_spatial(sc.scene) == []
        for v in write_prompts(sc, seed=sc.seed):
            low = v.text.lower()
            assert "shots" in low, v.text
            if sc.duration_mode == "total":
                assert "second" in low


def _ok_multi(seed: int) -> bool:
    try:
        generate(seed, multi_shot=True)
    except Rejected:
        return False
    return True


def test_shot_edits_verify() -> None:
    kinds: dict[str, int] = {}
    for sc in _multi_scenes(25, 700):
        edits, _rej = make_edits(sc, 4, seed=sc.seed)
        for e in edits:
            if e.kind.startswith("shot_"):
                kinds[e.kind] = kinds.get(e.kind, 0) + 1
                assert e.after is not None and e.ops
                ChatEditResult.model_validate_json(json.dumps(e.assistant_json()))
                assert any(c["type"].startswith(("shot_", "shots_")) for c in e.checks)
    assert {"shot_add", "shot_remove", "shot_reorder"} <= set(kinds), kinds
