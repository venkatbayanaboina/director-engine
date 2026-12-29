"""Offline scene-generation scorer (FR-MDL-01, docs/08 §2 and §7).

Usage (repo root):
  .venv/bin/python eval/scorer.py --suite ev1 [--provider mock] [--limit N] [--out eval/reports/x.md]
  .venv/bin/python eval/scorer.py --suite ev2 [--provider mock] [--limit N]

EV-1 metrics (per prompt): JSON validity after retries (generate_scene did not raise), pre-fix spatial
validity, post-fix spatial validity (`check_spatial` on the validated scene), object recall
(judge `judge-heuristic-1`), environment/preset expectations, framing pass, latency per stage.

Pre-fix spatial validity: the raw LLM output of the accepted attempt (`PlanResult.raw_output`) is parsed
again, passed through the planner's own server-field normalization and preset-keyframe step (the exact
scene the planner hands to `validate_scene`), re-validated with pydantic, and `check_spatial` is run on
it with no fixes. A raw output that is not schema-valid counts as pre-fix invalid.

EV-2 metrics (per edit): the paired EV-1 prompt is generated (cached per prompt), then `chat_edit` →
`apply_patch` → `validate_scene(patched, previous=before)`. An edit is correct when every machine check
passes AND every node not targeted by the instruction is unchanged except for validator fixes. Checks
and reference resolution are documented in eval/README.md.

Pipeline modules (planner, editor, gateway) are imported lazily so the metric functions can be unit
tested without them.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import importlib
import itertools
import json
import math
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "eval"
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

from app.scene import camera as cam  # noqa: E402
from app.scene import mathutil as mu  # noqa: E402
from app.schemas.report import ValidationReport  # noqa: E402
from app.schemas.scene import PrimitiveAsset, SceneGraph, SceneObject, Shot  # noqa: E402

SCORER_VERSION = "scorer-1"
JUDGE_VERSION = "judge-heuristic-1"
SUITE_FILES = {"ev1": "ev1_prompts.jsonl", "ev2": "ev2_edits.jsonl"}

# docs/08 §1 targets: metric key -> (label, unit, target text, comparator, threshold)
TARGETS: dict[str, tuple[str, str, str, str, float]] = {
    "json_validity": ("JSON validity", "%", "≥ 99", ">=", 99.0),
    "spatial_validity": ("Spatial validity (post-fix)", "%", "≥ 95", ">=", 95.0),
    "prefix_spatial_validity": ("Pre-fix spatial validity", "%", "track", "", 0.0),
    "object_recall": ("Object recall", "%", "≥ 80", ">=", 80.0),
    "framing_pass_rate": ("Framing pass rate", "%", "≥ 90", ">=", 90.0),
    "env_expectation": ("Environment/preset expectations", "%", "track", "", 0.0),
    "ttfb_p50_s": ("TTFB p50 (server-side generate_scene)", "s", "< 3", "<", 3.0),
    "ttfb_p95_s": ("TTFB p95 (server-side generate_scene)", "s", "< 6", "<", 6.0),
    "edit_accuracy": ("Edit accuracy", "%", "≥ 85", ">=", 85.0),
    "edit_checks_pass": ("Edit checks pass (ignoring side effects)", "%", "track", "", 0.0),
    "edit_untouched_ok": ("Untouched nodes preserved", "%", "track", "", 0.0),
    "edit_patch_applied": ("Patch applied + validated", "%", "track", "", 0.0),
    "edit_ops_kind_match": ("Op kinds as expected", "%", "track", "", 0.0),
    "edit_latency_p50_s": ("Edit latency p50 (server-side)", "s", "< 1.5", "<", 1.5),
    "edit_latency_p95_s": ("Edit latency p95 (server-side)", "s", "< 3", "<", 3.0),
}
SUITE_METRICS = {
    "ev1": [
        "json_validity",
        "spatial_validity",
        "prefix_spatial_validity",
        "object_recall",
        "framing_pass_rate",
        "env_expectation",
        "ttfb_p50_s",
        "ttfb_p95_s",
    ],
    "ev2": [
        "edit_accuracy",
        "edit_checks_pass",
        "edit_untouched_ok",
        "edit_patch_applied",
        "edit_ops_kind_match",
        "edit_latency_p50_s",
        "edit_latency_p95_s",
    ],
}


# ================================================================ small utilities
def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}:{n}: invalid JSON: {e}") from e
    return rows


def dataset_version() -> str:
    p = EVAL_DIR / "VERSION"
    return p.read_text(encoding="utf-8").strip() if p.exists() else "unknown"


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile (numpy 'linear' method); None for an empty list."""
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = min(lo + 1, len(xs) - 1)
    return float(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo))


def pct(num: float, den: float) -> float | None:
    return None if den == 0 else round(100.0 * num / den, 2)


def git_commit() -> str:
    try:
        sha = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if sha.returncode != 0 or not sha.stdout.strip():
            return "uncommitted"
        dirty = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True, check=False
        )
        return sha.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except OSError:
        return "uncommitted"


_STOP = {
    "a",
    "an",
    "the",
    "of",
    "with",
    "and",
    "in",
    "on",
    "old",
    "new",
    "big",
    "small",
    "large",
    "tiny",
    "s",
}


def _singular(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("es") and tok[-3] in "sxz":
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokens(text: str) -> list[str]:
    raw = re.findall(r"[a-z0-9]+", text.lower().replace("'s", "").replace("-", " ").replace("_", " "))
    return [_singular(t) for t in raw if t not in _STOP]


# ================================================================ object recall (judge-heuristic-1)
# Synonym groups: any token of a group matches any other token of the same group.
SYNONYM_GROUPS: list[set[str]] = [
    {"car", "sedan", "hatchback", "suv", "coupe", "taxi", "cab", "automobile", "jeep", "racecar"},
    {"truck", "pickup", "lorry", "van", "forklift", "tipper"},
    {"bus", "coach", "doubledecker", "decker"},
    {"bike", "bicycle", "cycle"},
    {"motorbike", "motorcycle", "scooter", "moped"},
    {"boat", "rowboat", "sailboat", "motorboat", "dinghy", "yacht", "ship"},
    {"airplane", "plane", "aircraft", "jet"},
    {"streetlamp", "streetlight", "lamppost", "lightpost"},
    {"lamp", "light", "lantern"},
    {"sign", "signpost", "billboard", "board"},
    {"bottle", "jug", "flask"},
    {"box", "crate", "carton", "package", "pallet", "toolbox"},
    {"plant", "fern", "cactus", "flower", "pot", "planter", "palm"},
    {"tree", "pine", "oak", "birch", "palm", "fir", "conifer"},
    {"bush", "hedge", "shrub"},
    {"rock", "boulder", "stone"},
    {"barrel", "drum", "keg", "cask", "tank"},
    {"screen", "tv", "television", "monitor", "display", "laptop", "whiteboard"},
    {
        "person",
        "man",
        "woman",
        "people",
        "child",
        "kid",
        "boy",
        "girl",
        "pedestrian",
        "figure",
        "human",
        "merchant",
        "hiker",
        "chef",
        "knight",
        "rider",
        "cowboy",
        "mechanic",
        "captain",
        "statue",
        "teacher",
    },
    {"animal", "dog", "puppy", "cat", "kitten", "horse", "cow", "bird", "heron", "pigeon"},
    {"creature", "dragon", "monster"},
    {"chair", "stool", "armchair", "seat", "wheelchair"},
    {"table", "workbench", "counter", "stall"},
    {"sofa", "couch", "loveseat", "settee"},
    {"bed", "bunk"},
    {"shelf", "bookshelf", "bookcase", "rack", "shelving"},
    {"desk", "workstation"},
    {"cabinet", "nightstand", "wardrobe", "cupboard", "counter", "dresser"},
    {"fence", "railing", "rail"},
    {"column", "pillar", "mast", "post"},
    {"door", "gate"},
    {"window"},
    {"wall"},
    {"building", "house", "barn"},
    {"stairs", "staircase", "step", "stair"},
    {"neon"},
    {"water", "pond", "pool", "lake", "fountain"},
    {"bench"},
]

CATEGORY_EQUIVALENTS: dict[str, set[str]] = {
    "prop.tree": {"nature.tree"},
    "nature.tree": {"prop.tree"},
    "prop.rock": {"nature.rock"},
    "nature.rock": {"prop.rock"},
    "prop.plant": {"nature.bush"},
    "nature.bush": {"prop.plant"},
    "character.creature": {"character.animal"},
    "character.animal": {"character.creature"},
}


def _groups_of(tok: str) -> set[int]:
    return {i for i, g in enumerate(SYNONYM_GROUPS) if tok in g}


def _canon_tokens(text: str) -> set[str]:
    toks = tokens(text)
    toks += [a + b for a, b in itertools.pairwise(toks)]  # "street lamp" -> "streetlamp"
    out: set[str] = set()
    for t in toks:
        out.add(t)
        out |= {f"g{i}" for i in _groups_of(t)}
    return out


def head_noun(name: str) -> str | None:
    toks = tokens(name)
    if len(toks) >= 2 and _groups_of(toks[-2] + toks[-1]):
        return toks[-2] + toks[-1]
    return toks[-1] if toks else None


def category_matches(want: str, have: str) -> bool:
    return want == have or have in CATEGORY_EQUIVALENTS.get(want, set())


def name_matches(name: str, obj: SceneObject) -> bool:
    """The required name's head noun (or one of its synonyms) appears in the object's name/tags/category."""
    head = head_noun(name)
    if head is None:
        return False
    want = {head} | {f"g{i}" for i in _groups_of(head)}
    have = _canon_tokens(obj.name + " " + " ".join(obj.tags) + " " + obj.category.rsplit(".", 1)[-1])
    return bool(want & have)


def object_matches(req: dict[str, Any], obj: SceneObject) -> bool:
    cat = req.get("category")
    name = req.get("name")
    if cat and category_matches(str(cat), obj.category):
        return True
    return bool(name) and name_matches(str(name), obj)


@dataclass
class RecallResult:
    required: int
    matched: int
    details: list[dict[str, Any]]
    judge: str = JUDGE_VERSION

    @property
    def recall(self) -> float:
        return 1.0 if self.required == 0 else self.matched / self.required


class RecallJudge(Protocol):
    version: str

    def judge(self, prompt: str, required: list[dict[str, Any]], scene: SceneGraph) -> RecallResult: ...


class HeuristicJudge:
    """judge-heuristic-1: deterministic category/synonym matching with counts and greedy assignment.

    Each scene object can satisfy one requirement. Requirements with fewer candidate objects are served
    first (ties: dataset order). Recall = matched / Σ required counts.
    """

    version = JUDGE_VERSION

    def judge(self, prompt: str, required: list[dict[str, Any]], scene: SceneGraph) -> RecallResult:
        objs = [o for o in scene.objects]
        cands = [[o.id for o in objs if object_matches(r, o)] for r in required]
        order = sorted(range(len(required)), key=lambda i: (len(cands[i]), i))
        used: set[str] = set()
        details: list[dict[str, Any]] = [{} for _ in required]
        matched_total = 0
        for i in order:
            r = required[i]
            need = int(r.get("count", 1))
            got = [c for c in cands[i] if c not in used][:need]
            used |= set(got)
            matched_total += len(got)
            details[i] = {"name": r.get("name"), "category": r.get("category"), "count": need, "matched": got}
        return RecallResult(sum(int(r.get("count", 1)) for r in required), matched_total, details)


class LLMJudge:
    """Hook for the docs/08 §2 LLM judge (fixed model + prompt, versioned). Not implemented yet."""

    version = "judge-llm-0"

    def __init__(self, provider: Any) -> None:
        self.provider = provider

    def judge(self, prompt: str, required: list[dict[str, Any]], scene: SceneGraph) -> RecallResult:
        raise NotImplementedError("LLM judge not implemented yet; use --judge heuristic")


# ================================================================ framing (docs/08 §2)
CONTAINER_CATEGORIES = {"structure.room", "structure.floor", "nature.terrain", "nature.water"}


def is_container(obj: SceneObject) -> bool:
    shape = obj.asset.shape if isinstance(obj.asset, PrimitiveAsset) else None
    return obj.category in CONTAINER_CATEGORIES or shape in ("room_shell", "plane")


def _lineage(scene: SceneGraph, obj_id: str) -> set[str]:
    """Ancestors and descendants of an object (excluded from its occlusion test)."""
    out: set[str] = set()
    cur = scene.object(obj_id)
    while cur is not None and cur.parent_id:
        out.add(cur.parent_id)
        cur = scene.object(cur.parent_id)
    frontier = {obj_id}
    while frontier:
        kids = {o.id for o in scene.objects if o.parent_id in frontier and o.id not in out}
        out |= kids
        frontier = kids
    return out


def segment_hits_aabb(p0: mu.V3, p1: mu.V3, lo: mu.V3, hi: mu.V3, eps: float = 1e-6) -> bool:
    """Slab test: does the open segment p0→p1 pass through the box?"""
    t0, t1 = 0.0, 1.0
    for a in range(3):
        d = p1[a] - p0[a]
        if abs(d) < 1e-12:
            if p0[a] < lo[a] or p0[a] > hi[a]:
                return False
            continue
        ta, tb = (lo[a] - p0[a]) / d, (hi[a] - p0[a]) / d
        if ta > tb:
            ta, tb = tb, ta
        t0, t1 = max(t0, ta), min(t1, tb)
        if t0 > t1:
            return False
    return t1 > eps and t0 < 1.0 - eps


@dataclass
class KeyframeFraming:
    t: float
    inside_frac: float
    area_frac: float
    occluded_by: str | None
    ok: bool
    reason: str = ""


@dataclass
class FramingResult:
    ok: bool
    shots: dict[str, list[KeyframeFraming]] = field(default_factory=dict)

    def first_failure(self) -> str:
        for sid, kfs in self.shots.items():
            for k in kfs:
                if not k.ok:
                    return f"{sid}@t={k.t:g}: {k.reason}"
        return ""


MIN_INSIDE = 0.5
MIN_AREA = 0.05


def framing_keyframe(
    scene: SceneGraph,
    target: SceneObject,
    position: Sequence[float],
    look_at: Sequence[float],
    focal_mm: float,
    roll_deg: float = 0.0,
    t: float = 0.0,
) -> KeyframeFraming:
    W, H = scene.render.resolution
    c2w = mu.look_at_matrix(list(position), list(look_at), roll_deg)
    lo, hi = cam.object_world_aabb(scene, target)
    us: list[float] = []
    vs: list[float] = []
    for x in (lo[0], hi[0]):
        for y in (lo[1], hi[1]):
            for z in (lo[2], hi[2]):
                u, v, depth = mu.project(c2w, focal_mm, W, H, (x, y, z))
                if depth <= 1e-6 or math.isnan(u):
                    return KeyframeFraming(
                        t, 0.0, 0.0, None, False, "part of the target is behind the camera"
                    )
                us.append(u)
                vs.append(v)
    bw, bh = max(us) - min(us), max(vs) - min(vs)
    area = bw * bh
    cw = max(0.0, min(max(us), W) - max(min(us), 0.0))
    ch = max(0.0, min(max(vs), H) - max(min(vs), 0.0))
    clipped = cw * ch
    inside = clipped / area if area > 0 else 0.0
    area_frac = clipped / float(W * H)
    center: mu.V3 = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2)
    eye = mu.v3(position)
    skip = _lineage(scene, target.id) | {target.id}
    occluder = None
    for o in sorted(scene.objects, key=lambda o: o.id):
        if o.id in skip or not o.solid or not o.visible or is_container(o):
            continue
        olo, ohi = cam.object_world_aabb(scene, o)
        if segment_hits_aabb(eye, center, olo, ohi):
            occluder = o.id
            break
    reasons = []
    if inside < MIN_INSIDE:
        reasons.append(f"only {inside:.0%} of the target bbox is inside the frame")
    if area_frac < MIN_AREA:
        reasons.append(f"target covers {area_frac:.1%} of the frame (< 5%)")
    if occluder:
        reasons.append(f"center ray occluded by '{occluder}'")
    return KeyframeFraming(
        t, round(inside, 4), round(area_frac, 4), occluder, not reasons, "; ".join(reasons)
    )


def framing_check(scene: SceneGraph, shots: Iterable[Shot] | None = None) -> FramingResult:
    """Every keyframe of every shot must frame its focus target (docs/08 §2)."""
    res = FramingResult(ok=True)
    for shot in sorted(shots if shots is not None else scene.shots, key=lambda s: s.order):
        target = scene.object(shot.focus_target)
        if target is None:
            res.ok = False
            res.shots[shot.id] = [KeyframeFraming(0.0, 0, 0, None, False, "focus target missing")]
            continue
        kfs = [
            framing_keyframe(scene, target, k.position, k.look_at, k.focal_length_mm, k.roll_deg, k.t)
            for k in shot.keyframes
        ]
        res.shots[shot.id] = kfs
        res.ok = res.ok and all(k.ok for k in kfs)
    return res


# ================================================================ EV-1 expectations
def env_expectations(expect: dict[str, Any], scene: SceneGraph) -> tuple[int, int, list[str]]:
    """(satisfied, total, failures) for expect.time_of_day / weather / preset (value or list of values)."""
    sat, tot, fails = 0, 0, []
    for key in ("time_of_day", "weather", "preset"):
        if key not in expect:
            continue
        allowed = expect[key] if isinstance(expect[key], list) else [expect[key]]
        if key == "preset":
            shot = min(scene.shots, key=lambda s: s.order)
            got: Any = shot.preset
        else:
            got = getattr(scene.environment, key)
        tot += 1
        if got in allowed:
            sat += 1
        else:
            fails.append(f"{key}: expected {allowed}, got {got}")
    return sat, tot, fails


# ================================================================ EV-2 checks
COLOR_FAMILIES = (
    "red",
    "orange",
    "yellow",
    "green",
    "cyan",
    "blue",
    "purple",
    "pink",
    "brown",
    "white",
    "black",
    "gray",
)


def color_family(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    mx, mn = max(r, g, b), min(r, g, b)
    v, s = mx, (0.0 if mx == 0 else (mx - mn) / mx)
    if v < 0.18:
        return "black"
    if s < 0.18:
        return "white" if v > 0.82 else "gray"
    d = mx - mn
    if mx == r:
        hue = 60 * (((g - b) / d) % 6)
    elif mx == g:
        hue = 60 * ((b - r) / d + 2)
    else:
        hue = 60 * ((r - g) / d + 4)
    if hue < 15 or hue >= 345:
        return "brown" if v < 0.55 and s > 0.3 and hue < 15 else "red"
    if hue < 45:
        return "brown" if v < 0.65 else "orange"
    if hue < 70:
        return "yellow" if v >= 0.55 else "brown"
    if hue < 165:
        return "green"
    if hue < 195:
        return "cyan"
    if hue < 255:
        return "blue"
    if hue < 290:
        return "purple"
    return "pink"


def object_color(obj: SceneObject) -> str:
    if obj.color:
        return obj.color
    from app.schemas.categories import default_color

    return default_color(obj.category)


def effective_dims(obj: SceneObject) -> list[float]:
    return [obj.dimensions[i] * obj.scale[i] for i in range(3)]


def world_center(scene: SceneGraph, obj: SceneObject) -> mu.V3:
    lo, hi = cam.object_world_aabb(scene, obj)
    return ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2)


def resolve_ref(spec: dict[str, Any], scene: SceneGraph, before_ids: set[str] | None = None) -> list[str]:
    """Object ids a target spec refers to. new=True restricts to objects absent from `before_ids`.

    Category candidates (with equivalents) are narrowed to name matches when any exist; without category
    candidates, name matching over all objects is used.
    """
    objs = sorted(scene.objects, key=lambda o: o.id)
    if spec.get("new"):
        objs = [o for o in objs if before_ids is None or o.id not in before_ids]
    cat = spec.get("category")
    # without an explicit name, the ref itself is the name hint ("van", "barrel_new" -> "barrel")
    name = (
        spec.get("name") or re.sub(r"(_new|_?\d+)$", "", str(spec.get("ref", ""))).replace("_", " ") or None
    )
    cands = [o for o in objs if cat and category_matches(str(cat), o.category)]
    if cands and name:
        named = [o for o in cands if name_matches(str(name), o)]
        cands = named or cands
    if not cands and name:
        cands = [o for o in objs if name_matches(str(name), o)]
    return [o.id for o in cands]


def count_matching(scene: SceneGraph, category: str | None, name: str | None) -> int:
    req = {"category": category, "name": name}
    return sum(1 for o in scene.objects if object_matches(req, o))


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _first_shot(scene: SceneGraph) -> Shot:
    return min(scene.shots, key=lambda s: (s.order, s.id))


def _cam_stats(scene: SceneGraph) -> tuple[float, float]:
    shot = _first_shot(scene)
    target = scene.object(shot.focus_target)
    c = world_center(scene, target) if target is not None else (0.0, 0.0, 0.0)
    focals = [k.focal_length_mm for k in shot.keyframes]
    dists = [mu.norm(mu.sub(mu.v3(k.position), c)) for k in shot.keyframes]
    return sum(focals) / len(focals), sum(dists) / len(dists)


DEFAULT_MIN_ABS = {"position": 0.05, "rotation_deg": 5.0, "scale": 0.01, "dimensions": 0.01}


@dataclass
class CheckResult:
    check: dict[str, Any]
    ok: bool
    detail: str = ""


def _quant(values: list[bool], quantifier: str) -> bool:
    if not values:
        return False
    return all(values) if quantifier == "all" else any(values)


def evaluate_check(
    check: dict[str, Any],
    before: SceneGraph,
    after: SceneGraph,
    refs: dict[str, list[str]],
    quant: dict[str, str],
) -> CheckResult:
    t = check["type"]
    ref = check.get("id_ref")
    ids = refs.get(ref, []) if ref else []
    q = quant.get(ref, "any") if ref else "any"

    def pair(i: str) -> tuple[SceneObject | None, SceneObject | None]:
        return before.object(i), after.object(i)

    if t == "delta":
        fld, axis, sign = check["field"], int(check["axis"]), int(check["sign"])
        min_abs = float(check.get("min_abs", DEFAULT_MIN_ABS.get(fld, 0.01)))
        oks, ds = [], []
        for i in ids:
            b, a = pair(i)
            if b is None or a is None:
                continue
            d = float(getattr(a, fld)[axis]) - float(getattr(b, fld)[axis])
            if fld == "rotation_deg":
                d = _wrap_deg(d)
            ds.append(round(d, 4))
            oks.append(d >= min_abs if sign > 0 else d <= -min_abs if sign < 0 else abs(d) >= min_abs)
        return CheckResult(check, _quant(oks, q), f"deltas={ds}")
    if t == "size":
        sign, min_ratio = int(check["sign"]), float(check.get("min_ratio", 1.1))
        size_axis: Any = check.get("axis")
        oks, rs = [], []
        for i in ids:
            b, a = pair(i)
            if b is None or a is None:
                continue
            eb, ea = effective_dims(b), effective_dims(a)
            if size_axis is None:
                vb, va = math.prod(eb) ** (1 / 3), math.prod(ea) ** (1 / 3)
            elif size_axis == "xz":
                vb, va = max(eb[0], eb[2]), max(ea[0], ea[2])
            else:
                vb, va = eb[int(size_axis)], ea[int(size_axis)]
            r = va / vb if vb > 0 else math.inf
            rs.append(round(r, 3))
            oks.append(r >= min_ratio if sign > 0 else r <= 1.0 / min_ratio)
        return CheckResult(check, _quant(oks, q), f"ratios={rs}")
    if t == "color":
        hues = check["hue"] if isinstance(check["hue"], list) else [check["hue"]]
        fams = [color_family(object_color(a)) for i in ids if (a := after.object(i)) is not None]
        return CheckResult(check, _quant([f in hues for f in fams], q), f"families={fams}")
    if t == "count_delta":
        cb = count_matching(before, check.get("category"), check.get("name"))
        ca = count_matching(after, check.get("category"), check.get("name"))
        return CheckResult(check, ca - cb == int(check["delta"]), f"count {cb} -> {ca}")
    if t == "count":
        ca = count_matching(after, check.get("category"), check.get("name"))
        v = int(check["value"])
        ok = {"eq": ca == v, "ge": ca >= v, "le": ca <= v}[check.get("op", "eq")]
        return CheckResult(check, ok, f"count={ca}")
    if t == "absent":
        gone = [after.object(i) is None for i in ids]
        return CheckResult(check, _quant(gone, q), f"gone={gone}")
    if t == "env":
        allowed = check["value"] if isinstance(check["value"], list) else [check["value"]]
        got = getattr(after.environment, check["field"])
        return CheckResult(check, got in allowed, f"{check['field']}={got}")
    if t == "shot":
        got = getattr(_first_shot(after), check["field"])
        want = check["value"]
        if isinstance(want, float | int) and not isinstance(want, bool) and isinstance(got, float | int):
            ok = abs(float(got) - float(want)) <= float(check.get("tol", 0.26))
        else:
            ok = got == want
        return CheckResult(check, ok, f"{check['field']}={got}")
    if t == "shot_focus":
        got = _first_shot(after).focus_target
        return CheckResult(check, got in ids, f"focus_target={got}, wanted one of {ids}")
    if t == "duration_change":
        db, da = _first_shot(before).duration_s, _first_shot(after).duration_s
        d = da - db
        ok = d >= 0.25 if int(check["sign"]) > 0 else d <= -0.25
        return CheckResult(check, ok, f"duration {db} -> {da}")
    if t in ("zoom", "focal_change"):
        fb, distb = _cam_stats(before)
        fa, dista = _cam_stats(after)
        sign = int(check["sign"])
        focal_ok = fa >= fb * 1.05 if sign > 0 else fa <= fb / 1.05
        dist_ok = dista <= distb * 0.95 if sign > 0 else dista >= distb * 1.05
        ok = focal_ok or (t == "zoom" and dist_ok)
        return CheckResult(check, ok, f"focal {fb:.1f}->{fa:.1f}, distance {distb:.2f}->{dista:.2f}")
    if t == "focal":
        fs = [k.focal_length_mm for k in _first_shot(after).keyframes]
        ok = all(abs(f - float(check["value"])) <= float(check.get("tol", 2.0)) for f in fs)
        return CheckResult(check, ok, f"focals={fs}")
    if t == "field":
        vals = [getattr(a, check["field"]) for i in ids if (a := after.object(i)) is not None]
        return CheckResult(check, _quant([v == check["value"] for v in vals], q), f"values={vals}")
    if t == "support":
        on = refs.get(check["on_ref"], [])
        oks = []
        for i in ids:
            a = after.object(i)
            if a is None:
                continue
            if a.supported_by in on:
                oks.append(True)
                continue
            lo, hi = cam.object_world_aabb(after, a)
            hit = False
            for j in on:
                s = after.object(j)
                if s is None:
                    continue
                slo, shi = cam.object_world_aabb(after, s)
                overlap = lo[0] < shi[0] and hi[0] > slo[0] and lo[2] < shi[2] and hi[2] > slo[2]
                hit = hit or (overlap and abs(lo[1] - shi[1]) <= 0.02)
            oks.append(hit)
        return CheckResult(check, _quant(oks, q), f"on={on}")
    if t in ("near", "closer", "relative", "same_dims"):
        to = refs.get(check["to_ref"], [])
        oks, info = [], []
        for i in ids:
            a = after.object(i)
            if a is None:
                continue
            others = [o for j in to if j != i and (o := after.object(j)) is not None]
            if not others:
                continue
            if t == "same_dims":
                ea = effective_dims(a)
                same = any(
                    all(abs(ea[k] - eo[k]) <= 0.05 * max(eo[k], 1e-6) for k in range(3))
                    for eo in (effective_dims(o) for o in others)
                )
                oks.append(same)
                continue
            center_a = world_center(after, a)
            if t == "relative":
                rel_axis, sign = int(check["axis"]), int(check["sign"])
                d = min((center_a[rel_axis] - world_center(after, o)[rel_axis] for o in others), key=abs)
                info.append(round(d, 3))
                oks.append(d > 0.05 if sign > 0 else d < -0.05)
                continue
            dist_a = min(mu.norm(mu.sub(center_a, world_center(after, o))) for o in others)
            info.append(round(dist_a, 3))
            if t == "near":
                oks.append(dist_a <= float(check["max_dist"]))
            else:
                b = before.object(i)
                bothers = [o for j in to if j != i and (o := before.object(j)) is not None]
                if b is None or not bothers:
                    continue
                dist_b = min(
                    mu.norm(mu.sub(world_center(before, b), world_center(before, o))) for o in bothers
                )
                oks.append(dist_a < dist_b - 0.1)
        return CheckResult(check, _quant(oks, q), f"values={info}")
    return CheckResult(check, False, f"unknown check type '{t}'")


CAMERA_CHECKS = {"shot", "shot_focus", "duration_change", "zoom", "focal_change", "focal"}


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 4) + 0.0
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    return value


def _diff_fields(a: dict[str, Any], b: dict[str, Any]) -> set[str]:
    ra, rb = _rounded(a), _rounded(b)
    return {k for k in set(ra) | set(rb) if ra.get(k) != rb.get(k)}


def untouched_violations(
    before: SceneGraph,
    after: SceneGraph,
    report: ValidationReport,
    *,
    targeted: set[str],
    allow: set[str],
    adds_objects: bool,
) -> list[str]:
    """Nodes not targeted by the instruction must be unchanged, except fields the validator fixed."""
    fixed: dict[str, set[str]] = {}
    for f in report.fixes:
        fixed.setdefault(f.id, set()).add(f.field.split(".")[0].split("[")[0])
    out: list[str] = []
    before_obj = {o.id: o for o in before.objects}
    for oid, ob in sorted(before_obj.items()):
        if oid in targeted:
            continue
        oa = after.object(oid)
        if oa is None:
            out.append(f"object '{oid}' was removed")
            continue
        changed = _diff_fields(ob.model_dump(mode="json"), oa.model_dump(mode="json")) - fixed.get(oid, set())
        if changed:
            out.append(f"object '{oid}' changed {sorted(changed)}")
    if "lights" not in allow:
        for lb in before.lights:
            if lb.attached_to in targeted:
                continue
            la = after.light(lb.id)
            if la is None:
                out.append(f"light '{lb.id}' was removed")
                continue
            changed = _diff_fields(lb.model_dump(mode="json"), la.model_dump(mode="json")) - fixed.get(
                lb.id, set()
            )
            if changed:
                out.append(f"light '{lb.id}' changed {sorted(changed)}")
        if not adds_objects:
            before_lights = {lt.id for lt in before.lights}
            out += [f"light '{lt.id}' was added" for lt in after.lights if lt.id not in before_lights]
    if "shots" not in allow:
        for sb in before.shots:
            sa = after.shot(sb.id)
            if sa is None:
                out.append(f"shot '{sb.id}' was removed")
                continue
            changed = _diff_fields(sb.model_dump(mode="json"), sa.model_dump(mode="json")) - fixed.get(
                sb.id, set()
            )
            if changed:
                out.append(f"shot '{sb.id}' changed {sorted(changed)}")
    if "environment" not in allow:
        changed = _diff_fields(
            before.environment.model_dump(mode="json"), after.environment.model_dump(mode="json")
        )
        if changed:
            out.append(f"environment changed {sorted(changed)}")
    return out


@dataclass
class EditEvaluation:
    ok: bool
    checks: list[CheckResult]
    violations: list[str]
    refs: dict[str, list[str]]
    unresolved: list[str]

    @property
    def checks_ok(self) -> bool:
        return all(c.ok for c in self.checks) and not self.unresolved


def evaluate_edit(
    expect: dict[str, Any], before: SceneGraph, after: SceneGraph, report: ValidationReport
) -> EditEvaluation:
    before_ids = {o.id for o in before.objects}
    refs: dict[str, list[str]] = {}
    quant: dict[str, str] = {}
    unresolved: list[str] = []
    targeted: set[str] = set()
    for spec in expect.get("targets", []):
        ref = spec["ref"]
        ids = resolve_ref(spec, after, before_ids) if spec.get("new") else resolve_ref(spec, before)
        refs[ref] = ids
        quant[ref] = spec.get("quantifier", "any")
        if not ids:
            unresolved.append(ref)
        if spec.get("role", "target") == "target" and not spec.get("new"):
            targeted |= set(ids)
    targeted |= {o.id for o in after.objects if o.id not in before_ids}
    checks = [evaluate_check(c, before, after, refs, quant) for c in expect.get("checks", [])]
    allow = set(expect.get("allow", []))
    types = {c["type"] for c in expect.get("checks", [])}
    if types & CAMERA_CHECKS or "apply_preset" in expect.get("ops_kinds", []):
        allow.add("shots")
    if "env" in types or "set_environment" in expect.get("ops_kinds", []):
        allow |= {"environment", "lights"}  # time of day / weather may legitimately relight the scene
    # removing an object may legitimately retarget shots / drop lights attached to it
    if any(o.id not in {x.id for x in after.objects} for o in before.objects if o.id in targeted):
        allow.add("shots")
    violations = untouched_violations(
        before,
        after,
        report,
        targeted=targeted,
        allow=allow,
        adds_objects=len(after.objects) > len(before.objects),
    )
    ev = EditEvaluation(False, checks, violations, refs, unresolved)
    ev.ok = ev.checks_ok and not violations
    return ev


# ================================================================ pipeline runs (lazy imports)
def _mod(name: str) -> Any:
    return importlib.import_module(name)


def _parse_raw(raw: str) -> dict[str, Any] | None:
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        m = re.search(r"\{.*\}", raw or "", re.S)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None


def prefix_scene(raw: str, *, prompt: str, scene_id: str, camera_preset: str | None) -> SceneGraph | None:
    """The scene the planner hands to the validator, rebuilt from the raw LLM output (no fixes)."""
    data = _parse_raw(raw)
    if data is None:
        return None
    planner = _mod("app.scene.planner")
    norm: Callable[..., dict[str, Any]] | None = getattr(planner, "_normalize", None)
    with_kf: Callable[[SceneGraph], SceneGraph] | None = getattr(planner, "_with_preset_keyframes", None)
    try:
        if norm is not None:
            data = norm(dict(data), prompt=prompt, scene_id=scene_id, camera_preset=camera_preset)
        scene = SceneGraph.model_validate(data)
        return with_kf(scene) if with_kf is not None else scene
    except Exception:
        return None


def run_ev1_item(item: dict[str, Any], provider: Any, judge: RecallJudge) -> dict[str, Any]:
    planner = _mod("app.scene.planner")
    validator = _mod("app.validate.validator")
    out: dict[str, Any] = {"id": item["id"], "tags": item.get("tags", [])}
    t0 = time.perf_counter()
    try:
        plan = planner.generate_scene(item["prompt"], provider=provider, scene_id="scn_eval")
    except Exception as e:
        out.update(json_valid=False, error=f"{type(e).__name__}: {getattr(e, 'code', '')} {str(e)[:300]}")
        out["latency_ms"] = {"scorer_total": round((time.perf_counter() - t0) * 1000.0, 3)}
        return out
    wall = (time.perf_counter() - t0) * 1000.0
    scene: SceneGraph = plan.scene
    pre = prefix_scene(plan.raw_output, prompt=item["prompt"], scene_id="scn_eval", camera_preset=None)
    pre_issues = validator.check_spatial(pre) if pre is not None else None
    post_issues = validator.check_spatial(scene)
    rec = judge.judge(item["prompt"], item.get("required_objects", []), scene)
    sat, tot, env_fails = env_expectations(item.get("expect", {}), scene)
    fr = framing_check(scene)
    out.update(
        json_valid=True,
        attempts=plan.attempts,
        model=plan.model,
        provider=plan.provider,
        prefix_schema_valid=pre is not None,
        prefix_spatial_valid=pre is not None and not pre_issues,
        prefix_issues=[i.message for i in (pre_issues or [])][:5],
        spatial_valid=not post_issues,
        spatial_issues=[f"{i.rule} {i.id}: {i.message}" for i in post_issues][:5],
        fixes=len(plan.report.fixes),
        recall_required=rec.required,
        recall_matched=rec.matched,
        recall_details=rec.details,
        env_satisfied=sat,
        env_total=tot,
        env_failures=env_fails,
        framing_ok=fr.ok,
        framing_failure=fr.first_failure(),
        objects=len(scene.objects),
        latency_ms={**{k: float(v) for k, v in plan.timings_ms.items()}, "scorer_total": round(wall, 3)},
    )
    return out


def aggregate_ev1(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    valid = [i for i in items if i.get("json_valid")]
    req = sum(i.get("recall_required", 0) for i in valid) + sum(
        i.get("recall_required_total", 0) for i in items if not i.get("json_valid")
    )
    totals = [i["latency_ms"].get("total", i["latency_ms"].get("scorer_total")) for i in valid]
    m: dict[str, Any] = {
        "n": n,
        "json_validity": pct(len(valid), n),
        "spatial_validity": pct(sum(1 for i in valid if i.get("spatial_valid")), n),
        "prefix_spatial_validity": pct(sum(1 for i in valid if i.get("prefix_spatial_valid")), n),
        "object_recall": pct(sum(i.get("recall_matched", 0) for i in valid), req),
        "object_recall_macro": pct(
            sum(i["recall_matched"] / i["recall_required"] for i in valid if i.get("recall_required")),
            sum(1 for i in valid if i.get("recall_required")),
        ),
        "framing_pass_rate": pct(sum(1 for i in valid if i.get("framing_ok")), n),
        "env_expectation": pct(
            sum(i.get("env_satisfied", 0) for i in valid), sum(i.get("env_total", 0) for i in valid)
        ),
        "ttfb_p50_s": _s(percentile(totals, 50)),
        "ttfb_p95_s": _s(percentile(totals, 95)),
        "mean_attempts": round(sum(i["attempts"] for i in valid) / len(valid), 3) if valid else None,
    }
    m["latency_ms"] = latency_table([i["latency_ms"] for i in items if "latency_ms" in i])
    return m


def _s(ms: float | None) -> float | None:
    return None if ms is None else round(ms / 1000.0, 4)


def latency_table(rows: list[dict[str, float]]) -> dict[str, dict[str, float | None]]:
    keys = sorted({k for r in rows for k in r})
    return {
        k: {
            "p50": _r3(percentile([r[k] for r in rows if k in r], 50)),
            "p95": _r3(percentile([r[k] for r in rows if k in r], 95)),
            "n": float(sum(1 for r in rows if k in r)),
        }
        for k in keys
    }


def _r3(v: float | None) -> float | None:
    return None if v is None else round(v, 3)


def run_ev2_item(
    item: dict[str, Any], base: SceneGraph | None, base_error: str | None, provider: Any
) -> dict[str, Any]:
    out: dict[str, Any] = {"id": item["id"], "ev1_id": item["ev1_id"], "tags": item.get("tags", [])}
    if base is None:
        out.update(ok=False, stage="base_generation", error=base_error or "base scene missing")
        return out
    editor = _mod("app.scene.editor")
    patch_engine = _mod("app.scene.patch_engine")
    validator = _mod("app.validate.validator")
    expect = item["expect"]
    lat: dict[str, float] = {}
    t0 = time.perf_counter()
    try:
        res = editor.chat_edit(base, item["instruction"], provider=provider)
    except Exception as e:
        out.update(ok=False, stage="chat_edit", error=f"{type(e).__name__}: {str(e)[:300]}")
        return out
    lat.update({f"chat_edit.{k}": float(v) for k, v in res.timings_ms.items()})
    lat["chat_edit"] = (time.perf_counter() - t0) * 1000.0
    kinds = sorted({op.op for op in res.ops})
    out["ops_kinds"] = kinds
    out["ops_kind_match"] = set(expect.get("ops_kinds", [])) <= set(kinds)
    t1 = time.perf_counter()
    try:
        patched = patch_engine.apply_patch(base, res.ops)
    except Exception as e:
        out.update(ok=False, stage="apply_patch", error=f"{type(e).__name__}: {str(e)[:300]}", latency_ms=lat)
        return out
    lat["apply_patch"] = (time.perf_counter() - t1) * 1000.0
    t2 = time.perf_counter()
    after, report = validator.validate_scene(patched, previous=base)
    lat["validate"] = (time.perf_counter() - t2) * 1000.0
    lat["edit_total"] = (time.perf_counter() - t0) * 1000.0
    out["latency_ms"] = {k: round(v, 3) for k, v in lat.items()}
    if after is None:
        out.update(ok=False, stage="validate", error="; ".join(i.message for i in report.errors)[:300])
        return out
    ev = evaluate_edit(expect, base, after, report)
    out.update(
        ok=ev.ok,
        stage="done",
        patch_applied=True,
        checks_ok=ev.checks_ok,
        untouched_ok=not ev.violations,
        checks=[{"type": c.check["type"], "ok": c.ok, "detail": c.detail} for c in ev.checks],
        violations=ev.violations[:10],
        unresolved=ev.unresolved,
        refs=ev.refs,
    )
    return out


def aggregate_ev2(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    applied = [i for i in items if i.get("patch_applied")]
    totals = [i["latency_ms"]["edit_total"] for i in items if "edit_total" in i.get("latency_ms", {})]
    m: dict[str, Any] = {
        "n": n,
        "edit_accuracy": pct(sum(1 for i in items if i.get("ok")), n),
        "edit_checks_pass": pct(sum(1 for i in applied if i.get("checks_ok")), n),
        "edit_untouched_ok": pct(sum(1 for i in applied if i.get("untouched_ok")), n),
        "edit_patch_applied": pct(len(applied), n),
        "edit_ops_kind_match": pct(sum(1 for i in items if i.get("ops_kind_match")), n),
        "edit_latency_p50_s": _s(percentile(totals, 50)),
        "edit_latency_p95_s": _s(percentile(totals, 95)),
        "failures_by_stage": _count(i.get("stage", "?") for i in items if not i.get("ok")),
    }
    m["latency_ms"] = latency_table([i["latency_ms"] for i in items if "latency_ms" in i])
    return m


def _count(xs: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items()))


# ================================================================ reports
def meets(key: str, value: float | None) -> str:
    if value is None:
        return "n/a"
    _, _, _, cmp, thr = TARGETS[key]
    if cmp == ">=":
        return "PASS" if value >= thr else "FAIL"
    if cmp == "<":
        return "PASS" if value < thr else "FAIL"
    return "-"


def find_previous(reports_dir: Path, suite: str, exclude: Path) -> dict[str, Any] | None:
    best: tuple[str, dict[str, Any]] | None = None
    for p in reports_dir.glob(f"*_{suite}_*.json"):
        if p.resolve() == exclude.resolve():
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if d.get("suite") != suite:
            continue
        key = str(d.get("created_at", ""))
        if best is None or key > best[0]:
            best = (key, d)
    return best[1] if best else None


def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.2f}" if abs(v) >= 1 or v == 0 else f"{v:.3f}"
    return str(v)


def render_markdown(report: dict[str, Any], previous: dict[str, Any] | None) -> str:
    suite = report["suite"]
    m = report["metrics"]
    lines = [
        f"# Eval report — {suite.upper()} — {report['provider']}",
        "",
        "| | |",
        "|---|---|",
        f"| Date | {report['created_at']} |",
        f"| Git commit | {report['git_commit']} |",
        f"| Dataset | {report['dataset']} ({report['dataset_version']}), {m['n']} items"
        + (f" (limit {report['limit']})" if report.get("limit") else "")
        + " |",
        f"| Provider / model | {report['provider']} / {', '.join(report['models']) or 'n/a'} |",
        f"| Prompt version | {report['prompt_version']} |",
        f"| Validator | {report['validator_version']} |",
        f"| Scorer / judge | {report['scorer_version']} / {report.get('judge_version', '-')} |",
        "",
        "## Metrics vs targets (docs/08 §1)",
        "",
        "| Metric | Value | Target | Status |" + (" Previous | Δ |" if previous else ""),
        "|---|---|---|---|" + ("---|---|" if previous else ""),
    ]
    prev_m = previous.get("metrics", {}) if previous else {}
    for key in SUITE_METRICS[suite]:
        label, unit, target, _, _ = TARGETS[key]
        v = m.get(key)
        row = f"| {label} | {_fmt(v)} {unit if v is not None else ''} | {target} {unit} | {meets(key, v)} |"
        if previous:
            pv = prev_m.get(key)
            delta = (
                _fmt(round(v - pv, 3))
                if isinstance(v, int | float) and isinstance(pv, int | float)
                else "n/a"
            )
            row += f" {_fmt(pv)} | {delta} |"
        lines.append(row)
    if previous:
        lines += ["", f"Previous run: {previous.get('created_at')} (commit {previous.get('git_commit')})."]
    else:
        lines += ["", "No previous report for this suite."]
    extra = {k: v for k, v in m.items() if k not in SUITE_METRICS[suite] and k not in ("latency_ms", "n")}
    if extra:
        lines += ["", "Other: " + ", ".join(f"{k}={_fmt(v)}" for k, v in extra.items())]
    lines += [
        "",
        "## Latency per stage (ms, server-side)",
        "",
        "| Stage | p50 | p95 | n |",
        "|---|---|---|---|",
    ]
    for k, row in m.get("latency_ms", {}).items():
        lines.append(f"| {k} | {_fmt(row['p50'])} | {_fmt(row['p95'])} | {int(row['n'] or 0)} |")
    lines += [
        "",
        "TTFB/edit latency here are server-side pipeline times; docs/08 defines them end to end "
        "in the client.",
        "",
        "## Failures (first 25)",
        "",
    ]
    fails = [i for i in report["items"] if not _item_ok(suite, i)]
    if not fails:
        lines.append("None.")
    for i in fails[:25]:
        lines.append(f"- `{i['id']}`: {_item_reason(suite, i)}")
    return "\n".join(lines) + "\n"


def _item_ok(suite: str, i: dict[str, Any]) -> bool:
    if suite == "ev2":
        return bool(i.get("ok"))
    return bool(
        i.get("json_valid")
        and i.get("spatial_valid")
        and i.get("framing_ok")
        and i.get("recall_matched") == i.get("recall_required")
    )


def _item_reason(suite: str, i: dict[str, Any]) -> str:
    if i.get("error"):
        return f"{i.get('stage', 'generate')}: {i['error']}"
    parts: list[str] = []
    if suite == "ev2":
        parts += [f"check {c['type']} failed ({c['detail']})" for c in i.get("checks", []) if not c["ok"]]
        parts += [f"unresolved ref {r}" for r in i.get("unresolved", [])]
        parts += i.get("violations", [])[:3]
        return "; ".join(parts) or "failed"
    if not i.get("spatial_valid"):
        parts.append("spatial: " + "; ".join(i.get("spatial_issues", [])[:2]))
    if not i.get("framing_ok"):
        parts.append("framing: " + str(i.get("framing_failure")))
    if i.get("recall_matched") != i.get("recall_required"):
        missing = [
            d["name"] for d in i.get("recall_details", []) if len(d.get("matched", [])) < d.get("count", 1)
        ]
        parts.append(f"recall {i.get('recall_matched')}/{i.get('recall_required')} missing {missing}")
    return "; ".join(parts)


def write_report(report: dict[str, Any], out_md: Path) -> tuple[Path, Path]:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json = out_md.with_suffix(".json")
    previous = find_previous(out_md.parent, report["suite"], out_json)
    report["previous"] = (
        {"created_at": previous.get("created_at"), "git_commit": previous.get("git_commit")}
        if previous
        else None
    )
    out_md.write_text(render_markdown(report, previous), encoding="utf-8")
    out_json.write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    return out_md, out_json


def _versions() -> tuple[str, str]:
    prompt_version, validator_version = "unknown", "unknown"
    with contextlib.suppress(ImportError):
        prompting = _mod("app.llm.prompting")
        planner_v = getattr(prompting, "PLANNER_PROMPT_VERSION", "?")
        prompt_version = f"{planner_v}/{getattr(prompting, 'EDITOR_PROMPT_VERSION', '?')}"
    with contextlib.suppress(ImportError, AttributeError):
        validator_version = str(_mod("app.validate.validator").VALIDATOR_VERSION)
    return prompt_version, validator_version


def build_report(
    suite: str, provider_name: str, items: list[dict[str, Any]], metrics: dict[str, Any], limit: int | None
) -> dict[str, Any]:
    prompt_version, validator_version = _versions()
    models = sorted({str(i["model"]) for i in items if i.get("model")})
    return {
        "suite": suite,
        "dataset": SUITE_FILES[suite],
        "dataset_version": dataset_version(),
        "provider": provider_name,
        "models": models,
        "prompt_version": prompt_version,
        "validator_version": validator_version,
        "scorer_version": SCORER_VERSION,
        "judge_version": JUDGE_VERSION if suite == "ev1" else None,
        "git_commit": git_commit(),
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "limit": limit,
        "metrics": metrics,
        "items": items,
    }


# ================================================================ CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=["ev1", "ev2"], required=True)
    ap.add_argument(
        "--provider", default=None, help="LLM provider name (default: env DE_LLM_PROVIDER or mock)"
    )
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--judge", choices=["heuristic", "llm"], default="heuristic")
    ap.add_argument("--out", type=Path, default=None, help="report .md path (a .json is written next to it)")
    args = ap.parse_args(argv)

    gateway = _mod("app.llm.gateway")
    provider = gateway.get_provider(args.provider)
    provider_name = str(getattr(provider, "name", args.provider or "unknown"))
    rows = (
        load_jsonl(EVAL_DIR / SUITE_FILES[args.suite])[: args.limit]
        if args.limit
        else load_jsonl(EVAL_DIR / SUITE_FILES[args.suite])
    )
    items: list[dict[str, Any]] = []
    if args.suite == "ev1":
        judge: RecallJudge = HeuristicJudge() if args.judge == "heuristic" else LLMJudge(provider)
        for n, row in enumerate(rows, 1):
            res = run_ev1_item(row, provider, judge)
            if not res.get("json_valid"):
                res["recall_required_total"] = sum(
                    int(r.get("count", 1)) for r in row.get("required_objects", [])
                )
            items.append(res)
            print(
                f"[{n}/{len(rows)}] {row['id']} valid={res.get('json_valid')} recall="
                f"{res.get('recall_matched')}/{res.get('recall_required')} framing={res.get('framing_ok')}"
            )
        metrics = aggregate_ev1(items)
    else:
        prompts = {r["id"]: r for r in load_jsonl(EVAL_DIR / SUITE_FILES["ev1"])}
        planner = _mod("app.scene.planner")
        cache: dict[str, tuple[SceneGraph | None, str | None]] = {}
        for n, row in enumerate(rows, 1):
            if row["ev1_id"] not in cache:
                try:
                    plan = planner.generate_scene(
                        prompts[row["ev1_id"]]["prompt"], provider=provider, scene_id="scn_eval"
                    )
                    cache[row["ev1_id"]] = (plan.scene, None)
                except Exception as e:
                    cache[row["ev1_id"]] = (None, f"{type(e).__name__}: {str(e)[:200]}")
            base, err = cache[row["ev1_id"]]
            res = run_ev2_item(row, base, err, provider)
            items.append(res)
            print(f"[{n}/{len(rows)}] {row['id']} ok={res.get('ok')} stage={res.get('stage')}")
        metrics = aggregate_ev2(items)
    report = build_report(args.suite, provider_name, items, metrics, args.limit)
    date = dt.date.today().isoformat()
    out = args.out or EVAL_DIR / "reports" / f"{date}_{args.suite}_{provider_name}.md"
    md, js = write_report(report, out)
    print(f"wrote {md} and {js}")
    for key in SUITE_METRICS[args.suite]:
        print(
            f"  {TARGETS[key][0]}: {_fmt(metrics.get(key))} (target {TARGETS[key][2]}) "
            f"{meets(key, metrics.get(key))}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
