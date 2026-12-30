"""Offline rule-based chat editor: (scene summary, instruction) -> {"ops": [...], "assistant_message": "..."}.

Directions are camera-relative ("left" = screen left, "forward"/"closer" = toward the camera, "back" =
away from it), derived from the first shot's first keyframe. Nothing is executed or evaluated.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from typing import Any

from app.llm.providers.mock_lexicon import (
    CAMERA_WORDS,
    COLORS,
    NOUNS,
    NUMBER_WORDS,
    TIME_WORDS,
    WEATHER_WORDS,
    match_noun,
    match_phrase,
    singular,
    slug,
    tokenize,
)
from app.llm.providers.mock_scene import (
    Focus,
    Placer,
    _near,
    parse_prompt,
    sky_for,
    sun_light,
)
from app.schemas.scene import MAX_SHOT_DURATION_S, MAX_SHOTS, MIN_SHOT_DURATION_S

NO_MATCH_MESSAGE = "I couldn't map that instruction to an edit; try 'move the car left by 2 m'."

PRONOUNS = frozenset({"it", "its", "them", "that", "this", "one", "itself", "him", "her"})
PLURAL_WORDS = frozenset({"all", "every", "each", "both", "everything"})
ORDINALS = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4, "last": -1}

MOVE_VERBS = frozenset(
    {
        "move",
        "shift",
        "slide",
        "push",
        "nudge",
        "bring",
        "drag",
        "position",
        "relocate",
        "put",
        "place",
        "raise",
        "lift",
        "lower",
        "drop",
    }
)
ROTATE_VERBS = frozenset({"rotate", "turn", "spin", "yaw", "swivel"})
SCALE_WORDS = {
    "bigger": "all",
    "larger": "all",
    "smaller": "all",
    "scale": "all",
    "resize": "all",
    "enlarge": "all",
    "shrink": "all",
    "grow": "all",
    "huge": "all",
    "tiny": "all",
    "taller": "y",
    "shorter": "y",
    "wider": "x",
    "narrower": "x",
    "thinner": "x",
    "longer": "z",
    "big": "all",
    "small": "all",
}
SHRINK_WORDS = frozenset({"smaller", "shrink", "shorter", "narrower", "thinner", "tiny", "small"})
COLOR_VERBS = frozenset(
    {"color", "colour", "paint", "recolor", "recolour", "make", "turn", "change", "set", "tint"}
)
ADD_VERBS = frozenset({"add", "insert", "create", "spawn", "include", "introduce"})
REMOVE_VERBS = frozenset({"remove", "delete", "erase", "eliminate", "hide"})
DUP_VERBS = frozenset({"duplicate", "copy", "clone", "replicate"})
RELATIONS: list[tuple[tuple[str, ...], str]] = [
    (("on", "top", "of"), "on"),
    (("next", "to"), "next"),
    (("in", "front", "of"), "front"),
    (("to", "the", "left", "of"), "left"),
    (("to", "the", "right", "of"), "right"),
    (("left", "of"), "left"),
    (("right", "of"), "right"),
    (("beside",), "next"),
    (("near",), "next"),
    (("by",), "next"),
    (("behind",), "behind"),
    (("on",), "on"),
    (("onto",), "on"),
    (("atop",), "on"),
    (("under",), "next"),
    (("towards",), "next"),
    (("toward",), "next"),
    (("around",), "next"),
    (("at",), "next"),
]
IGNORE_WORDS = frozenset(
    {
        "the",
        "and",
        "with",
        "into",
        "that",
        "this",
        "make",
        "turn",
        "left",
        "right",
        "forward",
        "forwards",
        "back",
        "backward",
        "backwards",
        "up",
        "down",
        "closer",
        "away",
        "higher",
        "lower",
        "farther",
        "further",
        "center",
        "centre",
        "middle",
        "meter",
        "meters",
        "metre",
        "metres",
        "degree",
        "degrees",
        "percent",
        "times",
        "bit",
        "little",
        "slightly",
        "lot",
        "much",
        "around",
        "next",
        "front",
        "behind",
        "top",
        "side",
        "all",
        "every",
        "both",
        "everything",
        "scene",
        "please",
        "can",
        "you",
        "could",
        "would",
        "want",
        "need",
        "should",
        "just",
        "now",
        "again",
        "more",
        "less",
        "too",
        "very",
        "rotate",
        "move",
        "color",
        "colour",
        "paint",
        "add",
        "remove",
        "delete",
        "duplicate",
        "copy",
        "clone",
        "lock",
        "unlock",
        "bigger",
        "smaller",
        "larger",
        "taller",
        "shorter",
        "wider",
        "narrower",
        "longer",
        "scale",
        "change",
        "set",
        "put",
        "place",
        "first",
        "second",
        "third",
        "last",
        "other",
        "another",
        "one",
    }
)
CAMERA_ONLY = {k: v for k, v in CAMERA_WORDS.items() if k not in ("truck", "track", "approach", "reveal")}


@dataclass
class Ctx:
    objects: dict[str, dict[str, Any]]
    lights: dict[str, dict[str, Any]]
    shot: dict[str, Any] | None  # the shot the current clause addresses (default: first in timeline order)
    env: dict[str, Any]
    floor: float
    back: tuple[float, float]  # unit xz vector from target toward camera
    right: tuple[float, float]
    ops: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    last_ref: list[str] = field(default_factory=list)
    id_counts: dict[str, int] = field(default_factory=dict)
    shots: list[dict[str, Any]] = field(default_factory=list)  # all shots, timeline order

    def all_ids(self) -> set[str]:
        ids = set(self.objects) | set(self.lights) | {str(s["id"]) for s in self.shots}
        if self.shot:
            ids.add(str(self.shot["id"]))
        return ids

    def new_id(self, base: str) -> str:
        b = slug(re.sub(r"_\d+$", "", base))[:40]
        taken = self.all_ids()
        n = 1
        while f"{b}_{n}" in taken:
            n += 1
        return f"{b}_{n}"


# ---------------------------------------------------------------- helpers
def _num(tok: str) -> float | None:
    if re.fullmatch(r"-?\d+(?:\.\d+)?", tok):
        return float(tok)
    if tok in NUMBER_WORDS and tok not in ("a", "an", "row", "line", "group", "crowd", "bunch", "some"):
        return float(NUMBER_WORDS[tok])
    return None


def _amount(tokens: list[str], units: tuple[str, ...]) -> float | None:
    """First number followed by one of `units` (or bare number when units contains "")."""
    for i, tok in enumerate(tokens):
        v = _num(tok)
        if v is None:
            continue
        unit = tokens[i + 1] if i + 1 < len(tokens) else ""
        if unit in units:
            if unit in ("cm", "centimeter", "centimeters", "centimetre", "centimetres"):
                return v / 100.0
            return v
    return None


def _distance(tokens: list[str]) -> float:
    d = _amount(
        tokens,
        (
            "m",
            "meter",
            "meters",
            "metre",
            "metres",
            "cm",
            "centimeter",
            "centimeters",
            "centimetre",
            "centimetres",
            "unit",
            "units",
            "feet",
            "foot",
            "ft",
        ),
    )
    if d is not None:
        return d
    text = " ".join(tokens)
    if any(w in text for w in ("a bit", "slightly", "a little", "a touch", "tiny bit")):
        return 0.5
    if any(w in text for w in ("a lot", "far", "much", "way")):
        return 3.0
    for i, tok in enumerate(tokens):  # "move the car left by 2"
        if tok == "by" and i + 1 < len(tokens) and (v := _num(tokens[i + 1])) is not None:
            return v
    return 1.0


def _bottom(o: dict[str, Any]) -> float:
    return float(o["position"][1]) - _h(o) / 2


def _h(o: dict[str, Any]) -> float:
    return float(o["dimensions"][1]) * float(o.get("scale", [1, 1, 1])[1])


def _footprint(o: dict[str, Any]) -> tuple[float, float, float]:
    s = o.get("scale", [1, 1, 1])
    w, h, d = (float(o["dimensions"][i]) * float(s[i]) for i in range(3))
    yaw = abs(float(o.get("rotation_deg", [0, 0, 0])[1])) % 180
    if 45 < yaw < 135:
        w, d = d, w
    return w, h, d


def _r3(v: list[float] | tuple[float, ...]) -> list[float]:
    return [round(float(c), 4) for c in v]


def _rank(category: str) -> int:
    fam = category.split(".", 1)[0]
    return {"vehicle": 5, "character": 4, "furniture": 3, "prop": 2, "light_fixture": 2, "nature": 1}.get(
        fam, 0
    )


def _placer(ctx: Ctx, exclude: set[str]) -> Placer:
    bx, _, bz = (float(c) for c in ctx.env.get("bounds", [100, 100, 100]))
    p = Placer((-min(bx, 60.0), -min(bz, 60.0)), (min(bx, 60.0), min(bz, 60.0)))
    for oid, o in ctx.objects.items():
        if oid in exclude or not o.get("solid", True) or o.get("category") == "structure.room":
            continue
        w, h, d = _footprint(o)
        x, y, z = (float(c) for c in o["position"])
        p.add(x, y, z, w, h, d)
    return p


# ---------------------------------------------------------------- reference resolution
def _match_objects(ctx: Ctx, tokens: list[str], text: str) -> tuple[list[str], bool]:
    """Objects referenced in `tokens` -> (ids, plural)."""
    if not tokens:
        return [], False
    # explicit ids
    ids = [
        oid for oid in sorted(ctx.objects, key=len, reverse=True) if re.search(rf"\b{re.escape(oid)}\b", text)
    ]
    if ids:
        return ids[:1] if len(ids) == 1 else ids, len(ids) > 1
    if any(t in PRONOUNS for t in tokens) and not any(match_noun(tokens, i) for i in range(len(tokens))):
        if ctx.last_ref:
            return list(ctx.last_ref), len(ctx.last_ref) > 1
        focus = str(ctx.shot["focus_target"]) if ctx.shot else None
        if focus and focus in ctx.objects:
            return [focus], False
        return ([next(iter(ctx.objects))] if ctx.objects else []), False
    # full names (longest first)
    by_name = sorted(ctx.objects.values(), key=lambda o: -len(str(o["name"])))
    for o in by_name:
        name = str(o["name"]).lower()
        if len(name) > 2 and re.search(rf"\b{re.escape(name)}s?\b", text):
            same = [x["id"] for x in ctx.objects.values() if str(x["name"]).lower() == name]
            plural = bool(re.search(rf"\b{re.escape(name)}s\b", text)) or any(
                t in PLURAL_WORDS for t in tokens
            )
            return _qualify(ctx, tokens, same, plural)
    # nouns -> categories / words
    for i in range(len(tokens)):
        m = match_noun(tokens, i)
        if m is None:
            continue
        key, name, n, plural = m
        words = [name, *name.split(), key, singular(tokens[i + n - 1])]
        cat = NOUNS[key].category
        cands = [oid for oid, o in ctx.objects.items() if o.get("category") == cat]
        word_hits = [
            oid
            for oid, o in ctx.objects.items()
            if any(re.search(rf"\b{re.escape(w)}", f"{o['name']} {oid}".lower()) for w in words if len(w) > 2)
        ]
        hits = [oid for oid in cands if oid in word_hits] or word_hits or cands
        if hits:
            return _qualify(ctx, tokens, hits, plural or any(t in PLURAL_WORDS for t in tokens))
    # other words that appear in an object's name, category or id (e.g. "neon", "wall")
    for tok in tokens:
        w = singular(tok)
        if len(w) < 3 or tok in IGNORE_WORDS or w in IGNORE_WORDS or _num(tok) is not None:
            continue
        hits = [
            oid
            for oid, o in ctx.objects.items()
            if re.search(rf"\b{re.escape(w)}", f"{o['name']} {o['category']} {oid}".lower())
        ]
        if hits:
            plural = tok != w or any(t in PLURAL_WORDS for t in tokens)
            return _qualify(ctx, tokens, hits, plural)
    return [], False


def _targets(ctx: Ctx, tokens: list[str], text: str) -> list[str]:
    """Referenced objects; a clause with no noun/pronoun/id continues with the previous clause's objects."""
    ids, _ = _match_objects(ctx, tokens, text)
    if ids:
        return ids
    return [i for i in ctx.last_ref if i in ctx.objects]


def _qualify(ctx: Ctx, tokens: list[str], hits: list[str], plural: bool) -> tuple[list[str], bool]:
    hits = sorted(
        hits, key=lambda s: (re.sub(r"\d+", "", s), int(m.group()) if (m := re.search(r"\d+$", s)) else 0)
    )
    colors = [t for t in tokens if t in COLORS]
    if colors and len(hits) > 1:
        c = colors[0]
        f = [
            h
            for h in hits
            if c in str(ctx.objects[h]["name"]).lower()
            or str(ctx.objects[h].get("color", "")).lower() == COLORS[c]
        ]
        hits = f or hits
    for t in tokens:
        if t in ORDINALS and len(hits) > 1:
            return [hits[ORDINALS[t]] if ORDINALS[t] < len(hits) else hits[-1]], False
    for i, t in enumerate(tokens):
        if (
            t in ("left", "leftmost", "right", "rightmost")
            and len(hits) > 1
            and i + 1 < len(tokens)
            and (t.endswith("most") or match_noun(tokens, i + 1) is not None)
        ):

            def sx(h: str) -> float:
                p = ctx.objects[h]["position"]
                return float(p[0]) * ctx.right[0] + float(p[2]) * ctx.right[1]

            return [min(hits, key=sx) if t.startswith("left") else max(hits, key=sx)], False
    if plural:
        return hits, True
    focus = str(ctx.shot["focus_target"]) if ctx.shot else ""
    return [focus if focus in hits else hits[0]], False


def _split_relation(tokens: list[str]) -> tuple[list[str], str | None, list[str]]:
    best: tuple[int, int, str] | None = None
    for words, rel in RELATIONS:
        n = len(words)
        for i in range(1, len(tokens) - n + 1):
            if tuple(tokens[i : i + n]) == words and (
                best is None or i < best[0] or (i == best[0] and n > best[1])
            ):
                best = (i, n, rel)
                break
    if best is None:
        return tokens, None, []
    i, n, rel = best
    return tokens[:i], rel, tokens[i + n :]


# ---------------------------------------------------------------- op builders
def _locked(ctx: Ctx, oid: str) -> bool:
    if ctx.objects[oid].get("locked"):
        ctx.errors.append(f"{oid} is locked; unlock it first (e.g. 'unlock the {ctx.objects[oid]['name']}').")
        return True
    return False


def _update(ctx: Ctx, oid: str, changes: dict[str, Any]) -> None:
    ctx.ops.append({"op": "update", "target": "object", "id": oid, "set": changes})
    ctx.objects[oid].update(copy.deepcopy(changes))


def _relative_spot(
    ctx: Ctx, w: float, h: float, d: float, anchor: dict[str, Any] | None, rel: str, exclude: set[str]
) -> tuple[float, float]:
    placer = _placer(ctx, exclude)
    if anchor is None:
        focus = ctx.objects.get(str(ctx.shot["focus_target"])) if ctx.shot else None
        anchor = focus or (next(iter(ctx.objects.values())) if ctx.objects else None)
    if anchor is None:
        return 0.0, 0.0
    ax, _, az = (float(c) for c in anchor["position"])
    aw, _, ad = _footprint(anchor)
    gap = 0.4
    rx, rz = ctx.right
    bx, bz = ctx.back
    side = max(aw, ad) / 2 + max(w, d) / 2 + gap
    first: list[tuple[float, float]] = []
    if rel == "left":
        first = [(ax - rx * side, az - rz * side)]
    elif rel == "right":
        first = [(ax + rx * side, az + rz * side)]
    elif rel == "behind":
        first = [(ax - bx * side, az - bz * side)]
    elif rel == "front":
        first = [(ax + bx * side, az + bz * side)]
    else:
        first = [(ax + rx * side, az + rz * side), (ax - rx * side, az - rz * side)]
    cands = first + _near(Focus(ax, az, aw / 2, ad / 2), w, d)
    return placer.place(cands, w, h, d, ctx.floor + h / 2, margin=0.2)


def op_move(ctx: Ctx, tokens: list[str], text: str) -> None:
    before, rel, after = _split_relation(tokens)
    targets = _targets(ctx, before if rel else tokens, text if not rel else " ".join(before))
    if not targets:
        return
    anchor_ids, _ = _match_objects(ctx, after, " ".join(after)) if rel else ([], False)
    anchor_ids = [a for a in anchor_ids if a not in targets]
    for oid in targets:
        if _locked(ctx, oid):
            continue
        o = ctx.objects[oid]
        x, y, z = (float(c) for c in o["position"])
        w, h, d = _footprint(o)
        changes: dict[str, Any] = {}
        # absolute "to x, y, z" / "to x, z"
        tail = text.rsplit(" to ", 1)[1] if " to " in text else ""
        nums = [float(v) for v in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", tail)]
        if len(nums) >= 2 and not rel and not any(t in ("m", "meters", "meter") for t in tokens):
            if len(nums) >= 3:
                x, y, z = nums[0], nums[1], nums[2]
            else:
                x, z = nums[0], nums[1]
            changes["position"] = _r3([x, y, z])
        elif rel and anchor_ids:
            anchor = ctx.objects[anchor_ids[0]]
            if rel == "on":
                top = float(anchor["position"][1]) + _h(anchor) / 2
                changes = {
                    "position": _r3(
                        [float(anchor["position"][0]), top + h / 2, float(anchor["position"][2])]
                    ),
                    "support": "on_object",
                    "supported_by": anchor["id"],
                }
            else:
                nx, nz = _relative_spot(ctx, w, h, d, anchor, rel, {oid})
                ny = ctx.floor + h / 2 if o.get("support") in ("grounded", "on_object") else y
                changes = {"position": _r3([nx, ny, nz])}
                if o.get("support") == "on_object":
                    changes.update({"support": "grounded", "supported_by": None})
        elif any(t in ("center", "centre", "middle", "origin") for t in tokens):
            changes["position"] = _r3([0.0, y, 0.0])
        else:
            dist = _distance(tokens)
            dx = dz = dy = 0.0
            for t in tokens:
                if t in ("left", "leftward", "leftwards"):
                    dx -= ctx.right[0] * dist
                    dz -= ctx.right[1] * dist
                elif t in ("right", "rightward", "rightwards"):
                    dx += ctx.right[0] * dist
                    dz += ctx.right[1] * dist
                elif t in ("forward", "forwards", "closer", "front", "foreground", "nearer"):
                    dx += ctx.back[0] * dist
                    dz += ctx.back[1] * dist
                elif t in ("back", "backward", "backwards", "away", "farther", "further", "background"):
                    dx -= ctx.back[0] * dist
                    dz -= ctx.back[1] * dist
                elif t in ("up", "upward", "upwards", "higher", "raise", "lift", "above"):
                    dy += dist
                elif t in ("down", "downward", "downwards", "lower", "below"):
                    dy -= dist
            if dx == dz == dy == 0.0:
                continue
            ny = y + dy
            floor_y = ctx.floor + h / 2
            if dy > 0 and o.get("support") == "grounded":
                changes["support"] = "flying"
            if dy < 0 and ny <= floor_y + 1e-6:
                ny = floor_y
                if o.get("support") in ("flying", "hanging"):
                    changes["support"] = "grounded"
            changes["position"] = _r3([x + dx, ny, z + dz])
            if o.get("support") == "on_object" and (dx or dz):
                changes.update(
                    {"support": "grounded", "supported_by": None, "position": _r3([x + dx, floor_y, z + dz])}
                )
        if changes:
            _update(ctx, oid, changes)
            ctx.notes.append(f"moved {o['name']}")
    ctx.last_ref = targets


def op_rotate(ctx: Ctx, tokens: list[str], text: str) -> None:
    targets = _targets(ctx, tokens, text)
    for oid in targets:
        if _locked(ctx, oid):
            continue
        o = ctx.objects[oid]
        deg = _amount(tokens, ("degree", "degrees", "deg", "°"))
        absolute = deg is not None and any(
            t == "to" and i + 1 < len(tokens) and _num(tokens[i + 1]) is not None
            for i, t in enumerate(tokens)
        )
        if deg is None:
            deg = 180.0 if "around" in tokens else 90.0 if "sideways" in tokens else 45.0
        if any(t in ("right", "clockwise", "cw") for t in tokens) and "counterclockwise" not in tokens:
            deg = -deg
        rot = [float(c) for c in o.get("rotation_deg", [0, 0, 0])]
        ry = deg if absolute else rot[1] + deg
        ry = ((ry + 180.0) % 360.0) - 180.0
        _update(ctx, oid, {"rotation_deg": _r3([rot[0], ry, rot[2]])})
        ctx.notes.append(f"rotated {o['name']} {'to' if absolute else 'by'} {abs(deg):g}°")
    ctx.last_ref = targets or ctx.last_ref


def op_scale(ctx: Ctx, tokens: list[str], text: str, word: str) -> None:
    targets = _targets(ctx, tokens, text)
    axis = SCALE_WORDS[word]
    shrink = word in SHRINK_WORDS
    pct = _amount(tokens, ("%", "percent", "per"))
    times = _amount(tokens, ("times", "x"))
    if "twice" in tokens or "double" in tokens:
        times = 2.0
    if "half" in tokens or "halve" in tokens:
        times = 0.5
    if times is not None and times > 0:
        f = times if not shrink or times < 1 else 1.0 / times
    elif pct is not None:
        f = 1.0 - pct / 100.0 if shrink else 1.0 + pct / 100.0
    else:
        f = 0.8 if shrink else 1.25
    f = max(f, 0.05)
    for oid in targets:
        if _locked(ctx, oid):
            continue
        o = ctx.objects[oid]
        dims = [float(c) for c in o["dimensions"]]
        idx = {"all": (0, 1, 2), "x": (0,), "y": (1,), "z": (2,)}[axis]
        new = [min(max(dims[i] * f, 0.01), 200.0) if i in idx else dims[i] for i in range(3)]
        bottom = _bottom(o)
        sy = float(o.get("scale", [1, 1, 1])[1])
        pos = [float(c) for c in o["position"]]
        if o.get("support") in ("grounded", "on_object"):
            pos[1] = bottom + new[1] * sy / 2
        _update(ctx, oid, {"dimensions": _r3(new), "position": _r3(pos)})
        ctx.notes.append(f"scaled {o['name']} ×{f:.2g}")
    ctx.last_ref = targets or ctx.last_ref


def op_color(ctx: Ctx, tokens: list[str], text: str, color_word: str) -> None:
    obj_tokens = [t for t in tokens if t != color_word]
    targets = _targets(ctx, obj_tokens, " ".join(obj_tokens))
    for oid in targets:
        if _locked(ctx, oid):
            continue
        o = ctx.objects[oid]
        name = str(o["name"])
        words = name.split()
        if words and words[0].lower() in COLORS:
            words = words[1:]
        new_name = f"{color_word} {' '.join(words)}".strip()[:120]
        _update(ctx, oid, {"color": COLORS[color_word], "name": new_name})
        ctx.notes.append(f"made {name} {color_word}")
    ctx.last_ref = targets or ctx.last_ref


def _object_value(ctx: Ctx, key: str, name: str, color_word: str | None) -> dict[str, Any]:
    noun = NOUNS[key]
    w, h, d = noun.dimensions()
    return {
        "id": ctx.new_id(name),
        "name": f"{color_word} {name}" if color_word else name,
        "category": noun.category,
        "asset": {"kind": "primitive", "shape": noun.shape},
        "position": [0.0, round(ctx.floor + h / 2, 4), 0.0],
        "rotation_deg": [0.0, 0.0, 0.0],
        "dimensions": [w, h, d],
        "color": COLORS[color_word] if color_word else noun.default_color(),
        "material_hint": noun.material,
        "support": "grounded",
        "solid": noun.solid,
    }


def _add_object(ctx: Ctx, value: dict[str, Any]) -> None:
    ctx.ops.append({"op": "add", "target": "object", "value": value})
    ctx.objects[value["id"]] = copy.deepcopy(value)


def _maybe_bulb(ctx: Ctx, obj: dict[str, Any]) -> None:
    cat = obj["category"]
    dark = ctx.env.get("time_of_day") in ("night", "dusk", "dawn")
    if len(ctx.lights) >= 16:
        return
    if (cat == "prop.streetlamp" and dark) or cat in ("light_fixture.lamp", "light_fixture.lantern"):
        x, y, z = obj["position"]
        top = float(y) + float(obj["dimensions"][1]) / 2
        lid = ctx.new_id(f"{obj['id']}_bulb")
        light = {
            "id": lid,
            "type": "point",
            "color": "#ffb36b",
            "intensity": 3.0 if cat == "prop.streetlamp" else 1.5,
            "position": _r3([float(x), top - 0.1, float(z)]),
            "attached_to": obj["id"],
        }
        ctx.ops.append({"op": "add", "target": "light", "value": light})
        ctx.lights[lid] = light


def op_add(ctx: Ctx, tokens: list[str], text: str) -> None:
    before, rel, after = _split_relation(tokens)
    anchor_ids, _ = _match_objects(ctx, after, " ".join(after)) if rel else ([], False)
    anchor = ctx.objects[anchor_ids[0]] if anchor_ids else None
    parsed = parse_prompt(" ".join(before))
    if not parsed.mentions:
        if any(t in ("light", "lights", "spotlight", "lamp") for t in before):
            lid = ctx.new_id("key_light")
            ref = anchor or (ctx.objects.get(str(ctx.shot["focus_target"])) if ctx.shot else None)
            px, pz = (float(ref["position"][0]), float(ref["position"][2])) if ref else (0.0, 0.0)
            light = {
                "id": lid,
                "type": "point",
                "color": "#fff1d6",
                "intensity": 3.0,
                "position": _r3([px + 1.5 * ctx.back[0], 3.0, pz + 1.5 * ctx.back[1]]),
            }
            ctx.ops.append({"op": "add", "target": "light", "value": light})
            ctx.lights[lid] = light
            ctx.notes.append("added a light")
        return
    added: list[str] = []
    for m in parsed.mentions:
        for _ in range(min(m.count, 20)):
            value = _object_value(ctx, m.noun.key, m.name, m.color_word)
            w, h, d = (float(c) for c in value["dimensions"])
            if rel == "on" and anchor is not None:
                top = float(anchor["position"][1]) + _h(anchor) / 2
                n_on = sum(1 for o in ctx.objects.values() if o.get("supported_by") == anchor["id"])
                ax = float(anchor["position"][0]) + (-0.25, 0.25, 0.0)[n_on % 3] * max(
                    _footprint(anchor)[0] - w, 0
                )
                value["position"] = _r3([ax, top + h / 2, float(anchor["position"][2])])
                value["support"], value["supported_by"] = "on_object", anchor["id"]
            else:
                nx, nz = _relative_spot(ctx, w, h, d, anchor, rel or "next", set())
                value["position"] = _r3([nx, ctx.floor + h / 2, nz])
            _add_object(ctx, value)
            _maybe_bulb(ctx, value)
            added.append(value["id"])
        ctx.notes.append(f"added {m.count if m.count > 1 else 'a'} {m.name}{'s' if m.count > 1 else ''}")
    ctx.last_ref = added or ctx.last_ref


def _best_focus(ctx: Ctx, exclude: set[str]) -> str | None:
    rest = [
        o for oid, o in ctx.objects.items() if oid not in exclude and o.get("category") != "structure.room"
    ]
    if not rest:
        return None
    return str(max(rest, key=lambda o: (_rank(str(o["category"])), -list(ctx.objects).index(o["id"])))["id"])


def _retarget(ctx: Ctx, new_focus: str) -> None:
    assert ctx.shot is not None
    sid = str(ctx.shot["id"])
    ctx.ops.append({"op": "update", "target": "shot", "id": sid, "set": {"focus_target": new_focus}})
    ctx.shot["focus_target"] = new_focus
    preset = str(ctx.shot.get("preset", "dolly_in"))
    _apply_preset(ctx, "static" if preset == "custom" else preset, ctx.shot.get("preset_params"))


def _apply_preset(ctx: Ctx, preset: str, params: dict[str, Any] | None) -> None:
    assert ctx.shot is not None
    op: dict[str, Any] = {"op": "apply_preset", "shot_id": ctx.shot["id"], "preset": preset}
    clean = {k: float(v) for k, v in (params or {}).items() if isinstance(v, int | float)}
    if clean:
        op["preset_params"] = clean
    ctx.ops.append(op)
    ctx.shot["preset"] = preset
    ctx.shot["preset_params"] = clean or None


def op_remove(ctx: Ctx, tokens: list[str], text: str) -> None:
    targets, _ = _match_objects(ctx, tokens, text)
    removed: set[str] = set()
    for oid in targets:
        if _locked(ctx, oid):
            continue
        removed.add(oid)
    if not removed:
        return
    if ctx.shot and ctx.shot.get("focus_target") in removed:
        nf = _best_focus(ctx, removed)
        if nf is None:
            ctx.errors.append(
                "I can't remove every object: a scene needs at least one object for the camera."
            )
            return
        _retarget(ctx, nf)
    for oid, o in list(ctx.objects.items()):
        if oid in removed:
            continue
        if o.get("supported_by") in removed:
            _update(
                ctx,
                oid,
                {
                    "support": "grounded",
                    "supported_by": None,
                    "position": _r3([o["position"][0], ctx.floor + _h(o) / 2, o["position"][2]]),
                },
            )
        if o.get("parent_id") in removed:
            _update(ctx, oid, {"parent_id": None})
    for oid in sorted(removed, key=list(ctx.objects).index):
        name = ctx.objects[oid]["name"]
        ctx.ops.append({"op": "remove", "target": "object", "id": oid})
        del ctx.objects[oid]
        for lid in [lid for lid, lt in ctx.lights.items() if lt.get("attached_to") == oid]:
            del ctx.lights[lid]  # the patch engine removes attached lights itself
        ctx.notes.append(f"removed {name}")
    ctx.last_ref = []


def op_duplicate(ctx: Ctx, tokens: list[str], text: str) -> None:
    targets = _targets(ctx, tokens, text)
    n = int(_amount(tokens, ("times", "copies", "copy")) or 1)
    added: list[str] = []
    for oid in targets:
        src = ctx.objects[oid]
        for _ in range(max(1, min(n, 10))):
            value = {k: copy.deepcopy(v) for k, v in src.items() if k not in ("locked",)}
            value["id"] = ctx.new_id(oid)
            w, h, d = _footprint(src)
            if src.get("support") == "on_object":
                value["support"] = "grounded"
                value.pop("supported_by", None)
            nx, nz = _relative_spot(ctx, w, h, d, src, "right", set())
            y = (
                float(src["position"][1])
                if src.get("support") in ("flying", "hanging")
                else ctx.floor + h / 2
            )
            value["position"] = _r3([nx, y, nz])
            _add_object(ctx, value)
            added.append(value["id"])
        ctx.notes.append(f"duplicated {src['name']}")
    ctx.last_ref = added or ctx.last_ref


def op_lock(ctx: Ctx, tokens: list[str], text: str, lock: bool) -> None:
    targets = _targets(ctx, [t for t in tokens if t not in ("lock", "unlock")], text)
    for oid in targets:
        ctx.ops.append({"op": "update", "target": "object", "id": oid, "set": {"locked": lock}})
        ctx.objects[oid]["locked"] = lock
        ctx.notes.append(f"{'locked' if lock else 'unlocked'} {ctx.objects[oid]['name']}")
    ctx.last_ref = targets or ctx.last_ref


def op_environment(ctx: Ctx, tod: str | None, weather: str | None) -> None:
    changes: dict[str, Any] = {}
    new_tod = tod or str(ctx.env.get("time_of_day", "day"))
    new_weather = weather or str(ctx.env.get("weather", "clear"))
    if tod:
        changes["time_of_day"] = tod
    if weather:
        changes["weather"] = weather
    changes["sky"] = sky_for(new_tod, new_weather)
    ctx.ops.append({"op": "set_environment", "set": changes})
    ctx.env.update({k: v for k, v in changes.items() if k != "sky"})
    sun = sun_light(new_tod, new_weather)
    suns = [lid for lid, lt in ctx.lights.items() if lt.get("type") == "sun"]
    if suns:
        upd = {"color": sun["color"], "intensity": sun["intensity"], "direction": sun["direction"]}
        ctx.ops.append({"op": "update", "target": "light", "id": suns[0], "set": upd})
        ctx.lights[suns[0]].update(upd)
    elif len(ctx.lights) < 16:
        sun["id"] = ctx.new_id(str(sun["id"]))
        ctx.ops.append({"op": "add", "target": "light", "value": sun})
        ctx.lights[str(sun["id"])] = sun
    if tod in ("night", "dusk"):
        lit = {lt.get("attached_to") for lt in ctx.lights.values()}
        for o in list(ctx.objects.values()):
            if o.get("category") == "prop.streetlamp" and o["id"] not in lit:
                _maybe_bulb(ctx, o)
    ctx.notes.append(
        f"set {'time to ' + tod.replace('_', ' ') if tod else ''}"
        f"{' and ' if tod and weather else ''}{'weather to ' + weather if weather else ''}"
    )


def _scaled_keyframes(
    shot: dict[str, Any], new_duration: float, focal_factor: float = 1.0
) -> list[dict[str, Any]]:
    old = float(shot["duration_s"])
    kfs = copy.deepcopy(shot.get("keyframes") or [])
    for i, k in enumerate(kfs):
        k["t"] = round(float(k["t"]) * new_duration / old, 4) if old > 0 else 0.0
        k["focal_length_mm"] = round(
            min(max(float(k.get("focal_length_mm", 35.0)) * focal_factor, 10.0), 300.0), 3
        )
        if i == len(kfs) - 1:
            k["t"] = round(new_duration, 4)
    if kfs:
        kfs[0]["t"] = 0.0
    return kfs


def op_camera(ctx: Ctx, tokens: list[str], text: str) -> bool:
    if ctx.shot is None:
        ctx.errors.append("The scene has no shot to change.")
        return True
    shot = ctx.shot
    sid = str(shot["id"])
    preset = str(shot.get("preset", "dolly_in"))
    params: dict[str, Any] = dict(shot.get("preset_params") or {})
    joined = " ".join(tokens)
    # focus
    if "focus" in tokens or "frame" in tokens or "look at" in joined or "point at" in joined:
        idx = max((i for i, t in enumerate(tokens) if t in ("focus", "frame", "at", "on")), default=0)
        targets, _ = _match_objects(ctx, tokens[idx + 1 :] or tokens, " ".join(tokens[idx + 1 :]) or text)
        if targets:
            _retarget(ctx, targets[0])
            ctx.notes.append(f"camera now focuses on {ctx.objects[targets[0]]['name']}")
            ctx.last_ref = targets[:1]
            return True
    # zoom
    if "zoom" in tokens:
        out = "out" in tokens
        base = float(
            params.get("focal_length_mm")
            or (shot["keyframes"][0]["focal_length_mm"] if shot.get("keyframes") else 35.0)
        )
        factor = 1 / 1.5 if out else 1.5
        new_f = round(min(max(base * factor, 10.0), 300.0), 3)
        if preset == "custom":
            kfs = _scaled_keyframes(shot, float(shot["duration_s"]), new_f / base)
            ctx.ops.append({"op": "update", "target": "shot", "id": sid, "set": {"keyframes": kfs}})
            shot["keyframes"] = kfs
        else:
            params["focal_length_mm"] = new_f
            _apply_preset(ctx, preset, params)
        ctx.notes.append(f"zoomed {'out' if out else 'in'} to {new_f:g} mm")
        return True
    # duration
    dur = _amount(tokens, ("s", "sec", "secs", "second", "seconds"))
    faster = any(t in ("faster", "quicker", "speed", "shorter") for t in tokens)
    slower = any(t in ("slower", "longer", "slow") for t in tokens)
    new_dur: float | None = None
    if dur is not None:
        new_dur = dur
    elif faster and not slower:
        new_dur = float(shot["duration_s"]) * 0.7
    elif slower:
        new_dur = float(shot["duration_s"]) * 1.3
    # preset
    new_preset: str | None = None
    for i in range(len(tokens)):
        cm = match_phrase(tokens, i, CAMERA_ONLY)
        if cm is not None:
            new_preset = cm[0]
            break
    if new_preset is None and ("zoom" in tokens or "push" in tokens):
        new_preset = "dolly_in"
    if new_preset is not None:
        deg = _amount(tokens, ("degree", "degrees", "deg", "°"))
        if "360" in tokens or "full" in tokens:
            deg = 360.0
        newp: dict[str, Any] = {
            k: v for k, v in params.items() if k in ("focal_length_mm", "distance", "height")
        }
        if deg is not None and new_preset in ("orbit", "pan", "tilt"):
            newp["degrees"] = deg
        if new_dur is not None:
            _set_duration(ctx, new_dur)
        targets, _ = _match_objects(ctx, tokens, text)
        if (
            targets
            and targets[0] != shot.get("focus_target")
            and any(t in ("around", "on", "at") for t in tokens)
        ):
            ctx.ops.append({"op": "update", "target": "shot", "id": sid, "set": {"focus_target": targets[0]}})
            shot["focus_target"] = targets[0]
        _apply_preset(ctx, new_preset, newp)
        ctx.notes.append(f"camera set to {new_preset.replace('_', ' ')}")
        return True
    if new_dur is not None:
        _set_duration(ctx, new_dur)
        return True
    return False


def _set_duration(ctx: Ctx, seconds: float) -> None:
    assert ctx.shot is not None
    d = round(min(max(seconds, MIN_SHOT_DURATION_S), MAX_SHOT_DURATION_S), 3)
    kfs = _scaled_keyframes(ctx.shot, d)
    ctx.ops.append(
        {"op": "update", "target": "shot", "id": ctx.shot["id"], "set": {"duration_s": d, "keyframes": kfs}}
    )
    ctx.shot["duration_s"], ctx.shot["keyframes"] = d, kfs
    ctx.notes.append(f"shot is now {d:g} s")


def op_light_intensity(ctx: Ctx, tokens: list[str], text: str, brighter: bool) -> bool:
    targets, _ = _match_objects(ctx, tokens, text)
    lids = [lid for lid, lt in ctx.lights.items() if lt.get("attached_to") in targets] if targets else []
    if not lids:
        lids = list(ctx.lights)
    if not lids:
        return False
    f = 1.5 if brighter else 1 / 1.5
    for lid in lids:
        val = round(min(float(ctx.lights[lid].get("intensity", 1.0)) * f, 10000.0), 4)
        ctx.ops.append({"op": "update", "target": "light", "id": lid, "set": {"intensity": val}})
        ctx.lights[lid]["intensity"] = val
    ctx.notes.append(f"made {len(lids)} light(s) {'brighter' if brighter else 'dimmer'}")
    return True


# ---------------------------------------------------------------- shots (FR-CAM-05)
SHOT_WORDS = frozenset({"shot", "shots"})


def _shot_ref(ctx: Ctx, tokens: list[str]) -> tuple[dict[str, Any] | None, list[str]]:
    """'shot 2' / 'shot two' / 'the second shot' / 'last shot' -> (shot, tokens minus the number).

    'shot N' is the shot with id `shot_N` (its default name is "Shot N") if there is one, else the N-th
    shot in timeline order; ordinals ('second', 'last') are timeline positions."""
    for i, tok in enumerate(tokens):
        if tok not in SHOT_WORDS:
            continue
        if i + 1 < len(tokens) and (v := _num(tokens[i + 1])) is not None and float(v).is_integer():
            n = int(v)
            rest = tokens[: i + 1] + tokens[i + 2 :]
            by_id = next((s for s in ctx.shots if s["id"] == f"shot_{n}"), None)
            if by_id is not None:
                return by_id, rest
            if 1 <= n <= len(ctx.shots):
                return ctx.shots[n - 1], rest
        if i > 0 and tokens[i - 1] in ORDINALS and ctx.shots:
            k = ORDINALS[tokens[i - 1]]
            if -len(ctx.shots) <= k < len(ctx.shots):
                return ctx.shots[k], tokens[: i - 1] + tokens[i:]
    return None, tokens


def _noun_before_shot(tokens: list[str]) -> bool:
    k = next((i for i, t in enumerate(tokens) if t in SHOT_WORDS), len(tokens))
    return any(match_noun(tokens, i) for i in range(k))


def op_add_shot(ctx: Ctx, tokens: list[str], text: str) -> None:
    preset = "static"
    for i in range(len(tokens)):
        cm = match_phrase(tokens, i, CAMERA_ONLY)
        if cm is not None:
            preset = cm[0]
            break
    params: dict[str, Any] = {}
    if any(t in ("close-up", "closeup", "tight", "telephoto") for t in tokens) or "close up" in text:
        params["focal_length_mm"] = 70.0
    elif any(t in ("wide", "wide-angle", "establishing") for t in tokens):
        params["focal_length_mm"] = 24.0
    deg = _amount(tokens, ("degree", "degrees", "deg"))
    if deg is not None and preset in ("orbit", "pan", "tilt"):
        params["degrees"] = deg
    targets, _ = _match_objects(ctx, tokens, text)
    focus = targets[0] if targets else (str(ctx.shot["focus_target"]) if ctx.shot else None)
    if focus is None:
        ctx.errors.append("Name the object the new shot should frame.")
        return
    if len(ctx.shots) >= MAX_SHOTS:
        ctx.errors.append(f"A scene holds at most {MAX_SHOTS} shots; delete one first.")
        return
    dur = _amount(tokens, ("s", "sec", "secs", "second", "seconds"))
    d = round(min(max(dur if dur is not None else 5.0, MIN_SHOT_DURATION_S), MAX_SHOT_DURATION_S), 3)
    sid = ctx.new_id("shot")
    order = max((int(s.get("order", 0)) for s in ctx.shots), default=0) + 1
    label = "close-up" if params.get("focal_length_mm") == 70.0 else preset.replace("_", " ")
    value: dict[str, Any] = {
        "id": sid,
        "name": f"{label} of {ctx.objects[focus]['name']}"[:120],
        "order": order,
        "duration_s": d,
        "preset": preset,
        "focus_target": focus,
    }
    if params:
        value["preset_params"] = params
    ctx.ops.append({"op": "add", "target": "shot", "value": value})
    ctx.shots.append({**value, "keyframes": []})
    ctx.notes.append(f"added {label} shot {sid} of {ctx.objects[focus]['name']}")
    ctx.last_ref = [focus]


def op_remove_shot(ctx: Ctx, shot: dict[str, Any] | None) -> None:
    if shot is None:
        ctx.errors.append("Say which shot to delete, e.g. 'delete shot 2'.")
        return
    if len(ctx.shots) <= 1:
        ctx.errors.append("A scene needs at least one shot; add another shot before deleting this one.")
        return
    ctx.ops.append({"op": "remove", "target": "shot", "id": shot["id"]})
    ctx.shots = [s for s in ctx.shots if s["id"] != shot["id"]]
    if ctx.shot is not None and ctx.shot["id"] == shot["id"]:
        ctx.shot = ctx.shots[0]
    ctx.notes.append(f"deleted shot {shot['id']}")


def op_reorder_shot(ctx: Ctx, shot: dict[str, Any], tokens: list[str]) -> bool:
    """'move shot 3 to the start' / 'make shot 2 last' / 'move shot 1 to position 3'."""
    tset = set(tokens)
    others = [s for s in ctx.shots if s["id"] != shot["id"]]
    if tset & {"start", "beginning", "front", "first", "opening"}:
        pos = 0
    elif tset & {"end", "last", "final"}:
        pos = len(others)
    elif "position" in tset and (v := _amount(tokens, ("",))) is not None:
        pos = int(min(max(v, 1), len(ctx.shots))) - 1
    else:
        return False
    new = [*others[:pos], shot, *others[pos:]]
    for k, s in enumerate(new, start=1):
        if int(s.get("order", 0)) != k:
            ctx.ops.append({"op": "update", "target": "shot", "id": s["id"], "set": {"order": k}})
            s["order"] = k
    ctx.shots = new
    ctx.notes.append(f"moved shot {shot['id']} to position {pos + 1}")
    return True


# ---------------------------------------------------------------- clause dispatch
CLAUSE_SPLIT = re.compile(
    r"\s*(?:;|,\s*(?:and\s+)?then\b|\bthen\b|\band then\b|\balso\b|,(?!\s*-?\d)|\band\b)\s*"
)
CAMERA_HINTS = frozenset(
    {"camera", "shot", "zoom", "focus", "faster", "slower", "quicker", "clip", "video", "frame"}
)


def _env_words(tokens: list[str]) -> tuple[str | None, str | None]:
    tod = weather = None
    for i in range(len(tokens)):
        if tod is None and (m := match_phrase(tokens, i, TIME_WORDS)) is not None:
            tod = m[0]
        if weather is None and (w := match_phrase(tokens, i, WEATHER_WORDS)) is not None:
            weather = w[0]
    if any(t in ("stop", "no", "without", "remove", "clear", "clears", "less") for t in tokens) and weather:
        weather = "clear"
    return tod, weather


def handle_clause(ctx: Ctx, tokens: list[str], text: str, verb_hint: str | None) -> str | None:
    """Apply one clause; returns the verb used (so a verb-less follow-up clause can inherit it)."""
    tset = set(tokens)
    n_before = len(ctx.ops) + len(ctx.errors)
    if tset & SHOT_WORDS:
        ref, rest = _shot_ref(ctx, tokens)
        noun_first = _noun_before_shot(tokens)
        if tset & ADD_VERBS and ref is None and not noun_first:
            op_add_shot(ctx, tokens, text)
            return "add_shot"
        if tset & (REMOVE_VERBS | {"drop", "cut"}) and not noun_first:
            op_remove_shot(ctx, ref)
            return "remove_shot"
        if ref is not None:
            ctx.shot = ref
            if tset & (MOVE_VERBS | {"make", "put"}) and op_reorder_shot(ctx, ref, rest):
                return "reorder_shot"
            tokens = rest
            tset = set(tokens)
            text = " ".join(tokens)
    has_noun = any(match_noun(tokens, i) for i in range(len(tokens)))
    if tset & {"unlock", "unfreeze"}:
        op_lock(ctx, tokens, text, False)
        return "unlock"
    if tset & {"lock", "freeze", "pin"}:
        op_lock(ctx, tokens, text, True)
        return "lock"
    tod, weather = _env_words(tokens)
    if (tod or weather) and not has_noun and not tset & CAMERA_HINTS:
        op_environment(ctx, tod, weather)
        return "env"
    verb = verb_hint
    for t in tokens:
        if t in REMOVE_VERBS or t in ("rid",):
            verb = "remove"
            break
        if t in DUP_VERBS:
            verb = "duplicate"
            break
        if t in ADD_VERBS:
            verb = "add"
            break
        if t in ("put", "place") and any(x in tset for x in ("a", "an", "another", "some")):
            verb = "add"
            break
    if verb in ("remove", "duplicate", "add"):
        if verb == "add" and "another" in tset and not tset & {"a", "an"}:
            op_duplicate(ctx, tokens, text)
        else:
            {"remove": op_remove, "duplicate": op_duplicate, "add": op_add}[verb](ctx, tokens, text)
        return verb
    wants_light = bool(tset & {"brighter", "dimmer", "brighten", "dim"}) and (
        bool(tset & {"light", "lights", "lamp", "lamps", "lighting"}) or not has_noun
    )
    if wants_light and op_light_intensity(ctx, tokens, text, bool(tset & {"brighter", "brighten"})):
        return "light"
    camera_words = bool(tset & CAMERA_HINTS) or any(
        match_phrase(tokens, i, CAMERA_ONLY) for i in range(len(tokens))
    )
    object_scale = (
        bool(tset & set(SCALE_WORDS)) and has_noun and not tset & {"shot", "camera", "clip", "video"}
    )
    if camera_words and not object_scale and op_camera(ctx, tokens, text):
        return "camera"
    color_word = next((t for t in tokens if t in COLORS), None)
    if color_word and tset & COLOR_VERBS:
        op_color(ctx, tokens, text, color_word)
        return "color"
    scale_word = next((t for t in tokens if t in SCALE_WORDS), None)
    if scale_word:
        op_scale(ctx, tokens, text, scale_word)
        return "scale"
    if tset & ROTATE_VERBS and not (tset & {"into", "to"} and color_word):
        op_rotate(ctx, tokens, text)
        return "rotate"
    directional = {
        "left",
        "right",
        "forward",
        "forwards",
        "back",
        "backward",
        "backwards",
        "up",
        "down",
        "closer",
        "away",
        "higher",
        "lower",
        "farther",
        "further",
        "center",
        "centre",
        "middle",
    }
    if tset & MOVE_VERBS or tset & directional or verb == "move":
        op_move(ctx, tokens, text)
        return "move"
    if color_word:
        op_color(ctx, tokens, text, color_word)
        return "color"
    if len(ctx.ops) + len(ctx.errors) == n_before:
        return verb_hint
    return verb


def camera_axes(shot: dict[str, Any] | None) -> tuple[tuple[float, float], tuple[float, float]]:
    back = (0.0, 1.0)
    if shot and shot.get("keyframes"):
        k = shot["keyframes"][0]
        bx = float(k["position"][0]) - float(k["look_at"][0])
        bz = float(k["position"][2]) - float(k["look_at"][2])
        n = math.hypot(bx, bz)
        if n > 1e-6:
            back = (bx / n, bz / n)
    right = (back[1], -back[0])
    return back, right


def edit_scene(summary: dict[str, Any], instruction: str) -> dict[str, Any]:
    objects = {str(o["id"]): dict(o) for o in summary.get("objects", [])}
    lights = {str(lt["id"]): dict(lt) for lt in summary.get("lights", [])}
    shots = sorted(
        (copy.deepcopy(s) for s in summary.get("shots") or []),
        key=lambda s: (int(s.get("order", 0)), str(s.get("id"))),
    )
    shot = shots[0] if shots else None
    env = dict(summary.get("environment", {}))
    back, right = camera_axes(shot)
    ctx = Ctx(objects, lights, shot, env, float(env.get("floor_y", 0.0)), back, right, shots=shots)
    text = instruction.lower().strip().replace("%", " percent ").replace("°", " degrees ")
    verb: str | None = None
    for clause in [c for c in CLAUSE_SPLIT.split(text) if c and c.strip()]:
        tokens = tokenize(clause)
        if not tokens:
            continue
        verb = handle_clause(ctx, tokens, clause, verb)
    if ctx.errors and not ctx.ops:
        return {"ops": [], "assistant_message": " ".join(ctx.errors)[:500]}
    if not ctx.ops:
        return {"ops": [], "assistant_message": NO_MATCH_MESSAGE}
    msg = "; ".join(n for n in ctx.notes if n)
    msg = (msg[:1].upper() + msg[1:] + ".") if msg else "Done."
    if ctx.errors:
        msg += " " + " ".join(ctx.errors)
    return {"ops": ctx.ops, "assistant_message": msg[:500]}
