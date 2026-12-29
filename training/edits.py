"""Edit-pair generator (FR-MDL-02, task 7.1c): (scene, instruction) -> patch ops.

An edit is sampled (move / rotate / scale / color / add / remove / duplicate / time of day / weather /
camera preset / timing / zoom / lens / focus / lock / unlock / hide / show / compound), built as patch
ops in the editor prompt's conventions (app/llm/prompts/editor_v1.md: directions relative to the
shot camera's first keyframe, zoom = focal × 1.5, faster = duration × 0.7, ...), applied with the real
patch engine and validator (`validate_scene(patched, previous=base)`), and kept only when:
  - the patch applies and the result validates without errors and passes `check_spatial`;
  - the EV-2 machine checks (eval/scorer.py `evaluate_check`) for the intended effect pass on the
    validated result (so a move the validator undid is dropped);
  - nodes the instruction does not target are unchanged except for validator fixes
    (eval/scorer.py `untouched_violations`).
Negatives (~6%): an instruction on a locked object or on an object that is not in the scene ->
`{"ops": [], "assistant_message": <why>}`, the editor's "cannot map" answer.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.scene import camera as cam
from app.scene.patch_engine import PatchError, apply_patch
from app.schemas.categories import default_color, typical_dimensions
from app.schemas.patch import ChatEditResult
from app.schemas.scene import SceneGraph, SceneObject
from app.validate import validator
from training.common import fmt_num, load_scorer, number_word, ordinal, with_article
from training.procedural import CLOSE_FOCAL, WIDE_FOCAL, ProcScene, _r
from training.shotchecks import SHOT_CHECK_TYPES
from training.shotchecks import evaluate as evaluate_shot_check
from training.vocab import (
    ABSENT_NOUNS,
    COLORS,
    KINDS,
    SKY,
    SKY_GREY,
    SUN,
    WEATHER_SUN_FACTOR,
    Kind,
)

EDIT_GEN_VERSION = "edits-2"  # v2: shot add / remove / reorder / rename / per-shot changes
EDIT_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("move", 14),
    ("rotate", 7),
    ("scale", 8),
    ("color", 9),
    ("add", 9),
    ("remove", 7),
    ("duplicate", 5),
    ("time", 6),
    ("weather", 5),
    ("preset", 7),
    ("timing", 5),
    ("zoom", 5),
    ("lens", 2),
    ("focus", 5),
    ("lock", 2),
    ("unlock", 1),
    ("hide", 1.5),
    ("show", 0.5),
    ("neg_locked", 3),
    ("neg_missing", 3),
    ("compound", 6),
    ("shot_add", 4),
    ("shot_remove", 3),
    ("shot_reorder", 3),
    ("shot_rename", 1.5),
    ("shot_duration", 2.5),
    ("shot_preset", 2.5),
    ("shot_focus", 2.5),
)
MULTI_SHOT_EDITS = frozenset({"shot_remove", "shot_reorder", "shot_duration", "shot_preset", "shot_focus"})
PRESETS = ("static", "orbit", "dolly_in", "dolly_out", "pan", "tilt", "truck", "crane", "flythrough")
SHOT_NAMES = (
    "Opening",
    "Establishing",
    "Hero shot",
    "Reveal",
    "Finale",
    "Close-up",
    "Detail",
    "Wide",
    "Intro",
    "Ending",
    "Arrival",
    "Reaction",
)
OBJECT_EDITS = ("move", "rotate", "scale", "color")
SCENE_EDITS = ("time", "weather", "zoom", "preset", "timing")
ADDABLE = (
    "barrel",
    "crate",
    "bench",
    "plant",
    "person",
    "dog",
    "trash_can",
    "cardboard_box",
    "traffic_cone",
    "streetlamp",
    "rock",
    "bush",
    "chair",
    "lantern",
    "bicycle",
)


@dataclass
class EditSample:
    kind: str
    instruction: str
    ops: list[dict[str, Any]]
    message: str
    base: SceneGraph
    after: SceneGraph | None
    checks: list[dict[str, Any]] = field(default_factory=list)
    negative: bool = False
    refs: dict[str, list[str]] = field(default_factory=dict)
    targeted: list[str] = field(default_factory=list)
    allow: list[str] = field(default_factory=list)

    def assistant_json(self) -> dict[str, Any]:
        return {"ops": self.ops, "assistant_message": self.message}


@dataclass
class _Draft:
    kind: str
    instruction: str
    ops: list[dict[str, Any]]
    message: str
    checks: list[dict[str, Any]]
    refs: dict[str, list[str]]
    targeted: set[str]
    allow: set[str]
    base: SceneGraph | None = None  # a modified base (locked / hidden object), else the scene


def _wchoice(rng: random.Random, items: tuple[tuple[str, float], ...]) -> str:
    total = sum(w for _, w in items)
    r = rng.random() * total
    for name, w in items:
        r -= w
        if r <= 0:
            return name
    return items[-1][0]


class EditMaker:
    def __init__(self, sc: ProcScene, rng: random.Random) -> None:
        self.sc = sc
        self.scene = sc.scene
        self.rng = rng
        self.scorer = load_scorer()
        shot = self.scene.shots[0]
        k0 = shot.keyframes[0]
        fx, fz = k0.look_at[0] - k0.position[0], k0.look_at[2] - k0.position[2]
        n = math.hypot(fx, fz) or 1.0
        self.fwd = (fx / n, fz / n)  # away from the camera, XZ
        self.right = (-self.fwd[1], self.fwd[0])

    # -------------------------------------------------- references
    def kind_of(self, oid: str) -> Kind | None:
        p = self.sc.placed(oid)
        if p is not None:
            return p.kind
        o = self.scene.object(oid)
        if o is None:
            return None
        stem = oid.rsplit("_", 1)[0]
        return KINDS.get(stem)

    def color_name(self, o: SceneObject) -> str | None:
        p = self.sc.placed(o.id)
        if p is not None and p.color_name and o.color == p.color:
            return p.color_name
        return next((n for n, h in COLORS.items() if h == o.color), None)

    def ref(self, oid: str, scene: SceneGraph | None = None) -> str | None:
        """Unambiguous noun phrase for an object (without article), or None."""
        sc = scene or self.scene
        o = sc.object(oid)
        kind = self.kind_of(oid)
        if o is None or kind is None or o.category == "structure.room":
            return None
        noun = kind.names[0]
        others = [q for q in sc.objects if q.id != oid and q.category != "structure.room"]
        clash = [
            q
            for q in others
            if (k := self.kind_of(q.id)) is not None and (noun in k.names or k.key == kind.key)
        ]
        if not clash:
            c = self.color_name(o)
            if c and self.rng.random() < 0.3:
                return f"{noun} in {c}" if o.category == "character.person" else f"{c} {noun}"
            return noun
        if len(clash) == 1 and self.kind_of(clash[0].id) == kind:
            s_me = o.position[0] * self.right[0] + o.position[2] * self.right[1]
            q = clash[0]
            s_q = q.position[0] * self.right[0] + q.position[2] * self.right[1]
            if abs(s_me - s_q) >= 1.0:
                return f"{'left' if s_me < s_q else 'right'} {noun}"
        return None

    def noun(self, oid: str) -> str:
        k = self.kind_of(oid)
        return k.names[0] if k else oid

    def candidates(self, *, grounded: bool = False, movable: bool = True) -> list[tuple[str, str]]:
        supporters = {o.supported_by for o in self.scene.objects if o.supported_by}
        out = []
        for o in sorted(self.scene.objects, key=lambda q: q.id):
            if o.category in validator.CONTAINER_CATEGORIES or o.locked or not o.visible:
                continue
            if grounded and (o.support != "grounded" or o.parent_id):
                continue
            if movable and (o.id in supporters or o.category in ("structure.wall", "structure.building")):
                continue
            r = self.ref(o.id)
            if r is not None:
                out.append((o.id, r))
        return out

    def new_id(self, key: str, scene: SceneGraph | None = None) -> str:
        sc = scene or self.scene
        ids = {o.id for o in sc.objects} | {lt.id for lt in sc.lights} | {s.id for s in sc.shots}
        n = 1
        while f"{key}_{n}" in ids:
            n += 1
        return f"{key}_{n}"

    def _dir_vec(self, d: str) -> tuple[float, float]:
        if d == "left":
            return (-self.right[0], -self.right[1])
        if d == "right":
            return self.right
        if d == "forward":
            return (-self.fwd[0], -self.fwd[1])
        return self.fwd

    @staticmethod
    def _delta_check(ref: str, vec: tuple[float, float], amount: float) -> dict[str, Any]:
        axis = 0 if abs(vec[0]) >= abs(vec[1]) else 2
        comp = vec[0] if axis == 0 else vec[1]
        return {
            "type": "delta",
            "id_ref": ref,
            "field": "position",
            "axis": axis,
            "sign": 1 if comp > 0 else -1,
            "min_abs": round(0.5 * amount * abs(comp), 3),
        }

    # -------------------------------------------------- object edits
    def e_move(self) -> _Draft | None:
        cands = self.candidates(grounded=True)
        if not cands:
            return None
        oid, ref = self.rng.choice(cands)
        o = self.scene.object(oid)
        assert o is not None
        d = self.rng.choice(("left", "right", "forward", "back"))
        amounts: tuple[tuple[float, tuple[str, ...]], ...] = (
            (0.5, ("half a meter", "50 cm", "0.5 m")),
            (1.0, ("one meter", "a meter", "1 m", "")),
            (1.5, ("1.5 meters", "one and a half meters")),
            (2.0, ("two meters", "2 m", "a couple of meters")),
            (3.0, ("three meters", "3 m")),
        )
        amount, words = self.rng.choice(amounts)
        aw = self.rng.choice(words)
        dir_words = {
            "left": ("to the left", "left"),
            "right": ("to the right", "right"),
            "forward": ("forward", "closer to the camera", "toward the camera"),
            "back": ("back", "away from the camera", "further back"),
        }[d]
        dw = self.rng.choice(dir_words)
        vx, vz = self._dir_vec(d)
        pos = [_r(o.position[0] + vx * amount), o.position[1], _r(o.position[2] + vz * amount)]
        verb = self.rng.choice(
            ("move", "shift", "slide", "push") if d != "forward" else ("move", "bring", "shift")
        )
        if aw:
            instr = self.rng.choice((f"{verb} the {ref} {aw} {dw}", f"{verb} the {ref} {dw} by {aw}"))
        else:
            instr = f"{verb} the {ref} {dw}"
        dword = {"left": "left", "right": "right", "forward": "closer to the camera", "back": "back"}[d]
        return _Draft(
            "move",
            instr,
            [{"op": "update", "target": "object", "id": oid, "set": {"position": pos}}],
            f"Moved the {self.noun(oid)} {fmt_num(amount)} m {dword}.",
            [self._delta_check("x", (vx, vz), amount)],
            {"x": [oid]},
            {oid},
            set(),
        )

    def e_rotate(self) -> _Draft | None:
        cands = [
            c
            for c in self.candidates()
            if (k := self.kind_of(c[0])) is not None and k.yaw != "fixed" and not k.surface
        ]
        if not cands:
            return None
        oid, ref = self.rng.choice(cands)
        o = self.scene.object(oid)
        assert o is not None
        angle, phrases = self.rng.choice(
            (
                (
                    90.0,
                    (f"rotate the {ref} 90 degrees", f"turn the {ref} 90°", f"give the {ref} a quarter turn"),
                ),
                (45.0, (f"rotate the {ref}", f"turn the {ref} 45 degrees", f"rotate the {ref} by 45°")),
                (30.0, (f"rotate the {ref} 30 degrees", f"turn the {ref} 30 degrees counterclockwise")),
                (
                    -90.0,
                    (f"turn the {ref} 90 degrees clockwise", f"rotate the {ref} a quarter turn clockwise"),
                ),
                (
                    180.0,
                    (f"turn the {ref} around", f"rotate the {ref} 180 degrees", f"spin the {ref} around"),
                ),
            )
        )
        yaw = o.rotation_deg[1] + angle
        yaw = (yaw + 180.0) % 360.0 - 180.0
        rot = [o.rotation_deg[0], _r(yaw, 2), o.rotation_deg[2]]
        sign = 0 if abs(angle) == 180.0 else (1 if angle > 0 else -1)
        check = {
            "type": "delta",
            "id_ref": "x",
            "field": "rotation_deg",
            "axis": 1,
            "sign": sign,
            "min_abs": 0.5 * abs(angle),
        }
        return _Draft(
            "rotate",
            self.rng.choice(phrases),
            [{"op": "update", "target": "object", "id": oid, "set": {"rotation_deg": rot}}],
            f"Rotated the {self.noun(oid)} {fmt_num(abs(angle))}°{' clockwise' if angle < 0 else ''}.",
            [check],
            {"x": [oid]},
            {oid},
            set(),
        )

    def e_scale(self) -> _Draft | None:
        cands = self.candidates(movable=False)
        cands = [c for c in cands if (o := self.scene.object(c[0])) is not None and o.support != "hanging"]
        if not cands:
            return None
        oid, ref = self.rng.choice(cands)
        o = self.scene.object(oid)
        assert o is not None
        factor, axis, phrases, ratio = self.rng.choice(
            (
                (
                    1.5,
                    None,
                    (f"make the {ref} bigger", f"make the {ref} 50% larger", f"scale the {ref} up"),
                    1.3,
                ),
                (2.0, None, (f"make the {ref} twice as big", f"double the size of the {ref}"), 1.6),
                (1.2, None, (f"make the {ref} a little bigger", f"make the {ref} slightly larger"), 1.1),
                (0.67, None, (f"make the {ref} smaller", f"scale the {ref} down", f"shrink the {ref}"), 1.3),
                (0.5, None, (f"make the {ref} half the size", f"halve the size of the {ref}"), 1.6),
                (2.0, 1, (f"make the {ref} twice as tall", f"double the height of the {ref}"), 1.6),
            )
        )
        dims = list(o.dimensions)
        if axis is None:
            dims = [_r(v * factor) for v in dims]
        else:
            dims[axis] = _r(dims[axis] * factor)
        if any(v < 0.01 or v > 200 for v in dims):
            return None
        bottom = o.position[1] - o.dimensions[1] / 2
        pos = [o.position[0], _r(bottom + dims[1] / 2), o.position[2]]
        check: dict[str, Any] = {
            "type": "size",
            "id_ref": "x",
            "sign": 1 if factor > 1 else -1,
            "min_ratio": ratio,
        }
        if axis is not None:
            check["axis"] = axis
        supported = {q.id for q in self.scene.objects if q.supported_by == oid}
        return _Draft(
            "scale",
            self.rng.choice(phrases),
            [{"op": "update", "target": "object", "id": oid, "set": {"dimensions": dims, "position": pos}}],
            f"Scaled the {self.noun(oid)} by {fmt_num(factor)}{' in height' if axis == 1 else ''}.",
            [check],
            {"x": [oid]},
            {oid} | supported,
            set(),
        )

    def e_color(self) -> _Draft | None:
        cands = [
            c
            for c in self.candidates(movable=False)
            if (o := self.scene.object(c[0])) is not None and o.color
        ]
        if not cands:
            return None
        oid, ref = self.rng.choice(cands)
        o = self.scene.object(oid)
        assert o is not None and o.color is not None
        fam = self.scorer.color_family(o.color)
        options = [n for n, h in COLORS.items() if self.scorer.color_family(h) != fam]
        cname = self.rng.choice(options)
        hexv = COLORS[cname]
        phrases: tuple[str, ...]
        if o.category == "character.person":
            phrases = (
                f"dress the {ref} in {cname}",
                f"make the {ref} wear {cname}",
                f"change the {ref}'s clothes to {cname}",
            )
        else:
            phrases = (
                f"make the {ref} {cname}",
                f"paint the {ref} {cname}",
                f"change the {ref} to {cname}",
                f"repaint the {ref} {cname}",
                f"make the {ref} {cname} instead",
            )
        return _Draft(
            "color",
            self.rng.choice(phrases),
            [{"op": "update", "target": "object", "id": oid, "set": {"color": hexv}}],
            f"Changed the {self.noun(oid)} to {cname}.",
            [{"type": "color", "id_ref": "x", "hue": self.scorer.color_family(hexv)}],
            {"x": [oid]},
            {oid},
            set(),
        )

    def _object_value(
        self, kind: Kind, oid: str, pos: list[float], dims: list[float], color: str
    ) -> dict[str, Any]:
        v: dict[str, Any] = {
            "id": oid,
            "name": kind.names[0],
            "category": kind.category,
            "asset": {"kind": "primitive", "shape": kind.shape},
            "position": pos,
            "dimensions": dims,
            "color": color,
        }
        return v

    def e_add(self) -> _Draft | None:
        anchors = self.candidates(grounded=True, movable=False)
        anchors = [
            a
            for a in anchors
            if (o := self.scene.object(a[0])) is not None and o.category != "structure.wall"
        ]
        if not anchors:
            return None
        aid, aref = self.rng.choice(anchors)
        a = self.scene.object(aid)
        assert a is not None
        pool = [k for k in ADDABLE if not any(o.id.startswith(k + "_") for o in self.scene.objects)]
        if not pool:
            return None
        kind = KINDS[self.rng.choice(pool)]
        dims = [_r(v) for v in (kind.dims or typical_dimensions(kind.category))]
        cname = self.rng.choice(kind.colors) if kind.colors else None
        color = COLORS[cname] if cname else default_color(kind.category)
        rel = self.rng.choice(("next to", "to the left of", "to the right of", "behind"))
        side = {"to the left of": "left", "to the right of": "right", "behind": "back"}.get(
            rel, self.rng.choice(("left", "right"))
        )
        vx, vz = self._dir_vec(side)
        alo, ahi = cam.object_world_aabb(self.scene, a)
        ahx, ahz = (ahi[0] - alo[0]) / 2, (ahi[2] - alo[2]) / 2
        reach = abs(vx) * (ahx + dims[0] / 2) + abs(vz) * (ahz + dims[2] / 2) + 0.4
        cx, cz = (alo[0] + ahi[0]) / 2, (alo[2] + ahi[2]) / 2
        bottom = alo[1]
        pos = [_r(cx + vx * reach), _r(bottom + dims[1] / 2), _r(cz + vz * reach)]
        nid = self.new_id(kind.key)
        np = (
            f"{cname} {kind.names[0]}"
            if cname and self.rng.random() < 0.5 and kind.category != "character.person"
            else kind.names[0]
        )
        verb = self.rng.choice(("add", "put", "place"))
        instr = f"{verb} {with_article(np)} {rel} the {aref}"
        checks: list[dict[str, Any]] = [
            {"type": "count_delta", "category": kind.category, "name": kind.names[0], "delta": 1}
        ]
        if rel == "next to":
            checks.append(
                {"type": "near", "id_ref": "new", "to_ref": "anchor", "max_dist": round(reach + 1.5, 2)}
            )
        else:
            axis = 0 if abs(vx) >= abs(vz) else 2
            comp = vx if axis == 0 else vz
            checks.append(
                {
                    "type": "relative",
                    "id_ref": "new",
                    "to_ref": "anchor",
                    "axis": axis,
                    "sign": 1 if comp > 0 else -1,
                }
            )
        return _Draft(
            "add",
            instr,
            [{"op": "add", "target": "object", "value": self._object_value(kind, nid, pos, dims, color)}],
            f"Added {with_article(kind.names[0])} {rel} the {self.noun(aid)}.",
            checks,
            {"new": [nid], "anchor": [aid]},
            {nid},
            set(),
        )

    def e_remove(self) -> _Draft | None:
        cands = self.candidates()
        if not cands:
            return None
        oid, ref = self.rng.choice(cands)
        shot = self.scene.shots[0]
        ops: list[dict[str, Any]] = []
        allow: set[str] = set()
        if shot.focus_target == oid:
            others = [
                o
                for o in self.scene.objects
                if o.id != oid and o.category not in validator.CONTAINER_CATEGORIES
            ]
            if not others:
                return None
            cur = self.scene.object(oid)
            assert cur is not None
            new_focus = min(others, key=lambda q: math.dist(q.position, cur.position))
            ops.append(
                {"op": "update", "target": "shot", "id": shot.id, "set": {"focus_target": new_focus.id}}
            )
            ops.append(_apply_preset(shot.id, shot.preset, shot.preset_params))
            allow.add("shots")
        ops.append({"op": "remove", "target": "object", "id": oid})
        verb = self.rng.choice(("remove the", "delete the", "get rid of the", "take out the"))
        return _Draft(
            "remove",
            f"{verb} {ref}",
            ops,
            f"Removed the {self.noun(oid)}.",
            [{"type": "absent", "id_ref": "x"}],
            {"x": [oid]},
            {oid},
            allow,
        )

    def e_duplicate(self) -> _Draft | None:
        cands = self.candidates(grounded=True)
        if not cands:
            return None
        oid, ref = self.rng.choice(cands)
        o = self.scene.object(oid)
        kind = self.kind_of(oid)
        if o is None or kind is None:
            return None
        side = self.rng.choice(("left", "right"))
        vx, vz = self._dir_vec(side)
        lo, hi = cam.object_world_aabb(self.scene, o)
        reach = abs(vx) * (hi[0] - lo[0]) + abs(vz) * (hi[2] - lo[2]) + 0.5
        nid = self.new_id(kind.key)
        value = o.model_dump(mode="json", exclude_defaults=True)
        value["id"] = nid
        value["asset"] = o.asset.model_dump(mode="json")
        value["position"] = [_r(o.position[0] + vx * reach), o.position[1], _r(o.position[2] + vz * reach)]
        value.pop("locked", None)
        phrases = (
            f"duplicate the {ref}",
            f"make a copy of the {ref} to its {side}",
            f"duplicate the {ref} and put the copy on the {side}",
            f"add another {self.noun(oid)} like this one to the {side} of it",
        )
        axis = 0 if abs(vx) >= abs(vz) else 2
        comp = vx if axis == 0 else vz
        return _Draft(
            "duplicate",
            self.rng.choice(phrases),
            [{"op": "add", "target": "object", "value": value}],
            f"Duplicated the {self.noun(oid)} to the {side}.",
            [
                {"type": "count_delta", "category": o.category, "name": kind.names[0], "delta": 1},
                {"type": "same_dims", "id_ref": "new", "to_ref": "orig"},
                {
                    "type": "relative",
                    "id_ref": "new",
                    "to_ref": "orig",
                    "axis": axis,
                    "sign": 1 if comp > 0 else -1,
                },
            ],
            {"new": [nid], "orig": [oid]},
            {nid},
            set(),
        )

    # -------------------------------------------------- environment / camera edits
    def _sun_ops(self, tod: str, weather: str) -> list[dict[str, Any]]:
        sun = next((lt for lt in self.scene.lights if lt.type == "sun"), None)
        if sun is None:
            return []
        color, inten, _ = SUN[tod]
        f = WEATHER_SUN_FACTOR[weather] * (0.6 if self.sc.scene_type.indoor else 1.0)
        return [
            {
                "op": "update",
                "target": "light",
                "id": sun.id,
                "set": {"color": color, "intensity": _r(inten * f, 2)},
            }
        ]

    @staticmethod
    def _sky(tod: str, weather: str) -> dict[str, Any]:
        top, bottom = (SKY if weather == "clear" else SKY_GREY)[tod]
        return {"kind": "gradient", "top": top, "bottom": bottom}

    def e_time(self) -> _Draft | None:
        env = self.scene.environment
        tod = self.rng.choice(
            [t for t in ("dawn", "day", "golden_hour", "dusk", "night") if t != env.time_of_day]
        )
        phrases = {
            "night": (
                "make it night",
                "make it night time",
                "turn it into a night scene",
                "switch to nighttime",
            ),
            "day": ("make it daytime", "change it to midday", "set it in broad daylight", "make it day"),
            "dawn": ("change the time to dawn", "make it dawn", "set it at sunrise"),
            "golden_hour": (
                "set it at golden hour",
                "make it golden hour",
                "change the light to golden hour",
            ),
            "dusk": ("make it dusk", "change the time to dusk", "set it at twilight"),
        }[tod]
        instr = self.rng.choice(phrases)
        if self.rng.random() < 0.2:
            instr += f" instead of {env.time_of_day.replace('_', ' ')}"
        ops = [{"op": "set_environment", "set": {"time_of_day": tod, "sky": self._sky(tod, env.weather)}}]
        ops += self._sun_ops(tod, env.weather)
        return _Draft(
            "time",
            instr,
            ops,
            f"Changed the time of day to {tod.replace('_', ' ')}.",
            [{"type": "env", "field": "time_of_day", "value": tod}],
            {},
            set(),
            {"environment", "lights"},
        )

    def e_weather(self) -> _Draft | None:
        env = self.scene.environment
        cur = env.weather
        options = [w for w in ("clear", "overcast", "rain", "fog", "snow") if w != cur]
        if self.sc.scene_type.indoor:
            options = [w for w in options if w in ("clear", "overcast", "rain")]
        w = self.rng.choice(options)
        phrases = {
            "rain": ("make it rain", "add rain", "make it rainy", "start a downpour"),
            "fog": ("make it foggy", "add some fog", "fill the scene with fog", "make it misty"),
            "snow": ("make it snow", "add falling snow", "make it a snowy scene"),
            "overcast": ("make the sky overcast", "make it cloudy and grey", "cover the sky with clouds"),
            "clear": ("clear up the weather", "make the sky clear", "make it a clear day"),
        }[w]
        instr = self.rng.choice(phrases)
        if w == "clear" and cur == "rain" and self.rng.random() < 0.5:
            instr = self.rng.choice(("stop the rain", "make the rain stop"))
        if w == "clear" and cur == "snow" and self.rng.random() < 0.5:
            instr = "stop the snow"
        sets: dict[str, Any] = {"weather": w, "sky": self._sky(env.time_of_day, w)}
        if w == "snow" and not self.sc.scene_type.indoor:
            sets["ground"] = {"color": "#e6eaee", "material_hint": "snow"}
        ops = [{"op": "set_environment", "set": sets}, *self._sun_ops(env.time_of_day, w)]
        return _Draft(
            "weather",
            instr,
            ops,
            f"Changed the weather to {w}.",
            [{"type": "env", "field": "weather", "value": w}],
            {},
            set(),
            {"environment", "lights"},
        )

    def e_preset(self) -> _Draft | None:
        shot = self.scene.shots[0]
        preset = self.rng.choice(
            [
                p
                for p in (
                    "static",
                    "orbit",
                    "dolly_in",
                    "dolly_out",
                    "pan",
                    "tilt",
                    "truck",
                    "crane",
                    "flythrough",
                )
                if p != shot.preset
            ]
        )
        focus_ref = self.ref(shot.focus_target) or "subject"
        params: dict[str, float] = {}
        if shot.preset_params and "focal_length_mm" in shot.preset_params and preset != "flythrough":
            params["focal_length_mm"] = shot.preset_params["focal_length_mm"]
        deg = None
        if preset == "orbit" and self.rng.random() < 0.4:
            deg = float(self.rng.choice((90, 180, 360)))
            params["degrees"] = deg
        new_focus: str | None = None
        others = [c for c in self.candidates(movable=False) if c[0] != shot.focus_target]
        if preset in ("orbit", "dolly_in", "crane") and others and self.rng.random() < 0.25:
            new_focus, focus_ref = self.rng.choice(others)
        s = focus_ref
        phr = {
            "orbit": (f"orbit around the {s}", f"make the camera circle the {s}", "switch to an orbit"),
            "static": ("switch to a static shot", "make it a static shot", "keep the camera still"),
            "dolly_in": (f"dolly in on the {s}", "push in slowly", "change the camera to a slow dolly in"),
            "dolly_out": ("pull the camera back", "dolly out instead", "pull back to reveal the scene"),
            "pan": ("pan across the scene", "make it a pan", "switch to a slow pan"),
            "tilt": ("tilt up instead", "make it a tilt up", "switch to a tilt shot"),
            "truck": ("use a sideways tracking shot", f"truck past the {s}", "make it a tracking shot"),
            "crane": ("make it a crane shot", f"crane up over the {s}", "switch to a rising crane shot"),
            "flythrough": ("make it a fly-through", "do a sweeping fly-past", "switch to a flythrough"),
        }[preset]
        instr = self.rng.choice(phr)
        if deg is not None:
            instr = self.rng.choice(
                (f"orbit {fmt_num(deg)} degrees around the {s}", f"do a {fmt_num(deg)}° orbit around the {s}")
            )
        if new_focus is not None and s not in instr:
            instr = {
                "orbit": f"orbit around the {s}",
                "dolly_in": f"dolly in on the {s}",
                "crane": f"crane up over the {s}",
            }[preset]
        ops: list[dict[str, Any]] = []
        checks: list[dict[str, Any]] = [{"type": "shot", "field": "preset", "value": preset}]
        refs: dict[str, list[str]] = {}
        if new_focus is not None:
            ops.append({"op": "update", "target": "shot", "id": shot.id, "set": {"focus_target": new_focus}})
            checks.append({"type": "shot_focus", "id_ref": "f"})
            refs["f"] = [new_focus]
        ops.append(_apply_preset(shot.id, preset, params or None))
        return _Draft(
            "preset",
            instr,
            ops,
            f"Switched the camera to {preset.replace('_', ' ')}.",
            checks,
            refs,
            set(),
            {"shots"},
        )

    def e_timing(self) -> _Draft | None:
        shot = self.scene.shots[0]
        d0 = shot.duration_s
        if self.rng.random() < 0.5:
            d = float(self.rng.choice([x for x in (3, 4, 6, 7, 8, 10) if abs(x - d0) > 0.5]))
            instr = self.rng.choice(
                (
                    f"make the shot {fmt_num(d)} seconds long",
                    f"make it {fmt_num(d)} seconds instead",
                    f"change the duration to {fmt_num(d)} s",
                    f"I want a {number_word(int(d))}-second shot",
                )
            )
            check: dict[str, Any] = {"type": "shot", "field": "duration_s", "value": d}
        else:
            faster = self.rng.random() < 0.5
            d = round(min(max(d0 * (0.7 if faster else 1.3), 2.0), 10.0), 2)
            if abs(d - d0) < 0.3:
                return None
            instr = self.rng.choice(
                ("make the shot shorter", "speed the camera up", "make the camera move faster")
                if faster
                else ("make the shot longer", "slow the camera down", "make the camera move slower")
            )
            check = {"type": "duration_change", "sign": -1 if faster else 1}
        ops = [
            {"op": "update", "target": "shot", "id": shot.id, "set": {"duration_s": d}},
            _apply_preset(shot.id, shot.preset, shot.preset_params),
        ]
        return _Draft(
            "timing", instr, ops, f"Set the shot duration to {fmt_num(d)} s.", [check], {}, set(), {"shots"}
        )

    def _focal(self) -> float:
        return self.scene.shots[0].keyframes[0].focal_length_mm

    def e_zoom(self) -> _Draft | None:
        shot = self.scene.shots[0]
        if shot.preset == "flythrough":
            return None
        f0 = self._focal()
        zoom_in = self.rng.random() < 0.55
        f = round(min(max(f0 * 1.5 if zoom_in else f0 / 1.5, 10.0), 300.0), 1)
        if abs(f - f0) < 1.0:
            return None
        s = self.ref(shot.focus_target)
        if zoom_in:
            opts = ["zoom in", "zoom in a bit", "tighter framing please", "use a longer lens"]
            if s:
                opts.append(f"zoom in on the {s}")
        else:
            opts = ["zoom out", "zoom out to show more of the scene", "go wider", "use a wider lens"]
        params = dict(shot.preset_params or {})
        params["focal_length_mm"] = f
        return _Draft(
            "zoom",
            self.rng.choice(opts),
            [_apply_preset(shot.id, shot.preset, params)],
            f"Zoomed {'in' if zoom_in else 'out'} to {with_article(fmt_num(f) + ' mm')} lens.",
            [{"type": "zoom", "sign": 1 if zoom_in else -1}],
            {},
            set(),
            {"shots"},
        )

    def e_lens(self) -> _Draft | None:
        shot = self.scene.shots[0]
        if shot.preset == "flythrough":
            return None
        f0 = self._focal()
        f = float(self.rng.choice([x for x in (20, 24, 35, 50, 85, 135) if abs(x - f0) > 2]))
        params = dict(shot.preset_params or {})
        params["focal_length_mm"] = f
        instr = self.rng.choice(
            (
                f"use {with_article(fmt_num(f) + 'mm')} lens",
                f"switch to {with_article(fmt_num(f) + ' mm')} lens",
                f"shoot it on {with_article(fmt_num(f) + 'mm')}",
            )
        )
        return _Draft(
            "lens",
            instr,
            [_apply_preset(shot.id, shot.preset, params)],
            f"Switched to {with_article(fmt_num(f) + ' mm')} lens.",
            [{"type": "focal", "value": f, "tol": 2.0}],
            {},
            set(),
            {"shots"},
        )

    def e_focus(self) -> _Draft | None:
        shot = self.scene.shots[0]
        others = [c for c in self.candidates(movable=False) if c[0] != shot.focus_target]
        if not others:
            return None
        oid, ref = self.rng.choice(others)
        cur = self.ref(shot.focus_target)
        opts = [
            f"focus on the {ref}",
            f"make the camera focus on the {ref}",
            f"frame the {ref} instead",
            f"point the camera at the {ref}",
        ]
        if cur:
            opts.append(f"focus the shot on the {ref} instead of the {cur}")
        return _Draft(
            "focus",
            self.rng.choice(opts),
            [{"op": "update", "target": "shot", "id": shot.id, "set": {"focus_target": oid}}],
            f"The shot now focuses on the {self.noun(oid)}.",
            [{"type": "shot_focus", "id_ref": "x"}],
            {"x": [oid]},
            set(),
            {"shots"},
        )

    def _with_flag(self, oid: str, **flags: Any) -> SceneGraph:
        data = self.scene.model_dump(mode="python")
        for o in data["objects"]:
            if o["id"] == oid:
                o.update(flags)
        return SceneGraph.model_validate(data)

    def _flag_edit(
        self,
        kind: str,
        fld: str,
        value: bool,
        phrases: Callable[[str], tuple[str, ...]],
        message: str,
        base_flag: dict[str, Any] | None,
    ) -> _Draft | None:
        cands = self.candidates(movable=False)
        if not cands:
            return None
        oid, ref = self.rng.choice(cands)
        if kind in ("hide", "show") and oid == self.scene.shots[0].focus_target:
            return None
        base = self._with_flag(oid, **base_flag) if base_flag else None
        return _Draft(
            kind,
            self.rng.choice(phrases(ref)),
            [{"op": "update", "target": "object", "id": oid, "set": {fld: value}}],
            message.format(n=self.noun(oid)),
            [{"type": "field", "id_ref": "x", "field": fld, "value": value}],
            {"x": [oid]},
            {oid},
            set(),
            base,
        )

    def e_lock(self) -> _Draft | None:
        return self._flag_edit(
            "lock",
            "locked",
            True,
            lambda r: (f"lock the {r}", f"lock the {r} so it can't be moved", f"freeze the {r} in place"),
            "Locked the {n}.",
            None,
        )

    def e_unlock(self) -> _Draft | None:
        return self._flag_edit(
            "unlock",
            "locked",
            False,
            lambda r: (f"unlock the {r}", f"unlock the {r} so I can move it"),
            "Unlocked the {n}.",
            {"locked": True},
        )

    def e_hide(self) -> _Draft | None:
        return self._flag_edit(
            "hide",
            "visible",
            False,
            lambda r: (f"hide the {r}", f"make the {r} invisible"),
            "Hid the {n}.",
            None,
        )

    def e_show(self) -> _Draft | None:
        return self._flag_edit(
            "show",
            "visible",
            True,
            lambda r: (f"show the {r} again", f"unhide the {r}", f"make the {r} visible"),
            "The {n} is visible again.",
            {"visible": False},
        )

    # -------------------------------------------------- negatives and compounds
    def e_neg_locked(self) -> EditSample | None:
        cands = self.candidates(grounded=True)
        if not cands:
            return None
        oid, ref = self.rng.choice(cands)
        base = self._with_flag(oid, locked=True)
        instr = self.rng.choice(
            (
                f"move the {ref} to the left",
                f"rotate the {ref} 90 degrees",
                f"make the {ref} bigger",
                f"remove the {ref}",
                f"move the {ref} back two meters",
            )
        )
        msg = f"The {self.noun(oid)} is locked; unlock it first to change it."
        return EditSample("neg_locked", instr, [], msg, base, None, negative=True)

    def e_neg_missing(self) -> EditSample | None:
        present = {o.name for o in self.scene.objects} | {o.category for o in self.scene.objects}
        options = [(n, c) for n, c in ABSENT_NOUNS if n not in present and c not in present]
        if not options:
            return None
        noun, _ = self.rng.choice(options)
        instr = self.rng.choice(
            (
                f"move the {noun} to the left",
                f"remove the {noun}",
                f"make the {noun} red",
                f"focus on the {noun}",
                f"rotate the {noun} 45 degrees",
            )
        )
        return EditSample(
            "neg_missing", instr, [], f"There is no {noun} in this scene.", self.scene, None, negative=True
        )

    # -------------------------------------------------- shots (editor-v2)
    def _shots(self) -> list[Any]:
        return sorted(self.scene.shots, key=lambda s: (s.order, s.id))

    def shot_ref(self, shot_id: str) -> str:
        """'shot 2' / 'the second shot' / 'the last shot' (ids are shot_<order> in generated scenes)."""
        shots = self._shots()
        k = next(i for i, s in enumerate(shots, 1) if s.id == shot_id)
        num = shot_id.split("_")[-1]
        opts = [f"the {ordinal(k)} shot"]
        if shot_id == f"shot_{num}" and num.isdigit() and int(num) == k:
            opts += [f"shot {k}", f"shot {k}"]
        if k == len(shots) and k > 1:
            opts.append("the last shot")
        if k == 1:
            opts.append("the opening shot" if len(shots) > 1 else "the shot")
        return self.rng.choice(opts)

    def _untouched(self, except_ids: list[str], ignore: list[str] | None = None) -> dict[str, Any]:
        c: dict[str, Any] = {"type": "shots_untouched", "except": except_ids}
        if ignore:
            c["ignore"] = ignore
        return c

    def e_shot_add(self) -> _Draft | None:
        shots = self._shots()
        if len(shots) >= 12:
            return None
        cands = self.candidates(movable=False)
        if not cands:
            return None
        oid, ref = self.rng.choice(cands)
        nums = [int(s.id.split("_")[-1]) for s in shots if s.id.split("_")[-1].isdigit()]
        new_id = f"shot_{max(nums, default=0) + 1}"
        taken = (
            {o.id for o in self.scene.objects} | {lt.id for lt in self.scene.lights} | {s.id for s in shots}
        )
        while new_id in taken:
            new_id += "b"
        kind = self.rng.choice(("close", "orbit", "wide", "static"))
        params: dict[str, float] = {}
        if kind == "close":
            preset, params["focal_length_mm"] = "static", CLOSE_FOCAL
            desc, name = f"a close-up of the {ref}", f"close-up of the {self.noun(oid)}"
        elif kind == "orbit":
            preset = "orbit"
            desc, name = f"an orbit around the {ref}", f"orbit around the {self.noun(oid)}"
        elif kind == "wide":
            preset, params["focal_length_mm"] = "dolly_in", WIDE_FOCAL
            oid, ref = shots[0].focus_target, ""
            desc, name = "a wide establishing shot", "wide establishing shot"
        else:
            preset = "static"
            desc, name = f"a static shot of the {ref}", f"static shot of the {self.noun(oid)}"
        at_start = len(shots) > 1 and self.rng.random() < 0.25
        n = len(shots)
        value: dict[str, Any] = {
            "id": new_id,
            "name": name,
            "order": 1 if at_start else max(s.order for s in shots) + 1,
            "duration_s": 5.0,
            "preset": preset,
        }
        if params:
            value["preset_params"] = params
        value["focus_target"] = oid
        ops: list[dict[str, Any]] = []
        if at_start:
            for s in reversed(shots):
                ops.append({"op": "update", "target": "shot", "id": s.id, "set": {"order": s.order + 1}})
            seq = [new_id, *[s.id for s in shots]]
            instr = self.rng.choice(
                (f"start with {desc}", f"add {desc} at the beginning", f"open the sequence with {desc}")
            )
        else:
            seq = [*[s.id for s in shots], new_id]
            instr = self.rng.choice(
                (
                    f"add {desc} at the end",
                    f"add another shot: {desc}",
                    f"add a {ordinal(n + 1)} shot, {desc}",
                    f"finish with {desc}",
                )
            )
        ops.append({"op": "add", "target": "shot", "value": value})
        checks: list[dict[str, Any]] = [
            {"type": "shots_count", "value": n + 1},
            {"type": "shot_field", "shot_id": new_id, "field": "preset", "value": preset},
            {"type": "shot_field", "shot_id": new_id, "field": "focus_target", "value": oid},
            {"type": "shot_sequence", "ids": seq},
            self._untouched([new_id], ["order"] if at_start else None),
        ]
        if "focal_length_mm" in params:
            checks.append({"type": "shot_focal", "shot_id": new_id, "value": params["focal_length_mm"]})
        return _Draft(
            "shot_add",
            instr,
            ops,
            f"Added {desc} as shot {seq.index(new_id) + 1}.",
            checks,
            {},
            set(),
            {"shots"},
        )

    def e_shot_remove(self) -> _Draft | None:
        shots = self._shots()
        if len(shots) < 2:
            return None
        s = self.rng.choice(shots)
        ref = self.shot_ref(s.id)
        instr = self.rng.choice((f"remove {ref}", f"delete {ref}", f"cut {ref}", f"drop {ref}"))
        return _Draft(
            "shot_remove",
            instr,
            [{"op": "remove", "target": "shot", "id": s.id}],
            f"Removed {ref.replace('the ', '', 1)}.",
            [
                {"type": "shot_absent", "shot_id": s.id},
                {"type": "shots_count", "value": len(shots) - 1},
                self._untouched([s.id]),
            ],
            {},
            set(),
            {"shots"},
        )

    def e_shot_reorder(self) -> _Draft | None:
        shots = self._shots()
        n = len(shots)
        if n < 2:
            return None
        ids = [s.id for s in shots]
        r = self.rng.random()
        if r < 0.4:
            i, j = sorted(self.rng.sample(range(n), 2))
            a, b = self.shot_ref(ids[i]), self.shot_ref(ids[j])
            if a == b:
                return None
            new = list(ids)
            new[i], new[j] = new[j], new[i]
            instr = self.rng.choice(
                (f"swap {a} and {b}", f"switch {a} with {b}", f"swap the order of {a} and {b}")
            )
        elif r < 0.7:
            i = self.rng.randrange(0, n - 1)
            ref = self.shot_ref(ids[i])
            new = [x for x in ids if x != ids[i]] + [ids[i]]
            instr = self.rng.choice(
                (f"move {ref} to the end", f"make {ref} the last shot", f"put {ref} last")
            )
        else:
            i = self.rng.randrange(1, n)
            ref = self.shot_ref(ids[i])
            new = [ids[i]] + [x for x in ids if x != ids[i]]
            instr = self.rng.choice(
                (f"move {ref} to the start", f"make {ref} the first shot", f"open with {ref}")
            )
        order = {s.id: s.order for s in shots}
        ops = [
            {"op": "update", "target": "shot", "id": sid, "set": {"order": k}}
            for k, sid in enumerate(new, 1)
            if order[sid] != k
        ]
        if not ops:
            return None
        return _Draft(
            "shot_reorder",
            instr,
            ops,
            "Reordered the shots.",
            [{"type": "shot_sequence", "ids": new}, self._untouched([], ["order"])],
            {},
            set(),
            {"shots"},
        )

    def e_shot_rename(self) -> _Draft | None:
        s = self.rng.choice(self._shots())
        name = self.rng.choice([x for x in SHOT_NAMES if x != s.name])
        ref = self.shot_ref(s.id)
        q = self.rng.choice(('"', "'", ""))
        instr = self.rng.choice(
            (f"rename {ref} to {q}{name}{q}", f"call {ref} {q}{name}{q}", f"name {ref} {q}{name}{q}")
        )
        return _Draft(
            "shot_rename",
            instr,
            [{"op": "update", "target": "shot", "id": s.id, "set": {"name": name}}],
            f'Renamed the shot to "{name}".',
            [
                {"type": "shot_field", "shot_id": s.id, "field": "name", "value": name},
                self._untouched([s.id]),
            ],
            {},
            set(),
            {"shots"},
        )

    def e_shot_duration(self) -> _Draft | None:
        shots = self._shots()
        if len(shots) < 2:
            return None
        s = self.rng.choice(shots)
        d = float(self.rng.choice([x for x in (2, 3, 4, 6, 7, 8, 10) if abs(x - s.duration_s) > 0.5]))
        ref = self.shot_ref(s.id)
        instr = self.rng.choice(
            (
                f"make {ref} {fmt_num(d)} seconds long",
                f"{ref} should last {fmt_num(d)} seconds",
                f"change the duration of {ref} to {fmt_num(d)} s",
                f"set {ref} to {number_word(int(d))} seconds",
            )
        )
        return _Draft(
            "shot_duration",
            instr,
            [
                {"op": "update", "target": "shot", "id": s.id, "set": {"duration_s": d}},
                _apply_preset(s.id, s.preset, s.preset_params),
            ],
            f"Set {ref.replace('the ', '', 1)} to {fmt_num(d)} s.",
            [
                {"type": "shot_field", "shot_id": s.id, "field": "duration_s", "value": d},
                self._untouched([s.id]),
            ],
            {},
            set(),
            {"shots"},
        )

    def e_shot_preset(self) -> _Draft | None:
        shots = self._shots()
        if len(shots) < 2:
            return None
        s = self.rng.choice(shots)
        preset = self.rng.choice([p for p in PRESETS if p != s.preset])
        params: dict[str, float] = {}
        if s.preset_params and "focal_length_mm" in s.preset_params and preset != "flythrough":
            params["focal_length_mm"] = s.preset_params["focal_length_mm"]
        ref = self.shot_ref(s.id)
        f = self.ref(s.focus_target) or "subject"
        what = {
            "static": "a static shot",
            "orbit": f"an orbit around the {f}",
            "dolly_in": f"a dolly in on the {f}",
            "dolly_out": "a pull-back",
            "pan": "a pan",
            "tilt": "a tilt up",
            "truck": "a tracking shot",
            "crane": "a crane shot",
            "flythrough": "a fly-through",
        }[preset]
        instr = self.rng.choice((f"make {ref} {what}", f"change {ref} to {what}", f"turn {ref} into {what}"))
        return _Draft(
            "shot_preset",
            instr,
            [_apply_preset(s.id, preset, params or None)],
            f"Changed {ref.replace('the ', '', 1)} to {preset.replace('_', ' ')}.",
            [
                {"type": "shot_field", "shot_id": s.id, "field": "preset", "value": preset},
                self._untouched([s.id]),
            ],
            {},
            set(),
            {"shots"},
        )

    def e_shot_focus(self) -> _Draft | None:
        shots = self._shots()
        if len(shots) < 2:
            return None
        s = self.rng.choice(shots)
        others = [c for c in self.candidates(movable=False) if c[0] != s.focus_target]
        if not others:
            return None
        oid, obj = self.rng.choice(others)
        ref = self.shot_ref(s.id)
        instr = self.rng.choice(
            (
                f"{ref} should focus on the {obj}",
                f"point {ref} at the {obj}",
                f"make {ref} about the {obj}",
                f"in {ref}, frame the {obj} instead",
            )
        )
        return _Draft(
            "shot_focus",
            instr,
            [{"op": "update", "target": "shot", "id": s.id, "set": {"focus_target": oid}}],
            f"{ref.replace('the ', '', 1).capitalize()} now focuses on the {self.noun(oid)}.",
            [
                {"type": "shot_field", "shot_id": s.id, "field": "focus_target", "value": oid},
                self._untouched([s.id]),
            ],
            {},
            set(),
            {"shots"},
        )

    def draft(self, kind: str) -> _Draft | None:
        fn: Callable[[], _Draft | None] = getattr(self, f"e_{kind}")
        return fn()

    def e_compound(self) -> _Draft | None:
        a = self.draft(self.rng.choice(OBJECT_EDITS))
        b = self.draft(self.rng.choice(SCENE_EDITS))
        if a is None or b is None or a.base is not None or b.base is not None:
            return None
        refs = {f"a_{k}": v for k, v in a.refs.items()} | {f"b_{k}": v for k, v in b.refs.items()}

        def remap(checks: list[dict[str, Any]], pre: str) -> list[dict[str, Any]]:
            out = []
            for c in checks:
                c = dict(c)
                for key in ("id_ref", "to_ref", "on_ref"):
                    if key in c:
                        c[key] = f"{pre}{c[key]}"
                out.append(c)
            return out

        joiner = self.rng.choice((" and ", ", then ", " and also "))
        return _Draft(
            "compound",
            a.instruction + joiner + b.instruction,
            a.ops + b.ops,
            f"{a.message} {b.message}",
            remap(a.checks, "a_") + remap(b.checks, "b_"),
            refs,
            a.targeted | b.targeted,
            a.allow | b.allow,
        )

    # -------------------------------------------------- verification
    def verify(self, d: _Draft) -> EditSample | None:
        base = d.base or self.scene
        try:
            parsed = ChatEditResult.model_validate({"ops": d.ops, "assistant_message": d.message})
            patched = apply_patch(base, parsed.ops)
        except (PatchError, ValueError):
            return None
        after, report = validator.validate_scene(patched, previous=base)
        if after is None or report.errors or validator.check_spatial(after):
            return None
        sc = self.scorer
        for c in d.checks:
            if c["type"] in SHOT_CHECK_TYPES:
                if not evaluate_shot_check(c, base, after)[0]:
                    return None
            elif not sc.evaluate_check(c, base, after, d.refs, {}).ok:
                return None
        allow = set(d.allow)
        violations = sc.untouched_violations(
            base,
            after,
            report,
            targeted=d.targeted,
            allow=allow,
            adds_objects=len(after.objects) > len(base.objects),
        )
        if violations:
            return None
        ops = [op.model_dump(mode="json", exclude_none=True) for op in parsed.ops]
        return EditSample(
            d.kind,
            d.instruction,
            ops,
            d.message,
            base,
            after,
            d.checks,
            refs=d.refs,
            targeted=sorted(d.targeted),
            allow=sorted(d.allow),
        )

    def sample(self, kind: str) -> EditSample | None:
        if kind == "neg_locked":
            return self.e_neg_locked()
        if kind == "neg_missing":
            return self.e_neg_missing()
        d = self.draft(kind)
        if d is None:
            return None
        s = self.verify(d)
        if s is not None:
            s.instruction = _finish(s.instruction, self.rng)
        return s


def _finish(text: str, rng: random.Random) -> str:
    text = " ".join(text.split())
    r = rng.random()
    if r < 0.25:
        text = text[:1].upper() + text[1:]
    if r > 0.9:
        text += rng.choice((" please", ".", "!"))
    return text


def _apply_preset(shot_id: str, preset: str, params: dict[str, float] | None) -> dict[str, Any]:
    op: dict[str, Any] = {"op": "apply_preset", "shot_id": shot_id, "preset": preset}
    if params:
        op["preset_params"] = dict(params)
    return op


def make_edits(sc: ProcScene, n: int, *, seed: int) -> tuple[list[EditSample], dict[str, int]]:
    """Up to n verified edit samples for a scene (distinct instructions). Returns (samples, rejections)."""
    rng = random.Random(seed * 104729 + 7)
    maker = EditMaker(sc, rng)
    out: list[EditSample] = []
    rejected: dict[str, int] = {}
    seen: set[str] = set()
    weights = EDIT_WEIGHTS
    if len(sc.scene.shots) < 2:
        weights = tuple((k, w) for k, w in EDIT_WEIGHTS if k not in MULTI_SHOT_EDITS)
    elif len(sc.shots) > 1:  # sequences get more shot edits
        weights = tuple((k, w * 2 if k.startswith("shot_") else w) for k, w in EDIT_WEIGHTS)
    for _ in range(n * 5):
        if len(out) >= n:
            break
        kind = _wchoice(rng, weights)
        s = maker.sample(kind)
        if s is None:
            rejected[kind] = rejected.get(kind, 0) + 1
            continue
        key = s.instruction.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out, rejected
