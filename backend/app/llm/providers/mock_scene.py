"""Offline rule-based scene director: prompt text -> complete scene graph dict.

Deterministic keyword parsing (nouns, counts, colors, setting, time, weather, style, camera words)
and a deterministic layout that keeps objects apart and the camera's line of sight to the focus
target clear, so the validator rarely needs to fix anything.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from app.llm.providers.mock_lexicon import (
    CAMERA_WORDS,
    COLORS,
    NOUNS,
    NUMBER_WORDS,
    SETTING_WORDS,
    SETTINGS,
    STYLE_WORDS,
    TIME_WORDS,
    WEATHER_WORDS,
    Noun,
    Setting,
    match_noun,
    match_phrase,
    slug,
    tokenize,
)
from app.llm.providers.mock_shots import plan_shots
from app.scene import camera
from app.schemas.scene import MAX_LIGHTS, MAX_SHOT_DURATION_S, MIN_SHOT_DURATION_S, CameraKeyframe, SceneGraph

MAX_MOCK_OBJECTS = 150
STOP_TOKENS = frozenset(
    {
        ",",
        ".",
        ";",
        "!",
        "?",
        "and",
        "with",
        "near",
        "beside",
        "in",
        "on",
        "under",
        "at",
        "by",
        "next",
        "behind",
        "while",
        "from",
        "into",
        "over",
        "between",
        "inside",
        "outside",
        "where",
        "that",
        "which",
    }
)
NEGATIONS = frozenset({"no", "without", "zero", "never"})
DEFINITES = frozenset({"the", "this", "that", "its", "his", "her", "their", "same"})
WALL_T = 0.2


# ---------------------------------------------------------------- parsing
@dataclass
class Mention:
    noun: Noun
    name: str
    count: int
    color_word: str | None
    order: int
    on_target: str | None = None
    explicit: bool = True


@dataclass
class Parsed:
    mentions: list[Mention] = field(default_factory=list)
    settings: list[str] = field(default_factory=list)
    time_of_day: str | None = None
    weather: str | None = None
    look: str | None = None
    mood: str | None = None
    preset: str | None = None
    degrees: float | None = None
    duration: float | None = None
    focal: float | None = None
    neon: bool = False
    flying: bool = False


def _scan_count_color(tokens: list[str], i: int) -> tuple[int | None, str | None, bool]:
    count: int | None = None
    color: str | None = None
    negated = False
    for j in range(i - 1, max(-1, i - 5), -1):
        tok = tokens[j]
        if tok in NEGATIONS:
            negated = True
            break
        if tok in STOP_TOKENS:
            break
        if count is None and tok.replace(".", "", 1).isdigit():
            count = max(0, int(float(tok)))
            break
        if count is None and tok in NUMBER_WORDS:
            count = NUMBER_WORDS[tok]
            break
        if color is None and tok in COLORS:
            color = tok
    return count, color, negated


def parse_prompt(text: str) -> Parsed:
    tokens = tokenize(text)
    p = Parsed()
    consumed = [False] * len(tokens)
    seen: set[str] = set()
    i = 0
    while i < len(tokens):
        m = match_noun(tokens, i)
        if m is None:
            i += 1
            continue
        key, name, n, plural = m
        nxt = match_noun(tokens, i + n) if i + n < len(tokens) else None
        if nxt is not None and not plural:
            # "stone wall", "tree house": the first noun is an adjective of the second
            i += n
            continue
        for k in range(i, i + n):
            consumed[k] = True
        count, color, negated = _scan_count_color(tokens, i)
        on_target: str | None = None
        j = i + n
        if j < len(tokens) and tokens[j] in ("on", "atop"):
            k = j + 1
            while k < len(tokens) and tokens[k] in ("a", "an", "the", "top", "of"):
                k += 1
            tm = match_noun(tokens, k) if k < len(tokens) else None
            if tm is not None:
                on_target = tm[0]
        prev = tokens[i - 1] if i > 0 else ""
        if count is None and prev in DEFINITES and key in seen:
            negated = True  # a reference to something already mentioned ("a bottle on the table")
        seen.add(key)
        if not negated:
            noun = NOUNS[key]
            if count is None:
                count = (3 if noun.place == "scatter" else 2) if plural else 1
            count = max(0, min(count, 40))
            if count > 0:
                p.mentions.append(Mention(noun, name, count, color, i, on_target))
        i += n

    for i, tok in enumerate(tokens):
        if consumed[i]:
            continue
        sm = match_phrase(tokens, i, SETTING_WORDS)
        if sm is not None and sm[0] not in p.settings:
            p.settings.append(sm[0])
        tod_m = match_phrase(tokens, i, TIME_WORDS)
        if tod_m is not None and p.time_of_day is None:
            p.time_of_day = tod_m[0]
        wm = match_phrase(tokens, i, WEATHER_WORDS)
        if wm is not None and (p.weather is None or p.weather == "clear"):
            p.weather = wm[0]
        if tok in STYLE_WORDS and p.look is None:
            p.look, p.mood = STYLE_WORDS[tok]
        cm = match_phrase(tokens, i, CAMERA_WORDS)
        if cm is not None and p.preset is None:
            p.preset = cm[0]
            if tok == "360":
                p.degrees = 360.0
        if tok.replace(".", "", 1).isdigit() and i + 1 < len(tokens):
            unit = tokens[i + 1]
            if unit in ("s", "sec", "secs", "second", "seconds"):
                p.duration = float(tok)
            elif unit in ("degree", "degrees", "deg"):
                p.degrees = float(tok)
            elif unit == "mm":
                p.focal = float(tok)
        if tok == "neon":
            p.neon = True
        if tok in ("flying", "airborne", "overhead", "soaring", "hovering") or (
            tok == "sky" and i > 0 and tokens[i - 1] == "the"
        ):
            p.flying = True
        if (
            tok in ("full", "complete")
            and i + 1 < len(tokens)
            and tokens[i + 1] in ("orbit", "circle", "360")
        ):
            p.degrees = 360.0
        if tok == "half" and i + 1 < len(tokens) and tokens[i + 1] in ("orbit", "circle"):
            p.degrees = 180.0
        if p.focal is None:
            if tok in ("wide", "wide-angle", "establishing"):
                p.focal = 24.0
            elif tok in ("close-up", "closeup", "telephoto", "tight") or (
                tok == "close" and i + 1 < len(tokens) and tokens[i + 1] == "up"
            ):
                p.focal = 70.0
    if p.neon and p.time_of_day is None:
        p.time_of_day = "night"
    if p.look is None and "cyberpunk" in tokens:
        p.look, p.mood = STYLE_WORDS["cyberpunk"]
    return p


# ---------------------------------------------------------------- layout
@dataclass
class Item:
    id: str
    name: str
    noun: Noun
    dims: tuple[float, float, float]
    pos: tuple[float, float, float]
    color: str
    rot_y: float = 0.0
    support: str = "grounded"
    supported_by: str | None = None
    material: str = ""
    shape: str = "box"
    shape_params: dict[str, Any] | None = None
    solid: bool = True

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "category": self.noun.category,
            "asset": {"kind": "primitive", "shape": self.shape},
            "position": [round(c, 4) for c in self.pos],
            "rotation_deg": [0.0, round(self.rot_y, 4), 0.0],
            "dimensions": [round(c, 4) for c in self.dims],
            "color": self.color,
            "material_hint": self.material,
            "support": self.support,
            "solid": self.solid,
        }
        if self.supported_by:
            d["supported_by"] = self.supported_by
        if self.shape_params is not None:
            d["shape_params"] = self.shape_params
        return d


Box = tuple[float, float, float, float, float, float]  # minx, maxx, miny, maxy, minz, maxz


class Placer:
    def __init__(self, lo: tuple[float, float], hi: tuple[float, float]) -> None:
        self.lo, self.hi = lo, hi
        self.boxes: list[Box] = []
        self.clear: list[tuple[float, float, float, float]] = []  # minx, maxx, minz, maxz

    def fits(
        self, x: float, y: float, z: float, w: float, h: float, d: float, margin: float, clear: bool
    ) -> bool:
        if (
            x - w / 2 < self.lo[0]
            or x + w / 2 > self.hi[0]
            or z - d / 2 < self.lo[1]
            or z + d / 2 > self.hi[1]
        ):
            return False
        if clear:
            for c in self.clear:
                if x + w / 2 > c[0] and x - w / 2 < c[1] and z + d / 2 > c[2] and z - d / 2 < c[3]:
                    return False
        for b in self.boxes:
            if (
                x + w / 2 + margin > b[0]
                and x - w / 2 - margin < b[1]
                and y + h / 2 > b[2] + 1e-6
                and y - h / 2 < b[3] - 1e-6
                and z + d / 2 + margin > b[4]
                and z - d / 2 - margin < b[5]
            ):
                return False
        return True

    def add(self, x: float, y: float, z: float, w: float, h: float, d: float) -> None:
        self.boxes.append((x - w / 2, x + w / 2, y - h / 2, y + h / 2, z - d / 2, z + d / 2))

    def place(
        self,
        cands: Iterable[tuple[float, float]],
        w: float,
        h: float,
        d: float,
        y: float,
        *,
        margin: float = 0.3,
        clear: bool = True,
        solid: bool = True,
    ) -> tuple[float, float]:
        last: tuple[float, float] | None = None
        for x, z in cands:
            last = (x, z)
            if self.fits(x, y, z, w, h, d, margin, clear):
                if solid:
                    self.add(x, y, z, w, h, d)
                return x, z
        x, z = last if last is not None else (0.0, 0.0)
        x = min(max(x, self.lo[0] + w / 2), self.hi[0] - w / 2)
        z = min(max(z, self.lo[1] + d / 2), self.hi[1] - d / 2)
        if solid:
            self.add(x, y, z, w, h, d)
        return x, z


@dataclass
class Focus:
    x: float
    z: float
    hw: float
    hd: float


def _row(f: Focus, w: float, d: float, lane_axis: str) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    if lane_axis == "z":  # alley / street: queue along z, second lane in x
        for m in range(0, 8):
            for lane in (0.0, -(f.hw + w / 2 + 1.2), f.hw + w / 2 + 1.2):
                out.append((f.x + lane, f.z - m * (max(d, 2 * f.hd) + 1.5)))
    else:
        for m in range(0, 5):
            for k in (1, -1, 2, -2, 3, -3, 0):
                out.append((f.x + k * (max(w, 2 * f.hw) + 1.2), f.z - m * (max(d, 2 * f.hd) + 1.5)))
    return out


_NEAR_ANGLES = (80, -80, 115, -115, 150, -150, 180, 50, -50, 25, -25, 0)


def _near(f: Focus, w: float, d: float) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for r in range(10):
        m = 0.5 + 0.8 * r
        for a in _NEAR_ANGLES:
            t = math.radians(a)
            out.append((f.x + math.sin(t) * (f.hw + w / 2 + m), f.z + math.cos(t) * (f.hd + d / 2 + m)))
    return out


def _flank(f: Focus, w: float, d: float, x_off: float) -> list[tuple[float, float]]:
    step = max(d + 2.0, 8.0)
    seq = (0.5, -1.0, 0.0, 1.5, -2.0, 2.5, -3.0, 3.5, -4.0, 4.5, -5.0)
    out: list[tuple[float, float]] = []
    for k, s in enumerate(seq):
        side = -1.0 if k % 2 == 0 else 1.0
        out.append((f.x + side * x_off, f.z + s * step))
        out.append((f.x - side * x_off, f.z + s * step))
    return out


def _scatter(f: Focus, w: float, d: float) -> list[tuple[float, float]]:
    r0 = max(f.hw, f.hd) + 3.0 + max(w, d) / 2
    out: list[tuple[float, float]] = []
    for i in range(120):
        r = r0 + 1.8 * math.sqrt(i)
        t = math.radians(180.0 + i * 137.508)
        out.append((f.x + math.sin(t) * r, f.z + math.cos(t) * r))
    return out


def _backdrop(f: Focus, w: float, d: float) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for row in range(4):
        z = f.z - f.hd - 3.0 - d / 2 - row * (d + 3.0)
        for k in (0, 1, -1, 2, -2, 3, -3):
            out.append((f.x + k * (w + 0.5), z))
    return out


def _grid(
    lo: tuple[float, float], hi: tuple[float, float], center: tuple[float, float], step: float = 0.5
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    nx = int((hi[0] - lo[0]) / step) + 1
    nz = int((hi[1] - lo[1]) / step) + 1
    for i in range(nx):
        for j in range(nz):
            pts.append((lo[0] + i * step, lo[1] + j * step))
    pts.sort(key=lambda p: ((p[0] - center[0]) ** 2 + (p[1] - center[1]) ** 2, p[0], p[1]))
    return pts


WALL_FURNITURE = frozenset({"bed", "sofa", "shelf", "cabinet", "fridge", "piano"})
SURFACES = ("desk", "table", "cabinet", "shelf")


class SceneBuilder:
    def __init__(self, parsed: Parsed, setting: Setting | None) -> None:
        self.p = parsed
        self.setting = setting
        self.layout = setting.layout if setting else "open"
        self.items: list[Item] = []
        self.ids: dict[str, int] = {}
        self.room: tuple[float, float, float] | None = None
        if self.layout == "room" and setting is not None:
            self.room = setting.room_dims or (8.0, 3.0, 6.0)
            w, _, d = self.room
            self.placer = Placer((-w / 2 + WALL_T, -d / 2 + WALL_T), (w / 2 - WALL_T, d / 2 - WALL_T))
        elif self.layout == "alley":
            self.placer = Placer((-3.8, -40.0), (3.8, 40.0))
        else:
            self.placer = Placer((-45.0, -45.0), (45.0, 45.0))
        self.focus: Focus | None = None
        self.focus_item: Item | None = None

    # -- ids / items
    def new_id(self, base: str) -> str:
        b = slug(base)
        n = self.ids.get(b, 0) + 1
        self.ids[b] = n
        return f"{b}_{n}"[:48]

    def add_item(self, item: Item) -> Item:
        self.items.append(item)
        return item

    def find(self, key: str) -> Item | None:
        return next((it for it in self.items if it.noun.key == key), None)

    # -- structure
    def build_structure(self) -> None:
        wet = self.p.weather == "rain"
        if self.layout == "alley":
            for side, nm in ((-1, "left"), (1, "right")):
                wid = self.new_id(f"wall_{nm}")
                self.add_item(
                    Item(
                        wid,
                        f"brick wall {nm}",
                        NOUNS["wall"],
                        (0.4, 6.0, 30.0),
                        (side * 4.0, 3.0, 0.0),
                        "#5a3b33",
                        material="wet old brick" if wet else "old brick",
                    )
                )
                self.placer.add(side * 4.0, 3.0, 0.0, 0.4, 6.0, 30.0)
        if self.room is not None and self.setting is not None:
            w, h, d = self.room
            room = Noun("room", "structure.room", "room_shell", "room", solid=False)
            self.add_item(
                Item(
                    self.new_id(self.setting.key),
                    self.setting.key.replace("_", " "),
                    room,
                    (w, h, d),
                    (0.0, h / 2, 0.0),
                    self.setting.floor_color,
                    shape="room_shell",
                    shape_params={"wall_thickness": WALL_T},
                    solid=False,
                    material="painted plaster walls",
                )
            )

    # -- generic placement of one instance
    def cands(self, noun: Noun, w: float, d: float) -> list[tuple[float, float]]:
        f = self.focus or Focus(0.0, 0.0, 0.5, 0.5)
        if self.room is not None and noun.place in ("furniture", "small", "near", "row", "flank", "scatter"):
            return self.room_cands(noun, w, d)
        lane = "z" if self.layout in ("alley", "street") else "x"
        if noun.place == "row":
            return _row(f, w, d, lane)
        if noun.place == "flank":
            if self.layout == "alley":
                return _flank(Focus(0.0, f.z, f.hw, f.hd), w, d, 3.8 - w / 2 - 0.3)
            if noun.category == "structure.building":
                x_off = (9.0 if self.layout == "street" else f.hw + 8.0) + w / 2
            elif noun.category.startswith("nature"):
                x_off = (7.0 if self.layout == "street" else f.hw + 4.0) + w / 2
            else:
                x_off = 5.5 if self.layout == "street" else f.hw + 2.5 + w / 2
            base = Focus(0.0 if self.layout == "street" else f.x, f.z, f.hw, f.hd)
            return _flank(base, w, d, x_off)
        if noun.place == "scatter":
            if self.layout in ("street", "alley"):
                return _flank(Focus(0.0, f.z, f.hw, f.hd), w, d, 7.0 + w / 2) + _scatter(f, w, d)
            return _scatter(f, w, d)
        if noun.place == "backdrop":
            return _backdrop(f, w, d)
        return _near(f, w, d)

    def room_cands(self, noun: Noun, w: float, d: float) -> list[tuple[float, float]]:
        assert self.room is not None
        rd = self.room[2]
        lo, hi = self.placer.lo, self.placer.hi
        back_z = lo[1] + d / 2 + 0.05
        out: list[tuple[float, float]] = []
        if noun.key in WALL_FURNITURE:
            for k in (0, 1, -1, 2, -2, 3, -3, 4, -4):
                out.append((k * (w + 0.3), back_z))
            for side in (-1, 1):
                x = side * (hi[0] - w / 2 - 0.05)
                for j in range(12):
                    out.append((x, back_z + j * 0.6))
        elif noun.key == "chair":
            for t in [it for it in self.items if it.noun.key in ("table", "desk")]:
                tx, _, tz = t.pos
                thw, thd = t.dims[0] / 2, t.dims[2] / 2
                out += [
                    (tx, tz + thd + d / 2 + 0.15),
                    (tx - thw - w / 2 - 0.15, tz),
                    (tx + thw + w / 2 + 0.15, tz),
                    (tx, tz - thd - d / 2 - 0.15),
                ]
        out += _grid((lo[0] + w / 2, lo[1] + d / 2), (hi[0] - w / 2, hi[1] - d / 2), (0.0, -rd * 0.1))
        return out

    def make_item(self, m: Mention) -> Item:
        noun = m.noun
        w, h, d = noun.dimensions()
        color = COLORS[m.color_word] if m.color_word else noun.default_color()
        name = f"{m.color_word} {m.name}" if m.color_word else m.name
        material = noun.material
        if self.p.weather == "rain" and noun.category.startswith("vehicle") and material:
            material = "wet " + material
        return Item(
            self.new_id(m.name),
            name,
            noun,
            (w, h, d),
            (0.0, h / 2, 0.0),
            color,
            material=material,
            shape=noun.shape,
            solid=noun.solid,
        )

    def is_flying(self, noun: Noun) -> bool:
        return noun.key == "bird" or (
            noun.key in ("plane", "helicopter", "spaceship", "dragon") and self.p.flying
        )

    def place_instance(self, m: Mention, idx: int) -> Item:
        item = self.make_item(m)
        noun = m.noun
        w, h, d = item.dims
        f = self.focus or Focus(0.0, 0.0, 0.5, 0.5)
        if self.is_flying(noun):
            y = (4.0 if noun.key == "bird" else 14.0) + h / 2
            x, z = self.placer.place(_scatter(f, w, d), w, h, d, y, clear=False)
            item.pos, item.support = (x, y, z), "flying"
            return self.add_item(item)
        parent = self.surface_for(m)
        if parent is not None and h < 1.5:
            return self.add_item(self.place_on(item, parent))
        if noun.place == "sign":
            return self.add_item(self.place_sign(item, idx))
        if noun.place == "water":
            boat_focus = self.focus_item is not None and self.focus_item.noun.key == "boat"
            z = f.z if boat_focus else f.z - f.hd - 2.0 - d / 2
            item.pos = (f.x, h / 2, z)
            return self.add_item(item)
        water = self.find("water")
        if noun.key == "boat" and water is not None:
            wx, _, wz = water.pos
            cands = _grid(
                (wx - water.dims[0] / 2 + w / 2, wz - water.dims[2] / 2 + d / 2),
                (wx + water.dims[0] / 2 - w / 2, wz + water.dims[2] / 2 - d / 2),
                (wx, wz),
                1.0,
            )
            x, z = self.placer.place(cands, w, h, d, h / 2)
        else:
            margin = 0.1 if self.room is not None else 0.3
            x, z = self.placer.place(self.cands(noun, w, d), w, h, d, h / 2, margin=margin, solid=noun.solid)
        item.pos = (x, h / 2, z)
        return self.add_item(item)

    def surface_for(self, m: Mention) -> Item | None:
        if m.on_target:
            t = self.find(m.on_target)
            if t is not None and t.noun.place in ("furniture", "near", "row"):
                return t
        if m.noun.place != "small":
            return None
        if m.noun.key in ("screen", "bottle"):
            for key in SURFACES:
                t = self.find(key)
                if t is not None and not (m.noun.key == "screen" and key == "table" and self.find("sofa")):
                    return t
        return None

    def place_on(self, item: Item, parent: Item) -> Item:
        px, py, pz = parent.pos
        top = py + parent.dims[1] / 2
        n_on = sum(1 for it in self.items if it.supported_by == parent.id)
        w, h, d = item.dims
        slots = (0.0, -0.3, 0.3, -0.15, 0.15)
        x = px + slots[n_on % len(slots)] * max(parent.dims[0] - w, 0.0)
        y = top + h / 2
        item.pos = (x, y, pz)
        item.support, item.supported_by = "on_object", parent.id
        self.placer.add(x, y, pz, w, h, d)
        return item

    def place_sign(self, item: Item, idx: int) -> Item:
        w, h, d = item.dims
        item.support = "hanging"
        f = self.focus or Focus(0, 0, 1, 1)
        if self.layout == "alley":
            side = -1.0 if idx % 2 == 0 else 1.0
            zs = (-4.0, 2.0, -10.0, 6.0, -16.0)
            item.pos = (side * (3.8 - d / 2 - 0.01), 3.2, f.z + zs[(idx // 2) % len(zs)])
            item.rot_y = 90.0 * side
            item.dims = (w, h, d)
            return item
        if self.room is not None:
            back = self.placer.lo[1] + d / 2 + 0.01
            item.pos = ((-1.5 if idx % 2 == 0 else 1.5) * (1 + idx // 2), 2.2, back)
            return item
        item.pos = (f.x + (-2.5 if idx % 2 == 0 else 2.5) * (1 + idx // 2), 3.2, f.z - f.hd - 2.5)
        return item

    def place_focus(self, m: Mention) -> Item:
        item = self.make_item(m)
        noun = m.noun
        w, h, d = item.dims
        if self.room is not None:
            z = (
                self.placer.lo[1] + d / 2 + 0.05
                if noun.key in WALL_FURNITURE
                else (-0.5 if self.room[2] >= 5 else 0.0)
            )
            x = 0.0
        elif self.layout == "alley":
            x, z = (0.6 if noun.category.startswith("vehicle") else 0.0), -2.0
        else:
            x, z = 0.0, 0.0
        if self.is_flying(noun):
            y = (4.0 if noun.key == "bird" else 14.0) + h / 2
            item.support = "flying"
        else:
            y = h / 2
            if noun.solid:
                self.placer.add(x, y, z, w, h, d)
        item.pos = (x, y, z)
        self.add_item(item)
        self.focus = Focus(x, z, w / 2, d / 2)
        self.focus_item = item
        # keep the camera corridor (toward +Z, where presets put the camera) clear
        self.placer.clear.append((x - w / 2 - 0.5, x + w / 2 + 0.5, z + d / 2 + 0.2, self.placer.hi[1]))
        return item


# ---------------------------------------------------------------- environment / lights / style
SKY: dict[str, tuple[str, str]] = {
    "day": ("#87a9d6", "#dfe8f2"),
    "golden_hour": ("#f5a25d", "#ffd9a0"),
    "dawn": ("#6d7fb3", "#f7c6a3"),
    "dusk": ("#2b2f5c", "#d9735b"),
    "night": ("#05060a", "#1a1030"),
}
SUN: dict[str, tuple[str, float, tuple[float, float, float]]] = {
    "day": ("#fff4e0", 3.0, (-0.4, -1.0, -0.3)),
    "golden_hour": ("#ffb46b", 2.5, (-0.8, -0.35, -0.4)),
    "dawn": ("#ffc9a8", 1.5, (0.8, -0.3, -0.4)),
    "dusk": ("#ff9a6b", 0.8, (-0.7, -0.25, 0.3)),
    "night": ("#8fa3ff", 0.2, (0.3, -1.0, 0.2)),
}


def sky_for(time_of_day: str, weather: str) -> dict[str, str]:
    top, bottom = SKY.get(time_of_day, SKY["day"])
    dark = time_of_day in ("night", "dusk")
    if weather in ("overcast", "rain"):
        top, bottom = ("#0a0b10", "#1c1f26") if dark else ("#6b7280", "#a0a6ad")
    elif weather == "fog":
        top, bottom = ("#1d2026", "#2e3138") if dark else ("#b8bcc2", "#d5d8dc")
    elif weather == "snow":
        top, bottom = ("#141a24", "#2a3340") if dark else ("#c9d3de", "#eef2f6")
    return {"kind": "gradient", "top": top, "bottom": bottom}


def sun_light(time_of_day: str, weather: str) -> dict[str, Any]:
    color, intensity, direction = SUN.get(time_of_day, SUN["day"])
    if weather in ("overcast", "rain", "fog", "snow") and time_of_day != "night":
        intensity *= 0.5
        color = "#e6ecf2"
    return {
        "id": "moon" if time_of_day == "night" else "sun",
        "type": "sun",
        "color": color,
        "intensity": round(intensity, 3),
        "direction": list(direction),
        "cast_shadows": True,
    }


NEON_COLORS = ("#ff2fd6", "#22d3ee", "#a855f7", "#f43f5e")


def fixture_lights(items: list[Item], time_of_day: str, budget: int) -> list[dict[str, Any]]:
    lights: list[dict[str, Any]] = []
    dark = time_of_day in ("night", "dusk", "dawn")
    for it in items:
        if len(lights) >= budget:
            break
        x, y, z = it.pos
        top = y + it.dims[1] / 2
        cat = it.noun.category
        if cat == "prop.streetlamp" and dark:
            lights.append(
                {
                    "id": f"{it.id}_bulb",
                    "type": "point",
                    "color": "#ffb36b",
                    "intensity": 3.0,
                    "position": [x, round(top - 0.1, 4), z],
                    "attached_to": it.id,
                }
            )
        elif cat in ("light_fixture.lamp", "light_fixture.lantern"):
            lights.append(
                {
                    "id": f"{it.id}_bulb",
                    "type": "point",
                    "color": "#ffcf8a",
                    "intensity": 1.5,
                    "position": [x, round(top + 0.05, 4), z],
                    "attached_to": it.id,
                }
            )
        elif cat == "light_fixture.neon":
            lights.append(
                {
                    "id": f"{it.id}_glow",
                    "type": "area",
                    "color": it.color,
                    "intensity": 4.0,
                    "position": [x, y, z],
                    "size": [it.dims[0], it.dims[1]],
                    "attached_to": it.id,
                }
            )
    return lights


def compose_style(p: Parsed, tod: str, weather: str, style_override: str | None) -> dict[str, str]:
    look = p.look or "cinematic photoreal"
    mood = p.mood
    if not mood:
        if weather == "rain" and tod in ("night", "dusk"):
            mood = "moody, wet reflections"
        elif weather == "fog":
            mood = "mysterious, hazy"
        elif weather == "snow":
            mood = "quiet, cold"
        elif tod == "golden_hour":
            mood = "warm, nostalgic"
        elif tod == "night":
            mood = "nocturnal, atmospheric"
        else:
            mood = "bright, natural"
    if style_override:
        look = style_override[:200]
    return {"look": look, "mood": mood, "notes": ""}


def shot_prompt(p: Parsed, tod: str, weather: str) -> str:
    parts: list[str] = []
    if weather == "rain":
        parts.append("rain streaks, wet reflections")
    if p.neon:
        parts.append("neon glow")
    if weather == "fog":
        parts.append("drifting fog")
    if weather == "snow":
        parts.append("falling snow")
    if tod == "golden_hour":
        parts.append("warm low sun, long shadows")
    elif tod == "night" and not p.neon:
        parts.append("night lighting")
    return ", ".join(parts)


def title_from(prompt: str) -> str:
    words = [w for w in prompt.replace("\n", " ").split(" ") if w]
    while words and words[0].lower() in ("a", "an", "the"):
        words = words[1:]
    t = " ".join(words[:8]).strip(" ,.")
    return (t[:1].upper() + t[1:])[:120] if t else "Untitled scene"


# ---------------------------------------------------------------- main entry
def pick_setting(p: Parsed) -> Setting | None:
    rooms = [s for s in p.settings if SETTINGS[s].layout == "room"]
    if rooms:
        return SETTINGS[rooms[0]]
    for pref in ("alley", "city", "street"):
        if pref in p.settings:
            return SETTINGS[pref]
    return SETTINGS[p.settings[0]] if p.settings else None


# motion words -> speed (m/s) of the subject travelling across the frame (+X), or a spin
TRAVEL_SPEEDS: tuple[tuple[str, float], ...] = (
    ("walk", 1.4),
    ("stroll", 1.0),
    ("run", 4.0),
    ("jog", 3.0),
    ("drift", 2.0),
    ("sail", 4.0),
    ("driv", 12.0),
    ("speed", 18.0),
    ("race", 20.0),
    ("racing", 20.0),
    ("roll", 3.0),
    ("fly", 12.0),
    ("flies", 12.0),
    ("passes", 8.0),
    ("passing", 8.0),
    ("moving", 5.0),
    ("cruis", 10.0),
)
SPIN_WORDS = ("spin", "rotat", "revolv", "turning")
MOVER_PREFIXES = ("vehicle.", "character.", "prop.", "misc.")
MAX_TRAVEL_LENGTHS = 6.0


def motion_track(prompt: str, scene: dict[str, Any], focus: str, duration: float) -> dict[str, Any] | None:
    """A simple object track for the shot's subject when the prompt says it moves (schema 1.1)."""
    words = re.findall(r"[a-z]+", prompt.lower())
    obj = next((o for o in scene["objects"] if o["id"] == focus), None)
    if obj is None or obj.get("parent_id") or not str(obj.get("category", "")).startswith(MOVER_PREFIXES):
        return None
    pos = [float(c) for c in obj["position"]]
    rot = [float(c) for c in obj.get("rotation_deg") or [0.0, 0.0, 0.0]]
    dims = [float(c) for c in obj["dimensions"]]
    if any(w.startswith(SPIN_WORDS) for w in words):
        end_rot = [rot[0], rot[1] + 360.0, rot[2]]
        return {
            "object_id": focus,
            "keyframes": [
                {"t": 0.0, "position": pos, "rotation_deg": rot, "interp": "linear"},
                {"t": duration, "position": pos, "rotation_deg": end_rot, "interp": "linear"},
            ],
        }
    speed = next((v for w in words for k, v in TRAVEL_SPEEDS if w.startswith(k)), None)
    if speed is None:
        return None
    # along the subject's length (its longer horizontal axis, turned by its yaw), away from the camera;
    # at most MAX_TRAVEL_LENGTHS body lengths so it stays a readable size in frame
    half = min(speed * duration, MAX_TRAVEL_LENGTHS * max(dims[0], dims[2])) / 2.0
    yaw = math.radians(rot[1])
    local = (1.0, 0.0) if dims[0] >= dims[2] else (0.0, 1.0)  # (x, z)
    dx = local[0] * math.cos(yaw) + local[1] * math.sin(yaw)
    dz = -local[0] * math.sin(yaw) + local[1] * math.cos(yaw)
    if dz > 1e-9 or (abs(dz) <= 1e-9 and dx < 0):  # away from the default camera (+Z), else to screen right
        dx, dz = -dx, -dz
    start = [round(pos[0] - dx * half, 4), pos[1], round(pos[2] - dz * half, 4)]
    end = [round(pos[0] + dx * half, 4), pos[1], round(pos[2] + dz * half, 4)]
    return {
        "object_id": focus,
        "keyframes": [
            {"t": 0.0, "position": start, "interp": "linear"},
            {"t": duration, "position": end, "interp": "linear"},
        ],
    }


def build_scene(
    prompt: str,
    *,
    style: str | None = None,
    camera_preset: str | None = None,
    scene_id: str = "scn_draft",
) -> dict[str, Any]:
    p = parse_prompt(prompt)
    setting = pick_setting(p)
    tod = p.time_of_day or "day"
    weather = p.weather or "clear"
    b = SceneBuilder(p, setting)
    outdoor = b.room is None

    mentions = list(p.mentions)
    # outdoor "lamp" means a streetlamp unless it stands on something
    for m in mentions:
        if outdoor and m.noun.key == "lamp" and m.on_target is None:
            m.noun = NOUNS["streetlamp"]
    mentioned = {m.noun.key for m in mentions}
    order = len(prompt) + 1
    if setting is not None:
        for key, n in setting.defaults:
            if key not in mentioned:
                mentions.append(
                    Mention(NOUNS[key], NOUNS[key].key.replace("_", " "), n, None, order, explicit=False)
                )
                order += 1
    if p.neon and "neon_sign" not in mentioned:
        mentions.append(Mention(NOUNS["neon_sign"], "neon sign", 2, None, order, explicit=False))
    if not any(m.noun.place != "sign" for m in mentions):
        mentions.append(Mention(NOUNS["cube"], "subject", 1, None, order, explicit=False))

    # cap total
    total = 0
    for m in mentions:
        m.count = max(0, min(m.count, MAX_MOCK_OBJECTS - total))
        total += m.count
    mentions = [m for m in mentions if m.count > 0]

    b.build_structure()
    candidates = [m for m in mentions if m.noun.place not in ("sign", "water")] or mentions
    focus_m = max(candidates, key=lambda m: (m.explicit, m.noun.rank(), -m.order))
    b.place_focus(focus_m)
    focus_m.count -= 1

    # surfaces before the things that sit on them; then mention order
    def prio(m: Mention) -> tuple[int, int]:
        if m.noun.place == "water":
            return (0, m.order)
        if m.noun.place == "furniture":
            return (1, m.order)
        if m.noun.place in ("small", "sign"):
            return (3, m.order)
        return (2, m.order)

    for m in sorted(mentions, key=prio):
        for k in range(m.count):
            b.place_instance(m, k)

    objects = [it.to_dict() for it in b.items]
    lights = [sun_light(tod, weather)]
    if b.room is not None:
        lights.append(
            {
                "id": "ceiling_light",
                "type": "point",
                "color": "#ffe2b8",
                "intensity": 2.0,
                "position": [0.0, round(b.room[1] - 0.3, 4), 0.0],
            }
        )
    lights += fixture_lights(b.items, tod, MAX_LIGHTS - len(lights))

    ground_color, ground_mat = setting.ground if setting else ("#808080", "")
    if weather == "rain" and ground_mat:
        ground_mat = "wet " + ground_mat
    if weather == "snow":
        ground_color, ground_mat = "#e8edf2", "snow"

    preset = camera_preset or p.preset or "dolly_in"
    duration = min(max(p.duration or 5.0, MIN_SHOT_DURATION_S), MAX_SHOT_DURATION_S)
    params: dict[str, float] = {}
    if p.degrees is not None and preset in ("orbit", "pan", "tilt"):
        params["degrees"] = p.degrees
    if p.focal is not None:
        params["focal_length_mm"] = min(max(p.focal, 10.0), 300.0)
    assert b.focus is not None and b.focus_item is not None
    focus_id = b.focus_item.id

    def room_params(pre: str, prm: dict[str, float], focus_z: float) -> dict[str, float]:
        if b.room is not None:
            factor = {"dolly_in": 1.6, "dolly_out": 1.6, "flythrough": 2.0}.get(pre, 1.0)
            avail = b.placer.hi[1] - 0.3 - focus_z
            prm["distance"] = round(max(1.0, avail / factor), 3)
        return prm

    params = room_params(preset, params, b.focus.z)

    scene: dict[str, Any] = {
        "schema_version": "1.0",
        "scene_id": scene_id,
        "title": title_from(prompt),
        "prompt": prompt[:2000],
        "style": compose_style(p, tod, weather, style),
        "environment": {
            "floor_y": 0.0,
            "ground": {
                "kind": "plane",
                "size": [80.0, 80.0],
                "color": ground_color,
                "material_hint": ground_mat,
            },
            "sky": sky_for(tod, weather),
            "time_of_day": tod,
            "weather": weather,
            "bounds": [100.0, 100.0, 100.0],
        },
        "render": {"fps": 24, "resolution": [1280, 720]},
        "objects": objects,
        "lights": lights,
        "shots": [],
    }
    base_prompt = shot_prompt(p, tod, weather)
    plans, seq_total = plan_shots(prompt)
    specs: list[tuple[str, str, float, dict[str, float], str]] = []  # (preset, focus, dur, params, label)
    if not plans:
        specs.append((preset, focus_id, duration, params, ""))
    else:
        explicit = [it for it in b.items if it.noun.key in {m.noun.key for m in p.mentions}]
        cycle = [b.focus_item, *[it for it in explicit if it.id != focus_id]]
        single = p.duration if p.duration and p.duration <= MAX_SHOT_DURATION_S else 5.0
        per: float = seq_total / len(plans) if seq_total else single
        for k, plan in enumerate(plans):
            target = next((it for it in b.items if plan.focus_key and it.noun.key == plan.focus_key), None)
            if target is None:
                target = cycle[k % len(cycle)]
            pre = camera_preset if (camera_preset and k == 0) else plan.preset
            prm: dict[str, float] = {}
            if plan.focal is not None:
                prm["focal_length_mm"] = min(max(plan.focal, 10.0), 300.0)
            if plan.degrees is not None and pre in ("orbit", "pan", "tilt"):
                prm["degrees"] = plan.degrees
            dur = min(max(plan.duration or per, MIN_SHOT_DURATION_S), MAX_SHOT_DURATION_S)
            prm = room_params(pre, prm, target.pos[2])
            specs.append((pre, target.id, round(dur, 3), prm, plan.label))
    tmp_shots: list[dict[str, Any]] = []
    for k, (pre, focus, dur, prm, label) in enumerate(specs):
        tmp_shots.append(
            {
                "id": f"shot_{k + 1}",
                "name": f"Shot {k + 1}" + (f" – {label}" if label else ""),
                "order": k + 1,
                "duration_s": dur,
                "preset": pre,
                "preset_params": prm or None,
                "focus_target": focus,
                "keyframes": [
                    {"t": 0.0, "position": [0.0, 1.6, 10.0], "look_at": [0.0, 1.0, 0.0]},
                    {"t": dur, "position": [0.0, 1.6, 9.0], "look_at": [0.0, 1.0, 0.0]},
                ],
                "shot_prompt": ", ".join(x for x in (label, base_prompt) if x)[:1000],
            }
        )
    scene["shots"] = tmp_shots
    for shot in tmp_shots:
        track = motion_track(prompt, scene, shot["focus_target"], float(shot["duration_s"]))
        if track is not None:
            shot["object_motion"] = [track]
    tmp = SceneGraph.model_validate(scene)
    for shot, tshot in zip(scene["shots"], tmp.shots, strict=True):
        kfs: list[CameraKeyframe] = camera.preset_keyframes(
            tmp,
            "static" if tshot.preset == "custom" else tshot.preset,
            tshot.focus_target,
            tshot.duration_s,
            tshot.preset_params,
            motion_shot=tshot,
        )
        shot["keyframes"] = [k.model_dump() for k in kfs]
    return scene
