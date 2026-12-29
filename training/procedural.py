"""Procedural scene generator (FR-MDL-02, task 7.1a). Seeded and deterministic: same seed -> same scene.

`generate(seed)` samples a scene type, objects with plausible dimensions and placements, lights by time
of day, weather, a camera preset and a focus target. The raw scene is passed through the exact planner
path (server-field normalization + preset keyframes, via eval/scorer.py `prefix_scene`) and the real
validator. It is kept only when:
  1. the validator needs at most `max_fixes` fixes (and reports no errors);
  2. the *training target* (the fixed scene in LLM-output form) re-run through the same planner path needs
     ZERO fixes and passes `check_spatial` before fixing (pre-fix spatially valid, docs/08 §2);
  3. the camera frames the focus target at every keyframe (eval framing check).
So every target teaches the model to emit scenes the validator does not have to repair.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from app.assets.primitives import room_floor_thickness, room_wall_thickness
from app.schemas.categories import (
    default_color,
    dimension_range,
    is_known,
    typical_dimensions,
)
from app.schemas.scene import MAX_LIGHTS, SceneGraph
from app.validate import validator
from training.common import compact_json, load_scorer
from training.vocab import (
    ATMOSPHERE,
    COLORS,
    KINDS,
    LAMP_COLORS,
    LOOKS,
    MOODS,
    SCENE_TYPES,
    SCENE_TYPES_LIST,
    SKY,
    SKY_GREY,
    SUN,
    WEATHER_SUN_FACTOR,
    Kind,
    Pool,
    SceneType,
)

GENERATOR_VERSION = "procgen-2"  # v2: multi-shot sequences (planner-v2, 2–6 shots)
DEFAULT_MAX_FIXES = 4
GAP = 0.3  # clearance between solid floor objects (planner prompt rule)
NEAR_GAP = 0.15
PRESET_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("dolly_in", 4.0),
    ("orbit", 2.5),
    ("static", 1.2),
    ("dolly_out", 1.0),
    ("pan", 1.0),
    ("tilt", 0.6),
    ("truck", 1.0),
    ("crane", 1.0),
    ("flythrough", 0.8),
)
DURATIONS = (3.0, 4.0, 5.0, 5.0, 5.0, 5.0, 6.0, 7.0, 8.0)
FOCALS = (24.0, 28.0, 35.0, 50.0, 85.0)
MULTI_SHOT_COUNTS: tuple[tuple[str, float], ...] = (
    ("2", 3.0),
    ("3", 4.0),
    ("4", 2.5),
    ("5", 1.2),
    ("6", 0.8),
)
WIDE_FOCAL = 24.0  # planner-v2: wide/establishing ≈ 24 mm
CLOSE_FOCAL = 70.0  # planner-v2: close-up ≈ 70 mm
WIDE_PRESETS: tuple[tuple[str, float], ...] = (
    ("static", 3.0),
    ("dolly_in", 3.0),
    ("pan", 1.5),
    ("crane", 1.5),
    ("dolly_out", 1.0),
    ("truck", 1.0),
)
CLOSE_PRESETS: tuple[tuple[str, float], ...] = (("static", 3.0), ("dolly_in", 3.0), ("orbit", 1.0))
MOVE_PRESETS: tuple[tuple[str, float], ...] = (
    ("dolly_in", 2.0),
    ("dolly_out", 1.5),
    ("truck", 1.5),
    ("crane", 1.5),
    ("tilt", 0.8),
    ("pan", 0.8),
    ("flythrough", 0.8),
)

Rect = tuple[float, float, float, float]  # x0, x1, z0, z1


@dataclass
class Placed:
    id: str
    kind: Kind
    role: str  # "subject" | "key" | "context"
    x: float
    z: float
    yaw: float
    dims: list[float]
    y: float = 0.0
    color_name: str | None = None
    color: str = "#9e9e9e"
    material: str = ""
    support: str = "grounded"
    supported_by: str | None = None
    surface_items: list[Rect] = field(default_factory=list)

    @property
    def rect(self) -> Rect:
        hx, hz = half_extents(self.dims, self.yaw)
        return (self.x - hx, self.x + hx, self.z - hz, self.z + hz)


@dataclass
class ShotSpec:
    """One shot of a multi-shot sequence, as the verbalizer must describe it."""

    id: str
    order: int
    kind: str  # "wide" | "close" | "orbit" | "move"
    preset: str
    params: dict[str, float] | None
    duration: float
    focus: str  # object id
    focal: float | None = None
    explicit_focal: bool = False  # focal that the shot kind does not imply (must be stated)


@dataclass
class ProcScene:
    seed: int
    scene_type: SceneType
    place: str
    tod: str
    weather: str
    preset: str
    preset_params: dict[str, float] | None
    duration: float
    look: str
    mood: str
    objects: list[Placed]
    scene: SceneGraph  # final validated scene (what the planner produces from `target`)
    target: dict[str, Any]  # assistant JSON of the (prompt -> scene) pair
    initial_fixes: int
    focal_mm: float | None = None
    shots: list[ShotSpec] = field(default_factory=list)  # filled only for multi-shot sequences
    duration_mode: str = "default"  # multi-shot: "default" (all 5 s) | "total" | "each"

    def placed(self, oid: str) -> Placed | None:
        return next((p for p in self.objects if p.id == oid), None)

    @property
    def subject(self) -> Placed:
        return next(p for p in self.objects if p.role == "subject")


class Rejected(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# ---------------------------------------------------------------- geometry helpers
def half_extents(dims: list[float], yaw_deg: float) -> tuple[float, float]:
    a = math.radians(yaw_deg)
    c, s = abs(math.cos(a)), abs(math.sin(a))
    return c * dims[0] / 2 + s * dims[2] / 2, s * dims[0] / 2 + c * dims[2] / 2


def rects_overlap(a: Rect, b: Rect, gap: float) -> bool:
    return a[0] < b[1] + gap and b[0] < a[1] + gap and a[2] < b[3] + gap and b[2] < a[3] + gap


def _wchoice(rng: random.Random, items: tuple[tuple[str, float], ...]) -> str:
    total = sum(w for _, w in items)
    r = rng.random() * total
    for name, w in items:
        r -= w
        if r <= 0:
            return name
    return items[-1][0]


def _r(x: float, nd: int = 3) -> float:
    return round(x, nd) + 0.0


# ---------------------------------------------------------------- the generator
class _Builder:
    def __init__(self, seed: int, scene_type: SceneType | None = None) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        rng = self.rng
        self.st = scene_type or rng.choice(SCENE_TYPES_LIST)
        self.place = rng.choice(self.st.places)
        self.tod = _wchoice(rng, self.st.tods)
        self.weather = _wchoice(rng, self.st.weathers)
        self.objects: list[Placed] = []
        self.hanging: list[Rect] = []
        self.counts: dict[str, int] = {}
        self.ground_y = 0.0
        self.room: Placed | None = None
        self.corridor: Rect | None = None
        self.alley_half = 0.0
        self.alley_len = 0.0
        self.region: Rect = self.st.region
        self.spread: Rect | None = None  # sampling area for "any"/"side" when smaller than the region
        self.subject_h = 1.0

    # -------------------------------------------------- ids, dims, colors
    def new_id(self, kind: Kind) -> str:
        n = self.counts.get(kind.key, 0) + 1
        self.counts[kind.key] = n
        return f"{kind.key}_{n}"

    def dims_for(self, kind: Kind) -> list[float]:
        base = kind.dims or typical_dimensions(kind.category)
        s = 1.0 + self.rng.uniform(-kind.jitter, kind.jitter)
        d = [b * s * (1.0 + self.rng.uniform(-0.04, 0.04)) for b in base]
        if is_known(kind.category) and kind.category != "misc.other":
            lo, hi = dimension_range(kind.category)
            d = [min(max(v, lo[i] * 1.001), hi[i] * 0.999) for i, v in enumerate(d)]
        return [_r(v) for v in d]

    def paint(self, kind: Kind) -> tuple[str | None, str]:
        if kind.colors:
            name = self.rng.choice(kind.colors)
            return name, COLORS[name]
        return None, default_color(kind.category)

    def yaw_for(self, kind: Kind) -> float:
        rng = self.rng
        if kind.yaw == "fixed" or kind.surface:
            return 0.0
        if kind.yaw == "face":
            return _r(rng.uniform(-15.0, 15.0), 1)
        if kind.yaw == "free":
            return float(rng.choice((0, 45, 90, 135, 180, -45, -90, -135)))
        base = float(rng.choice((0, 90, 180, -90)))
        return _r(base + rng.uniform(-10.0, 10.0), 1) if rng.random() < 0.5 else base

    # -------------------------------------------------- placement
    def blocked(self, rect: Rect, gap: float, kind: Kind, *, ignore: str | None = None) -> bool:
        x0, x1, z0, z1 = self.region
        if rect[0] < x0 or rect[1] > x1 or rect[2] < z0 or rect[3] > z1:
            return True
        if self.corridor is not None and rects_overlap(rect, self.corridor, 0.0):
            dims = kind.dims or typical_dimensions(kind.category)
            low = dims[1] <= 0.6 * self.subject_h and rect[2] > self.corridor[2] + 0.5
            if not low:
                return True
        for p in self.objects:
            if p.id == ignore or p.support != "grounded" or not p.kind.solid:
                continue
            if rects_overlap(rect, p.rect, gap):
                return True
        return False

    def add(self, kind: Kind, role: str, x: float, z: float, yaw: float, dims: list[float]) -> Placed:
        color_name, color = self.paint(kind)
        material = self.rng.choice(kind.materials) if kind.materials else ""
        p = Placed(
            id=self.new_id(kind),
            kind=kind,
            role=role,
            x=_r(x),
            z=_r(z),
            yaw=yaw,
            dims=dims,
            y=_r(self.ground_y + dims[1] / 2),
            color_name=color_name,
            color=color,
            material=material,
        )
        self.objects.append(p)
        return p

    def sample_xz(self, mode: str, kind: Kind, dims: list[float], yaw: float) -> tuple[float, float, float]:
        rng = self.rng
        x0, x1, z0, z1 = self.region
        hx, hz = half_extents(dims, yaw)
        layout = self.st.layout
        if mode == "side":
            if layout == "street" and kind.category == "structure.building":
                side = rng.choice((-1.0, 1.0))
                return side * (7.2 + hx + rng.uniform(0.0, 1.5)), rng.uniform(z0 + hz, -hz), yaw
            if layout == "street":
                side = rng.choice((-1.0, 1.0))
                return side * rng.uniform(3.2 + hx, 6.4 - hx), rng.uniform(-22.0 + hz, 3.0 - hz), yaw
            if layout == "room":
                return self.wall_spot(kind, dims, sides_only=True)
            band = 0.55 * max(abs(x0), abs(x1))
            side = rng.choice((-1.0, 1.0))
            lim = x1 if side > 0 else -x0
            return (
                side * rng.uniform(min(band, lim - hx - 0.01), lim - hx - 0.01),
                rng.uniform(z0 + hz, z1 - hz),
                yaw,
            )
        if mode == "back":
            return rng.uniform(x0 + hx, x1 - hx), rng.uniform(z0 + hz, min(-2.5, z1 - hz)), yaw
        if mode == "wall":
            if layout == "room":
                return self.wall_spot(kind, dims, sides_only=False)
            return rng.uniform(x0 + hx, x1 - hx), rng.uniform(z0 + hz, z0 + hz + 4.0), yaw
        if mode == "center":
            return rng.uniform(-3.5, 3.5), rng.uniform(-4.0, 1.5), yaw
        if mode == "row":
            row_z = rng.choice((0.0, -7.0))
            slot = rng.choice(
                (-9.0, -6.0, -3.0, 3.0, 6.0, 9.0) if row_z == 0.0 else (-9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0)
            )
            return slot, row_z + rng.uniform(-0.3, 0.3), float(rng.choice((0, 180)))
        sx0, sx1, sz0, sz1 = self.spread or self.region
        return rng.uniform(sx0 + hx, sx1 - hx), rng.uniform(sz0 + hz, sz1 - hz), yaw

    def wall_spot(self, kind: Kind, dims: list[float], *, sides_only: bool) -> tuple[float, float, float]:
        rng = self.rng
        x0, x1, z0, z1 = self.region
        options = ["left", "right"] if sides_only else ["back", "back", "left", "right"]
        side = rng.choice(options)
        if side == "back":
            hx, hz = half_extents(dims, 0.0)
            return rng.uniform(x0 + hx, x1 - hx), z0 + hz + 0.02, 0.0
        yaw = 90.0 if side == "left" else -90.0
        hx, hz = half_extents(dims, yaw)
        x = x0 + hx + 0.02 if side == "left" else x1 - hx - 0.02
        return x, rng.uniform(z0 + hz, z1 - hz - 1.0), yaw

    def place_floor(self, kind: Kind, role: str, mode: str) -> Placed | None:
        dims = self.dims_for(kind)
        for _ in range(40):
            yaw = self.yaw_for(kind)
            if mode.startswith("near:"):
                spot = self.near_spot(mode[5:], kind, dims)
                if spot is None:
                    return None
                x, z, yaw = spot
                gap = NEAR_GAP
            else:
                x, z, yaw = self.sample_xz(mode, kind, dims, yaw)
                gap = GAP
            hx, hz = half_extents(dims, yaw)
            rect = (x - hx, x + hx, z - hz, z + hz)
            if not self.blocked(rect, gap, kind):
                return self.add(kind, role, x, z, yaw, dims)
        return None

    def near_spot(self, keys: str, kind: Kind, dims: list[float]) -> tuple[float, float, float] | None:
        anchors = [p for p in self.objects if p.kind.key in keys.split("|") and p.support == "grounded"]
        if not anchors:
            return None
        a = self.rng.choice(anchors)
        ax0, ax1, az0, az1 = a.rect
        side = self.rng.choice(("left", "right", "back", "front"))
        off = self.rng.uniform(NEAR_GAP + 0.02, 0.6)
        if side in ("left", "right"):
            yaw = -90.0 if side == "left" else 90.0
            hx, hz = half_extents(dims, yaw)
            x = ax0 - off - hx if side == "left" else ax1 + off + hx
            z = self.rng.uniform(min(az0 + hz, a.z), max(az1 - hz, a.z))
        else:
            yaw = 0.0 if side == "back" else 180.0
            hx, hz = half_extents(dims, yaw)
            z = az0 - off - hz if side == "back" else az1 + off + hz
            x = self.rng.uniform(min(ax0 + hx, a.x), max(ax1 - hx, a.x))
        if kind.yaw == "fixed":
            yaw = 0.0
        return x, z, yaw

    def place_on(self, kind: Kind, role: str, keys: str) -> Placed | None:
        surfaces = [p for p in self.objects if p.kind.key in keys.split("|") and p.kind.surface]
        if not surfaces:
            return None
        dims = self.dims_for(kind)
        for _ in range(12):
            s = self.rng.choice(surfaces)
            sx0, sx1, sz0, sz1 = s.rect
            hx, hz = half_extents(dims, 0.0)
            if sx1 - sx0 < 2 * hx + 0.08 or sz1 - sz0 < 2 * hz + 0.08:
                continue
            x = self.rng.uniform(sx0 + hx + 0.04, sx1 - hx - 0.04)
            z = self.rng.uniform(sz0 + hz + 0.04, sz1 - hz - 0.04)
            rect = (x - hx, x + hx, z - hz, z + hz)
            if any(rects_overlap(rect, r, 0.05) for r in s.surface_items):
                continue
            s.surface_items.append(rect)
            p = self.add(kind, role, x, z, 0.0, dims)
            p.support = "on_object"
            p.supported_by = s.id
            p.y = _r(s.y + s.dims[1] / 2 + dims[1] / 2)
            return p
        return None

    def place_hanging(self, kind: Kind, role: str) -> Placed | None:
        if self.st.layout != "alley":
            return None
        dims = self.dims_for(kind)
        for _ in range(20):
            side = self.rng.choice((-1.0, 1.0))
            yaw = 90.0 if side < 0 else -90.0
            hx, hz = half_extents(dims, yaw)
            x = side * (self.alley_half - 0.012 - hx)
            z = self.rng.uniform(-self.alley_len + 6.0, 0.5)
            rect = (x - hx, x + hx, z - hz, z + hz)
            if any(rects_overlap(rect, r, 0.3) for r in self.hanging):
                continue
            self.hanging.append(rect)
            p = self.add(kind, role, x, z, yaw, dims)
            p.support = "hanging"
            p.y = _r(self.rng.uniform(2.6, 3.4))
            return p
        return None

    # -------------------------------------------------- layout
    def layout_structure(self) -> None:
        rng = self.rng
        st = self.st
        if st.layout == "room" and st.room is not None:
            (w0, w1), (h0, h1), (d0, d1) = st.room
            w, h, d = _r(rng.uniform(w0, w1), 2), _r(rng.uniform(h0, h1), 2), _r(rng.uniform(d0, d1), 2)
            room_kind = Kind(
                "room",
                "structure.room",
                (st.places[0],),
                "room_shell",
                dims=(w, h, d),
                colors=("cream", "beige", "white", "grey"),
                yaw="fixed",
                solid=False,
            )
            p = self.add(room_kind, "context", 0.0, 0.0, 0.0, [w, h, d])
            p.y = _r(h / 2)
            self.room = p
            ft = room_floor_thickness([w, h, d], {"wall_thickness": 0.2})
            wt = room_wall_thickness([w, h, d], {"wall_thickness": 0.2})
            self.ground_y = ft
            self.region = (-w / 2 + wt + 0.05, w / 2 - wt - 0.05, -d / 2 + wt + 0.05, d / 2 - 0.3)
        elif st.layout == "alley":
            self.alley_half = _r(rng.uniform(2.6, 3.6), 2)
            self.alley_len = _r(rng.uniform(18.0, 26.0), 1)
            wh = _r(rng.uniform(4.0, 7.0), 2)
            wall = KINDS["wall"]
            for side in (-1.0, 1.0):
                dims = [0.3, wh, self.alley_len]
                self.add(
                    wall, "context", side * (self.alley_half + 0.15), 4.0 - self.alley_len / 2, 0.0, dims
                )
            self.region = (-self.alley_half + 0.05, self.alley_half - 0.05, -self.alley_len + 4.5, 3.0)
        elif st.layout == "street":
            self.region = (-24.0, 24.0, -30.0, 3.0)
            self.spread = (-6.5, 6.5, -22.0, 3.0)

    def place_subject(self) -> Placed:
        rng = self.rng
        kind = KINDS[rng.choice(self.st.subjects)]
        dims = self.dims_for(kind)
        for _ in range(40):
            yaw = self.yaw_for(kind)
            if self.st.layout == "room" and kind.key == "bed":
                x, z, yaw = rng.uniform(-0.8, 0.8), self.region[2] + dims[2] / 2 + 0.03, 0.0
            elif self.st.layout == "room":
                z_lo = self.region[2] + half_extents(dims, yaw)[1] + 0.6
                x, z = rng.uniform(-0.6, 0.6), rng.uniform(z_lo, max(z_lo, 0.0))
            elif self.st.layout == "alley":
                x, z = rng.uniform(-0.4, 0.4), rng.uniform(-2.0, 0.5)
                if kind.category.startswith("vehicle"):
                    yaw = float(rng.choice((0, 180)))
            else:
                x, z = rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.0)
            hx, hz = half_extents(dims, yaw)
            rect = (x - hx, x + hx, z - hz, z + hz)
            if not self.blocked(rect, GAP, kind):
                p = self.add(kind, "subject", x, z, yaw, dims)
                self.subject_h = dims[1]
                self.corridor = (rect[0] - 0.6, rect[1] + 0.6, rect[3] - 0.1, 1e6)
                return p
        raise Rejected("subject could not be placed")

    def place_pools(self) -> None:
        rng = self.rng
        subject_key = self.subject.kind.key
        for pool in self.st.pools:
            if pool.kind == "wall" and self.st.layout == "alley":
                continue
            if pool.kind == subject_key or rng.random() >= pool.p:
                continue
            kind = KINDS[pool.kind]
            n = rng.randint(*pool.count)
            for _ in range(n):
                if len(self.objects) >= 40:
                    return
                self.place_one(kind, pool)

    def place_one(self, kind: Kind, pool: Pool) -> Placed | None:
        if pool.place.startswith("on:"):
            return self.place_on(kind, pool.role, pool.place[3:])
        if pool.place == "hang":
            return self.place_hanging(kind, pool.role)
        return self.place_floor(kind, pool.role, pool.place)

    @property
    def subject(self) -> Placed:
        return next(p for p in self.objects if p.role == "subject")

    # -------------------------------------------------- lights, env, shot
    def lights(self) -> list[dict[str, Any]]:
        rng = self.rng
        color, inten, direction = SUN[self.tod]
        f = WEATHER_SUN_FACTOR[self.weather] * (0.6 if self.st.indoor else 1.0)
        d = [_r(c + rng.uniform(-0.1, 0.1), 2) for c in direction]
        sun_id = "moon" if self.tod == "night" else "sun"
        out: list[dict[str, Any]] = [
            {
                "id": sun_id,
                "type": "sun",
                "color": color,
                "intensity": _r(inten * f * rng.uniform(0.9, 1.1), 2),
                "direction": d,
            }
        ]
        dark = self.tod in ("night", "dusk", "dawn")
        for p in self.objects:
            if p.kind.light is None or len(out) >= MAX_LIGHTS:
                continue
            top = p.y + p.dims[1] / 2
            if p.kind.light == "lamp" and (dark or self.st.indoor):
                strength = {"streetlamp": (4.0, 8.0), "floor_lamp": (1.5, 3.0)}.get(p.kind.key, (0.8, 2.0))
                out.append(
                    {
                        "id": f"{p.id}_light",
                        "type": "point",
                        "color": rng.choice(LAMP_COLORS),
                        "intensity": _r(rng.uniform(*strength), 2),
                        "position": [p.x, _r(top + 0.15), p.z],
                        "attached_to": p.id,
                    }
                )
            elif p.kind.light == "neon":
                nx = 1.0 if p.x < 0 else -1.0
                out.append(
                    {
                        "id": f"{p.id}_glow",
                        "type": "area",
                        "color": p.color,
                        "intensity": _r(rng.uniform(3.0, 6.0), 2),
                        "position": [_r(p.x + nx * 0.3), p.y, p.z],
                        "direction": [nx, 0.0, 0.0],
                        "size": [p.dims[0], p.dims[1]],
                        "attached_to": p.id,
                    }
                )
            elif p.kind.light == "screen" and (dark or rng.random() < 0.5):
                a = math.radians(p.yaw)
                fx, fz = math.sin(a), math.cos(a)
                out.append(
                    {
                        "id": f"{p.id}_glow",
                        "type": "area",
                        "color": "#bcd4ff",
                        "intensity": _r(rng.uniform(1.0, 2.0), 2),
                        "position": [_r(p.x + fx * 0.2), p.y, _r(p.z + fz * 0.2)],
                        "direction": [_r(fx, 3), 0.0, _r(fz, 3)],
                        "size": [p.dims[0], p.dims[1]],
                        "attached_to": p.id,
                    }
                )
        if self.room is not None and len(out) < MAX_LIGHTS and (dark or rng.random() < 0.7):
            h = self.room.dims[1]
            out.append(
                {
                    "id": "ceiling_light",
                    "type": "point",
                    "color": rng.choice(LAMP_COLORS),
                    "intensity": _r(rng.uniform(2.0, 4.0), 2),
                    "position": [0.0, _r(h - 0.3), 0.0],
                }
            )
        return out

    def environment(self) -> dict[str, Any]:
        rng = self.rng
        color, material = self.st.ground
        if self.weather == "snow" and not self.st.indoor:
            color, material = "#e6eaee", "snow"
        elif self.weather == "rain" and not self.st.indoor and not material.startswith("wet"):
            material = f"wet {material}"
        size = 40.0 if self.st.indoor else float(rng.choice((60, 80, 100, 120)))
        top, bottom = (SKY if self.weather == "clear" else SKY_GREY)[self.tod]
        return {
            "time_of_day": self.tod,
            "weather": self.weather,
            "ground": {"kind": "plane", "size": [size, size], "color": color, "material_hint": material},
            "sky": {"kind": "gradient", "top": top, "bottom": bottom},
        }

    def shot(self) -> tuple[dict[str, Any], str, dict[str, float] | None, float, float | None]:
        rng = self.rng
        preset = _wchoice(rng, PRESET_WEIGHTS)
        params: dict[str, float] = {}
        if preset == "orbit" and rng.random() < 0.6:
            params["degrees"] = float(rng.choice((60, 90, 120, 180, 360)))
        elif preset == "pan" and rng.random() < 0.5:
            params["degrees"] = float(rng.choice((20, 30, 45, 60)))
        elif preset == "tilt" and rng.random() < 0.4:
            params["degrees"] = float(rng.choice((15, 20, 30)))
        elif preset == "crane" and rng.random() < 0.3:
            params["rise"] = float(rng.choice((2, 3, 4)))
        focal: float | None = None
        if preset != "flythrough" and rng.random() < 0.25:
            focal = rng.choice(FOCALS)
            params["focal_length_mm"] = focal
        duration = rng.choice(DURATIONS)
        shot: dict[str, Any] = {
            "id": "shot_1",
            "order": 1,
            "duration_s": duration,
            "preset": preset,
        }
        if params:
            shot["preset_params"] = params
        shot["focus_target"] = self.subject.id
        shot["shot_prompt"] = rng.choice(ATMOSPHERE[self.weather])
        return shot, preset, params or None, duration, focal

    def focus_candidates(self) -> list[Placed]:
        """Subject + key objects that a prompt can name unambiguously (one of their kind)."""
        keyed = [p for p in self.objects if p.role in ("subject", "key")]
        counts: dict[str, int] = {}
        for p in keyed:
            counts[p.kind.key] = counts.get(p.kind.key, 0) + 1
        out = [self.subject]
        for p in keyed:
            if p.role == "key" and counts[p.kind.key] == 1 and p.kind.solid and p.support == "grounded":
                out.append(p)
        return out

    def multi_shots(
        self, rng: random.Random, atmosphere: str
    ) -> tuple[list[dict[str, Any]], list[ShotSpec], str]:
        n = int(_wchoice(rng, MULTI_SHOT_COUNTS))
        r = rng.random()
        mode = "default" if r < 0.45 else "total" if r < 0.8 else "each"
        per_shot = float(rng.choice((3, 4, 5, 6))) if mode == "total" else 5.0
        cands = self.focus_candidates()
        subj = self.subject.id
        specs: list[ShotSpec] = []
        seen: set[tuple[str, str, str]] = set()
        for k in range(1, n + 1):
            for _ in range(20):
                if k == 1 and rng.random() < 0.6:
                    kind = "wide"
                else:
                    kind = _wchoice(rng, (("close", 3.5), ("move", 4.0), ("orbit", 2.5), ("wide", 0.6)))
                params: dict[str, float] = {}
                focal: float | None = None
                explicit = False
                focus = subj
                if kind == "wide":
                    preset = _wchoice(rng, WIDE_PRESETS)
                    focal = WIDE_FOCAL
                elif kind == "close":
                    preset = _wchoice(rng, CLOSE_PRESETS)
                    focal = 85.0 if rng.random() < 0.2 else CLOSE_FOCAL
                    explicit = focal != CLOSE_FOCAL
                    focus = subj if rng.random() < 0.5 else rng.choice(cands).id
                elif kind == "orbit":
                    preset = "orbit"
                    if rng.random() < 0.6:
                        params["degrees"] = float(rng.choice((60, 90, 180, 360)))
                    focus = rng.choice(cands).id
                else:
                    preset = _wchoice(rng, MOVE_PRESETS)
                    if preset != "flythrough" and rng.random() < 0.15:
                        focal, explicit = float(rng.choice((35, 50))), True
                    focus = subj if rng.random() < 0.6 else rng.choice(cands).id
                key = (kind, preset, focus)
                if key in seen:
                    continue
                seen.add(key)
                break
            if focal is not None:
                params["focal_length_mm"] = focal
            dur = per_shot if mode != "each" else float(rng.choice((3, 4, 6, 7, 8)))
            specs.append(ShotSpec(f"shot_{k}", k, kind, preset, params or None, dur, focus, focal, explicit))
        shots: list[dict[str, Any]] = []
        for s in specs:
            d: dict[str, Any] = {"id": s.id, "order": s.order, "duration_s": s.duration, "preset": s.preset}
            if s.params:
                d["preset_params"] = dict(s.params)
            d["focus_target"] = s.focus
            if s.order == 1:
                d["shot_prompt"] = atmosphere
            shots.append(d)
        return shots, specs, mode

    def title(self) -> str:
        tod = {"night": "at night", "dusk": "at dusk", "dawn": "at dawn", "golden_hour": "at golden hour"}
        wx = {"rain": "Rainy", "fog": "Foggy", "snow": "Snowy", "overcast": "Overcast"}
        t = self.st.title_noun or self.place.capitalize()
        if self.weather in wx:
            t = f"{wx[self.weather]} {t.lower()}"
        if self.tod in tod:
            t = f"{t} {tod[self.tod]}"
        return t[:1].upper() + t[1:]


def object_json(p: Placed) -> dict[str, Any]:
    o: dict[str, Any] = {
        "id": p.id,
        "name": p.kind.names[0],
        "category": p.kind.category,
        "asset": {"kind": "primitive", "shape": p.kind.shape},
    }
    if p.kind.shape == "room_shell":
        o["shape_params"] = {"wall_thickness": 0.2}
    o["position"] = [_r(p.x), _r(p.y), _r(p.z)]
    if abs(p.yaw) > 1e-9:
        o["rotation_deg"] = [0.0, _r(p.yaw, 1), 0.0]
    o["dimensions"] = [_r(v) for v in p.dims]
    o["color"] = p.color
    if p.material:
        o["material_hint"] = p.material
    if p.support != "grounded":
        o["support"] = p.support
    if p.supported_by:
        o["supported_by"] = p.supported_by
    if not p.kind.solid:
        o["solid"] = False
    return o


# ---------------------------------------------------------------- LLM-output form of a scene
def _rv(v: list[float]) -> list[float]:
    return [_r(float(c)) for c in v]


def target_from_scene(scene: SceneGraph) -> dict[str, Any]:
    """The scene as the planner expects it from the LLM: no server fields, no keyframes, defaults omitted."""
    env = scene.environment
    environment: dict[str, Any] = {"time_of_day": env.time_of_day, "weather": env.weather}
    if env.floor_y != 0.0:
        environment["floor_y"] = env.floor_y
    environment["ground"] = {
        "kind": env.ground.kind,
        "size": _rv(env.ground.size),
        "color": env.ground.color,
        "material_hint": env.ground.material_hint,
    }
    environment["sky"] = {"kind": env.sky.kind, "top": env.sky.top, "bottom": env.sky.bottom}
    objects: list[dict[str, Any]] = []
    for o in scene.objects:
        d: dict[str, Any] = {
            "id": o.id,
            "name": o.name,
            "category": o.category,
            "asset": o.asset.model_dump(mode="json"),
        }
        if o.shape_params is not None:
            d["shape_params"] = o.shape_params
        d["position"] = _rv(o.position)
        if any(abs(c) > 1e-9 for c in o.rotation_deg):
            d["rotation_deg"] = _rv(o.rotation_deg)
        d["dimensions"] = _rv(o.dimensions)
        if o.scale != [1.0, 1.0, 1.0]:
            d["scale"] = _rv(o.scale)
        if o.color:
            d["color"] = o.color
        if o.material_hint:
            d["material_hint"] = o.material_hint
        if o.support != "grounded":
            d["support"] = o.support
        if o.supported_by:
            d["supported_by"] = o.supported_by
        if o.parent_id:
            d["parent_id"] = o.parent_id
        if not o.solid:
            d["solid"] = False
        if o.locked:
            d["locked"] = True
        if not o.visible:
            d["visible"] = False
        objects.append(d)
    lights: list[dict[str, Any]] = []
    for lt in scene.lights:
        ld: dict[str, Any] = {"id": lt.id, "type": lt.type, "color": lt.color, "intensity": _r(lt.intensity)}
        if lt.position is not None:
            ld["position"] = _rv(lt.position)
        if lt.direction is not None:
            ld["direction"] = _rv(lt.direction)
        if lt.type == "area" and lt.size is not None:
            ld["size"] = _rv(lt.size)
        if lt.type == "spot" and lt.spot_angle_deg is not None:
            ld["spot_angle_deg"] = lt.spot_angle_deg
        if not lt.cast_shadows:
            ld["cast_shadows"] = False
        if lt.attached_to:
            ld["attached_to"] = lt.attached_to
        lights.append(ld)
    shots: list[dict[str, Any]] = []
    for s in scene.shots:
        sd: dict[str, Any] = {
            "id": s.id,
            "order": s.order,
            "duration_s": _r(s.duration_s),
            "preset": s.preset,
        }
        if s.preset_params:
            sd["preset_params"] = dict(s.preset_params)
        sd["focus_target"] = s.focus_target
        if s.shot_prompt:
            sd["shot_prompt"] = s.shot_prompt
        shots.append(sd)
    out: dict[str, Any] = {"title": scene.title}
    style: dict[str, Any] = {"look": scene.style.look}
    if scene.style.mood:
        style["mood"] = scene.style.mood
    out["style"] = style
    out["environment"] = environment
    out["objects"] = objects
    out["lights"] = lights
    out["shots"] = shots
    return out


def _follow_attached_lights(target: dict[str, Any], raw: dict[str, Any]) -> None:
    """Lights attached to an object the validator moved move with it (keeps lamps lit from the lamp)."""
    before = {o["id"]: o["position"] for o in raw["objects"]}
    after = {o["id"]: o["position"] for o in target["objects"]}
    for lt in target["lights"]:
        a = lt.get("attached_to")
        if a in before and a in after and "position" in lt:
            delta = [after[a][i] - before[a][i] for i in range(3)]
            if any(abs(d) > 1e-6 for d in delta):
                lt["position"] = [_r(lt["position"][i] + delta[i]) for i in range(3)]


def planner_roundtrip(target: dict[str, Any], *, prompt: str = "") -> SceneGraph | None:
    """The pre-fix scene the planner would hand to the validator for this LLM output."""
    sc = load_scorer()
    pre: SceneGraph | None = sc.prefix_scene(
        compact_json(target), prompt=prompt, scene_id="scn_draft", camera_preset=None
    )
    return pre


def generate(
    seed: int,
    *,
    max_fixes: int = DEFAULT_MAX_FIXES,
    scene_type: str | None = None,
    multi_shot: bool = False,
) -> ProcScene:
    """One validated procedural scene, or raises Rejected(reason).

    `multi_shot`: a 2–6 shot sequence over the same world (planner-v2). Its shot plan comes from a
    separate RNG stream, so the world of a seed is the same with or without it.
    """
    b = _Builder(seed, SCENE_TYPES[scene_type] if scene_type else None)
    rng = b.rng
    b.layout_structure()
    b.place_subject()
    b.place_pools()
    look = rng.choice(b.st.styles) if b.st.styles and rng.random() < 0.4 else rng.choice(LOOKS)
    mood = rng.choice(MOODS[b.tod])
    shot, preset, params, duration, focal = b.shot()
    shots = [shot]
    specs: list[ShotSpec] = []
    mode = "default"
    if multi_shot:
        shots, specs, mode = b.multi_shots(random.Random(seed * 2_654_435_761 + 97), shot["shot_prompt"])
        first = specs[0]
        preset, params, duration, focal = first.preset, first.params, first.duration, first.focal
    raw: dict[str, Any] = {
        "title": b.title(),
        "style": {"look": look, "mood": mood},
        "environment": b.environment(),
        "objects": [object_json(p) for p in b.objects],
        "lights": b.lights(),
        "shots": shots,
    }
    pre = planner_roundtrip(raw)
    if pre is None:
        raise Rejected("raw scene failed schema/keyframes")
    fixed, report = validator.validate_scene(pre)
    if fixed is None or report.errors:
        raise Rejected("validator error")
    real_fixes = [f for f in report.fixes if f.rule != "normalize"]
    if len(real_fixes) > max_fixes:
        raise Rejected(f"too many fixes ({len(real_fixes)})")
    target = target_from_scene(fixed)
    _follow_attached_lights(target, raw)
    pre2 = planner_roundtrip(target)
    if pre2 is None:
        raise Rejected("target failed schema/keyframes")
    if validator.check_spatial(pre2):
        raise Rejected("target not pre-fix spatially valid")
    final, report2 = validator.validate_scene(pre2)
    if final is None or report2.errors or report2.fixes:
        raise Rejected("target needs fixes")
    if not load_scorer().framing_check(final).ok:
        raise Rejected("framing")
    # positions after fixes, for the verbalizer
    for p in b.objects:
        o = final.object(p.id)
        if o is not None:
            p.x, p.y, p.z = o.position[0], o.position[1], o.position[2]
            p.yaw = o.rotation_deg[1]
    return ProcScene(
        seed=seed,
        scene_type=b.st,
        place=b.place,
        tod=b.tod,
        weather=b.weather,
        preset=preset,
        preset_params=params,
        duration=duration,
        look=look,
        mood=mood,
        objects=b.objects,
        scene=final,
        target=target,
        initial_fixes=len(real_fixes),
        focal_mm=focal,
        shots=specs,
        duration_mode=mode,
    )
