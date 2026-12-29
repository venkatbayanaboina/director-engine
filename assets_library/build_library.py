"""Build the original procedural low-poly asset library (FR-AST-02/03/04).

Every model is authored here from boxes, cylinders, cones and ellipsoids — no downloaded content —
and released as CC0-1.0 by the project. Conventions: meters, +Y up, front faces +Z, model centered on
its bounding-box center. `dimensions` in the index is the native bounding-box size.

Usage (repo root):  .venv/bin/python assets_library/build_library.py [--check]
  --check  rebuild in memory and fail if any file or index entry would change (determinism check).
Output: assets_library/glb/{asset_id}.glb and assets_library/index.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from tools.glb_writer import write_glb  # noqa: E402
from tools.shapes import Part, box, center_parts, cone, cylinder, frustum, sphere  # noqa: E402

LIBRARY_VERSION = "lib-1.0"
CHECKED_ON = "2026-12-28"
LICENSE = "CC0-1.0"
AUTHOR = "Director Engine (procedural)"
SOURCE_URL = "generated:assets_library/build_library.py"
GLB_DIR = HERE / "glb"
INDEX = HERE / "index.json"

V3 = tuple[float, float, float]
Builder = Callable[[], list[Part]]

# palette (sRGB hex)
GLASS = "#3b4a5c"
TIRE = "#1e1e1e"
RIM = "#9a9a9a"
CHROME = "#b8bcc2"
HEADLIGHT = "#fff3c4"
TAIL = "#c0262d"
WOOD = "#8b5a2b"
WOOD_DARK = "#5e3b1d"
WOOD_LIGHT = "#b48a5a"
METAL = "#5d6166"
DARK = "#2a2a2a"
WHITE = "#e8e8e4"
LEAF = "#3f7a34"
LEAF_DARK = "#2f5e2a"
BARK = "#5b4030"
SKIN = "#d9a066"
FABRIC = "#5b6e8c"
POT = "#a0522d"
STONE = "#a8a39a"


@dataclass(frozen=True)
class ItemDef:
    asset_id: str
    name: str
    category: str
    tags: list[str]
    build: Builder
    extra: dict[str, Any] = field(default_factory=dict)


ITEMS: list[ItemDef] = []


def item(asset_id: str, name: str, category: str, tags: list[str], build: Builder) -> None:
    ITEMS.append(ItemDef(asset_id, name, category, tags, build))


# ============================================================== helpers
def wheel(x: float, y: float, z: float, r: float, w: float) -> list[Part]:
    return [
        cylinder((x, y, z), r, w, TIRE, rot=(0, 0, 90), segments=8),
        cylinder((x + (0.005 if x > 0 else -0.005), y, z), r * 0.55, w, RIM, rot=(0, 0, 90), segments=6),
    ]


def four_wheels(width: float, length: float, r: float, inset: float, w: float = 0.22) -> list[Part]:
    parts: list[Part] = []
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts += wheel(sx * (width / 2 - w / 2 + 0.02), r, sz * (length / 2 - inset), r, w)
    return parts


def legs4(w: float, d: float, h: float, t: float, color: str, inset: float = 0.03) -> list[Part]:
    return [
        box((sx * (w / 2 - t / 2 - inset), h / 2, sz * (d / 2 - t / 2 - inset)), (t, h, t), color)
        for sx in (-1, 1)
        for sz in (-1, 1)
    ]


# ============================================================== vehicles
def car(
    L: float,
    W: float,
    body_h: float,
    cab_h: float,
    cab_frac: float,
    cab_off: float,
    wr: float,
    color: str,
    roof: list[Part] | None = None,
) -> Builder:
    def b() -> list[Part]:
        ride = wr * 0.8
        y_body = ride + body_h / 2
        cab_len = L * cab_frac
        y_cab = ride + body_h + cab_h / 2
        parts = [
            box((0, y_body, 0), (W, body_h, L), color),
            box((0, y_cab, cab_off), (W * 0.86, cab_h, cab_len), color),
            box((0, y_cab, cab_off + cab_len / 2 + 0.01), (W * 0.76, cab_h * 0.72, 0.02), GLASS),
            box((0, y_cab, cab_off - cab_len / 2 - 0.01), (W * 0.76, cab_h * 0.72, 0.02), GLASS),
            box((0, y_cab, cab_off), (W * 0.86 + 0.02, cab_h * 0.65, cab_len * 0.85), GLASS),
        ]
        for sx in (-1, 1):
            parts.append(
                box((sx * W * 0.32, y_body + body_h * 0.2, L / 2 + 0.01), (0.3, 0.12, 0.02), HEADLIGHT)
            )
            parts.append(box((sx * W * 0.34, y_body + body_h * 0.2, -L / 2 - 0.01), (0.26, 0.1, 0.02), TAIL))
        parts += four_wheels(W, L, wr, wr + 0.35)
        top = ride + body_h + cab_h
        for p in roof or []:
            parts.append(Part(p.tris + np.array([0.0, top, cab_off]), p.color))
        return parts

    return b


item(
    "lib_car_sedan",
    "sedan car",
    "vehicle.car",
    ["car", "sedan", "automobile", "saloon"],
    car(4.6, 1.8, 0.65, 0.5, 0.5, -0.2, 0.34, "#3a4f7a"),
)
item(
    "lib_car_hatchback",
    "red hatchback",
    "vehicle.car",
    ["car", "hatchback", "compact", "red"],
    car(3.9, 1.75, 0.65, 0.55, 0.55, -0.45, 0.32, "#b3262d"),
)
item(
    "lib_car_suv",
    "suv",
    "vehicle.car",
    ["car", "suv", "jeep", "crossover", "4x4"],
    car(4.7, 1.95, 0.85, 0.65, 0.62, -0.3, 0.4, "#2f3b33"),
)
item(
    "lib_car_sports",
    "yellow sports car",
    "vehicle.car",
    ["car", "sports", "coupe", "racecar", "yellow"],
    car(4.4, 1.9, 0.5, 0.4, 0.4, -0.3, 0.33, "#e0b31c"),
)
item(
    "lib_car_taxi",
    "taxi cab",
    "vehicle.car",
    ["car", "taxi", "cab", "yellow"],
    car(4.6, 1.8, 0.65, 0.5, 0.5, -0.2, 0.34, "#f2c12e", roof=[box((0, 0.1, 0), (0.6, 0.2, 0.3), WHITE)]),
)
item(
    "lib_car_police",
    "police car",
    "vehicle.car",
    ["car", "police", "cop", "patrol"],
    car(
        4.8,
        1.85,
        0.65,
        0.5,
        0.5,
        -0.2,
        0.35,
        "#1b2a4a",
        roof=[
            box((-0.25, 0.07, 0), (0.45, 0.14, 0.25), "#d11f2a"),
            box((0.25, 0.07, 0), (0.45, 0.14, 0.25), "#1f4fd1"),
        ],
    ),
)


def truck_box(color: str, cargo: str) -> list[Part]:
    L, W = 7.5, 2.4
    return [
        box((0, 1.45, L / 2 - 1.0), (W, 2.1, 2.0), color),
        box((0, 1.95, L / 2 - 0.02), (W * 0.8, 0.8, 0.04), GLASS),
        box((0, 0.65, 0), (W * 0.9, 0.3, L), DARK),
        box((0, 2.0, -0.95), (W, 2.8, L - 2.1), cargo),
        *four_wheels(W, L, 0.5, 1.2, 0.3),
    ]


def pickup(color: str) -> list[Part]:
    L, W = 5.4, 1.95
    return [
        box((0, 0.85, 0.3), (W, 0.7, L - 0.6), color),
        box((0, 1.6, 0.55), (W * 0.9, 0.8, 1.7), color),
        box((0, 1.65, 1.41), (W * 0.78, 0.55, 0.02), GLASS),
        box((0, 2.16, 0.55), (W * 0.7, 0.1, 0.3), DARK),
        box((0, 0.65, -L / 2 + 0.3), (W, 0.3, 0.6), color),
        box((W / 2 - 0.05, 1.3, -1.3), (0.1, 0.4, 2.0), color),
        box((-W / 2 + 0.05, 1.3, -1.3), (0.1, 0.4, 2.0), color),
        box((0, 1.3, -2.25), (W, 0.4, 0.1), color),
        *four_wheels(W, L, 0.42, 1.0, 0.26),
    ]


def flatbed(color: str) -> list[Part]:
    L, W = 8.5, 2.45
    return [
        box((0, 1.5, L / 2 - 1.0), (W, 2.2, 2.0), color),
        box((0, 2.0, L / 2 - 0.02), (W * 0.8, 0.8, 0.04), GLASS),
        box((0, 1.05, -1.0), (W, 0.2, L - 2.0), WOOD_DARK),
        box((0, 0.75, 0), (W * 0.8, 0.4, L), DARK),
        *four_wheels(W, L, 0.5, 1.3, 0.3),
    ]


def dump_truck(color: str) -> list[Part]:
    L, W = 8.0, 2.5
    return [
        box((0, 1.6, L / 2 - 1.0), (W, 2.3, 2.0), color),
        box((0, 2.1, L / 2 - 0.02), (W * 0.8, 0.8, 0.04), GLASS),
        box((0, 0.75, 0), (W * 0.85, 0.4, L), DARK),
        box((0, 1.4, -1.0), (W, 0.2, L - 2.2), METAL),
        box((W / 2 - 0.08, 2.0, -1.0), (0.16, 1.2, L - 2.2), METAL),
        box((-W / 2 + 0.08, 2.0, -1.0), (0.16, 1.2, L - 2.2), METAL),
        box((0, 2.0, -L / 2 + 0.2), (W, 1.2, 0.16), METAL),
        *four_wheels(W, L, 0.55, 1.3, 0.34),
    ]


item(
    "lib_truck_box",
    "box truck",
    "vehicle.truck",
    ["truck", "lorry", "delivery", "van"],
    lambda: truck_box("#e6e6e0", "#d8d8d0"),
)
item(
    "lib_truck_pickup", "pickup truck", "vehicle.truck", ["truck", "pickup", "ute"], lambda: pickup("#7a2e22")
)
item(
    "lib_truck_flatbed",
    "flatbed truck",
    "vehicle.truck",
    ["truck", "flatbed", "lorry"],
    lambda: flatbed("#2f5a8a"),
)
item(
    "lib_truck_dump",
    "dump truck",
    "vehicle.truck",
    ["truck", "dump", "construction", "tipper"],
    lambda: dump_truck("#e0a21c"),
)


def bus(L: float, W: float, H: float, color: str, decks: int = 1, hood: float = 0.0) -> Builder:
    def b() -> list[Part]:
        parts = [box((0, 0.35 + H / 2, -hood / 2), (W, H, L - hood), color)]
        if hood > 0:
            parts.append(box((0, 0.35 + 0.55, L / 2 - hood / 2), (W * 0.9, 1.1, hood), color))
        deck_h = H / decks
        for d in range(decks):
            y = 0.35 + deck_h * d + deck_h * 0.62
            for sx in (-1, 1):
                parts.append(
                    box((sx * (W / 2 + 0.01), y, -hood / 2), (0.02, deck_h * 0.35, (L - hood) * 0.85), GLASS)
                )
            parts.append(box((0, y, L / 2 - hood - 0.01 + 0.02), (W * 0.85, deck_h * 0.4, 0.02), GLASS))
        parts += four_wheels(W, L, 0.5, 1.8, 0.3)
        return parts

    return b


item("lib_bus_city", "city bus", "vehicle.bus", ["bus", "coach", "transit"], bus(12.0, 2.55, 2.8, "#d23b2f"))
item(
    "lib_bus_school",
    "yellow school bus",
    "vehicle.bus",
    ["bus", "school", "yellow"],
    bus(11.0, 2.45, 2.6, "#f2b705", hood=1.4),
)
item(
    "lib_bus_double",
    "double-decker bus",
    "vehicle.bus",
    ["bus", "double", "decker", "london"],
    bus(10.5, 2.55, 4.0, "#c8102e", decks=2),
)


def bicycle(scale: float, color: str) -> Builder:
    def b() -> list[Part]:
        r, s = 0.34 * scale, scale
        parts = [
            cylinder((0, r, 0.52 * s), r, 0.04, TIRE, rot=(0, 0, 90), segments=14),
            cylinder((0, r, -0.52 * s), r, 0.04, TIRE, rot=(0, 0, 90), segments=14),
            box((0, r + 0.22 * s, 0), (0.04, 0.04, 0.95 * s), color, rot=(8, 0, 0)),
            box((0, r + 0.12 * s, -0.25 * s), (0.04, 0.45 * s, 0.04), color, rot=(-20, 0, 0)),
            box((0, r + 0.2 * s, 0.45 * s), (0.04, 0.5 * s, 0.04), color, rot=(15, 0, 0)),
            box((0, r + 0.5 * s, -0.32 * s), (0.12, 0.05, 0.24 * s), DARK),
            box((0, r + 0.5 * s, 0.5 * s), (0.5 * s, 0.04, 0.04), DARK),
        ]
        return parts

    return b


item("lib_bike_bicycle", "bicycle", "vehicle.bike", ["bike", "bicycle", "cycle"], bicycle(1.0, "#2a7ab0"))
item(
    "lib_bike_kids",
    "kids bicycle",
    "vehicle.bike",
    ["bike", "bicycle", "kids", "child", "small"],
    bicycle(0.93, "#d94f8c"),
)


def motorbike(L: float, color: str, scooter: bool) -> Builder:
    def b() -> list[Part]:
        r = 0.27 if scooter else 0.33
        parts = [
            cylinder((0, r, L / 2 - r), r, 0.12, TIRE, rot=(0, 0, 90), segments=12),
            cylinder((0, r, -L / 2 + r), r, 0.12, TIRE, rot=(0, 0, 90), segments=12),
            box((0, r + 0.3, 0), (0.35, 0.35, L * 0.55), color),
            box((0, r + 0.55, -0.15), (0.3, 0.1, L * 0.35), DARK),
            box((0, r + 0.6, L / 2 - r - 0.1), (0.7, 0.05, 0.05), CHROME),
            box((0, r + 0.35, L / 2 - r - 0.05), (0.06, 0.55, 0.06), CHROME, rot=(-20, 0, 0)),
        ]
        if scooter:
            parts.append(box((0, r + 0.1, 0.05), (0.38, 0.08, L * 0.5), color))
            parts.append(box((0, r + 0.7, L / 2 - r - 0.15), (0.4, 0.3, 0.03), "#a6d3e8", rot=(-15, 0, 0)))
        return parts

    return b


item(
    "lib_motorbike",
    "motorbike",
    "vehicle.motorbike",
    ["motorbike", "motorcycle", "bike"],
    motorbike(2.1, "#a51f1f", False),
)
item(
    "lib_motorbike_scooter",
    "scooter",
    "vehicle.motorbike",
    ["scooter", "moped", "vespa"],
    motorbike(1.8, "#7fb8a4", True),
)


def hull(L: float, W: float, H: float, color: str) -> list[Part]:
    bow = 1.2 if L > 4 else 0.8
    return [
        box((0, H / 2, -bow / 2), (W, H, L - bow), color),
        frustum(
            (0, H / 2, L / 2 - bow / 2),
            W / 2 * 1.05,
            0.0,
            bow,
            color,
            rot=(90, 0, 0),
            segments=4,
            scale_xz=(1.0, H / W),
        ),
    ]


item(
    "lib_boat_rowboat",
    "wooden rowboat",
    "vehicle.boat",
    ["boat", "rowboat", "dinghy", "wooden"],
    lambda: [*hull(3.2, 1.2, 0.5, WOOD), box((0, 0.45, 0), (1.1, 0.05, 0.25), WOOD_LIGHT)],
)
item(
    "lib_boat_sailboat",
    "sailboat",
    "vehicle.boat",
    ["boat", "sailboat", "yacht", "sail"],
    lambda: [
        *hull(6.0, 2.0, 0.9, WHITE),
        cylinder((0, 4.4, 0.3), 0.06, 7.0, METAL),
        box((0, 4.2, -0.9), (0.03, 5.6, 2.2), "#f4f1e6"),
    ],
)
item(
    "lib_boat_motorboat",
    "motorboat",
    "vehicle.boat",
    ["boat", "motorboat", "speedboat", "launch"],
    lambda: [
        *hull(5.5, 2.0, 0.8, "#e9ecef"),
        box((0, 1.1, -0.3), (1.6, 0.6, 1.4), "#22577a"),
        box((0, 1.15, 0.41), (1.4, 0.4, 0.02), GLASS),
    ],
)
item(
    "lib_aircraft_light",
    "light aircraft",
    "vehicle.aircraft",
    ["aircraft", "plane", "airplane", "propeller"],
    lambda: [
        cylinder((0, 1.6, 0), 0.65, 8.0, WHITE, rot=(90, 0, 0), segments=10),
        cone((0, 1.6, 4.4), 0.65, 0.8, WHITE, rot=(90, 0, 0), segments=10),
        box((0, 1.9, 0.6), (11.0, 0.15, 1.6), WHITE),
        box((0, 1.75, -3.7), (3.6, 0.1, 0.9), WHITE),
        box((0, 2.5, -3.7), (0.1, 1.4, 0.9), "#c0392b"),
        box((0, 1.6, 4.85), (0.12, 1.9, 0.08), DARK),
        box((0, 2.05, 1.6), (1.0, 0.45, 1.2), GLASS),
        cylinder((1.0, 0.35, 1.0), 0.3, 0.15, TIRE, rot=(0, 0, 90)),
        cylinder((-1.0, 0.35, 1.0), 0.3, 0.15, TIRE, rot=(0, 0, 90)),
        box((1.0, 0.8, 1.0), (0.08, 0.8, 0.08), METAL),
        box((-1.0, 0.8, 1.0), (0.08, 0.8, 0.08), METAL),
    ],
)


# ============================================================== props
def streetlamp_classic() -> list[Part]:
    return [
        frustum((0, 0.3, 0), 0.18, 0.1, 0.6, DARK),
        cylinder((0, 2.2, 0), 0.07, 3.4, DARK),
        box((0, 4.1, 0), (0.35, 0.45, 0.35), "#f5d98b"),
        cone((0, 4.45, 0), 0.3, 0.25, DARK, segments=4),
    ]


def streetlamp_modern(arms: int) -> list[Part]:
    parts = [cylinder((0, 0.1, 0), 0.2, 0.2, METAL), cylinder((0, 3.0, 0), 0.08, 6.0, METAL)]
    reach = 1.1 if arms == 1 else 0.68
    for sx in [1, -1][:arms]:
        parts.append(box((sx * reach / 2, 5.95, 0), (reach, 0.08, 0.08), METAL))
        parts.append(box((sx * (reach - 0.15), 5.88, 0), (0.3, 0.1, 0.22), "#fff6d6"))
    return parts


item(
    "lib_streetlamp_classic",
    "classic street lamp",
    "prop.streetlamp",
    ["streetlamp", "lamp", "lamppost", "lantern", "victorian"],
    streetlamp_classic,
)
item(
    "lib_streetlamp_modern",
    "modern street light",
    "prop.streetlamp",
    ["streetlamp", "streetlight", "lamppost", "light", "modern"],
    lambda: streetlamp_modern(1),
)
item(
    "lib_streetlamp_double",
    "double-arm street light",
    "prop.streetlamp",
    ["streetlamp", "streetlight", "lamppost", "double"],
    lambda: streetlamp_modern(2),
)

item(
    "lib_sign_stop",
    "stop sign",
    "prop.sign",
    ["sign", "stop", "traffic", "road"],
    lambda: [
        cylinder((0, 1.1, 0), 0.03, 2.2, METAL),
        cylinder((0, 2.2, 0.04), 0.38, 0.03, "#c0262d", rot=(90, 0, 22.5), segments=8),
    ],
)
item(
    "lib_sign_street",
    "street name sign",
    "prop.sign",
    ["sign", "street", "name", "road"],
    lambda: [
        cylinder((0, 1.3, 0), 0.035, 2.6, METAL),
        box((0.3, 2.45, 0), (0.9, 0.18, 0.02), "#1f6f3f"),
        box((0, 2.68, 0.3), (0.02, 0.18, 0.9), "#1f6f3f"),
    ],
)
item(
    "lib_sign_billboard",
    "billboard",
    "prop.sign",
    ["sign", "billboard", "advert", "hoarding", "poster"],
    lambda: [
        box((-1.6, 2.0, 0), (0.2, 4.0, 0.2), METAL),
        box((1.6, 2.0, 0), (0.2, 4.0, 0.2), METAL),
        box((0, 4.5, 0.15), (5.0, 2.5, 0.15), "#e8e2d0"),
        box((0, 4.5, 0.235), (4.6, 2.1, 0.02), "#d94f3d"),
    ],
)
item(
    "lib_sign_arrow",
    "arrow sign",
    "prop.sign",
    ["sign", "arrow", "direction", "wayfinding"],
    lambda: [
        cylinder((0, 1.0, 0), 0.03, 2.0, METAL),
        box((-0.1, 1.9, 0.03), (0.6, 0.25, 0.03), "#2a62b5"),
        cone((0.35, 1.9, 0.03), 0.22, 0.25, "#2a62b5", rot=(0, 0, -90), segments=3),
    ],
)

item(
    "lib_bottle_wine",
    "wine bottle",
    "prop.bottle",
    ["bottle", "wine", "glass"],
    lambda: [
        cylinder((0, 0.1, 0), 0.037, 0.2, "#2e4a2a"),
        frustum((0, 0.225, 0), 0.037, 0.014, 0.05, "#2e4a2a"),
        cylinder((0, 0.29, 0), 0.014, 0.08, "#2e4a2a"),
    ],
)
item(
    "lib_bottle_soda",
    "soda bottle",
    "prop.bottle",
    ["bottle", "soda", "plastic", "drink"],
    lambda: [
        cylinder((0, 0.09, 0), 0.04, 0.18, "#c8402f"),
        frustum((0, 0.205, 0), 0.04, 0.015, 0.05, "#a6d3e8"),
        cylinder((0, 0.245, 0), 0.016, 0.03, WHITE),
    ],
)
item(
    "lib_bottle_jug",
    "water jug",
    "prop.bottle",
    ["bottle", "jug", "water", "flask"],
    lambda: [
        cylinder((0, 0.15, 0), 0.09, 0.3, "#8fc1e3"),
        frustum((0, 0.33, 0), 0.09, 0.03, 0.06, "#8fc1e3"),
        cylinder((0, 0.38, 0), 0.03, 0.04, "#2a62b5"),
    ],
)


def crate(s: float, color: str, slats: str) -> list[Part]:
    parts = [box((0, s / 2, 0), (s, s, s), color)]
    for sz in (-1, 1):
        parts.append(box((0, s * 0.85, sz * (s / 2 + 0.01)), (s * 0.98, s * 0.12, 0.02), slats))
        parts.append(box((0, s * 0.15, sz * (s / 2 + 0.01)), (s * 0.98, s * 0.12, 0.02), slats))
        parts.append(box((0, s / 2, sz * (s / 2 + 0.01)), (s * 0.98, s * 0.1, 0.02), slats, rot=(0, 0, 45)))
    return parts


item(
    "lib_box_cardboard",
    "cardboard box",
    "prop.box",
    ["box", "cardboard", "package", "carton"],
    lambda: [
        box((0, 0.2, 0), (0.6, 0.4, 0.45), "#b08a5a"),
        box((0, 0.401, 0), (0.08, 0.002, 0.45), "#c9b18a"),
    ],
)
item(
    "lib_box_crate",
    "wooden crate",
    "prop.box",
    ["box", "crate", "wooden", "cargo"],
    lambda: crate(0.8, WOOD_LIGHT, WOOD_DARK),
)
item(
    "lib_box_crate_small",
    "small crate",
    "prop.box",
    ["box", "crate", "small", "wooden"],
    lambda: crate(0.45, "#a67c52", WOOD_DARK),
)
item(
    "lib_box_pallet",
    "pallet with boxes",
    "prop.box",
    ["box", "pallet", "boxes", "stack", "warehouse"],
    lambda: [
        box((0, 0.07, 0), (1.2, 0.14, 1.0), WOOD_LIGHT),
        box((-0.3, 0.39, -0.25), (0.55, 0.5, 0.45), "#b08a5a"),
        box((0.3, 0.39, -0.25), (0.55, 0.5, 0.45), "#a37e50"),
        box((-0.3, 0.39, 0.25), (0.55, 0.5, 0.45), "#a37e50"),
        box((0.3, 0.39, 0.25), (0.55, 0.5, 0.45), "#b08a5a"),
        box((0, 0.84, 0), (0.55, 0.4, 0.45), "#b08a5a"),
    ],
)

item(
    "lib_plant_potted",
    "potted plant",
    "prop.plant",
    ["plant", "potted", "houseplant", "pot", "fern"],
    lambda: [frustum((0, 0.15, 0), 0.15, 0.2, 0.3, POT), sphere((0, 0.55, 0), (0.28, 0.3, 0.28), LEAF)],
)
item(
    "lib_plant_cactus",
    "cactus in pot",
    "prop.plant",
    ["plant", "cactus", "succulent", "pot"],
    lambda: [
        frustum((0, 0.1, 0), 0.12, 0.15, 0.2, POT),
        cylinder((0, 0.45, 0), 0.07, 0.5, "#4f8a3a"),
        cylinder((0.12, 0.5, 0), 0.04, 0.2, "#4f8a3a"),
        box((0.08, 0.42, 0), (0.1, 0.05, 0.05), "#4f8a3a"),
    ],
)
item(
    "lib_plant_flowers",
    "flower pot",
    "prop.plant",
    ["plant", "flowers", "flower", "pot", "planter"],
    lambda: [
        box((0, 0.12, 0), (0.6, 0.24, 0.25), POT),
        sphere((-0.18, 0.32, 0), (0.12, 0.1, 0.1), LEAF, segments=6, rings=4),
        sphere((0.0, 0.34, 0), (0.12, 0.12, 0.1), LEAF, segments=6, rings=4),
        sphere((0.18, 0.32, 0), (0.12, 0.1, 0.1), LEAF, segments=6, rings=4),
        sphere((-0.12, 0.44, 0.02), (0.05, 0.05, 0.05), "#e04b7a", segments=5, rings=3),
        sphere((0.06, 0.46, -0.02), (0.05, 0.05, 0.05), "#f2c12e", segments=5, rings=3),
        sphere((0.2, 0.42, 0.02), (0.05, 0.05, 0.05), "#e04b7a", segments=5, rings=3),
    ],
)


def wood_barrel() -> list[Part]:
    return [
        frustum((0, 0.225, 0), 0.26, 0.31, 0.45, "#6d4c2c", segments=12),
        frustum((0, 0.675, 0), 0.31, 0.26, 0.45, "#6d4c2c", segments=12),
        cylinder((0, 0.2, 0), 0.3, 0.04, DARK, segments=12),
        cylinder((0, 0.7, 0), 0.3, 0.04, DARK, segments=12),
    ]


item("lib_barrel_wood", "wooden barrel", "prop.barrel", ["barrel", "wooden", "cask", "keg"], wood_barrel)
item(
    "lib_barrel_drum",
    "oil drum",
    "prop.barrel",
    ["barrel", "drum", "oil", "steel", "metal"],
    lambda: [
        cylinder((0, 0.44, 0), 0.29, 0.88, "#2a5d8a", segments=12),
        cylinder((0, 0.3, 0), 0.295, 0.03, METAL, segments=12),
        cylinder((0, 0.6, 0), 0.295, 0.03, METAL, segments=12),
    ],
)
item(
    "lib_barrel_trashcan",
    "trash can",
    "prop.barrel",
    ["barrel", "trash", "bin", "garbage", "can", "dustbin"],
    lambda: [
        frustum((0, 0.42, 0), 0.24, 0.3, 0.84, "#5d6166", segments=12),
        frustum((0, 0.88, 0), 0.32, 0.12, 0.08, "#4a4d52", segments=12),
        box((0, 0.95, 0), (0.12, 0.04, 0.04), DARK),
    ],
)

item(
    "lib_screen_tv",
    "flat tv",
    "prop.screen",
    ["screen", "tv", "television", "display"],
    lambda: [
        box((0, 0.5, 0), (1.25, 0.72, 0.05), "#121216"),
        box((0, 0.5, 0.026), (1.19, 0.66, 0.002), "#1d2b44"),
        box((0, 0.1, 0), (0.08, 0.2, 0.04), DARK),
        box((0, 0.01, 0), (0.4, 0.02, 0.22), DARK),
    ],
)
item(
    "lib_screen_monitor",
    "computer monitor",
    "prop.screen",
    ["screen", "monitor", "computer", "display", "pc"],
    lambda: [
        box((0, 0.32, 0), (0.6, 0.36, 0.03), "#121216"),
        box((0, 0.32, 0.016), (0.56, 0.32, 0.002), "#24456e"),
        box((0, 0.1, -0.02), (0.05, 0.2, 0.03), DARK),
        box((0, 0.01, -0.02), (0.24, 0.02, 0.18), DARK),
    ],
)
item(
    "lib_screen_video_wall",
    "outdoor video screen",
    "prop.screen",
    ["screen", "billboard", "video", "jumbotron", "led", "display"],
    lambda: [
        box((0, 2.0, 0), (0.3, 4.0, 0.3), METAL),
        box((0, 4.6, 0.1), (4.0, 2.3, 0.2), "#111111"),
        box((0, 4.6, 0.205), (3.8, 2.1, 0.01), "#2b6fd6"),
    ],
)


# ============================================================== nature
def pine(h: float) -> list[Part]:
    return [
        cylinder((0, h * 0.12, 0), h * 0.04, h * 0.24, BARK, segments=7),
        cone((0, h * 0.38, 0), h * 0.22, h * 0.36, LEAF_DARK, segments=8),
        cone((0, h * 0.6, 0), h * 0.17, h * 0.32, LEAF_DARK, segments=8),
        cone((0, h * 0.82, 0), h * 0.11, h * 0.36, LEAF_DARK, segments=8),
    ]


item(
    "lib_tree_pine",
    "pine tree",
    "nature.tree",
    ["tree", "pine", "conifer", "fir", "evergreen"],
    lambda: pine(7.0),
)
item(
    "lib_tree_pine_small",
    "small pine tree",
    "nature.tree",
    ["tree", "pine", "conifer", "small", "christmas"],
    lambda: pine(3.2),
)
item(
    "lib_tree_oak",
    "oak tree",
    "nature.tree",
    ["tree", "oak", "deciduous", "broadleaf"],
    lambda: [
        cylinder((0, 1.3, 0), 0.25, 2.6, BARK, segments=8),
        sphere((0, 3.9, 0), (2.0, 1.6, 2.0), LEAF),
        sphere((1.2, 3.4, 0.4), (1.1, 0.9, 1.1), LEAF),
        sphere((-1.1, 3.5, -0.5), (1.1, 0.9, 1.1), LEAF),
    ],
)
item(
    "lib_tree_birch",
    "birch tree",
    "nature.tree",
    ["tree", "birch", "slender", "white"],
    lambda: [
        cylinder((0, 2.0, 0), 0.12, 4.0, "#e6e2d8", segments=7),
        sphere((0, 4.6, 0), (1.0, 1.8, 1.0), "#7fae4a"),
    ],
)


def palm() -> list[Part]:
    parts = [
        frustum((0.1 * i, 0.6 + 1.2 * i, 0), 0.2 - 0.02 * i, 0.18 - 0.02 * i, 1.2, "#8a6a45", segments=7)
        for i in range(5)
    ]
    for k in range(6):
        a = 360 * k / 6
        parts.append(
            box(
                (0.5 + 1.1 * math.cos(math.radians(a)), 6.1, 1.1 * math.sin(math.radians(a))),
                (2.2, 0.06, 0.5),
                "#4f8a2a",
                rot=(0, -a, -15),
            )
        )
    return parts


item("lib_tree_palm", "palm tree", "nature.tree", ["tree", "palm", "tropical", "beach"], palm)
item(
    "lib_tree_dead",
    "dead tree",
    "nature.tree",
    ["tree", "dead", "bare", "leafless", "spooky", "winter"],
    lambda: [
        cylinder((0, 1.6, 0), 0.2, 3.2, "#4b3a2e", segments=7),
        box((0.55, 3.0, 0), (1.3, 0.12, 0.12), "#4b3a2e", rot=(0, 0, 35)),
        box((-0.45, 2.6, 0.2), (1.1, 0.1, 0.1), "#4b3a2e", rot=(0, 20, -40)),
        box((0.1, 3.5, -0.3), (0.9, 0.08, 0.08), "#4b3a2e", rot=(0, 70, 60)),
    ],
)

item(
    "lib_bush_round",
    "round bush",
    "nature.bush",
    ["bush", "shrub", "round", "greenery"],
    lambda: [
        sphere((0, 0.55, 0), (0.7, 0.55, 0.7), "#4f8f3f"),
        sphere((0.4, 0.4, 0.2), (0.45, 0.4, 0.45), "#4f8f3f"),
    ],
)
item(
    "lib_bush_hedge",
    "hedge",
    "nature.bush",
    ["bush", "hedge", "hedgerow", "boxwood"],
    lambda: [box((0, 0.5, 0), (2.5, 1.0, 0.7), "#3f7a34"), box((0, 1.02, 0), (2.4, 0.06, 0.6), "#4a8a3c")],
)
item(
    "lib_bush_cluster",
    "shrub cluster",
    "nature.bush",
    ["bush", "shrub", "shrubs", "undergrowth", "cluster"],
    lambda: [
        sphere((-0.5, 0.35, 0), (0.45, 0.35, 0.45), "#4f8f3f"),
        sphere((0.3, 0.45, 0.1), (0.55, 0.45, 0.5), "#3f7a34"),
        sphere((0.0, 0.3, -0.45), (0.4, 0.3, 0.35), "#5a9a48"),
    ],
)

item(
    "lib_rock_boulder",
    "boulder",
    "nature.rock",
    ["rock", "boulder", "stone"],
    lambda: [sphere((0, 0.45, 0), (0.7, 0.45, 0.55), "#7c7670", segments=7, rings=4)],
)
item(
    "lib_rock_flat",
    "flat rock",
    "nature.rock",
    ["rock", "flat", "slab", "stone"],
    lambda: [sphere((0, 0.15, 0), (0.9, 0.15, 0.6), "#8a857e", segments=7, rings=3)],
)
item(
    "lib_rock_cluster",
    "rock cluster",
    "nature.rock",
    ["rock", "rocks", "stones", "cluster", "rubble"],
    lambda: [
        sphere((-0.4, 0.3, 0), (0.45, 0.3, 0.4), "#7c7670", segments=6, rings=4),
        sphere((0.35, 0.22, 0.2), (0.35, 0.22, 0.3), "#6e6862", segments=6, rings=4),
        sphere((0.1, 0.15, -0.35), (0.25, 0.15, 0.2), "#8a857e", segments=6, rings=3),
    ],
)


# ============================================================== furniture
def chair(color: str, seat_h: float = 0.45, back_h: float = 0.45) -> list[Part]:
    w = 0.46
    return [
        *legs4(w, w, seat_h - 0.04, 0.04, color, 0.0),
        box((0, seat_h - 0.02, 0), (w, 0.04, w), color),
        box((0, seat_h + back_h / 2, -w / 2 + 0.02), (w, back_h, 0.04), color),
    ]


def office_chair() -> list[Part]:
    parts = [box((0, 0.04, 0), (0.6, 0.05, 0.08), DARK, rot=(0, a, 0)) for a in (0, 60, 120)]
    parts += [
        cylinder((0, 0.25, 0), 0.03, 0.4, CHROME),
        box((0, 0.48, 0), (0.5, 0.08, 0.48), "#26303d"),
        box((0, 0.82, -0.22), (0.46, 0.58, 0.06), "#26303d"),
        box((0.27, 0.62, 0), (0.05, 0.04, 0.3), DARK),
        box((-0.27, 0.62, 0), (0.05, 0.04, 0.3), DARK),
    ]
    return parts


item(
    "lib_chair_dining",
    "wooden dining chair",
    "furniture.chair",
    ["chair", "dining", "wooden", "seat"],
    lambda: chair("#7a4b26"),
)
item(
    "lib_chair_stool",
    "bar stool",
    "furniture.chair",
    ["chair", "stool", "bar", "seat"],
    lambda: [
        cylinder((0, 0.74, 0), 0.19, 0.05, "#7a4b26", segments=12),
        *legs4(0.32, 0.32, 0.72, 0.03, METAL, 0.0),
        box((0, 0.25, 0), (0.3, 0.02, 0.02), METAL),
    ],
)
item(
    "lib_chair_armchair",
    "armchair",
    "furniture.chair",
    ["chair", "armchair", "lounge", "seat", "upholstered"],
    lambda: [
        box((0, 0.22, 0), (0.85, 0.3, 0.8), "#7a3b3b"),
        box((0, 0.42, 0.04), (0.6, 0.12, 0.7), "#8c4646"),
        box((0, 0.65, -0.32), (0.85, 0.6, 0.16), "#7a3b3b"),
        box((0.36, 0.5, 0), (0.13, 0.26, 0.8), "#7a3b3b"),
        box((-0.36, 0.5, 0), (0.13, 0.26, 0.8), "#7a3b3b"),
        *legs4(0.75, 0.7, 0.07, 0.05, WOOD_DARK, 0.0),
    ],
)
item(
    "lib_chair_office",
    "office chair",
    "furniture.chair",
    ["chair", "office", "swivel", "desk", "seat"],
    office_chair,
)


def table(w: float, d: float, h: float, color: str) -> list[Part]:
    return [box((0, h - 0.025, 0), (w, 0.05, d), color), *legs4(w, d, h - 0.05, 0.06, color)]


item(
    "lib_table_dining",
    "dining table",
    "furniture.table",
    ["table", "dining", "wooden", "kitchen"],
    lambda: table(1.6, 0.9, 0.75, WOOD),
)
item(
    "lib_table_round",
    "round table",
    "furniture.table",
    ["table", "round", "cafe", "bistro"],
    lambda: [
        cylinder((0, 0.73, 0), 0.5, 0.04, "#d9cbb4", segments=14),
        cylinder((0, 0.37, 0), 0.05, 0.7, DARK),
        cylinder((0, 0.02, 0), 0.25, 0.04, DARK, segments=12),
    ],
)
item(
    "lib_table_coffee",
    "coffee table",
    "furniture.table",
    ["table", "coffee", "low", "living"],
    lambda: table(1.1, 0.6, 0.42, WOOD_DARK),
)
item(
    "lib_table_side",
    "side table",
    "furniture.table",
    ["table", "side", "end", "small"],
    lambda: table(0.5, 0.5, 0.55, WOOD_LIGHT),
)


def sofa(w: float, color: str) -> list[Part]:
    d = 0.92
    parts = [
        box((0, 0.24, 0.05), (w, 0.32, d - 0.1), color),
        box((0, 0.6, -d / 2 + 0.1), (w, 0.6, 0.2), color),
        box((w / 2 - 0.1, 0.45, 0), (0.2, 0.4, d), color),
        box((-w / 2 + 0.1, 0.45, 0), (0.2, 0.4, d), color),
        *legs4(w - 0.1, d - 0.1, 0.08, 0.05, WOOD_DARK, 0.0),
    ]
    seats = max(2, round((w - 0.4) / 0.6))
    sw = (w - 0.4) / seats
    for i in range(seats):
        parts.append(box((-w / 2 + 0.2 + sw * (i + 0.5), 0.46, 0.08), (sw - 0.02, 0.12, d - 0.32), color))
    return parts


item(
    "lib_sofa_loveseat",
    "two-seat sofa",
    "furniture.sofa",
    ["sofa", "couch", "loveseat", "settee"],
    lambda: sofa(1.6, "#5b6e8c"),
)
item(
    "lib_sofa_three",
    "three-seat sofa",
    "furniture.sofa",
    ["sofa", "couch", "three", "settee"],
    lambda: sofa(2.2, "#6b5b4a"),
)
item(
    "lib_sofa_corner",
    "corner sofa",
    "furniture.sofa",
    ["sofa", "couch", "corner", "sectional", "l-shaped"],
    lambda: [
        *sofa(2.6, "#4a5a4a"),
        box((-0.95, 0.24, 1.04), (0.7, 0.32, 1.38), "#4a5a4a"),
        box((-0.95, 0.46, 1.05), (0.66, 0.12, 1.3), "#4a5a4a"),
    ],
)


def bed(w: float, color: str) -> list[Part]:
    L = 2.1
    return [
        box((0, 0.17, 0), (w, 0.26, L), WOOD),
        box((0, 0.4, 0.02), (w - 0.06, 0.2, L - 0.1), "#f0ece2"),
        box((0, 0.42, 0.35), (w - 0.04, 0.18, L * 0.6), color),
        box((0, 0.55, -L / 2 + 0.3), (w * 0.7, 0.1, 0.35), WHITE),
        box((0, 0.55, -L / 2 - 0.03), (w, 1.1, 0.06), WOOD),
        *legs4(w, L, 0.05, 0.06, WOOD_DARK, 0.0),
    ]


item("lib_bed_single", "single bed", "furniture.bed", ["bed", "single", "twin"], lambda: bed(1.0, "#5b7fa6"))
item(
    "lib_bed_double",
    "double bed",
    "furniture.bed",
    ["bed", "double", "queen", "king"],
    lambda: bed(1.6, "#a65b5b"),
)
item(
    "lib_bed_bunk",
    "bunk bed",
    "furniture.bed",
    ["bed", "bunk", "kids", "dorm"],
    lambda: [
        *[box((sx * 0.48, 0.75, sz * 1.0), (0.06, 1.5, 0.06), WOOD) for sx in (-1, 1) for sz in (-1, 1)],
        box((0, 0.25, 0), (0.96, 0.12, 2.0), WOOD),
        box((0, 0.37, 0), (0.9, 0.14, 1.94), "#5b7fa6"),
        box((0, 1.05, 0), (0.96, 0.12, 2.0), WOOD),
        box((0, 1.17, 0), (0.9, 0.14, 1.94), "#7fa65b"),
        box((0.52, 0.85, 0.6), (0.04, 1.1, 0.4), WOOD_LIGHT),
    ],
)


def bookshelf(w: float, h: float, d: float, shelves: int, books: bool) -> list[Part]:
    parts = [
        box((-w / 2 + 0.02, h / 2, 0), (0.04, h, d), WOOD),
        box((w / 2 - 0.02, h / 2, 0), (0.04, h, d), WOOD),
        box((0, h / 2, -d / 2 + 0.01), (w, h, 0.02), WOOD_DARK),
    ]
    colors = ["#a63d40", "#3d6ea6", "#e0a21c", "#4a8a3c", "#6b4a8a"]
    for i in range(shelves + 1):
        y = 0.02 + (h - 0.04) * i / shelves
        parts.append(box((0, y, 0), (w - 0.08, 0.03, d), WOOD))
        if books and i < shelves:
            for k in range(4):
                bh = 0.18 + 0.03 * (k % 3)
                parts.append(
                    box(
                        (-w / 2 + 0.12 + k * 0.1, y + 0.015 + bh / 2, 0.02),
                        (0.07, bh, d * 0.7),
                        colors[(i + k) % 5],
                    )
                )
    return parts


item(
    "lib_shelf_bookshelf",
    "bookshelf",
    "furniture.shelf",
    ["shelf", "bookshelf", "bookcase", "books"],
    lambda: bookshelf(0.9, 1.8, 0.32, 5, True),
)
item(
    "lib_shelf_wall",
    "wall shelf",
    "furniture.shelf",
    ["shelf", "wall", "floating", "ledge"],
    lambda: [
        box((0, 0.015, 0), (1.0, 0.03, 0.22), WOOD_LIGHT),
        box((-0.4, -0.135, -0.1), (0.03, 0.27, 0.02), METAL),
        box((0.4, -0.135, -0.1), (0.03, 0.27, 0.02), METAL),
    ],
)
item(
    "lib_shelf_rack",
    "metal storage rack",
    "furniture.shelf",
    ["shelf", "rack", "storage", "metal", "shelving"],
    lambda: [
        *[box((sx * 0.58, 0.95, sz * 0.2), (0.04, 1.9, 0.04), METAL) for sx in (-1, 1) for sz in (-1, 1)],
        *[box((0, 0.1 + 0.55 * i, 0), (1.2, 0.03, 0.44), "#8a8f96") for i in range(4)],
    ],
)

item(
    "lib_desk_office",
    "office desk",
    "furniture.desk",
    ["desk", "office", "workstation", "table"],
    lambda: [
        box((0, 0.73, 0), (1.4, 0.04, 0.7), "#d9cbb4"),
        box((-0.68, 0.36, 0), (0.04, 0.71, 0.66), DARK),
        box((0.68, 0.36, 0), (0.04, 0.71, 0.66), DARK),
        box((0, 0.45, -0.32), (1.3, 0.4, 0.02), DARK),
    ],
)
item(
    "lib_desk_writing",
    "writing desk",
    "furniture.desk",
    ["desk", "writing", "study", "wooden", "drawer"],
    lambda: [
        box((0, 0.74, 0), (1.2, 0.04, 0.6), WOOD),
        *legs4(1.2, 0.6, 0.72, 0.05, WOOD),
        box((0.3, 0.62, 0), (0.5, 0.16, 0.5), WOOD_DARK),
        box((0.3, 0.62, 0.255), (0.1, 0.03, 0.02), CHROME),
    ],
)
item(
    "lib_desk_corner",
    "l-shaped desk",
    "furniture.desk",
    ["desk", "corner", "l-shaped", "office"],
    lambda: [
        box((0, 0.73, 0), (1.6, 0.04, 0.7), "#d9cbb4"),
        box((-0.45, 0.73, 0.75), (0.7, 0.04, 0.8), "#d9cbb4"),
        box((0.78, 0.36, 0), (0.04, 0.71, 0.66), DARK),
        box((-0.45, 0.36, 1.13), (0.66, 0.71, 0.04), DARK),
        box((-0.78, 0.36, -0.3), (0.04, 0.71, 0.04), DARK),
    ],
)


def cabinet(w: float, h: float, d: float, color: str, doors: int, drawers: int) -> list[Part]:
    parts = [box((0, h / 2, 0), (w, h, d), color)]
    for i in range(doors):
        x = -w / 2 + w * (i + 0.5) / doors
        parts.append(box((x, h / 2, d / 2 + 0.005), (w / doors - 0.03, h - 0.06, 0.01), color))
        parts.append(
            box(
                (x + (0.3 if i % 2 == 0 else -0.3) * w / doors, h / 2, d / 2 + 0.02),
                (0.02, 0.12, 0.02),
                CHROME,
            )
        )
    for j in range(drawers):
        y = h * (j + 0.5) / drawers
        parts.append(box((0, y, d / 2 + 0.005), (w - 0.04, h / drawers - 0.03, 0.01), color))
        parts.append(box((0, y, d / 2 + 0.02), (0.14, 0.02, 0.02), CHROME))
    return parts


item(
    "lib_cabinet_kitchen",
    "kitchen cabinet",
    "furniture.cabinet",
    ["cabinet", "kitchen", "cupboard", "counter"],
    lambda: [*cabinet(1.2, 0.86, 0.6, "#e8e2d0", 2, 0), box((0, 0.88, 0.01), (1.22, 0.04, 0.62), "#4a4d52")],
)
item(
    "lib_cabinet_wardrobe",
    "wardrobe",
    "furniture.cabinet",
    ["cabinet", "wardrobe", "closet", "armoire"],
    lambda: cabinet(1.2, 2.0, 0.6, WOOD, 2, 0),
)
item(
    "lib_cabinet_filing",
    "filing cabinet",
    "furniture.cabinet",
    ["cabinet", "filing", "office", "drawers", "metal"],
    lambda: cabinet(0.47, 1.32, 0.62, "#8a8f96", 0, 4),
)
item(
    "lib_cabinet_nightstand",
    "nightstand",
    "furniture.cabinet",
    ["cabinet", "nightstand", "bedside", "drawers"],
    lambda: cabinet(0.48, 0.55, 0.4, WOOD_LIGHT, 0, 2),
)


# ============================================================== characters
def mannequin(h: float, shoulders: float, body: str, legs: str, walk: float = 0.0) -> list[Part]:
    s = h / 1.75
    leg_h = 0.82 * s
    torso_h = 0.6 * s
    parts: list[Part] = []
    for sx, sgn in ((-1, 1), (1, -1)):
        parts.append(
            box((sx * 0.1 * s, leg_h / 2, 0), (0.13 * s, leg_h, 0.14 * s), legs, rot=(sgn * walk, 0, 0))
        )
        parts.append(
            box(
                (sx * (shoulders / 2 + 0.05 * s), leg_h + torso_h * 0.55, 0),
                (0.09 * s, 0.62 * s, 0.1 * s),
                body,
                rot=(-sgn * walk, 0, 0),
            )
        )
    parts.append(box((0, leg_h + torso_h / 2, 0), (shoulders, torso_h, 0.22 * s), body))
    parts.append(cylinder((0, leg_h + torso_h + 0.04 * s, 0), 0.05 * s, 0.08 * s, SKIN, segments=6))
    parts.append(
        sphere(
            (0, leg_h + torso_h + 0.08 * s + 0.12 * s, 0.01),
            (0.1 * s, 0.125 * s, 0.11 * s),
            SKIN,
            segments=8,
            rings=5,
        )
    )
    parts.append(box((0, leg_h + torso_h + 0.21 * s, 0.11 * s), (0.1 * s, 0.03 * s, 0.01), "#3a2a20"))
    return parts


item(
    "lib_person_man",
    "standing man",
    "character.person",
    ["person", "man", "male", "adult", "human", "figure", "pedestrian"],
    lambda: mannequin(1.78, 0.42, "#3a5a8a", "#2a2a3a"),
)
item(
    "lib_person_woman",
    "standing woman",
    "character.person",
    ["person", "woman", "female", "adult", "human", "figure", "pedestrian"],
    lambda: mannequin(1.66, 0.36, "#a63d5a", "#3a3a4a"),
)
item(
    "lib_person_child",
    "child with backpack",
    "character.person",
    ["person", "child", "kid", "boy", "girl", "human", "backpack"],
    lambda: [*mannequin(1.2, 0.3, "#e0a21c", "#3d6ea6"), box((0, 0.78, -0.11), (0.24, 0.3, 0.1), "#c0392b")],
)
item(
    "lib_person_walking",
    "walking person",
    "character.person",
    ["person", "walking", "pedestrian", "human", "figure", "man"],
    lambda: mannequin(1.75, 0.4, "#4a6a4a", "#2a2a3a", walk=22.0),
)


def quadruped(
    L: float,
    H: float,
    W: float,
    color: str,
    head: float,
    neck_up: float,
    tail: float,
    accent: str | None = None,
) -> list[Part]:
    leg_h = H * 0.55
    body_h = H * 0.35
    parts = [box((0, leg_h + body_h / 2, 0), (W, body_h, L * 0.7), color)]
    parts += [
        box((sx * (W / 2 - 0.06 * W), leg_h / 2, sz * L * 0.28), (W * 0.22, leg_h, W * 0.22), color)
        for sx in (-1, 1)
        for sz in (-1, 1)
    ]
    hy = leg_h + body_h + neck_up
    parts.append(box((0, hy, L * 0.38), (head * 0.8, head, head * 1.2), accent or color))
    if neck_up > head * 0.5:
        parts.append(
            box(
                (0, leg_h + body_h * 0.6 + neck_up / 2, L * 0.33),
                (W * 0.35, neck_up + body_h * 0.4, W * 0.4),
                color,
                rot=(25, 0, 0),
            )
        )
    parts.append(
        box(
            (0, leg_h + body_h * 0.8, -L * 0.35 - tail / 2),
            (0.05 * W + 0.02, 0.05 * W + 0.02, tail),
            color,
            rot=(-30, 0, 0),
        )
    )
    return parts


item(
    "lib_animal_dog",
    "dog",
    "character.animal",
    ["animal", "dog", "puppy", "pet", "hound"],
    lambda: quadruped(0.9, 0.6, 0.3, "#a9744f", 0.2, 0.12, 0.25),
)
item(
    "lib_animal_cat",
    "cat",
    "character.animal",
    ["animal", "cat", "kitten", "pet"],
    lambda: quadruped(0.5, 0.3, 0.18, "#7a7a7a", 0.12, 0.06, 0.25),
)
item(
    "lib_animal_horse",
    "horse",
    "character.animal",
    ["animal", "horse", "pony", "stallion", "mare"],
    lambda: quadruped(2.2, 1.65, 0.55, "#6b4426", 0.3, 0.55, 0.45),
)
item(
    "lib_animal_cow",
    "cow",
    "character.animal",
    ["animal", "cow", "cattle", "bull", "ox"],
    lambda: quadruped(2.2, 1.45, 0.75, "#f0ece2", 0.38, 0.2, 0.4, accent="#2a2a2a"),
)
item(
    "lib_animal_bird",
    "bird",
    "character.animal",
    ["animal", "bird", "pigeon", "crow", "seagull"],
    lambda: [
        sphere((0, 0.15, 0), (0.08, 0.08, 0.14), "#5d6166"),
        sphere((0, 0.25, 0.1), (0.05, 0.05, 0.05), "#5d6166"),
        cone((0, 0.25, 0.17), 0.015, 0.05, "#e0a21c", rot=(90, 0, 0), segments=4),
        box((0, 0.17, -0.15), (0.08, 0.01, 0.1), "#4a4d52"),
        box((0.03, 0.04, 0), (0.01, 0.08, 0.01), "#e0a21c"),
        box((-0.03, 0.04, 0), (0.01, 0.08, 0.01), "#e0a21c"),
    ],
)


# ============================================================== structure
def picket_fence(w: float) -> list[Part]:
    parts = [box((0, 0.35, 0), (w, 0.08, 0.03), WHITE), box((0, 0.8, 0), (w, 0.08, 0.03), WHITE)]
    n = int(w / 0.15)
    for i in range(n):
        x = -w / 2 + 0.075 + i * (w - 0.15) / max(1, n - 1)
        parts.append(box((x, 0.5, 0.03), (0.09, 1.0, 0.025), WHITE))
        parts.append(cone((x, 1.04, 0.03), 0.06, 0.08, WHITE, segments=4))
    return parts


item(
    "lib_fence_picket",
    "white picket fence",
    "structure.fence",
    ["fence", "picket", "white", "garden"],
    lambda: picket_fence(2.4),
)
item(
    "lib_fence_rail",
    "wooden rail fence",
    "structure.fence",
    ["fence", "rail", "wooden", "ranch", "farm"],
    lambda: [
        *[box((x, 0.6, 0), (0.12, 1.2, 0.12), WOOD_DARK) for x in (-1.4, 0.0, 1.4)],
        box((0, 0.45, 0.08), (3.0, 0.1, 0.04), WOOD),
        box((0, 0.95, 0.08), (3.0, 0.1, 0.04), WOOD),
    ],
)
item(
    "lib_fence_chainlink",
    "chain-link fence panel",
    "structure.fence",
    ["fence", "chainlink", "chain-link", "wire", "metal", "security"],
    lambda: [
        cylinder((-1.5, 1.0, 0), 0.03, 2.0, METAL),
        cylinder((1.5, 1.0, 0), 0.03, 2.0, METAL),
        box((0, 1.97, 0), (3.0, 0.04, 0.04), METAL),
        box((0, 1.0, 0), (2.94, 1.9, 0.01), "#9aa0a6"),
    ],
)

item(
    "lib_column_round",
    "round column",
    "structure.column",
    ["column", "pillar", "round", "concrete"],
    lambda: [
        cylinder((0, 2.0, 0), 0.25, 3.7, "#b0aaa0", segments=12),
        box((0, 0.075, 0), (0.65, 0.15, 0.65), "#9a948a"),
        box((0, 3.925, 0), (0.65, 0.15, 0.65), "#9a948a"),
    ],
)
item(
    "lib_column_square",
    "square pillar",
    "structure.column",
    ["column", "pillar", "square", "post"],
    lambda: [box((0, 1.5, 0), (0.4, 3.0, 0.4), "#a8a39a")],
)
item(
    "lib_column_classical",
    "classical column",
    "structure.column",
    ["column", "pillar", "classical", "greek", "roman", "marble"],
    lambda: [
        box((0, 0.1, 0), (0.8, 0.2, 0.8), "#e8e4da"),
        frustum((0, 0.3, 0), 0.36, 0.3, 0.2, "#e8e4da", segments=16),
        cylinder((0, 2.4, 0), 0.28, 4.0, "#ece8de", segments=16),
        frustum((0, 4.5, 0), 0.3, 0.38, 0.2, "#e8e4da", segments=16),
        box((0, 4.7, 0), (0.85, 0.2, 0.85), "#e8e4da"),
    ],
)


def door(w: float, color: str, leaves: int) -> list[Part]:
    h = 2.1
    parts = [
        box((-w / 2 - 0.04, h / 2 + 0.04, 0), (0.08, h + 0.08, 0.12), WHITE),
        box((w / 2 + 0.04, h / 2 + 0.04, 0), (0.08, h + 0.08, 0.12), WHITE),
        box((0, h + 0.04, 0), (w + 0.16, 0.08, 0.12), WHITE),
    ]
    lw = w / leaves
    for i in range(leaves):
        x = -w / 2 + lw * (i + 0.5)
        parts.append(box((x, h / 2, 0), (lw - 0.01, h, 0.045), color))
        parts.append(box((x, h * 0.72, 0.03), (lw * 0.6, h * 0.3, 0.015), color))
        parts.append(box((x, h * 0.28, 0.03), (lw * 0.6, h * 0.3, 0.015), color))
        hx = x + lw * 0.38 * (1 if i == 0 and leaves == 1 else (1 if i == 0 else -1))
        if leaves == 2:
            hx = x + lw * 0.38 * (1 if i == 0 else -1)
        parts.append(sphere((hx, h * 0.48, 0.05), (0.03, 0.03, 0.03), CHROME, segments=6, rings=3))
    return parts


item(
    "lib_door_panel",
    "panel door",
    "structure.door",
    ["door", "panel", "wooden", "entrance"],
    lambda: door(0.9, "#6e4b2f", 1),
)
item(
    "lib_door_double",
    "double door",
    "structure.door",
    ["door", "double", "entrance", "french"],
    lambda: door(1.6, "#3d4f6e", 2),
)
item(
    "lib_door_garage",
    "garage door",
    "structure.door",
    ["door", "garage", "roller", "shutter"],
    lambda: [
        box((0, 1.1, 0), (2.6, 2.2, 0.06), "#d8d8d0"),
        *[box((0, 0.27 + 0.55 * i, 0.035), (2.5, 0.03, 0.01), "#b8b8b0") for i in range(4)],
        box((-1.35, 1.15, 0), (0.1, 2.3, 0.14), WHITE),
        box((1.35, 1.15, 0), (0.1, 2.3, 0.14), WHITE),
        box((0, 2.3, 0), (2.8, 0.1, 0.14), WHITE),
    ],
)


def window(w: float, h: float, panes: int) -> list[Part]:
    parts = [
        box((0, 0.04, 0), (w, 0.08, 0.12), WHITE),
        box((0, h - 0.04, 0), (w, 0.08, 0.12), WHITE),
        box((-w / 2 + 0.04, h / 2, 0), (0.08, h, 0.12), WHITE),
        box((w / 2 - 0.04, h / 2, 0), (0.08, h, 0.12), WHITE),
        box((0, h / 2, 0), (w - 0.16, h - 0.16, 0.02), "#9fc3d9"),
        box((0, h / 2, 0.01), (w - 0.16, 0.04, 0.04), WHITE),
    ]
    for i in range(1, panes):
        parts.append(box((-w / 2 + w * i / panes, h / 2, 0.01), (0.04, h - 0.16, 0.04), WHITE))
    return parts


item(
    "lib_window_single",
    "window",
    "structure.window",
    ["window", "single", "glass", "pane"],
    lambda: window(1.0, 1.3, 1),
)
item(
    "lib_window_double",
    "double window",
    "structure.window",
    ["window", "double", "glass", "wide"],
    lambda: window(1.8, 1.4, 3),
)
item(
    "lib_stairs_straight",
    "straight stairs",
    "structure.stairs",
    ["stairs", "staircase", "steps", "stairway"],
    lambda: [
        box((0, 0.18 * (i + 1) / 2, 1.35 - 0.3 * i), (1.2, 0.18 * (i + 1), 0.3), "#8c8c8c") for i in range(10)
    ],
)
item(
    "lib_wall_brick",
    "brick wall segment",
    "structure.wall",
    ["wall", "brick", "segment", "masonry"],
    lambda: [box((0, 1.5, 0), (4.0, 3.0, 0.25), "#8a4b3a"), box((0, 3.04, 0), (4.1, 0.08, 0.3), "#9a948a")],
)
item(
    "lib_wall_concrete",
    "concrete wall",
    "structure.wall",
    ["wall", "concrete", "barrier", "segment"],
    lambda: [box((0, 1.25, 0), (4.0, 2.5, 0.3), "#9a9a96"), box((0, 0.1, 0), (4.0, 0.2, 0.4), "#8a8a86")],
)


# ============================================================== light fixtures
item(
    "lib_lantern_hanging",
    "hanging lantern",
    "light_fixture.lantern",
    ["lantern", "hanging", "lamp", "iron", "light"],
    lambda: [
        cone((0, 0.42, 0), 0.16, 0.12, DARK, segments=4),
        box((0, 0.22, 0), (0.22, 0.28, 0.22), "#f5d98b"),
        box((0, 0.05, 0), (0.26, 0.04, 0.26), DARK),
        *[box((sx * 0.11, 0.22, sz * 0.11), (0.02, 0.3, 0.02), DARK) for sx in (-1, 1) for sz in (-1, 1)],
        cylinder((0, 0.53, 0), 0.03, 0.1, DARK),
    ],
)
item(
    "lib_lantern_paper",
    "paper lantern",
    "light_fixture.lantern",
    ["lantern", "paper", "chinese", "festival", "red"],
    lambda: [
        sphere((0, 0.22, 0), (0.2, 0.18, 0.2), "#d6332a", segments=10, rings=6),
        cylinder((0, 0.03, 0), 0.08, 0.04, "#e0a21c"),
        cylinder((0, 0.41, 0), 0.08, 0.04, "#e0a21c"),
    ],
)
item(
    "lib_lantern_camping",
    "camping lantern",
    "light_fixture.lantern",
    ["lantern", "camping", "camp", "portable", "light"],
    lambda: [
        cylinder((0, 0.03, 0), 0.08, 0.06, "#2f5a3a"),
        cylinder((0, 0.14, 0), 0.06, 0.16, "#fff3c4"),
        cylinder((0, 0.25, 0), 0.08, 0.06, "#2f5a3a"),
        box((0, 0.31, 0), (0.12, 0.06, 0.01), DARK),
    ],
)
item(
    "lib_neon_bar",
    "neon sign",
    "light_fixture.neon",
    ["neon", "sign", "bar", "glow", "open"],
    lambda: [
        box((0, 0.25, -0.02), (1.5, 0.5, 0.03), "#1a1a22"),
        box((0, 0.38, 0.01), (1.3, 0.04, 0.04), "#ff2fd6"),
        box((0, 0.12, 0.01), (1.3, 0.04, 0.04), "#2ff3ff"),
        box((-0.63, 0.25, 0.01), (0.04, 0.3, 0.04), "#ff2fd6"),
        box((0.63, 0.25, 0.01), (0.04, 0.3, 0.04), "#2ff3ff"),
    ],
)
item(
    "lib_neon_ring",
    "neon ring",
    "light_fixture.neon",
    ["neon", "ring", "circle", "glow"],
    lambda: [
        box(
            (0.4 * math.cos(math.radians(a)), 0.45 + 0.4 * math.sin(math.radians(a)), 0),
            (0.04, 0.17, 0.04),
            "#2ff3ff",
            rot=(0, 0, a),
        )
        for a in range(0, 360, 24)
    ],
)
item(
    "lib_neon_arrow",
    "neon arrow",
    "light_fixture.neon",
    ["neon", "arrow", "sign", "glow"],
    lambda: [
        box((-0.15, 0.2, 0), (0.7, 0.05, 0.04), "#ffde2f"),
        box((0.28, 0.29, 0), (0.25, 0.05, 0.04), "#ffde2f", rot=(0, 0, -40)),
        box((0.28, 0.11, 0), (0.25, 0.05, 0.04), "#ffde2f", rot=(0, 0, 40)),
    ],
)
item(
    "lib_lamp_floor",
    "floor lamp",
    "light_fixture.lamp",
    ["lamp", "floor", "standing", "light"],
    lambda: [
        cylinder((0, 0.02, 0), 0.16, 0.04, DARK, segments=12),
        cylinder((0, 0.75, 0), 0.015, 1.45, METAL),
        frustum((0, 1.5, 0), 0.22, 0.14, 0.3, "#f2e6c8", segments=12),
    ],
)
item(
    "lib_lamp_desk",
    "desk lamp",
    "light_fixture.lamp",
    ["lamp", "desk", "reading", "task", "light"],
    lambda: [
        cylinder((0, 0.015, 0), 0.08, 0.03, DARK, segments=10),
        box((0, 0.17, -0.03), (0.02, 0.32, 0.02), METAL, rot=(-15, 0, 0)),
        box((0, 0.36, 0.06), (0.02, 0.02, 0.22), METAL),
        cone((0, 0.32, 0.17), 0.07, 0.12, "#2a62b5", segments=10),
    ],
)
item(
    "lib_lamp_table",
    "table lamp",
    "light_fixture.lamp",
    ["lamp", "table", "bedside", "light"],
    lambda: [
        cylinder((0, 0.02, 0), 0.08, 0.04, "#7a5a3a"),
        sphere((0, 0.14, 0), (0.08, 0.1, 0.08), "#c9b18a"),
        cylinder((0, 0.27, 0), 0.012, 0.12, METAL),
        frustum((0, 0.4, 0), 0.17, 0.11, 0.2, "#f2e6c8", segments=12),
    ],
)


# ============================================================== misc street furniture
item(
    "lib_misc_bench",
    "park bench",
    "misc.other",
    ["bench", "park", "seat", "street"],
    lambda: [
        *[box((0, 0.45, -0.15 + 0.12 * i), (1.6, 0.04, 0.1), WOOD) for i in range(3)],
        *[box((0, 0.6 + 0.12 * i, -0.24), (1.6, 0.1, 0.04), WOOD) for i in range(2)],
        *[box((sx * 0.7, 0.22, 0), (0.06, 0.44, 0.4), DARK) for sx in (-1, 1)],
        *[box((sx * 0.7, 0.6, -0.24), (0.06, 0.4, 0.04), DARK) for sx in (-1, 1)],
    ],
)
item(
    "lib_misc_hydrant",
    "fire hydrant",
    "misc.other",
    ["hydrant", "fire", "street", "plug"],
    lambda: [
        cylinder((0, 0.3, 0), 0.11, 0.6, "#c0262d"),
        sphere((0, 0.62, 0), (0.11, 0.08, 0.11), "#c0262d"),
        cylinder((0, 0.4, 0), 0.05, 0.36, "#c0262d", rot=(0, 0, 90)),
        cylinder((0, 0.03, 0), 0.15, 0.06, "#c0262d"),
    ],
)
item(
    "lib_misc_traffic_cone",
    "traffic cone",
    "misc.other",
    ["cone", "traffic", "pylon", "road", "construction"],
    lambda: [
        box((0, 0.015, 0), (0.36, 0.03, 0.36), "#e8641c"),
        cone((0, 0.36, 0), 0.14, 0.66, "#e8641c", segments=10),
        frustum((0, 0.4, 0), 0.075, 0.06, 0.1, WHITE, segments=10),
    ],
)
item(
    "lib_misc_traffic_light",
    "traffic light",
    "misc.other",
    ["traffic", "light", "signal", "stoplight", "intersection"],
    lambda: [
        cylinder((0, 1.6, 0), 0.06, 3.2, METAL),
        box((0, 3.4, 0.05), (0.3, 0.9, 0.25), DARK),
        cylinder((0, 3.67, 0.18), 0.08, 0.03, "#c0262d", rot=(90, 0, 0)),
        cylinder((0, 3.4, 0.18), 0.08, 0.03, "#e0a21c", rot=(90, 0, 0)),
        cylinder((0, 3.13, 0.18), 0.08, 0.03, "#2fa84f", rot=(90, 0, 0)),
    ],
)
item(
    "lib_misc_mailbox",
    "mailbox",
    "misc.other",
    ["mailbox", "postbox", "letterbox", "mail", "post"],
    lambda: [
        box((0, 0.5, 0), (0.08, 1.0, 0.08), WOOD_DARK),
        box((0, 1.1, 0), (0.22, 0.2, 0.45), "#2a62b5"),
        cylinder((0, 1.2, 0), 0.11, 0.45, "#2a62b5", rot=(90, 0, 0)),
    ],
)


# ============================================================== build
def build_item(d: ItemDef) -> tuple[bytes, list[float]]:
    parts, size = center_parts(d.build())
    extras = {"license": LICENSE, "author": AUTHOR, "source_url": SOURCE_URL, "asset_id": d.asset_id}
    data = write_glb(parts, name=d.asset_id, extras=extras)
    return data, [round(s, 4) for s in size]


def build_index() -> tuple[dict[str, Any], dict[str, bytes]]:
    ids = [d.asset_id for d in ITEMS]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate asset_id in ITEMS")
    files: dict[str, bytes] = {}
    items: list[dict[str, Any]] = []
    for d in ITEMS:
        data, dims = build_item(d)
        rel = f"glb/{d.asset_id}.glb"
        files[rel] = data
        items.append(
            {
                "asset_id": d.asset_id,
                "name": d.name,
                "category": d.category,
                "tags": d.tags,
                "license": LICENSE,
                "author": AUTHOR,
                "source_url": SOURCE_URL,
                "checked_on": CHECKED_ON,
                "glb_path": rel,
                "content_hash": "sha256:" + hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
                "dimensions": dims,
            }
        )
    index = {
        "version": LIBRARY_VERSION,
        "conventions": (
            "meters, +Y up, front faces +Z, centered on bounding-box center; dimensions = native bbox [w,h,d]"
        ),
        "items": items,
    }
    return index, files


def index_text(index: dict[str, Any]) -> str:
    return json.dumps(index, indent=1, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="fail if outputs on disk differ from a fresh build")
    args = ap.parse_args(argv)
    index, files = build_index()
    if args.check:
        stale = [
            rel
            for rel, data in files.items()
            if not (HERE / rel).exists() or (HERE / rel).read_bytes() != data
        ]
        if not INDEX.exists() or INDEX.read_text() != index_text(index):
            stale.append("index.json")
        if stale:
            print(f"library is stale ({len(stale)} files): {stale[:10]}")
            return 1
        print(f"library up to date ({len(files)} items)")
        return 0
    GLB_DIR.mkdir(parents=True, exist_ok=True)
    keep = set(files)
    for old in GLB_DIR.glob("*.glb"):
        if f"glb/{old.name}" not in keep:
            old.unlink()
    for rel, data in files.items():
        (HERE / rel).write_bytes(data)
    INDEX.write_text(index_text(index))
    total = sum(len(b) for b in files.values())
    cats = {i["category"] for i in index["items"]}
    biggest = max(index["items"], key=lambda i: i["bytes"])
    print(
        f"wrote {len(files)} items in {len(cats)} categories, total {total / 1024:.1f} KiB "
        f"(largest {biggest['asset_id']} {biggest['bytes'] / 1024:.1f} KiB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
