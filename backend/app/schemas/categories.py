"""Category vocabulary (docs/05 §7) with default colors and plausible dimension ranges (V8)."""

from __future__ import annotations

from typing import Final

# category -> (default color, (min_dims), (max_dims), typical dims) ; dims are [w, h, d] meters
_Range = tuple[tuple[float, float, float], tuple[float, float, float]]

CATEGORIES: Final[dict[str, tuple[str, _Range, tuple[float, float, float]]]] = {
    # structure
    "structure.wall": ("#8a8178", ((0.05, 0.5, 0.05), (200, 30, 200)), (6.0, 3.0, 0.2)),
    "structure.floor": ("#6b6b6b", ((0.5, 0.01, 0.5), (200, 1, 200)), (10.0, 0.1, 10.0)),
    "structure.ceiling": ("#9a9a9a", ((0.5, 0.01, 0.5), (200, 1, 200)), (10.0, 0.1, 10.0)),
    "structure.room": ("#a39e93", ((1.5, 2.0, 1.5), (100, 20, 100)), (8.0, 3.0, 6.0)),
    "structure.building": ("#7d7468", ((3, 3, 3), (200, 200, 200)), (12.0, 15.0, 12.0)),
    "structure.stairs": ("#8c8c8c", ((0.5, 0.3, 0.5), (20, 20, 30)), (1.2, 3.0, 4.0)),
    "structure.column": ("#b0aaa0", ((0.1, 1.0, 0.1), (5, 50, 5)), (0.5, 4.0, 0.5)),
    "structure.door": ("#6e4b2f", ((0.5, 1.5, 0.02), (4, 5, 0.5)), (0.9, 2.1, 0.05)),
    "structure.window": ("#9fc3d9", ((0.3, 0.3, 0.02), (10, 6, 0.5)), (1.2, 1.4, 0.05)),
    "structure.fence": ("#7a6a55", ((0.5, 0.4, 0.02), (100, 4, 2)), (5.0, 1.2, 0.1)),
    # vehicles
    "vehicle.car": ("#3a4f7a", ((1.4, 1.1, 3.0), (2.3, 2.2, 6.0)), (1.8, 1.45, 4.5)),
    "vehicle.truck": ("#5a6b4a", ((2.0, 2.2, 5.0), (3.0, 4.5, 16.0)), (2.5, 3.5, 8.0)),
    "vehicle.bus": ("#c9a227", ((2.3, 2.8, 8.0), (2.8, 4.5, 18.0)), (2.5, 3.2, 12.0)),
    "vehicle.bike": ("#2f2f2f", ((0.3, 0.8, 1.4), (0.8, 1.3, 2.0)), (0.6, 1.0, 1.7)),
    "vehicle.motorbike": ("#2a2a2a", ((0.5, 0.9, 1.7), (1.2, 1.5, 2.6)), (0.8, 1.2, 2.1)),
    "vehicle.boat": ("#d8d8d0", ((1.0, 0.5, 2.5), (20, 15, 80)), (2.5, 1.5, 6.0)),
    "vehicle.aircraft": ("#cfd4d8", ((5, 1.5, 5), (80, 25, 80)), (20.0, 6.0, 20.0)),
    # furniture
    "furniture.table": ("#8b5a2b", ((0.4, 0.4, 0.4), (5, 1.2, 3)), (1.6, 0.75, 0.9)),
    "furniture.chair": ("#7a4b26", ((0.35, 0.6, 0.35), (1.2, 1.4, 1.2)), (0.5, 0.9, 0.5)),
    "furniture.sofa": ("#5b6e8c", ((1.0, 0.6, 0.6), (4, 1.3, 2.2)), (2.2, 0.85, 0.95)),
    "furniture.bed": ("#d0c8b8", ((0.8, 0.3, 1.8), (2.4, 1.5, 2.5)), (1.6, 0.6, 2.1)),
    "furniture.shelf": ("#9c7a54", ((0.3, 0.3, 0.2), (5, 3, 1)), (1.0, 1.8, 0.4)),
    "furniture.desk": ("#8f6a45", ((0.6, 0.6, 0.4), (3, 1.2, 1.5)), (1.4, 0.75, 0.7)),
    "furniture.cabinet": ("#a0825e", ((0.3, 0.4, 0.3), (4, 2.6, 1.2)), (1.0, 1.2, 0.5)),
    # props
    "prop.streetlamp": ("#333333", ((0.08, 2.5, 0.08), (1.5, 12, 1.5)), (0.25, 4.5, 0.25)),
    "prop.sign": ("#d94f3d", ((0.2, 0.2, 0.01), (10, 6, 1)), (1.2, 0.6, 0.1)),
    "prop.bottle": ("#3d7a4f", ((0.04, 0.1, 0.04), (0.2, 0.5, 0.2)), (0.08, 0.3, 0.08)),
    "prop.box": ("#b08a5a", ((0.1, 0.1, 0.1), (3, 3, 3)), (0.6, 0.5, 0.6)),
    "prop.plant": ("#4a8a3c", ((0.1, 0.1, 0.1), (3, 4, 3)), (0.5, 0.9, 0.5)),
    "prop.tree": ("#3f7a34", ((0.5, 2.0, 0.5), (20, 40, 20)), (3.0, 6.0, 3.0)),
    "prop.rock": ("#7c7670", ((0.1, 0.1, 0.1), (20, 15, 20)), (1.0, 0.7, 1.0)),
    "prop.barrel": ("#6d4c2c", ((0.3, 0.4, 0.3), (1.2, 1.5, 1.2)), (0.6, 0.9, 0.6)),
    "prop.screen": ("#1b1b22", ((0.2, 0.15, 0.01), (20, 12, 0.5)), (1.2, 0.7, 0.06)),
    # characters
    "character.person": ("#d9a066", ((0.3, 0.9, 0.2), (1.0, 2.2, 0.8)), (0.5, 1.75, 0.3)),
    "character.animal": ("#a9744f", ((0.1, 0.1, 0.1), (3, 4, 6)), (0.4, 0.6, 0.9)),
    "character.creature": ("#7d5aa6", ((0.1, 0.1, 0.1), (30, 30, 30)), (1.0, 2.0, 1.0)),
    # nature
    "nature.tree": ("#3f7a34", ((0.5, 2.0, 0.5), (20, 40, 20)), (3.0, 6.0, 3.0)),
    "nature.bush": ("#4f8f3f", ((0.2, 0.2, 0.2), (6, 4, 6)), (1.2, 1.0, 1.2)),
    "nature.rock": ("#7c7670", ((0.1, 0.1, 0.1), (20, 15, 20)), (1.0, 0.7, 1.0)),
    "nature.water": ("#2f6f9f", ((0.5, 0.01, 0.5), (200, 5, 200)), (10.0, 0.1, 10.0)),
    "nature.terrain": ("#6f7f4f", ((1, 0.01, 1), (200, 50, 200)), (40.0, 1.0, 40.0)),
    # light fixtures
    "light_fixture.lamp": ("#e0c98f", ((0.1, 0.1, 0.1), (1.5, 2.5, 1.5)), (0.35, 0.6, 0.35)),
    "light_fixture.neon": ("#ff2fd6", ((0.1, 0.05, 0.01), (10, 4, 0.5)), (1.5, 0.5, 0.1)),
    "light_fixture.lantern": ("#d9a441", ((0.1, 0.15, 0.1), (1, 1.5, 1)), (0.3, 0.45, 0.3)),
    # fallback
    "misc.other": ("#9e9e9e", ((0.01, 0.01, 0.01), (200, 200, 200)), (1.0, 1.0, 1.0)),
}

CATEGORY_NAMES: Final[tuple[str, ...]] = tuple(sorted(CATEGORIES))


def default_color(category: str) -> str:
    return CATEGORIES.get(category, CATEGORIES["misc.other"])[0]


def dimension_range(category: str) -> _Range:
    return CATEGORIES.get(category, CATEGORIES["misc.other"])[1]


def typical_dimensions(category: str) -> tuple[float, float, float]:
    return CATEGORIES.get(category, CATEGORIES["misc.other"])[2]


def is_known(category: str) -> bool:
    return category in CATEGORIES


# Words an LLM uses for things the vocabulary has under another name (matched against every
# dot-separated part of an unknown category, e.g. "animal.bird" -> "animal" / "bird").
_ALIASES: Final[dict[str, str]] = {
    **dict.fromkeys(
        [
            "animal",
            "animals",
            "bird",
            "birds",
            "seagull",
            "gull",
            "dog",
            "cat",
            "horse",
            "deer",
            "cow",
            "fish",
            "wildlife",
            "pet",
        ],
        "character.animal",
    ),
    **dict.fromkeys(["human", "humans", "people", "man", "woman", "child", "figure"], "character.person"),
    **dict.fromkeys(["monster", "robot", "alien", "dragon"], "character.creature"),
    **dict.fromkeys(["ship", "yacht", "sailboat", "canoe", "kayak", "ferry"], "vehicle.boat"),
    **dict.fromkeys(["airplane", "plane", "jet", "helicopter"], "vehicle.aircraft"),
    **dict.fromkeys(["van", "suv", "taxi", "sedan"], "vehicle.car"),
    **dict.fromkeys(["bicycle", "cycle"], "vehicle.bike"),
    **dict.fromkeys(
        ["lighthouse", "tower", "house", "cabin", "hut", "shed", "skyscraper"], "structure.building"
    ),
    **dict.fromkeys(["sea", "ocean", "lake", "river", "pond", "pool"], "nature.water"),
    **dict.fromkeys(["cliff", "boulder", "stone", "mountain"], "nature.rock"),
    **dict.fromkeys(
        ["ground", "grass", "hill", "landscape", "field", "sand", "beach", "snow"], "nature.terrain"
    ),
    **dict.fromkeys(["flower", "flowers", "vase", "pot"], "prop.plant"),
    **dict.fromkeys(["crate", "package", "container"], "prop.box"),
    **dict.fromkeys(["bench", "stool"], "furniture.chair"),
    **dict.fromkeys(["tv", "monitor", "television", "billboard"], "prop.screen"),
}


def closest_category(category: str) -> str | None:
    """A known category for an unknown one, or None: an alias of one of its parts first, then a
    known category with the same last part ("outdoor.tree" -> "nature.tree")."""
    parts = [x for x in category.lower().replace("-", "_").replace("/", ".").split(".") if x]
    for part in reversed(parts):  # the most specific word wins ("animal.bird" -> "bird")
        if part in _ALIASES:
            return _ALIASES[part]
    if parts:
        same_leaf = [c for c in CATEGORY_NAMES if c.split(".")[-1] == parts[-1]]
        if same_leaf:
            return same_leaf[0]
    return None
