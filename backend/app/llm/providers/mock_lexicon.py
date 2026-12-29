"""Vocabulary for the offline mock "scene director": nouns, settings, colors, numbers, camera words.

Pure data + tiny text helpers. Deterministic; nothing is executed or evaluated.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass

from app.schemas.categories import default_color, typical_dimensions

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class Noun:
    key: str  # id base, e.g. "car"
    category: str
    shape: str
    place: str  # placement class: row | near | flank | scatter | backdrop | furniture | small | water | sky
    dims: Vec3 | None = None  # None -> categories.typical_dimensions
    color: str | None = None
    material: str = ""
    solid: bool = True
    importance: int = 0  # 0 -> by category family

    def dimensions(self) -> Vec3:
        return self.dims or typical_dimensions(self.category)

    def default_color(self) -> str:
        return self.color or default_color(self.category)

    def rank(self) -> int:
        if self.importance:
            return self.importance
        fam = self.category.split(".", 1)[0]
        return {
            "vehicle": 50,
            "character": 40,
            "furniture": 30,
            "prop": 20,
            "light_fixture": 20,
            "nature": 15,
        }.get(fam, 10)


def _n(key: str, category: str, shape: str, place: str, **kw: object) -> Noun:
    return Noun(key, category, shape, place, **kw)  # type: ignore[arg-type]


NOUNS: dict[str, Noun] = {
    n.key: n
    for n in [
        _n("car", "vehicle.car", "box", "row", material="glossy paint"),
        _n("truck", "vehicle.truck", "box", "row", material="painted metal"),
        _n("bus", "vehicle.bus", "box", "row", material="painted metal"),
        _n("train", "vehicle.truck", "box", "row", dims=(3.0, 4.0, 16.0), material="steel"),
        _n("bike", "vehicle.bike", "box", "near", material="metal frame"),
        _n("motorbike", "vehicle.motorbike", "box", "near", material="chrome"),
        _n("boat", "vehicle.boat", "box", "row", material="painted wood"),
        _n("plane", "vehicle.aircraft", "box", "row", dims=(20.0, 6.0, 20.0), material="aluminium"),
        _n("helicopter", "vehicle.aircraft", "box", "row", dims=(5.0, 3.5, 12.0), material="painted metal"),
        _n("spaceship", "vehicle.aircraft", "box", "row", dims=(18.0, 6.0, 24.0), material="brushed metal"),
        _n("person", "character.person", "cylinder", "near"),
        _n("child", "character.person", "cylinder", "near", dims=(0.4, 1.2, 0.25)),
        _n("dog", "character.animal", "box", "near", dims=(0.3, 0.6, 0.9)),
        _n("cat", "character.animal", "box", "near", dims=(0.2, 0.3, 0.5)),
        _n("horse", "character.animal", "box", "near", dims=(0.6, 1.6, 2.2)),
        _n("cow", "character.animal", "box", "near", dims=(0.8, 1.5, 2.3)),
        _n("bird", "character.animal", "sphere", "near", dims=(0.2, 0.2, 0.3)),
        _n("creature", "character.creature", "box", "near", dims=(1.2, 2.4, 1.0)),
        _n("robot", "character.creature", "box", "near", dims=(0.7, 1.8, 0.5), material="brushed steel"),
        _n("dragon", "character.creature", "box", "near", dims=(6.0, 5.0, 12.0)),
        _n("streetlamp", "prop.streetlamp", "cylinder", "flank", material="painted iron"),
        _n("traffic_light", "prop.sign", "box", "flank", dims=(0.4, 3.5, 0.4), color="#2f2f2f"),
        _n("lamp", "light_fixture.lamp", "cylinder", "small"),
        _n("lantern", "light_fixture.lantern", "cylinder", "small"),
        _n("neon_sign", "light_fixture.neon", "box", "sign", material="glowing neon tubes", solid=False),
        _n("sign", "prop.sign", "box", "near"),
        _n("billboard", "prop.sign", "box", "backdrop", dims=(6.0, 3.0, 0.3)),
        _n("tree", "nature.tree", "cone", "scatter", material="leafy foliage"),
        _n("palm_tree", "nature.tree", "cylinder", "scatter", dims=(2.5, 7.0, 2.5)),
        _n("bush", "nature.bush", "sphere", "scatter"),
        _n("rock", "nature.rock", "sphere", "scatter", material="rough stone"),
        _n(
            "mountain", "nature.terrain", "cone", "backdrop", dims=(40.0, 20.0, 30.0), material="rocky slopes"
        ),
        _n("water", "nature.water", "box", "water", dims=(30.0, 0.1, 14.0), solid=False, material="water"),
        _n("plant", "prop.plant", "cylinder", "near"),
        _n("table", "furniture.table", "box", "furniture", material="wood"),
        _n("chair", "furniture.chair", "box", "furniture"),
        _n(
            "bench",
            "misc.other",
            "box",
            "near",
            dims=(1.6, 0.9, 0.6),
            color="#7a5a3a",
            material="weathered wood",
        ),
        _n("sofa", "furniture.sofa", "box", "furniture", material="fabric"),
        _n("bed", "furniture.bed", "box", "furniture", material="linen"),
        _n("desk", "furniture.desk", "box", "furniture", material="wood"),
        _n("shelf", "furniture.shelf", "box", "furniture", material="wood"),
        _n("cabinet", "furniture.cabinet", "box", "furniture"),
        _n("fridge", "furniture.cabinet", "box", "furniture", dims=(0.8, 1.8, 0.7), color="#d8dadc"),
        _n(
            "piano",
            "misc.other",
            "box",
            "furniture",
            dims=(1.5, 1.2, 0.6),
            color="#151515",
            material="lacquer",
        ),
        _n("building", "structure.building", "box", "flank", material="concrete"),
        _n("house", "structure.building", "box", "flank", dims=(9.0, 7.0, 10.0), material="painted siding"),
        _n(
            "skyscraper",
            "structure.building",
            "box",
            "flank",
            dims=(16.0, 60.0, 16.0),
            material="glass and steel",
        ),
        _n("wall", "structure.wall", "box", "backdrop", dims=(8.0, 3.0, 0.3), material="brick"),
        _n("fence", "structure.fence", "box", "backdrop", material="wood planks"),
        _n("column", "structure.column", "cylinder", "near", material="stone"),
        _n("door", "structure.door", "box", "backdrop"),
        _n("window", "structure.window", "box", "backdrop", material="glass"),
        _n("stairs", "structure.stairs", "stairs", "backdrop"),
        _n("barrel", "prop.barrel", "cylinder", "near", material="rusty metal"),
        _n("trash_can", "prop.barrel", "cylinder", "near", dims=(0.6, 0.95, 0.6), color="#4a4f4a"),
        _n(
            "dumpster",
            "prop.box",
            "box",
            "near",
            dims=(1.9, 1.3, 1.1),
            color="#2f5a3a",
            material="dented metal",
        ),
        _n("crate", "prop.box", "box", "near", material="wood"),
        _n("screen", "prop.screen", "box", "small"),
        _n("bottle", "prop.bottle", "cylinder", "small", material="glass"),
        _n("hydrant", "misc.other", "cylinder", "near", dims=(0.4, 0.8, 0.4), color="#c0392b"),
        _n("mailbox", "misc.other", "box", "near", dims=(0.5, 1.2, 0.5), color="#2a4d9b"),
        _n("statue", "misc.other", "box", "near", dims=(1.0, 2.5, 1.0), color="#b5b0a5", material="marble"),
        _n(
            "fountain",
            "misc.other",
            "cylinder",
            "near",
            dims=(3.0, 1.5, 3.0),
            color="#a9a9a9",
            material="stone",
        ),
        _n("tent", "misc.other", "cone", "near", dims=(3.0, 2.0, 3.0), color="#c46a2b", material="canvas"),
        _n("campfire", "misc.other", "cone", "near", dims=(1.0, 0.5, 1.0), color="#ff7a1a"),
        _n("umbrella", "misc.other", "cone", "near", dims=(1.8, 2.2, 1.8), color="#1f2a55"),
        _n("cube", "misc.other", "box", "near"),
    ]
}

# phrase (singular) -> (noun key, display name)
SYNONYMS: dict[str, tuple[str, str]] = {}


def _syn(key: str, *words: str) -> None:
    for w in words:
        SYNONYMS[w] = (key, w)


_syn(
    "car",
    "car",
    "sedan",
    "taxi",
    "cab",
    "van",
    "jeep",
    "suv",
    "coupe",
    "convertible",
    "police car",
    "sports car",
    "hatchback",
    "limo",
    "limousine",
    "vehicle",
    "automobile",
)
_syn("truck", "truck", "pickup", "pickup truck", "lorry", "fire truck", "food truck")
_syn("bus", "bus", "school bus", "tram")
_syn("train", "train", "locomotive", "subway car")
_syn("bike", "bike", "bicycle")
_syn("motorbike", "motorbike", "motorcycle", "scooter", "moped")
_syn("boat", "boat", "ship", "yacht", "sailboat", "canoe", "kayak", "rowboat", "ferry")
_syn("plane", "plane", "airplane", "aeroplane", "jet", "aircraft", "airliner")
_syn("helicopter", "helicopter")
_syn("spaceship", "spaceship", "spacecraft", "starship", "ufo", "rocket")
_syn(
    "person",
    "person",
    "man",
    "woman",
    "detective",
    "soldier",
    "cop",
    "police officer",
    "officer",
    "chef",
    "dancer",
    "worker",
    "astronaut",
    "knight",
    "wizard",
    "pedestrian",
    "guy",
    "lady",
    "girl",
    "boy",
    "character",
    "figure",
    "musician",
    "doctor",
    "nurse",
    "student",
    "teacher",
    "waiter",
    "bartender",
    "driver",
    "runner",
    "businessman",
    "businesswoman",
    "old man",
    "old woman",
    "samurai",
    "ninja",
    "cowboy",
    "pirate",
    "guard",
)
_syn("child", "child", "kid", "toddler", "baby")
_syn("dog", "dog", "puppy")
_syn("cat", "cat", "kitten")
_syn("horse", "horse", "pony")
_syn("cow", "cow", "deer", "elk", "moose", "bear", "lion", "tiger", "wolf", "fox", "sheep", "goat", "pig")
_syn("bird", "bird", "pigeon", "crow", "seagull")
_syn("creature", "creature", "monster", "alien", "zombie", "ghost", "giant")
_syn("robot", "robot", "android", "droid", "mech")
_syn("dragon", "dragon")
_syn(
    "streetlamp",
    "streetlamp",
    "street lamp",
    "streetlight",
    "street light",
    "lamp post",
    "lamppost",
    "lamp pole",
    "light pole",
)
_syn("traffic_light", "traffic light", "stoplight")
_syn("lamp", "lamp", "floor lamp", "desk lamp", "table lamp")
_syn("lantern", "lantern", "torch", "candle")
_syn("neon_sign", "neon sign", "neon light", "neon tube")
_syn("sign", "sign", "signpost", "road sign", "street sign", "poster")
_syn("billboard", "billboard")
_syn("tree", "tree", "oak", "pine", "pine tree", "oak tree", "birch", "maple")
_syn("palm_tree", "palm tree", "palm")
_syn("bush", "bush", "shrub", "hedge")
_syn("rock", "rock", "boulder", "stone")
_syn("mountain", "mountain", "hill", "cliff")
_syn("water", "lake", "pond", "river", "sea", "ocean", "pool")
_syn("plant", "plant", "potted plant", "flower", "flower pot", "houseplant", "fern", "cactus")
_syn("table", "table", "coffee table", "dining table", "kitchen table", "counter", "workbench", "bar counter")
_syn("chair", "chair", "stool", "armchair", "bar stool", "seat")
_syn("bench", "bench", "park bench")
_syn("sofa", "sofa", "couch", "loveseat")
_syn("bed", "bed")
_syn("desk", "desk", "office desk", "writing desk")
_syn("shelf", "shelf", "bookshelf", "bookcase", "shelving")
_syn("cabinet", "cabinet", "cupboard", "wardrobe", "dresser", "nightstand", "drawer")
_syn("fridge", "fridge", "refrigerator")
_syn("piano", "piano")
_syn(
    "building", "building", "shop", "store", "apartment building", "office building", "storefront", "factory"
)
_syn("house", "house", "cabin", "cottage", "barn", "hut")
_syn("skyscraper", "skyscraper", "tower", "high-rise")
_syn("wall", "wall", "brick wall")
_syn("fence", "fence", "railing", "gate")
_syn("column", "column", "pillar", "pole", "post")
_syn("door", "door", "doorway")
_syn("window", "window")
_syn("stairs", "stairs", "staircase", "steps", "stairway")
_syn("barrel", "barrel", "drum", "oil drum")
_syn("trash_can", "trash can", "bin", "garbage can", "trash bin", "rubbish bin")
_syn("dumpster", "dumpster")
_syn("crate", "crate", "box", "cardboard box", "chest", "package")
_syn("screen", "screen", "tv", "television", "monitor", "computer", "laptop", "display")
_syn("bottle", "bottle", "wine bottle", "vase", "cup", "mug", "glass")
_syn("hydrant", "hydrant", "fire hydrant")
_syn("mailbox", "mailbox", "postbox", "phone booth")
_syn("statue", "statue", "sculpture", "monument")
_syn("fountain", "fountain", "well")
_syn("tent", "tent")
_syn("campfire", "campfire", "bonfire", "fire pit")
_syn("umbrella", "umbrella", "parasol")
_syn("cube", "cube", "object", "thing")

IRREGULAR_PLURALS: dict[str, str] = {
    "people": "person",
    "men": "man",
    "women": "woman",
    "children": "child",
    "kids": "kid",
    "geese": "bird",
    "mice": "creature",
    "shelves": "shelf",
    "knives": "crate",
    "police": "cop",
    "cacti": "cactus",
    "benches": "bench",
    "boxes": "box",
    "buses": "bus",
    "torches": "torch",
    "glasses": "glass",
    "couches": "couch",
    "bushes": "bush",
    "ladies": "lady",
    "factories": "factory",
    "puppies": "puppy",
    "ponies": "pony",
    "lorries": "lorry",
    "limousines": "limousine",
}
NOT_PLURAL = frozenset(
    {"bus", "glass", "grass", "class", "gas", "canvas", "cactus", "us", "this", "is", "was"}
)


# ---------------------------------------------------------------- settings
@dataclass(frozen=True)
class Setting:
    key: str
    layout: str  # alley | street | open | room
    ground: tuple[str, str]  # (color, material)
    defaults: tuple[tuple[str, int], ...] = ()
    room_dims: Vec3 | None = None
    floor_color: str = "#8a7560"


SETTINGS: dict[str, Setting] = {
    s.key: s
    for s in [
        Setting("alley", "alley", ("#2b2b2e", "cracked asphalt"), (("dumpster", 1),)),
        Setting("street", "street", ("#2e2f33", "asphalt"), (("streetlamp", 2),)),
        Setting("city", "street", ("#2e2f33", "asphalt"), (("building", 4), ("streetlamp", 2))),
        Setting("forest", "open", ("#4b5a32", "forest floor with fallen leaves"), (("tree", 8), ("bush", 3))),
        Setting("park", "open", ("#5f7f3a", "grass"), (("tree", 4), ("bench", 1))),
        Setting("garden", "open", ("#5f7f3a", "grass"), (("bush", 4), ("plant", 3))),
        Setting("beach", "open", ("#d8c79a", "sand"), (("water", 1), ("palm_tree", 2), ("rock", 2))),
        Setting("desert", "open", ("#d2b48c", "sand dunes"), (("rock", 4),)),
        Setting("field", "open", ("#6f8a3f", "tall grass"), (("tree", 2),)),
        Setting("harbor", "open", ("#6b6b6b", "concrete dock"), (("water", 1), ("crate", 3))),
        Setting("rooftop", "open", ("#5a5a5a", "tar roof"), (("crate", 2),)),
        Setting("parking_lot", "open", ("#3a3a3d", "asphalt with painted lines"), ()),
        Setting("mountain", "open", ("#7a7f72", "rocky ground"), (("mountain", 1), ("rock", 3))),
        Setting(
            "kitchen",
            "room",
            ("#5a5a5a", "concrete"),
            (("table", 1), ("chair", 2), ("cabinet", 2), ("fridge", 1)),
            (7.0, 3.0, 6.0),
            "#b8b0a0",
        ),
        Setting(
            "office",
            "room",
            ("#5a5a5a", "concrete"),
            (("desk", 1), ("chair", 1), ("shelf", 1), ("plant", 1), ("screen", 1)),
            (8.0, 3.0, 6.0),
            "#6f6a64",
        ),
        Setting(
            "bedroom",
            "room",
            ("#5a5a5a", "concrete"),
            (("bed", 1), ("cabinet", 1), ("lamp", 1)),
            (6.0, 3.0, 6.0),
            "#8a7560",
        ),
        Setting(
            "living_room",
            "room",
            ("#5a5a5a", "concrete"),
            (("sofa", 1), ("table", 1), ("screen", 1), ("plant", 1), ("lamp", 1)),
            (8.0, 3.0, 7.0),
        ),
        Setting("bathroom", "room", ("#5a5a5a", "concrete"), (("cabinet", 1),), (4.0, 2.8, 4.0), "#d0d4d8"),
        Setting(
            "bar",
            "room",
            ("#5a5a5a", "concrete"),
            (("table", 2), ("chair", 4), ("shelf", 1)),
            (10.0, 3.2, 8.0),
            "#4a3426",
        ),
        Setting(
            "cafe",
            "room",
            ("#5a5a5a", "concrete"),
            (("table", 2), ("chair", 4), ("plant", 1)),
            (10.0, 3.2, 8.0),
            "#7a5a40",
        ),
        Setting(
            "classroom",
            "room",
            ("#5a5a5a", "concrete"),
            (("desk", 4), ("chair", 4), ("screen", 1)),
            (10.0, 3.2, 8.0),
            "#9a8f7f",
        ),
        Setting(
            "library",
            "room",
            ("#5a5a5a", "concrete"),
            (("shelf", 4), ("table", 1), ("chair", 2)),
            (12.0, 4.0, 9.0),
            "#6a4a30",
        ),
        Setting(
            "warehouse",
            "room",
            ("#5a5a5a", "concrete"),
            (("crate", 6), ("barrel", 3)),
            (24.0, 8.0, 18.0),
            "#6b6b6b",
        ),
        Setting(
            "garage",
            "room",
            ("#5a5a5a", "concrete"),
            (("shelf", 1), ("barrel", 1)),
            (8.0, 3.2, 8.0),
            "#707070",
        ),
        Setting("studio", "room", ("#5a5a5a", "concrete"), (("lamp", 2),), (10.0, 4.0, 10.0), "#3a3a3a"),
        Setting("room", "room", ("#5a5a5a", "concrete"), (), (8.0, 3.0, 6.0)),
    ]
}

SETTING_WORDS: dict[str, str] = {
    "alley": "alley",
    "alleyway": "alley",
    "back alley": "alley",
    "street": "street",
    "road": "street",
    "avenue": "street",
    "boulevard": "street",
    "intersection": "street",
    "crosswalk": "street",
    "sidewalk": "street",
    "highway": "street",
    "city": "city",
    "downtown": "city",
    "town": "city",
    "metropolis": "city",
    "forest": "forest",
    "woods": "forest",
    "jungle": "forest",
    "park": "park",
    "garden": "garden",
    "beach": "beach",
    "shore": "beach",
    "coast": "beach",
    "desert": "desert",
    "field": "field",
    "meadow": "field",
    "farm": "field",
    "countryside": "field",
    "harbor": "harbor",
    "harbour": "harbor",
    "dock": "harbor",
    "pier": "harbor",
    "port": "harbor",
    "marina": "harbor",
    "rooftop": "rooftop",
    "roof": "rooftop",
    "parking lot": "parking_lot",
    "car park": "parking_lot",
    "mountains": "mountain",
    "kitchen": "kitchen",
    "office": "office",
    "bedroom": "bedroom",
    "living room": "living_room",
    "lounge": "living_room",
    "bathroom": "bathroom",
    "bar": "bar",
    "pub": "bar",
    "saloon": "bar",
    "cafe": "cafe",
    "café": "cafe",
    "coffee shop": "cafe",
    "restaurant": "cafe",
    "diner": "cafe",
    "classroom": "classroom",
    "library": "library",
    "warehouse": "warehouse",
    "garage": "garage",
    "workshop": "garage",
    "studio": "studio",
    "room": "room",
    "interior": "room",
    "apartment": "room",
    "hotel room": "room",
    "lobby": "room",
    "hallway": "room",
    "corridor": "room",
}

# ---------------------------------------------------------------- words
COLORS: dict[str, str] = {
    "red": "#b22222",
    "crimson": "#a3162b",
    "blue": "#2a4d9b",
    "navy": "#1f2a55",
    "green": "#2e7d32",
    "yellow": "#e0b000",
    "orange": "#e07020",
    "purple": "#6a3d9a",
    "violet": "#7f4fc9",
    "pink": "#e86aa6",
    "black": "#1a1a1a",
    "white": "#eeeeee",
    "gray": "#808080",
    "grey": "#808080",
    "silver": "#c0c0c0",
    "gold": "#c9a227",
    "golden": "#c9a227",
    "brown": "#6b4423",
    "beige": "#d8c8a8",
    "teal": "#1f8a8a",
    "cyan": "#00bcd4",
    "magenta": "#d0208f",
    "turquoise": "#30c0b0",
    "maroon": "#6b1a1a",
    "tan": "#c8a878",
    "cream": "#efe6cf",
    "olive": "#6b7a2a",
    "lime": "#8bc34a",
    "rusty": "#8a4b2a",
    "wooden": "#8b5a2b",
}

NUMBER_WORDS: dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "single": 1,
    "lone": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "twenty": 20,
    "pair": 2,
    "couple": 2,
    "both": 2,
    "few": 3,
    "several": 4,
    "some": 3,
    "many": 6,
    "lots": 6,
    "dozen": 12,
    "row": 5,
    "line": 5,
    "group": 4,
    "crowd": 8,
    "bunch": 5,
    "handful": 3,
    "double": 2,
    "twin": 2,
    "triple": 3,
}

TIME_WORDS: dict[str, str] = {
    "night": "night",
    "nighttime": "night",
    "midnight": "night",
    "moonlit": "night",
    "moonlight": "night",
    "evening": "dusk",
    "dusk": "dusk",
    "twilight": "dusk",
    "dawn": "dawn",
    "sunrise": "dawn",
    "daybreak": "dawn",
    "sunset": "golden_hour",
    "golden hour": "golden_hour",
    "magic hour": "golden_hour",
    "noon": "day",
    "midday": "day",
    "day": "day",
    "daytime": "day",
    "afternoon": "day",
    "morning": "day",
    "daylight": "day",
    "sunny": "day",
}

WEATHER_WORDS: dict[str, str] = {
    "rain": "rain",
    "rainy": "rain",
    "raining": "rain",
    "drizzle": "rain",
    "storm": "rain",
    "stormy": "rain",
    "downpour": "rain",
    "wet": "rain",
    "thunderstorm": "rain",
    "snow": "snow",
    "snowy": "snow",
    "snowing": "snow",
    "blizzard": "snow",
    "snowfall": "snow",
    "fog": "fog",
    "foggy": "fog",
    "mist": "fog",
    "misty": "fog",
    "haze": "fog",
    "hazy": "fog",
    "smoky": "fog",
    "overcast": "overcast",
    "cloudy": "overcast",
    "gloomy": "overcast",
    "clear": "clear",
    "sunny": "clear",
}

STYLE_WORDS: dict[str, tuple[str, str]] = {
    "noir": ("film noir, high-contrast black and white", "tense, shadowy"),
    "cyberpunk": ("cyberpunk, neon-soaked", "electric, dystopian"),
    "anime": ("anime cel-shaded", "vivid"),
    "cartoon": ("stylized cartoon", "playful"),
    "pixar": ("stylized 3D animation", "warm, playful"),
    "watercolor": ("watercolor painting", "soft"),
    "documentary": ("handheld documentary", "naturalistic"),
    "vintage": ("vintage 35mm film, grain", "nostalgic"),
    "retro": ("retro 1980s film", "nostalgic"),
    "horror": ("horror film", "ominous, dread"),
    "creepy": ("horror film", "unsettling"),
    "fantasy": ("epic fantasy", "magical"),
    "scifi": ("science fiction", "futuristic"),
    "sci-fi": ("science fiction", "futuristic"),
    "futuristic": ("science fiction", "futuristic"),
    "minimalist": ("minimalist, clean", "calm"),
    "dreamy": ("soft-focus dreamlike", "dreamy"),
    "moody": ("cinematic photoreal", "moody"),
    "cozy": ("cinematic photoreal", "warm, cozy"),
    "epic": ("epic cinematic", "grand"),
    "photoreal": ("photoreal", ""),
    "realistic": ("photoreal", ""),
}

# camera phrase -> preset (longest phrases first when matching)
CAMERA_WORDS: dict[str, str] = {
    "orbit": "orbit",
    "orbits": "orbit",
    "orbiting": "orbit",
    "circle around": "orbit",
    "circles around": "orbit",
    "circling": "orbit",
    "360": "orbit",
    "turntable": "orbit",
    "revolve": "orbit",
    "go around": "orbit",
    "dolly in": "dolly_in",
    "dolly-in": "dolly_in",
    "push in": "dolly_in",
    "push-in": "dolly_in",
    "move in": "dolly_in",
    "move closer": "dolly_in",
    "approach": "dolly_in",
    "dolly out": "dolly_out",
    "dolly-out": "dolly_out",
    "pull back": "dolly_out",
    "pull out": "dolly_out",
    "pull-back": "dolly_out",
    "pullback": "dolly_out",
    "move away": "dolly_out",
    "reveal": "dolly_out",
    "pan": "pan",
    "pans": "pan",
    "panning": "pan",
    "tilt": "tilt",
    "tilts": "tilt",
    "tilting": "tilt",
    "truck": "truck",
    "trucking": "truck",
    "tracking": "truck",
    "track": "truck",
    "tracking shot": "truck",
    "sideways": "truck",
    "crane": "crane",
    "crane up": "crane",
    "jib": "crane",
    "boom up": "crane",
    "rise up": "crane",
    "rising": "crane",
    "flythrough": "flythrough",
    "fly through": "flythrough",
    "fly-through": "flythrough",
    "flyover": "flythrough",
    "fly over": "flythrough",
    "drone": "flythrough",
    "static": "static",
    "locked off": "static",
    "locked-off": "static",
    "still shot": "static",
    "tripod": "static",
    "fixed camera": "static",
}

TAG_RE_CACHE: dict[str, re.Pattern[str]] = {}


def extract_tag(text: str, tag: str) -> str | None:
    pat = TAG_RE_CACHE.get(tag)
    if pat is None:
        pat = re.compile(rf"<{tag}>(.*?)</{tag}>", re.DOTALL)
        TAG_RE_CACHE[tag] = pat
    m = pat.search(text)
    return html.unescape(m.group(1)).strip() if m else None


TOKEN_RE = re.compile(r"-?\d+(?:\.\d+)?|[a-zA-Zé]+(?:-[a-zA-Z]+)?|[,.;!?]")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def singular(word: str) -> str:
    if word in IRREGULAR_PLURALS:
        return IRREGULAR_PLURALS[word]
    if word in NOT_PLURAL or len(word) <= 3:
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "sses")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def is_plural(word: str) -> bool:
    return singular(word) != word and word not in SYNONYMS


def match_noun(tokens: list[str], i: int) -> tuple[str, str, int, bool] | None:
    """Longest noun phrase starting at tokens[i] -> (noun key, display name, n tokens, plural)."""
    for n in (3, 2, 1):
        if i + n > len(tokens):
            continue
        words = tokens[i : i + n]
        last = words[-1]
        for cand_last, plural in ((last, False), (singular(last), True)):
            phrase = " ".join([*words[:-1], cand_last])
            if phrase in SYNONYMS:
                key, name = SYNONYMS[phrase]
                if last in IRREGULAR_PLURALS:
                    plural = True
                return key, name, n, plural and cand_last != last
    return None


def match_phrase(tokens: list[str], i: int, table: dict[str, str]) -> tuple[str, int] | None:
    for n in (3, 2, 1):
        if i + n <= len(tokens):
            phrase = " ".join(tokens[i : i + n])
            if phrase in table:
                return table[phrase], n
    return None


def slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    if not s or not s[0].isalpha():
        s = "obj_" + s
    return s[:40]


def word_count(text: str) -> int:
    return len(text.split())
