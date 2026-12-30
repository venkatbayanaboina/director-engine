"""Scene graph schema v1 (docs/05-scene-graph-spec.md).

These Pydantic models ARE the spec's implementation. JSON Schema (for the LLM and for the
generated TypeScript types) is exported from them by `scripts/export_schema.py`.
Conventions: right-handed, +Y up, meters, degrees, seconds, sRGB hex colors.
"""

from __future__ import annotations

import itertools
from typing import Annotated, Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION: Final = "1.1"  # 1.1: style.palette, emissive, layer (backdrop), scatter groups, object_motion

ID_PATTERN = r"^[a-z][a-z0-9_]{1,47}$"
HEX_PATTERN = r"^#[0-9a-fA-F]{6}$"

NodeId = Annotated[str, Field(pattern=ID_PATTERN)]
HexColor = Annotated[str, Field(pattern=HEX_PATTERN)]
Vec3 = Annotated[list[float], Field(min_length=3, max_length=3)]
Vec2 = Annotated[list[float], Field(min_length=2, max_length=2)]
# up to 1e10 m: backdrop objects (planets, a sun disc of 1.4e9 m) may be huge; scene-layer objects larger than
# SCENE_MAX_DIM_M are moved to the backdrop layer by the validator
Dim3 = Annotated[list[Annotated[float, Field(ge=0.01, le=1e10)]], Field(min_length=3, max_length=3)]
Scale3 = Annotated[list[Annotated[float, Field(gt=0, le=100)]], Field(min_length=3, max_length=3)]

Shape = Literal["box", "plane", "cylinder", "sphere", "cone", "room_shell", "stairs"]
Support = Literal["grounded", "on_object", "hanging", "flying"]
TimeOfDay = Literal["dawn", "day", "golden_hour", "dusk", "night"]
Weather = Literal["clear", "overcast", "rain", "snow", "fog"]
LightType = Literal["sun", "point", "spot", "area"]
Preset = Literal[
    "static", "orbit", "dolly_in", "dolly_out", "pan", "tilt", "truck", "crane", "flythrough", "custom"
]
Interp = Literal["linear", "ease_in_out"]
Layer = Literal["scene", "backdrop"]
ScatterRegion = Literal["box", "ring", "shell"]

MAX_OBJECTS = 500  # object entries; a scatter group counts once
MAX_LIGHTS = 64
MAX_SHOTS = 48
MAX_MOVING_OBJECTS = 64  # object tracks in one shot
MAX_SCATTER_COUNT = 5000  # instances in one group
MAX_INSTANCES = 20000  # scatter instances in the whole scene
SCENE_MAX_DIM_M = 2000.0  # largest scene-layer object; larger ones belong on the backdrop layer
MAX_BOUNDS_M = 10000.0
MIN_SHOT_DURATION_S = 2.0
MAX_SHOT_DURATION_S = 60.0  # longer than a video model's clip: rendered as chained segments (Q5)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=False)


# ---------------------------------------------------------------- style / environment / render
class Style(_Strict):
    look: str = Field(default="cinematic photoreal", max_length=200)
    mood: str = Field(default="", max_length=200)
    notes: str = Field(default="", max_length=1000)
    # colour palette for the whole scene, e.g. "teal and orange, magenta nebula" (prompt conditioning)
    palette: str = Field(default="", max_length=200)


GroundSize = Annotated[
    list[Annotated[float, Field(gt=0, le=2 * MAX_BOUNDS_M)]], Field(min_length=2, max_length=2)
]
Bounds3 = Annotated[list[Annotated[float, Field(gt=0, le=MAX_BOUNDS_M)]], Field(min_length=3, max_length=3)]


class Ground(_Strict):
    kind: Literal["plane", "none"] = "plane"
    size: Annotated[
        list[Annotated[float, Field(gt=0, le=2 * MAX_BOUNDS_M)]], Field(min_length=2, max_length=2)
    ] = Field(default_factory=lambda: [50.0, 50.0])
    color: HexColor = "#808080"
    material_hint: str = Field(default="", max_length=200)


class Sky(_Strict):
    kind: Literal["color", "gradient"] = "gradient"
    top: HexColor = "#87a9d6"
    bottom: HexColor = "#dfe8f2"


class Environment(_Strict):
    floor_y: float = 0.0
    ground: Ground = Field(default_factory=Ground)
    sky: Sky = Field(default_factory=Sky)
    time_of_day: TimeOfDay = "day"
    weather: Weather = "clear"
    bounds: Annotated[
        list[Annotated[float, Field(gt=0, le=MAX_BOUNDS_M)]], Field(min_length=3, max_length=3)
    ] = Field(default_factory=lambda: [100.0, 100.0, 100.0])


class RenderSettings(_Strict):
    fps: int = Field(default=24, ge=8, le=60)
    resolution: Annotated[list[Annotated[int, Field(ge=64, le=4096)]], Field(min_length=2, max_length=2)] = (
        Field(default_factory=lambda: [1280, 720])
    )


# ---------------------------------------------------------------- objects
class PrimitiveAsset(_Strict):
    kind: Literal["primitive"] = "primitive"
    shape: Shape


class RefAsset(_Strict):
    kind: Literal["library", "generated", "upload"]
    asset_id: str = Field(min_length=1, max_length=128)


Asset = Annotated[PrimitiveAsset | RefAsset, Field(discriminator="kind")]


class References(_Strict):
    image_ids: list[str] = Field(default_factory=list, max_length=8)


class Scatter(_Strict):
    """A group of `count` copies of the object (asteroids, a crowd, a forest), one scene-graph entry.

    Instances are placed deterministically from `seed` (app/scene/scatter.py, mirrored in the frontend)
    inside a region centred on the object's position, in the object's local frame (so the object's
    rotation and scale apply to the whole group). `region_size` is the region's full extent [x, y, z]:
    box = a box; ring = a flat elliptical ring (y = thickness), hole = `inner_ratio` of the radius;
    shell = an ellipsoid shell, hole = `inner_ratio`. A grounded group keeps every instance on the
    ground (no vertical spread, yaw-only rotation jitter). Each instance is `dimensions` big times
    1 ± `scale_jitter`.
    """

    count: int = Field(ge=1, le=MAX_SCATTER_COUNT)
    region: ScatterRegion = "box"
    region_size: Annotated[list[Annotated[float, Field(ge=0, le=1e10)]], Field(min_length=3, max_length=3)]
    inner_ratio: float = Field(default=0.0, ge=0, le=0.95)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    scale_jitter: float = Field(default=0.0, ge=0, le=0.9)
    rotation_jitter_deg: float = Field(default=0.0, ge=0, le=180)


class SceneObject(_Strict):
    id: NodeId
    name: str = Field(min_length=1, max_length=120)
    category: str = Field(min_length=1, max_length=64)
    asset: Asset
    shape_params: dict[str, Any] | None = None
    position: Vec3
    rotation_deg: Vec3 = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    dimensions: Dim3
    scale: Scale3 = Field(default_factory=lambda: [1.0, 1.0, 1.0])
    color: HexColor | None = None
    material_hint: str = Field(default="", max_length=200)
    # glowing surface (windows, engines, screens, a star): emission in the clay preview, "glowing" in prompts
    emissive: bool = False
    emission_strength: float = Field(default=1.0, ge=0, le=100)
    # backdrop: far scenery (planet, moon, skyline, sun disc) drawn behind the scene at its on-screen size;
    # not clamped to the bounds, no collisions (docs/05 §3)
    layer: Layer = "scene"
    scatter: Scatter | None = None
    support: Support = "grounded"
    supported_by: NodeId | None = None
    parent_id: NodeId | None = None
    solid: bool = True
    locked: bool = False
    visible: bool = True
    tags: list[str] = Field(default_factory=list, max_length=32)
    references: References | None = None

    @model_validator(mode="after")
    def _support_rules(self) -> SceneObject:
        if self.support == "on_object" and not self.supported_by:
            raise ValueError("support 'on_object' requires 'supported_by'")
        if self.supported_by == self.id or self.parent_id == self.id:
            raise ValueError("an object cannot support or parent itself")
        return self


# ---------------------------------------------------------------- lights
class Light(_Strict):
    id: NodeId
    type: LightType
    color: HexColor = "#ffffff"
    intensity: float = Field(ge=0, le=10000)
    position: Vec3 | None = None
    direction: Vec3 | None = None
    size: Vec2 | None = None
    spot_angle_deg: float | None = Field(default=None, ge=1, le=179)
    cast_shadows: bool = True
    attached_to: NodeId | None = None

    @model_validator(mode="after")
    def _type_rules(self) -> Light:
        if self.type in ("point", "spot", "area") and self.position is None:
            raise ValueError(f"{self.type} light requires 'position'")
        if self.type in ("sun", "spot") and self.direction is None:
            raise ValueError(f"{self.type} light requires 'direction'")
        if self.direction is not None and sum(c * c for c in self.direction) < 1e-12:
            raise ValueError("'direction' must be non-zero")
        if self.type == "area" and self.size is None:
            self.size = [1.0, 1.0]
        if self.type == "spot" and self.spot_angle_deg is None:
            self.spot_angle_deg = 45.0
        return self


# ---------------------------------------------------------------- shots
class CameraKeyframe(_Strict):
    t: float = Field(ge=0)
    position: Vec3
    look_at: Vec3
    focal_length_mm: float = Field(default=35.0, ge=10, le=300)
    roll_deg: float = Field(default=0.0, ge=-180, le=180)
    interp: Interp = "ease_in_out"

    @model_validator(mode="after")
    def _look_at_differs(self) -> CameraKeyframe:
        d = [a - b for a, b in zip(self.look_at, self.position, strict=True)]
        if sum(c * c for c in d) < 1e-8:
            raise ValueError("look_at must differ from position")
        return self


class ObjectKeyframe(_Strict):
    """A moving object's local transform at shot time t (same space as the object's own position)."""

    t: float = Field(ge=0)
    position: Vec3
    rotation_deg: Vec3 | None = None  # None: the object's own rotation; angles are lerped (0 -> 360 = a turn)
    scale: Scale3 | None = None  # None: the object's own scale
    interp: Interp = "ease_in_out"


class ObjectTrack(_Strict):
    """Motion of one object (and its children, and lights attached to it) during a shot."""

    object_id: NodeId
    keyframes: list[ObjectKeyframe] = Field(min_length=1, max_length=64)


class Shot(_Strict):
    id: NodeId
    name: str = Field(default="", max_length=120)
    order: int = Field(ge=0, le=1000)
    duration_s: float = Field(ge=MIN_SHOT_DURATION_S, le=MAX_SHOT_DURATION_S)
    preset: Preset
    preset_params: dict[str, float] | None = None
    focus_target: NodeId
    keyframes: list[CameraKeyframe] = Field(min_length=2, max_length=64)
    shot_prompt: str = Field(default="", max_length=1000)
    # moving objects (schema 1.1): before the first / after the last key an object holds that key
    object_motion: list[ObjectTrack] = Field(default_factory=list, max_length=MAX_MOVING_OBJECTS)

    @model_validator(mode="after")
    def _keyframe_times(self) -> Shot:
        ts = [k.t for k in self.keyframes]
        if any(b < a for a, b in itertools.pairwise(ts)):
            raise ValueError("keyframes must be sorted by t")
        if abs(ts[0]) > 1e-6:
            raise ValueError("first keyframe must have t = 0")
        if abs(ts[-1] - self.duration_s) > 1e-6:
            raise ValueError("last keyframe must have t = duration_s")
        seen: set[str] = set()
        for tr in self.object_motion:
            if tr.object_id in seen:
                raise ValueError(f"object_motion: '{tr.object_id}' has more than one track")
            seen.add(tr.object_id)
            ots = [k.t for k in tr.keyframes]
            if any(b < a for a, b in itertools.pairwise(ots)):
                raise ValueError(f"object_motion '{tr.object_id}': keyframes must be sorted by t")
            if ots[-1] > self.duration_s + 1e-6:
                raise ValueError(f"object_motion '{tr.object_id}': keyframe t is past duration_s")
        return self

    def track(self, object_id: str) -> ObjectTrack | None:
        return next((tr for tr in self.object_motion if tr.object_id == object_id), None)


# ---------------------------------------------------------------- scene
class SceneGraph(_Strict):
    schema_version: Literal["1.0", "1.1"] = SCHEMA_VERSION
    scene_id: str = Field(default="scn_draft", max_length=64)
    title: str = Field(default="Untitled scene", max_length=200)
    prompt: str = Field(default="", max_length=2000)
    style: Style = Field(default_factory=Style)
    environment: Environment = Field(default_factory=Environment)
    render: RenderSettings = Field(default_factory=RenderSettings)
    objects: list[SceneObject] = Field(min_length=1, max_length=MAX_OBJECTS)
    lights: list[Light] = Field(default_factory=list, max_length=MAX_LIGHTS)
    shots: list[Shot] = Field(min_length=1, max_length=MAX_SHOTS)

    @model_validator(mode="after")
    def _references(self) -> SceneGraph:
        seen: set[str] = set()
        for node_id in (
            [o.id for o in self.objects] + [lt.id for lt in self.lights] + [s.id for s in self.shots]
        ):
            if node_id in seen:
                raise ValueError(f"duplicate id '{node_id}'")
            seen.add(node_id)
        instances = sum(o.scatter.count for o in self.objects if o.scatter is not None)
        if instances > MAX_INSTANCES:
            raise ValueError(f"too many scatter instances: {instances} > {MAX_INSTANCES}")
        obj_ids = {o.id for o in self.objects}
        for o in self.objects:
            if o.supported_by and o.supported_by not in obj_ids:
                raise ValueError(f"object '{o.id}': supported_by '{o.supported_by}' does not exist")
            if o.parent_id and o.parent_id not in obj_ids:
                raise ValueError(f"object '{o.id}': parent_id '{o.parent_id}' does not exist")
        for lt in self.lights:
            if lt.attached_to and lt.attached_to not in obj_ids:
                raise ValueError(f"light '{lt.id}': attached_to '{lt.attached_to}' does not exist")
        for s in self.shots:
            if s.focus_target not in obj_ids:
                raise ValueError(f"shot '{s.id}': focus_target '{s.focus_target}' does not exist")
            for tr in s.object_motion:
                if tr.object_id not in obj_ids:
                    raise ValueError(f"shot '{s.id}': object_motion '{tr.object_id}' does not exist")
        # parent cycles
        parents = {o.id: o.parent_id for o in self.objects}
        for start in parents:
            cur: str | None = start
            hops = 0
            while cur is not None:
                cur = parents.get(cur)
                hops += 1
                if cur == start or hops > len(parents):
                    raise ValueError(f"parent cycle involving '{start}'")
        return self

    # convenience lookups (not part of the JSON)
    def object(self, node_id: str) -> SceneObject | None:
        return next((o for o in self.objects if o.id == node_id), None)

    def light(self, node_id: str) -> Light | None:
        return next((lt for lt in self.lights if lt.id == node_id), None)

    def shot(self, node_id: str) -> Shot | None:
        return next((s for s in self.shots if s.id == node_id), None)


def scene_json_schema() -> dict[str, Any]:
    """JSON Schema of the scene graph (source for TS types and LLM structured output)."""
    return SceneGraph.model_json_schema()
