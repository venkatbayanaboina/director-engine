"""Scene graph schema v1 (docs/05-scene-graph-spec.md).

These Pydantic models ARE the spec's implementation. JSON Schema (for the LLM and for the
generated TypeScript types) is exported from them by `scripts/export_schema.py`.
Conventions: right-handed, +Y up, meters, degrees, seconds, sRGB hex colors.
"""

from __future__ import annotations

import itertools
from typing import Annotated, Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION: Final = "1.0"

ID_PATTERN = r"^[a-z][a-z0-9_]{1,47}$"
HEX_PATTERN = r"^#[0-9a-fA-F]{6}$"

NodeId = Annotated[str, Field(pattern=ID_PATTERN)]
HexColor = Annotated[str, Field(pattern=HEX_PATTERN)]
Vec3 = Annotated[list[float], Field(min_length=3, max_length=3)]
Vec2 = Annotated[list[float], Field(min_length=2, max_length=2)]
Dim3 = Annotated[list[Annotated[float, Field(ge=0.01, le=200)]], Field(min_length=3, max_length=3)]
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

MAX_OBJECTS = 200
MAX_LIGHTS = 16
MAX_SHOTS = 12


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=False)


# ---------------------------------------------------------------- style / environment / render
class Style(_Strict):
    look: str = Field(default="cinematic photoreal", max_length=200)
    mood: str = Field(default="", max_length=200)
    notes: str = Field(default="", max_length=1000)


class Ground(_Strict):
    kind: Literal["plane", "none"] = "plane"
    size: Annotated[list[Annotated[float, Field(gt=0, le=400)]], Field(min_length=2, max_length=2)] = Field(
        default_factory=lambda: [50.0, 50.0]
    )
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
    bounds: Annotated[list[Annotated[float, Field(gt=0, le=1000)]], Field(min_length=3, max_length=3)] = (
        Field(default_factory=lambda: [100.0, 100.0, 100.0])
    )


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


class Shot(_Strict):
    id: NodeId
    name: str = Field(default="", max_length=120)
    order: int = Field(ge=0, le=1000)
    duration_s: float = Field(ge=2, le=10)
    preset: Preset
    preset_params: dict[str, float] | None = None
    focus_target: NodeId
    keyframes: list[CameraKeyframe] = Field(min_length=2, max_length=64)
    shot_prompt: str = Field(default="", max_length=1000)

    @model_validator(mode="after")
    def _keyframe_times(self) -> Shot:
        ts = [k.t for k in self.keyframes]
        if any(b < a for a, b in itertools.pairwise(ts)):
            raise ValueError("keyframes must be sorted by t")
        if abs(ts[0]) > 1e-6:
            raise ValueError("first keyframe must have t = 0")
        if abs(ts[-1] - self.duration_s) > 1e-6:
            raise ValueError("last keyframe must have t = duration_s")
        return self


# ---------------------------------------------------------------- scene
class SceneGraph(_Strict):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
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
