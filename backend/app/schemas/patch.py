"""Scene patch operations (docs/05 §9, ADR-003): ID-addressed, atomic."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.scene import ID_PATTERN, Preset

Target = Literal["object", "light", "shot"]


class _Op(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AddOp(_Op):
    op: Literal["add"] = "add"
    target: Target
    value: dict[str, Any]


class UpdateOp(_Op):
    op: Literal["update"] = "update"
    target: Target
    id: Annotated[str, Field(pattern=ID_PATTERN)]
    set: dict[str, Any] = Field(min_length=1)


class RemoveOp(_Op):
    op: Literal["remove"] = "remove"
    target: Target
    id: Annotated[str, Field(pattern=ID_PATTERN)]


class SetEnvironmentOp(_Op):
    op: Literal["set_environment"] = "set_environment"
    set: dict[str, Any] = Field(min_length=1)


class SetStyleOp(_Op):
    """Shallow merge into `style` (look, mood, notes, palette) — schema 1.1."""

    op: Literal["set_style"] = "set_style"
    set: dict[str, Any] = Field(min_length=1)


class ApplyPresetOp(_Op):
    op: Literal["apply_preset"] = "apply_preset"
    shot_id: Annotated[str, Field(pattern=ID_PATTERN)]
    preset: Preset
    preset_params: dict[str, float] | None = None


PatchOp = Annotated[
    AddOp | UpdateOp | RemoveOp | SetEnvironmentOp | SetStyleOp | ApplyPresetOp, Field(discriminator="op")
]


class ScenePatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_version: int | None = None
    ops: list[PatchOp] = Field(min_length=1, max_length=200)


class ChatEditResult(BaseModel):
    """What the LLM returns for a chat edit: ops plus a short message for the user."""

    model_config = ConfigDict(extra="forbid")
    ops: list[PatchOp] = Field(min_length=1, max_length=50)
    assistant_message: str = Field(default="", max_length=500)
