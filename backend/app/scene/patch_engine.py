"""Patch engine (docs/05 §9, ADR-003): ID-addressed scene patches, applied atomically.

Rules (in addition to docs/05 §9):
- `add`: `value` is validated as SceneObject / Light / Shot; its id must be new across all node
  types. A shot without `keyframes` gets preset keyframes (a missing `order` = max order + 1).
- `update`: shallow merge; unknown fields and id changes are rejected. When a shot's preset,
  focus_target, duration_s or preset_params change and the update carries no keyframes, keyframes are
  regenerated with `camera.preset_keyframes` (not for `custom`; for a custom shot whose duration
  changes the keyframe times are scaled).
- `remove`: removing an object removes lights attached to it, re-parents its children to the world
  (their world position is kept) and turns objects supported by it into grounded ones. A shot
  focused on it must be retargeted by the same patch. The last object / last shot cannot be removed.
- `set_environment`: shallow merge; `ground` and `sky` are merged as dicts.
- `set_style`: shallow merge into `style` (look, mood, notes, palette).
- `apply_preset`: sets preset (+ preset_params) and regenerates keyframes.
- Locked objects (FR-VAL-08): updating position / rotation_deg / dimensions / scale / parent_id or
  removing them raises PatchError("object_locked"). Setting `locked: false` (unlock) is allowed.
Keyframe regeneration is deferred to the end of the patch, so it frames the final object positions.
The whole patch works on a copy and is revalidated with `SceneGraph.model_validate`: all or nothing.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ValidationError

from app.scene import camera as cam
from app.scene import mathutil as mu
from app.schemas.patch import AddOp, ApplyPresetOp, PatchOp, RemoveOp, SetEnvironmentOp, SetStyleOp, UpdateOp
from app.schemas.scene import (
    Environment,
    Light,
    RenderSettings,
    SceneGraph,
    SceneObject,
    Shot,
    Style,
)

LOCKED_FIELDS = frozenset({"position", "rotation_deg", "dimensions", "scale", "parent_id"})
REGEN_FIELDS = ("preset", "focus_target", "duration_s", "preset_params")
_COLLECTION = {"object": "objects", "light": "lights", "shot": "shots"}
_MODEL: dict[str, type[BaseModel]] = {"object": SceneObject, "light": Light, "shot": Shot}


class PatchError(Exception):
    def __init__(self, code: str, message: str, details: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.code = code  # "invalid_patch" | "object_locked"
        self.message = message
        self.details = details or []


def error_path(loc: Sequence[int | str]) -> str:
    """pydantic `loc` -> JSON-path-like string, e.g. ('shots', 0, 'duration_s') -> 'shots[0].duration_s'."""
    out = ""
    for part in loc:
        if isinstance(part, int):
            out += f"[{part}]"
        else:
            out += f".{part}" if out else str(part)
    return out or "$"


def _details(exc: ValidationError, op_index: int | None, prefix: str = "") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for err in exc.errors(include_url=False):
        loc = (prefix, *err["loc"]) if prefix else tuple(err["loc"])
        path = error_path(loc)
        d: dict[str, Any] = {"path": path, "message": err["msg"]}
        if op_index is not None:
            d["op_index"] = op_index
        out.append(d)
    return out


def _invalid(message: str, op_index: int | None = None, **extra: Any) -> PatchError:
    d: dict[str, Any] = {"message": message, **extra}
    if op_index is not None:
        d["op_index"] = op_index
    return PatchError("invalid_patch", message, [d])


class _Work:
    """Mutable dict copy of the scene with id lookups."""

    def __init__(self, scene: SceneGraph) -> None:
        self.data: dict[str, Any] = copy.deepcopy(scene.model_dump(mode="python"))
        self.regen: set[str] = set()

    def items(self, target: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = self.data[_COLLECTION[target]]
        return items

    def find(self, target: str, node_id: str) -> dict[str, Any] | None:
        return next((n for n in self.items(target) if n["id"] == node_id), None)

    def all_ids(self) -> set[str]:
        return {n["id"] for t in _COLLECTION for n in self.items(t)}

    def graph(self) -> SceneGraph:
        """Unvalidated SceneGraph view (objects/env/render validated) for camera presets."""
        return SceneGraph.model_construct(
            objects=[SceneObject.model_validate(o) for o in self.items("object")],
            environment=Environment.model_validate(self.data["environment"]),
            render=RenderSettings.model_validate(self.data["render"]),
            lights=[],
            shots=[],
        )


def _validate_node(target: str, value: dict[str, Any], op_index: int) -> dict[str, Any]:
    try:
        model = _MODEL[target].model_validate(value)
    except ValidationError as exc:
        raise PatchError(
            "invalid_patch", f"invalid {target} in op {op_index}", _details(exc, op_index, "value")
        ) from exc
    dumped: dict[str, Any] = model.model_dump(mode="python")
    return dumped


def _placeholder_keyframes(duration: Any) -> list[dict[str, Any]]:
    d = duration if isinstance(duration, int | float) and not isinstance(duration, bool) else 0.0
    kf = {"position": [0.0, 1.6, 5.0], "look_at": [0.0, 1.0, 0.0]}
    return [{"t": 0.0, **kf}, {"t": float(d), **kf}]


def _op_add(w: _Work, op: AddOp, i: int) -> None:
    value = copy.deepcopy(op.value)
    node_id = value.get("id")
    if isinstance(node_id, str) and node_id in w.all_ids():
        raise _invalid(f"id '{node_id}' already exists", i, path="value.id")
    needs_keyframes = False
    if op.target == "shot":
        if "order" not in value:
            value["order"] = max((s["order"] for s in w.items("shot")), default=0) + 1
        if not value.get("keyframes"):
            needs_keyframes = True
            value["keyframes"] = _placeholder_keyframes(value.get("duration_s"))
    node = _validate_node(op.target, value, i)
    w.items(op.target).append(node)
    if needs_keyframes:
        w.regen.add(node["id"])


def _check_locked(obj: dict[str, Any], fields: set[str], i: int) -> None:
    if obj.get("locked") and fields & LOCKED_FIELDS:
        bad = sorted(fields & LOCKED_FIELDS)
        raise PatchError(
            "object_locked",
            f"object '{obj['id']}' is locked; cannot change {', '.join(bad)} (unlock it first)",
            [{"op_index": i, "id": obj["id"], "fields": bad, "message": "object is locked"}],
        )


def _op_update(w: _Work, op: UpdateOp, i: int) -> None:
    node = w.find(op.target, op.id)
    if node is None:
        raise _invalid(f"{op.target} '{op.id}' not found", i, path="id")
    model = _MODEL[op.target]
    unknown = sorted(set(op.set) - set(model.model_fields))
    if unknown:
        raise _invalid(f"unknown field(s) for {op.target}: {', '.join(unknown)}", i, path="set")
    fields = set(op.set)
    if "id" in fields:
        if op.set["id"] != op.id:
            raise _invalid("id cannot change", i, path="set.id")
        fields.discard("id")
    if op.target == "object":
        _check_locked(node, fields, i)
    merged = {**node, **{k: copy.deepcopy(v) for k, v in op.set.items() if k != "id"}}
    if op.target == "shot":
        changed = {f for f in REGEN_FIELDS if f in fields and op.set[f] != node.get(f)}
        if "keyframes" in fields:
            w.regen.discard(op.id)
        elif changed:
            if merged.get("preset") != "custom":
                w.regen.add(op.id)
                merged["keyframes"] = _placeholder_keyframes(merged.get("duration_s"))
            elif "duration_s" in changed:
                merged["keyframes"] = _scaled_keyframes(node, merged.get("duration_s"))
        if "duration_s" in changed and "object_motion" not in fields:
            merged["object_motion"] = _scaled_tracks(node, merged.get("duration_s"))
    new = _validate_node(op.target, merged, i)
    node.clear()
    node.update(new)


def _scaled_keyframes(shot: dict[str, Any], new_duration: Any) -> list[dict[str, Any]]:
    kfs = copy.deepcopy(shot["keyframes"])
    old = float(shot["duration_s"])
    if not isinstance(new_duration, int | float) or isinstance(new_duration, bool) or old <= 0:
        return list(kfs)
    k = float(new_duration) / old
    for kf in kfs:
        kf["t"] = round(kf["t"] * k, 6)
    kfs[0]["t"] = 0.0
    kfs[-1]["t"] = float(new_duration)
    return list(kfs)


def _scaled_tracks(shot: dict[str, Any], new_duration: Any) -> list[dict[str, Any]]:
    """Object motion follows a duration change: key times scale with the shot."""
    tracks = copy.deepcopy(shot.get("object_motion") or [])
    old = float(shot["duration_s"])
    if not isinstance(new_duration, int | float) or isinstance(new_duration, bool) or old <= 0:
        return list(tracks)
    k = float(new_duration) / old
    for tr in tracks:
        for kf in tr["keyframes"]:
            kf["t"] = min(round(kf["t"] * k, 6), float(new_duration))
    return list(tracks)


def _op_remove(w: _Work, op: RemoveOp, i: int) -> None:
    node = w.find(op.target, op.id)
    if node is None:
        raise _invalid(f"{op.target} '{op.id}' not found", i, path="id")
    if op.target == "object":
        if node.get("locked"):
            raise PatchError(
                "object_locked",
                f"object '{op.id}' is locked; unlock it before removing it",
                [{"op_index": i, "id": op.id, "message": "object is locked"}],
            )
        _detach_children(w, op.id)
        for o in w.items("object"):
            if o.get("supported_by") == op.id:
                o["supported_by"] = None
                o["support"] = "grounded"
        w.data["lights"] = [lt for lt in w.items("light") if lt.get("attached_to") != op.id]
        for shot in w.items("shot"):
            if shot.get("object_motion"):
                shot["object_motion"] = [tr for tr in shot["object_motion"] if tr["object_id"] != op.id]
    w.data[_COLLECTION[op.target]] = [n for n in w.items(op.target) if n["id"] != op.id]
    if op.target == "shot":
        w.regen.discard(op.id)


def _detach_children(w: _Work, parent_id: str) -> None:
    """Children of a removed object move up to the removed object's parent (or the world).

    Position is exact (parent_local · child_position). Rotation: yaws are summed when both
    rotations are pure yaw, else the child's local rotation is kept. Scale is multiplied.
    """
    parent = w.find("object", parent_id)
    assert parent is not None
    p_local = mu.compose_trs(parent["position"], parent["rotation_deg"], parent["scale"])
    pr = parent["rotation_deg"]
    for child in w.items("object"):
        if child.get("parent_id") != parent_id:
            continue
        child["position"] = list(mu.transform_point(p_local, mu.v3(child["position"])))
        cr = child["rotation_deg"]
        if pr[0] == pr[2] == 0 and cr[0] == cr[2] == 0:
            child["rotation_deg"] = [0.0, float(pr[1] + cr[1]), 0.0]
        child["scale"] = [float(a * b) for a, b in zip(child["scale"], parent["scale"], strict=True)]
        child["parent_id"] = parent.get("parent_id")


def _op_set_environment(w: _Work, op: SetEnvironmentOp, i: int) -> None:
    env = copy.deepcopy(w.data["environment"])
    for key, value in op.set.items():
        if key in ("ground", "sky") and isinstance(value, dict) and isinstance(env.get(key), dict):
            env[key] = {**env[key], **copy.deepcopy(value)}
        else:
            env[key] = copy.deepcopy(value)
    try:
        w.data["environment"] = Environment.model_validate(env).model_dump(mode="python")
    except ValidationError as exc:
        raise PatchError("invalid_patch", f"invalid environment in op {i}", _details(exc, i, "set")) from exc


def _op_set_style(w: _Work, op: SetStyleOp, i: int) -> None:
    style = {**copy.deepcopy(w.data["style"]), **copy.deepcopy(op.set)}
    try:
        w.data["style"] = Style.model_validate(style).model_dump(mode="python")
    except ValidationError as exc:
        raise PatchError("invalid_patch", f"invalid style in op {i}", _details(exc, i, "set")) from exc


def _op_apply_preset(w: _Work, op: ApplyPresetOp, i: int) -> None:
    shot = w.find("shot", op.shot_id)
    if shot is None:
        raise _invalid(f"shot '{op.shot_id}' not found", i, path="shot_id")
    shot["preset"] = op.preset
    shot["preset_params"] = dict(op.preset_params) if op.preset_params is not None else None
    w.regen.add(op.shot_id)


def _regenerate(w: _Work) -> None:
    if not w.regen:
        return
    graph = w.graph()
    for shot in w.items("shot"):
        if shot["id"] not in w.regen:
            continue
        try:
            kfs = cam.preset_keyframes(
                graph,
                shot["preset"],
                shot["focus_target"],
                float(shot["duration_s"]),
                shot.get("preset_params"),
                motion_shot=graph.shot(shot["id"]),
            )
        except (ValueError, ValidationError) as exc:
            raise _invalid(f"cannot generate keyframes for shot '{shot['id']}': {exc}") from exc
        shot["keyframes"] = [k.model_dump(mode="python") for k in kfs]


def _final_checks(w: _Work) -> None:
    objects = w.items("object")
    if not objects:
        raise _invalid("a scene needs at least one object; the patch removes the last one")
    if not w.items("shot"):
        raise _invalid("a scene needs at least one shot; the patch removes the last one")
    obj_ids = {o["id"] for o in objects}
    for shot in w.items("shot"):
        if shot["focus_target"] not in obj_ids:
            raise _invalid(
                f"shot '{shot['id']}' focuses on '{shot['focus_target']}', which does not exist; "
                "retarget the shot in the same patch",
                path=f"shots.{shot['id']}.focus_target",
            )


def apply_patch(scene: SceneGraph, ops: Sequence[PatchOp]) -> SceneGraph:
    """Apply ops atomically (all or none). Does NOT run the validator. Raises PatchError."""
    w = _Work(scene)
    for i, op in enumerate(ops):
        if isinstance(op, AddOp):
            _op_add(w, op, i)
        elif isinstance(op, UpdateOp):
            _op_update(w, op, i)
        elif isinstance(op, RemoveOp):
            _op_remove(w, op, i)
        elif isinstance(op, SetEnvironmentOp):
            _op_set_environment(w, op, i)
        elif isinstance(op, SetStyleOp):
            _op_set_style(w, op, i)
        elif isinstance(op, ApplyPresetOp):
            _op_apply_preset(w, op, i)
        else:  # pragma: no cover - PatchOp is a closed union
            raise _invalid(f"unsupported op {op!r}", i)
    _final_checks(w)
    _regenerate(w)
    try:
        return SceneGraph.model_validate(w.data)
    except ValidationError as exc:
        raise PatchError("invalid_patch", "patched scene is invalid", _details(exc, None)) from exc
