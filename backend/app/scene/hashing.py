"""Canonical JSON and content hashes (docs/05 §8).

canonical_json:
- keys sorted, no whitespace (separators "," and ":"), UTF-8 (non-ASCII kept as is);
- floats rounded to 4 decimals; -0.0 becomes 0; a float with an integral value is written as an
  integer (so `1.0` and `1` hash the same, matching JavaScript's JSON.stringify);
- NaN / infinity are rejected (ValueError);
- pydantic models are dumped with `model_dump(mode="json")` (all fields, defaults included).

Hashes are "sha256:<64 hex chars>" of the UTF-8 canonical JSON.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from app.scene.visibility import VISIBILITY_VERSION, visible_object_ids
from app.schemas.scene import SceneGraph

FLOAT_DECIMALS = 4


def _canon(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _canon(value.model_dump(mode="json"))
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("canonical_json: non-finite float")
        r = round(value, FLOAT_DECIMALS) + 0.0
        if r.is_integer() and abs(r) < 1e15:
            return int(r)
        return r
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError(f"canonical_json: non-string key {k!r}")
            out[k] = _canon(v)
        return out
    if isinstance(value, list | tuple):
        return [_canon(v) for v in value]
    raise TypeError(f"canonical_json: unsupported type {type(value).__name__}")


def canonical_json(obj: Any) -> str:
    """Sorted keys, no whitespace, floats rounded to 4 decimals."""
    return json.dumps(_canon(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def node_hash(node: BaseModel | Mapping[str, Any]) -> str:
    """sha256 of the node's canonical JSON."""
    return _sha(canonical_json(node))


def scene_hash(scene: SceneGraph) -> str:
    """Hash of the ordered node hashes plus environment and render (docs/05 §8).

    Title, prompt and style are not geometry and do not change the hash.
    """
    payload = {
        "schema_version": scene.schema_version,
        "environment": node_hash(scene.environment),
        "render": node_hash(scene.render),
        "objects": [node_hash(o) for o in scene.objects],
        "lights": [node_hash(lt) for lt in scene.lights],
        "shots": [node_hash(s) for s in scene.shots],
    }
    return _sha(canonical_json(payload))


HASH_VERSION = "sih-2"  # bumped in P6: frustum visibility (old pass/render caches no longer match)


def _settings_resolution(settings: Mapping[str, Any]) -> list[int] | None:
    res = settings.get("resolution")
    if isinstance(res, list | tuple) and len(res) == 2 and all(isinstance(v, int) and v > 0 for v in res):
        return [int(res[0]), int(res[1])]
    return None


def shot_input_hash(scene: SceneGraph, shot_id: str, settings: dict[str, Any], compiler_version: str) -> str:
    """Cache key for a shot's passes/renders (FR-VID-12).

    Objects count only when visible in the shot: not hidden and inside the view frustum of some
    sampled frame (`app.scene.visibility`; the aspect comes from `settings["resolution"]` when given).
    All lights count. Node hashes are sorted by id so list order does not matter. The shot's `name`
    and timeline `order` do not change what is rendered, so they are left out (reordering shots does
    not invalidate their passes or renders). Raises KeyError for an unknown shot.
    """
    shot = scene.shot(shot_id)
    if shot is None:
        raise KeyError(f"unknown shot '{shot_id}'")
    seen = set(visible_object_ids(scene, shot_id, _settings_resolution(settings)))
    payload = {
        "hash_version": HASH_VERSION,
        "visibility": VISIBILITY_VERSION,
        "shot": node_hash(shot.model_dump(mode="json", exclude={"name", "order"})),
        "environment": node_hash(scene.environment),
        "render": node_hash(scene.render),
        "objects": [node_hash(o) for o in sorted(scene.objects, key=lambda o: o.id) if o.id in seen],
        "lights": [node_hash(lt) for lt in sorted(scene.lights, key=lambda lt: lt.id)],
        "settings": _canon(settings),
        "compiler_version": compiler_version,
    }
    return _sha(canonical_json(payload))
