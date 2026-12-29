"""JSON Schema helpers for structured LLM output.

Pydantic emits a few keywords that are not plain JSON Schema (`discriminator`, an OpenAPI keyword)
or that some vendors reject. These helpers return cleaned deep copies; the source is never mutated.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from app.schemas.patch import ChatEditResult
from app.schemas.scene import scene_json_schema

# Not JSON Schema (OpenAPI); rejected by some vendors' structured output.
NON_STANDARD_KEYS: frozenset[str] = frozenset({"discriminator"})
# Gemini's responseJsonSchema supports a subset; drop what it does not document.
GEMINI_DROP_KEYS: frozenset[str] = frozenset(
    {"discriminator", "default", "pattern", "minLength", "maxLength", "exclusiveMinimum", "exclusiveMaximum"}
)


def strip_keys(schema: Any, drop: frozenset[str] = NON_STANDARD_KEYS, *, const_to_enum: bool = False) -> Any:
    """Recursively remove keywords in `drop` (only where they are schema keywords, not property names)."""

    def walk(node: Any, in_properties: bool) -> Any:
        if isinstance(node, dict):
            out: dict[str, Any] = {}
            for k, v in node.items():
                if not in_properties and k in drop:
                    continue
                if not in_properties and const_to_enum and k == "const":
                    out["enum"] = [v]
                    continue
                # children of "properties"/"$defs" are name -> schema maps
                out[k] = walk(v, in_properties=(not in_properties and k in ("properties", "$defs")))
            return out
        if isinstance(node, list):
            return [walk(x, False) for x in node]
        return node

    return walk(copy.deepcopy(schema), False)


def require_const_fields(schema: dict[str, Any]) -> dict[str, Any]:
    """Make discriminator-like fields (`const` with a default, e.g. `op`, `kind`) required."""
    out = copy.deepcopy(schema)
    for node in [out, *out.get("$defs", {}).values()]:
        props = node.get("properties")
        if not isinstance(props, dict):
            continue
        req = list(node.get("required", []))
        for pname, p in props.items():
            if isinstance(p, dict) and "const" in p and pname not in req:
                req.append(pname)
        if req:
            node["required"] = req
    return out


def planner_json_schema() -> dict[str, Any]:
    """Scene schema for generation: `scene_id`/`schema_version` optional, shot keyframes optional
    (the server regenerates them from the preset)."""
    s = require_const_fields(scene_json_schema())
    s["required"] = [r for r in s.get("required", []) if r not in ("scene_id", "schema_version")]
    shot = s["$defs"]["Shot"]
    shot["required"] = [r for r in shot.get("required", []) if r != "keyframes"]
    result: dict[str, Any] = strip_keys(s)
    return result


def editor_json_schema() -> dict[str, Any]:
    s = require_const_fields(ChatEditResult.model_json_schema())
    result: dict[str, Any] = strip_keys(s)
    return result


def schema_size(schema: dict[str, Any]) -> int:
    return len(json.dumps(schema, separators=(",", ":")))
