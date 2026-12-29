"""Scene schema migrations (NFR-MNT-03, docs/05 §8 "Schema evolution").

`schema_version` is "MAJOR.MINOR". Rules:
- Minor versions only add optional fields, so an older minor of the current major is migrated by
  stamping the current version (identity otherwise).
- A newer minor of the current major, or any newer major, is rejected (this server cannot read it).
- An older major is migrated step by step through `MIGRATIONS[major]` (major -> major + 1).
  A missing step means the version is unknown and is rejected.
- A document without `schema_version` is treated as the current version.

Stored scenes are migrated on read: call `migrate_scene` before `SceneGraph.model_validate`.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Callable, Mapping
from typing import Any

from app.schemas.scene import SCHEMA_VERSION

Migration = Callable[[dict[str, Any]], dict[str, Any]]

# major -> function that turns a document of that major into one of major + 1 (any minor).
# v1.0 is the first schema, so the registry is empty; future majors register here, e.g.
# MIGRATIONS[1] = _v1_to_v2.
MIGRATIONS: dict[int, Migration] = {}

_VERSION_RE = re.compile(r"^(\d{1,4})\.(\d{1,4})$")


class MigrationError(ValueError):
    """The document's schema_version cannot be migrated to the current version."""


def parse_version(version: object) -> tuple[int, int]:
    if not isinstance(version, str) or not (m := _VERSION_RE.match(version)):
        raise MigrationError(f"invalid schema_version {version!r} (expected 'MAJOR.MINOR')")
    return int(m.group(1)), int(m.group(2))


def migrate_scene(
    data: dict[str, Any],
    *,
    target: str = SCHEMA_VERSION,
    registry: Mapping[int, Migration] | None = None,
) -> dict[str, Any]:
    """Return a deep copy of `data` migrated to `target` (default: the current schema version).

    Raises MigrationError for malformed, newer or unknown versions. Never mutates `data`.
    """
    if not isinstance(data, dict):
        raise MigrationError("scene must be a JSON object")
    steps = MIGRATIONS if registry is None else registry
    out = copy.deepcopy(data)
    t_major, t_minor = parse_version(target)
    major, minor = parse_version(out.get("schema_version", target))
    if (major, minor) > (t_major, t_minor):
        raise MigrationError(
            f"schema_version {major}.{minor} is newer than the supported version {t_major}.{t_minor}"
        )
    while major < t_major:
        step = steps.get(major)
        if step is None:
            raise MigrationError(f"no migration from schema major version {major} (unknown version)")
        out = step(out)
        if not isinstance(out, dict):
            raise MigrationError(f"migration from major {major} did not return an object")
        new_major, minor = parse_version(out.get("schema_version"))
        if new_major != major + 1:
            raise MigrationError(f"migration from major {major} produced major {new_major}")
        major = new_major
    # same major, older (or equal) minor: minor versions only add optional fields
    out["schema_version"] = target
    return out
