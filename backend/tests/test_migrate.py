"""Schema migrations (NFR-MNT-03)."""

from __future__ import annotations

from typing import Any

import pytest

from app.schemas.migrate import MIGRATIONS, MigrationError, migrate_scene, parse_version
from app.schemas.scene import SCHEMA_VERSION


def test_v1_identity_and_no_mutation() -> None:
    data: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "objects": [{"id": "a"}]}
    out = migrate_scene(data)
    assert out == data and out is not data
    assert migrate_scene({"schema_version": "1.0"})["schema_version"] == SCHEMA_VERSION == "1.1"
    out["objects"][0]["id"] = "b"
    assert data["objects"][0]["id"] == "a"
    assert MIGRATIONS == {}


def test_missing_version_is_current() -> None:
    assert migrate_scene({})["schema_version"] == SCHEMA_VERSION


@pytest.mark.parametrize("version", ["2.0", "1.2", "9.3"])
def test_newer_versions_rejected(version: str) -> None:
    with pytest.raises(MigrationError, match="newer"):
        migrate_scene({"schema_version": version})


@pytest.mark.parametrize("version", ["1", "v1.0", 1.0, None, "1.0.0"])
def test_malformed_versions_rejected(version: Any) -> None:
    with pytest.raises(MigrationError, match="invalid"):
        migrate_scene({"schema_version": version})


def test_non_dict_rejected() -> None:
    with pytest.raises(MigrationError):
        migrate_scene([])  # type: ignore[arg-type]


def test_parse_version() -> None:
    assert parse_version("12.3") == (12, 3)


def test_older_minor_stamped() -> None:
    assert migrate_scene({"schema_version": "1.0"}, target="1.2")["schema_version"] == "1.2"


def test_registry_chain_and_unknown_major() -> None:
    def v0_to_v1(d: dict[str, Any]) -> dict[str, Any]:
        d = dict(d)
        d["schema_version"] = "1.0"
        d["objects"] = d.pop("things")
        return d

    def v1_to_v2(d: dict[str, Any]) -> dict[str, Any]:
        return {**d, "schema_version": "2.0", "migrated": True}

    out = migrate_scene(
        {"schema_version": "0.4", "things": []}, target="2.0", registry={0: v0_to_v1, 1: v1_to_v2}
    )
    assert out == {"schema_version": "2.0", "objects": [], "migrated": True}
    with pytest.raises(MigrationError, match="unknown"):
        migrate_scene({"schema_version": "0.4"}, target="2.0", registry={1: v1_to_v2})


def test_bad_migration_step_detected() -> None:
    with pytest.raises(MigrationError, match="produced major"):
        migrate_scene({"schema_version": "0.1"}, registry={0: lambda d: {**d, "schema_version": "0.2"}})
    with pytest.raises(MigrationError, match="did not return"):
        migrate_scene({"schema_version": "0.1"}, registry={0: lambda d: []})  # type: ignore[return-value,dict-item]
