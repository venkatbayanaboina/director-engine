"""Asset library (FR-AST-02/03/04): index, GLB files, best_match, CI metadata check."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import ModuleType

import pytest

from app.assets import library as lib
from app.schemas.categories import dimension_range, is_known

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / "assets_library"


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


check_assets = _load("de_check_assets", ROOT / "scripts" / "check_assets.py")
build_library = _load("de_build_library", LIB / "build_library.py")


@pytest.fixture(scope="module")
def library() -> lib.AssetLibrary:
    return lib.AssetLibrary(LIB)


def test_library_size_and_metadata(library: lib.AssetLibrary) -> None:
    items = library.items
    assert len(items) >= 100
    assert len({it.category for it in items}) >= 20
    total = sum((LIB / it.glb_path).stat().st_size for it in items)
    assert total < 5 * 1024 * 1024
    for it in items:
        assert it.license == "CC0-1.0" and it.author and it.source_url and it.checked_on
        assert is_known(it.category), it.asset_id
        assert it.tags and it.content_hash.startswith("sha256:")


def test_glb_files_match_index(library: lib.AssetLibrary) -> None:
    from tools.glb_writer import (
        glb_bounds,
        read_glb,
    )  # importable: build_library put assets_library on sys.path

    for it in library.items:
        data = (LIB / it.glb_path).read_bytes()
        assert "sha256:" + hashlib.sha256(data).hexdigest() == it.content_hash
        doc, _ = read_glb(data)
        assert doc["asset"]["version"] == "2.0"
        assert doc["asset"]["extras"]["license"] == "CC0-1.0"
        lo, hi = glb_bounds(data)
        size = [h - lo_ for lo_, h in zip(lo, hi, strict=True)]
        assert size == pytest.approx(it.dimensions, abs=2e-3), it.asset_id
        assert [(a + b) / 2 for a, b in zip(lo, hi, strict=True)] == pytest.approx([0, 0, 0], abs=2e-3)


def test_dimensions_plausible_for_category(library: lib.AssetLibrary) -> None:
    for it in library.items:
        lo, hi = dimension_range(it.category)
        assert all(lo[k] - 1e-6 <= it.dimensions[k] <= hi[k] + 1e-6 for k in range(3)), it.asset_id


def test_build_is_deterministic() -> None:
    d = next(i for i in build_library.ITEMS if i.asset_id == "lib_car_sedan")
    a, dims_a = build_library.build_item(d)
    b, dims_b = build_library.build_item(d)
    assert a == b and dims_a == dims_b
    assert build_library.main(["--check"]) == 0


def test_search_get_glb_path(library: lib.AssetLibrary) -> None:
    cars = library.search(category="vehicle.car")
    assert len(cars) >= 5 and all(c.category == "vehicle.car" for c in cars)
    assert [i.asset_id for i in library.search(q="taxi")] == ["lib_car_taxi"]
    assert library.get("lib_car_taxi") is not None and library.get("nope") is None
    p = library.glb_path("lib_car_taxi")
    assert p.is_file() and p.suffix == ".glb"
    with pytest.raises(KeyError):
        library.glb_path("nope")
    attr = library.get("lib_car_taxi")
    assert attr is not None and attr.attribution()["license"] == "CC0-1.0"


@pytest.mark.parametrize(
    ("category", "name", "expected"),
    [
        ("vehicle.car", "yellow taxi", "lib_car_taxi"),
        ("vehicle.car", "dark sedan", "lib_car_sedan"),
        ("vehicle.car", "vehicle", "lib_car_sedan"),  # no token match -> category default (first variant)
        ("prop.tree", "pine", "lib_tree_pine"),  # equivalent category
        ("nature.tree", "palm tree", "lib_tree_palm"),
        ("furniture.chair", "office chair", "lib_chair_office"),
        ("character.person", "woman waiting", "lib_person_woman"),
        ("misc.other", "fire hydrant", "lib_misc_hydrant"),
        ("misc.other", "wooden crate", "lib_box_crate"),
        ("misc.other", "spaceship", None),
        ("structure.building", "warehouse", None),
    ],
)
def test_best_match(library: lib.AssetLibrary, category: str, name: str, expected: str | None) -> None:
    m = library.best_match(category, name)
    assert (m.asset_id if m else None) == expected


def test_module_level_api_uses_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DE_ASSETS_LIBRARY", str(LIB))
    assert lib.get("lib_car_sedan") is not None
    match = lib.best_match("vehicle.bus", "school bus")
    assert match is not None and match.asset_id == "lib_bus_school"
    assert lib.glb_path("lib_bus_school").is_file()
    assert lib.search(category="vehicle.bus")


def _copy_lib(tmp_path: Path) -> Path:
    dst = tmp_path / "lib"
    (dst / "glb").mkdir(parents=True)
    index = json.loads((LIB / "index.json").read_text())
    index["items"] = index["items"][:3]
    for it in index["items"]:
        shutil.copy(LIB / it["glb_path"], dst / it["glb_path"])
    (dst / "index.json").write_text(json.dumps(index))
    return dst


def test_check_assets_passes_on_real_library() -> None:
    errors, _, stats = check_assets.check(LIB, ROOT / "licenses" / "allowlist.json")
    assert errors == [] and stats["items"] >= 100


@pytest.mark.parametrize(
    "defect", ["missing_license", "bad_license", "hash", "orphan", "missing_file", "no_checked_on"]
)
def test_check_assets_fails(tmp_path: Path, defect: str) -> None:
    root = _copy_lib(tmp_path)
    allow = ROOT / "licenses" / "allowlist.json"
    assert check_assets.check(root, allow)[0] == []
    index = json.loads((root / "index.json").read_text())
    first = index["items"][0]
    if defect == "missing_license":
        first["license"] = ""
    elif defect == "bad_license":
        first["license"] = "CC-BY-NC-4.0"
    elif defect == "no_checked_on":
        del first["checked_on"]
    elif defect == "hash":
        (root / first["glb_path"]).write_bytes((root / first["glb_path"]).read_bytes() + b"\0\0\0\0")
    elif defect == "orphan":
        shutil.copy(root / first["glb_path"], root / "glb" / "stray.glb")
    elif defect == "missing_file":
        (root / first["glb_path"]).unlink()
    (root / "index.json").write_text(json.dumps(index))
    errors, _, _ = check_assets.check(root, allow)
    assert errors, defect
    assert check_assets.main(["--root", str(root)]) == 1
