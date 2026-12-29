"""License scanner (FR-PLT-10): expression parsing, policy, JS collection, self-test. No network."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ls = _load("de_license_scan", ROOT / "scripts" / "license_scan.py")


@pytest.fixture(scope="module")
def policy() -> object:
    return ls.Policy.load()


@pytest.mark.parametrize(
    ("expr", "status"),
    [
        ("MIT", "approved"),
        ("MIT License", "approved"),
        ("MIT; MIT License", "approved"),
        ("Apache Software License; MIT License", "approved"),
        ("BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0", "approved"),
        ("Apache-2.0 OR BSD-2-Clause", "approved"),
        ("(MIT OR GPL-3.0-only)", "approved"),
        ("MIT AND GPL-3.0-only", "unknown"),
        ("Apache-2.0 WITH LLVM-exception", "approved"),
        ("Mozilla Public License 2.0 (MPL 2.0)", "conditional"),
        ("LGPL-2.1-or-later", "conditional"),
        ("MIT-CMU", "approved"),
        ("CC-BY-NC-4.0", "denied"),
        ("CC-BY-NC-SA-4.0", "denied"),
        ("AGPL-3.0-only", "denied"),
        ("GNU Affero General Public License v3", "denied"),
        ("SSPL-1.0", "denied"),
        ("BUSL-1.1", "denied"),
        ("Qwen Research License", "denied"),
        ("Non-Commercial Use Only", "denied"),
        ("MIT OR CC-BY-NC-4.0", "approved"),
        ("CC-BY-4.0", "unknown"),  # asset-only license on a code dependency
        ("UNKNOWN", "unknown"),
        ("", "unknown"),
        ("SEE LICENSE IN LICENSE.md", "unknown"),
        ("WTFPL", "unknown"),
    ],
)
def test_classify_expression(policy: object, expr: str, status: str) -> None:
    assert ls.classify_expression(expr, policy)[0] == status


def test_evaluate_exceptions_own_and_stale(policy: object) -> None:
    deps = [
        ls.Dep("npm", "webgl-constants", "1.1.1", ""),  # excepted (missing license)
        ls.Dep("npm", "webgl-constants", "9.9.9", ""),  # exception pinned to 1.1.1 -> unknown
        ls.Dep("npm", "caniuse-lite", "1.0.1", "CC-BY-4.0"),  # excepted, any version
        ls.Dep("npm", "caniuse-lite", "1.0.2", "CC-BY-NC-4.0"),  # license changed -> stale exception
        ls.Dep("pypi", "director-engine", "0.1.0", "UNKNOWN"),  # own package
        ls.Dep("pypi", "numpy", "2.0", "BSD-3-Clause"),
    ]
    got = {(v.dep.name, v.dep.version): v for v in ls.evaluate(deps, policy)}
    assert got[("webgl-constants", "1.1.1")].status == "excepted"
    assert got[("webgl-constants", "9.9.9")].status == "unknown"
    assert got[("caniuse-lite", "1.0.1")].status == "excepted"
    assert got[("caniuse-lite", "1.0.2")].status == "unknown"
    assert "stale exception" in got[("caniuse-lite", "1.0.2")].detail
    assert got[("director-engine", "0.1.0")].status == "own"
    assert got[("numpy", "2.0")].status == "approved"
    ok, text = ls.summarize(list(got.values()), [])
    assert not ok and "RESULT: FAIL" in text


def test_blocked_register_component_is_denied(tmp_path: Path) -> None:
    lic = tmp_path / "licenses"
    lic.mkdir()
    (lic / "allowlist.json").write_text((ROOT / "licenses" / "allowlist.json").read_text())
    with (lic / "register.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "component",
                "version",
                "license",
                "spdx",
                "status",
                "conditions",
                "url",
                "date_checked",
                "owner",
            ]
        )
        w.writerow(["rmbg", "2.0", "MIT", "MIT", "blocked", "x", "", "2026-12-28", "lead"])
    pol = ls.Policy.load(lic)
    (v,) = ls.evaluate([ls.Dep("pypi", "rmbg", "2.0", "MIT")], pol)
    assert v.status == "denied" and "blocked" in v.resolved


def test_exception_without_reason_rejected(tmp_path: Path) -> None:
    lic = tmp_path / "licenses"
    lic.mkdir()
    (lic / "allowlist.json").write_text((ROOT / "licenses" / "allowlist.json").read_text())
    (lic / "exceptions.json").write_text(
        json.dumps({"exceptions": [{"ecosystem": "npm", "name": "x", "reason": " "}]})
    )
    with pytest.raises(SystemExit):
        ls.Policy.load(lic)


def test_collect_js_walks_scoped_and_nested(tmp_path: Path) -> None:
    nm = tmp_path / "node_modules"
    pkgs = {
        "a": {"name": "a", "version": "1.0.0", "license": "MIT"},
        "@s/b": {"name": "@s/b", "version": "2.0.0", "license": {"type": "ISC"}},
        "c": {"name": "c", "version": "3.0.0", "licenses": [{"type": "MIT"}, {"type": "Apache-2.0"}]},
        "a/node_modules/d": {"name": "d", "version": "0.1.0"},
    }
    for path, manifest in pkgs.items():
        (nm / path).mkdir(parents=True)
        (nm / path / "package.json").write_text(json.dumps(manifest))
    (nm / "a" / "dist").mkdir()
    (nm / "a" / "dist" / "package.json").write_text('{"type": "module"}')  # not a package root
    (nm / ".bin").mkdir()
    deps = {d.name: d for d in ls.collect_js(nm)}
    assert set(deps) == {"a", "@s/b", "c", "d"}
    assert deps["@s/b"].license == "ISC"
    assert deps["c"].license == "(MIT OR Apache-2.0)"
    assert deps["d"].license == ""


def test_unregistered_direct_dependencies(policy: object) -> None:
    assert ls.unregistered([("pypi", "fastapi"), ("npm", "react")], policy) == []
    assert ls.unregistered([("pypi", "totally-new-lib")], policy) == ["pypi:totally-new-lib"]
    # every currently declared direct dependency has a register row
    assert ls.unregistered(ls.direct_dependencies(), policy) == []


def test_self_test_fails_on_fake_nc_dependency(policy: object, capsys: pytest.CaptureFixture[str]) -> None:
    assert ls.self_test(policy) is True
    out = capsys.readouterr().out
    assert "evil-nc-lib" in out and "RESULT: FAIL" in out and "SELF-TEST OK" in out


def test_register_has_required_columns_and_statuses() -> None:
    with (ROOT / "licenses" / "register.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows and set(rows[0]) == {
        "component",
        "version",
        "license",
        "spdx",
        "status",
        "conditions",
        "url",
        "date_checked",
        "owner",
    }
    assert {r["status"] for r in rows} <= {"approved", "conditional", "blocked"}
    names = {r["component"] for r in rows}
    assert {"Blender", "RMBG-2.0", "fastapi", "three"} <= names
