"""Dependency license scanner (FR-PLT-10, docs/09 §4).

Python deps: `pip-licenses --format=json`, run with the repo's venv interpreter
(`.venv/bin/python -m piplicenses`).
JS deps: every package manifest under `frontend/node_modules` (`license` / `licenses` fields).
Policy: `licenses/allowlist.json` (allowed SPDX ids + aliases + deny patterns), explicit reviewed
exceptions in `licenses/exceptions.json`, and `licenses/register.csv` (blocked components; every direct
dependency must have a register row).

Fails (exit 1) on: denied licenses, unknown/unrecognized licenses, stale exceptions, direct dependencies
missing from the register. Conditional licenses pass and are listed.

Usage (repo root):
  .venv/bin/python scripts/license_scan.py [--json OUT] [--skip-python] [--skip-js]
  .venv/bin/python scripts/license_scan.py --self-test     # proves the scan fails on a fake NC dependency
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LIC_DIR = ROOT / "licenses"
RANK = {"approved": 0, "conditional": 1, "unknown": 2, "denied": 3}
PASSING = {"approved", "conditional", "excepted", "own"}


@dataclass(frozen=True)
class Dep:
    ecosystem: str  # "pypi" | "npm"
    name: str
    version: str
    license: str  # as found ("" if missing)
    source: str = ""


@dataclass
class Verdict:
    dep: Dep
    status: str  # approved | conditional | unknown | denied | excepted | own
    resolved: str
    detail: str = ""


@dataclass
class Policy:
    code: dict[str, str]
    assets: dict[str, str]
    aliases: dict[str, str]
    deny: list[re.Pattern[str]]
    own: set[str]
    exceptions: list[dict[str, Any]] = field(default_factory=list)
    blocked: set[str] = field(default_factory=set)
    registered: set[str] = field(default_factory=set)

    @classmethod
    def load(cls, lic_dir: Path = LIC_DIR) -> Policy:
        allow = json.loads((lic_dir / "allowlist.json").read_text(encoding="utf-8"))
        exc_path = lic_dir / "exceptions.json"
        exceptions = (
            json.loads(exc_path.read_text(encoding="utf-8"))["exceptions"] if exc_path.exists() else []
        )
        for e in exceptions:
            if not str(e.get("reason", "")).strip():
                raise SystemExit(f"exception for {e.get('name')} has no reason")
        blocked: set[str] = set()
        registered: set[str] = set()
        reg = lic_dir / "register.csv"
        if reg.exists():
            with reg.open(newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    comp = row["component"].strip().lower()
                    registered.add(comp)
                    if row["status"].strip() == "blocked":
                        blocked.add(comp)
        return cls(
            code=allow["code_licenses"],
            assets=allow.get("asset_licenses", {}),
            aliases={k.lower(): v for k, v in allow.get("aliases", {}).items()},
            deny=[re.compile(p) for p in allow["deny_patterns"]],
            own={p.lower() for p in allow.get("own_packages", [])},
            exceptions=exceptions,
            blocked=blocked,
            registered=registered,
        )

    def normalize(self, leaf: str) -> str:
        s = leaf.strip().strip('"').strip()
        s = re.split(r"\s+WITH\s+", s)[0].strip()  # exceptions only add permissions
        return self.aliases.get(s.lower(), s)


# ---------------------------------------------------------------- license expressions
def _tokenize(expr: str) -> list[str]:
    out: list[str] = []
    buf = ""

    def flush() -> None:
        nonlocal buf
        if buf.strip():
            for part in re.split(r"(?:^|\s+)(AND|OR)(?:\s+|$)", buf.strip()):
                if part.strip():
                    out.append(part.strip())
        buf = ""

    for ch in expr:
        if ch in "()":
            flush()
            out.append(ch)
        else:
            buf += ch
    flush()
    return out


def classify_leaf(leaf: str, policy: Policy) -> tuple[str, str]:
    if any(p.search(leaf) for p in policy.deny):
        return "denied", leaf
    norm = policy.normalize(leaf)
    if any(p.search(norm) for p in policy.deny):
        return "denied", norm
    if norm in policy.code:
        return policy.code[norm], norm
    if norm in policy.assets:
        return "unknown", f"{norm} (asset-only license on a code dependency)"
    return "unknown", norm


def classify_expression(expr: str, policy: Policy) -> tuple[str, str]:
    """SPDX-ish expression -> (worst status under AND / best under OR, resolved text).

    pip-licenses joins several classifiers with '; ' — treated conservatively as AND.
    """
    expr = expr.strip()
    if not expr or expr.upper() in {"UNKNOWN", "NONE", "UNLICENSED"}:
        return "unknown", expr or "(missing)"
    if expr.upper().startswith("SEE LICENSE"):
        return "unknown", expr
    parts = [p for p in (s.strip() for s in expr.split(";")) if p]
    # parentheses only group when there is an operator: "Mozilla Public License 2.0 (MPL 2.0)" is one leaf
    results = [
        _parse(_tokenize(p), policy) if re.search(r"\b(AND|OR)\b", p) else classify_leaf(p, policy)
        for p in parts
    ]
    status = max((r[0] for r in results), key=RANK.__getitem__)
    return status, " ; ".join(r[1] for r in results)


def _parse(toks: list[str], policy: Policy) -> tuple[str, str]:
    pos = 0

    def expr() -> tuple[str, str]:
        nonlocal pos
        res = term()
        while pos < len(toks) and toks[pos] == "OR":
            pos += 1
            rhs = term()
            res = (min(res[0], rhs[0], key=RANK.__getitem__), f"{res[1]} OR {rhs[1]}")
        return res

    def term() -> tuple[str, str]:
        nonlocal pos
        res = factor()
        while pos < len(toks) and toks[pos] == "AND":
            pos += 1
            rhs = factor()
            res = (max(res[0], rhs[0], key=RANK.__getitem__), f"{res[1]} AND {rhs[1]}")
        return res

    def factor() -> tuple[str, str]:
        nonlocal pos
        if pos >= len(toks):
            return "unknown", "(truncated expression)"
        tok = toks[pos]
        pos += 1
        if tok == "(":
            res = expr()
            if pos < len(toks) and toks[pos] == ")":
                pos += 1
            return res[0], f"({res[1]})"
        return classify_leaf(tok, policy)

    result = expr()
    if pos != len(toks):  # trailing garbage: classify the whole thing as one leaf
        return classify_leaf(" ".join(toks), policy)
    return result


# ---------------------------------------------------------------- evaluation
def _exception_for(dep: Dep, policy: Policy) -> dict[str, Any] | None:
    for e in policy.exceptions:
        if e.get("ecosystem") != dep.ecosystem or str(e.get("name", "")).lower() != dep.name.lower():
            continue
        if e.get("version", "*") not in ("*", dep.version):
            continue
        return e
    return None


def evaluate(deps: Iterable[Dep], policy: Policy) -> list[Verdict]:
    out: list[Verdict] = []
    for dep in sorted(set(deps), key=lambda d: (d.ecosystem, d.name.lower(), d.version)):
        if dep.name.lower() in policy.own:
            out.append(Verdict(dep, "own", dep.license or "-", "our own package"))
            continue
        status, resolved = classify_expression(dep.license, policy)
        if dep.name.lower() in policy.blocked:
            status, resolved = "denied", f"{resolved} (component is blocked in register.csv)"
        exc = _exception_for(dep, policy)
        if exc is not None and status not in ("approved", "conditional"):
            found = exc.get("license_as_found", "")
            matches = (not dep.license and found.startswith("(missing")) or found == dep.license
            if matches:
                out.append(
                    Verdict(dep, "excepted", str(exc.get("resolved_license", resolved)), str(exc["reason"]))
                )
                continue
            out.append(
                Verdict(
                    dep,
                    "unknown",
                    resolved,
                    f"stale exception: expected license '{found}', found '{dep.license}'",
                )
            )
            continue
        out.append(Verdict(dep, status, resolved))
    return out


# ---------------------------------------------------------------- collectors
def collect_python(python: Path) -> list[Dep]:
    cmd = [
        str(python),
        "-m",
        "piplicenses",
        "--format=json",
        "--include-system",
        "--with-urls",
        "--from=mixed",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"pip-licenses failed ({proc.returncode}): {proc.stderr.strip()[:500]}")
    rows = json.loads(proc.stdout)
    return [
        Dep("pypi", r["Name"], r["Version"], r.get("License", "") or "", r.get("URL", "") or "") for r in rows
    ]


def _manifest_license(d: dict[str, Any]) -> str:
    lic = d.get("license")
    if isinstance(lic, dict):
        lic = lic.get("type")
    if isinstance(lic, str) and lic.strip():
        return lic.strip()
    lics = d.get("licenses")
    if isinstance(lics, list) and lics:
        names = [str(x.get("type", "")) if isinstance(x, dict) else str(x) for x in lics]
        names = [n for n in names if n]
        if len(names) == 1:
            return names[0]
        return "(" + " OR ".join(names) + ")" if names else ""
    if isinstance(lics, str):
        return lics
    return ""


def _package_dirs(node_modules: Path) -> Iterator[Path]:
    stack = [node_modules]
    while stack:
        nm = stack.pop()
        try:
            entries = sorted(os.scandir(nm), key=lambda e: e.name)
        except (FileNotFoundError, NotADirectoryError):
            continue
        for e in entries:
            if not e.is_dir() or e.name.startswith("."):
                continue
            if e.name.startswith("@"):
                for sub in sorted(os.scandir(e.path), key=lambda s: s.name):
                    if sub.is_dir():
                        yield Path(sub.path)
                        stack.append(Path(sub.path) / "node_modules")
            else:
                yield Path(e.path)
                stack.append(Path(e.path) / "node_modules")


def collect_js(node_modules: Path) -> list[Dep]:
    deps: list[Dep] = []
    for pkg in _package_dirs(node_modules):
        manifest = pkg / "package.json"
        if not manifest.is_file():
            continue
        try:
            d = json.loads(manifest.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            deps.append(Dep("npm", pkg.name, "?", "", str(manifest)))
            continue
        if not isinstance(d, dict) or "name" not in d:
            continue
        deps.append(Dep("npm", str(d["name"]), str(d.get("version", "?")), _manifest_license(d), str(pkg)))
    return deps


def direct_dependencies(root: Path = ROOT) -> list[tuple[str, str]]:
    """(ecosystem, name) of every declared direct dependency (all extras / devDependencies)."""
    out: list[tuple[str, str]] = []
    pyproject = root / "backend" / "pyproject.toml"
    if pyproject.exists():
        proj = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
        reqs = list(proj.get("dependencies", []))
        for extra in proj.get("optional-dependencies", {}).values():
            reqs += extra
        for r in reqs:
            m = re.match(r"[A-Za-z0-9_.\-]+", r)
            if m:
                out.append(("pypi", m.group(0)))
    pkg = root / "frontend" / "package.json"
    if pkg.exists():
        d = json.loads(pkg.read_text(encoding="utf-8"))
        for key in ("dependencies", "devDependencies"):
            out += [("npm", n) for n in d.get(key, {})]
    return out


def _canon(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.lower())


def unregistered(direct: list[tuple[str, str]], policy: Policy) -> list[str]:
    reg = {_canon(r) for r in policy.registered}
    return sorted({f"{eco}:{n}" for eco, n in direct if _canon(n) not in reg})


# ---------------------------------------------------------------- reporting
def summarize(verdicts: list[Verdict], missing: list[str]) -> tuple[bool, str]:
    counts: dict[str, int] = {}
    for v in verdicts:
        counts[v.status] = counts.get(v.status, 0) + 1
    bad = [v for v in verdicts if v.status not in PASSING]
    lines = [
        f"license scan: {len(verdicts)} packages "
        + ", ".join(f"{k}={counts[k]}" for k in sorted(counts))
        + f"; unregistered direct deps={len(missing)}"
    ]
    for v in verdicts:
        if v.status == "conditional":
            lines.append(f"  CONDITIONAL {v.dep.ecosystem}:{v.dep.name}@{v.dep.version}: {v.resolved}")
    for v in verdicts:
        if v.status == "excepted":
            lines.append(
                f"  EXCEPTION   {v.dep.ecosystem}:{v.dep.name}@{v.dep.version}: {v.resolved} — {v.detail}"
            )
    for v in bad:
        lines.append(
            f"  FAIL {v.status.upper():8s} {v.dep.ecosystem}:{v.dep.name}@{v.dep.version}: "
            f"'{v.dep.license or '(missing)'}' -> {v.resolved} {v.detail}".rstrip()
        )
    for m in missing:
        lines.append(f"  FAIL UNREGISTERED direct dependency {m} (add a row to licenses/register.csv)")
    ok = not bad and not missing
    lines.append("RESULT: " + ("PASS" if ok else "FAIL"))
    return ok, "\n".join(lines)


def run_scan(
    policy: Policy,
    *,
    python: Path | None,
    node_modules: Path | None,
    check_register: bool = True,
    extra: list[Dep] | None = None,
) -> tuple[bool, str, list[Verdict], list[str]]:
    deps: list[Dep] = list(extra or [])
    if python is not None:
        deps += collect_python(python)
    if node_modules is not None:
        if not node_modules.is_dir():
            raise SystemExit(f"node_modules not found: {node_modules} (run npm ci)")
        deps += collect_js(node_modules)
    verdicts = evaluate(deps, policy)
    missing = unregistered(direct_dependencies(), policy) if check_register else []
    ok, text = summarize(verdicts, missing)
    return ok, text, verdicts, missing


# ---------------------------------------------------------------- self-test (FR-PLT-10 acceptance)
def self_test(policy: Policy) -> bool:
    """The scanner must FAIL on fake NC / AGPL / unknown deps and PASS on a clean set."""
    with tempfile.TemporaryDirectory() as tmp:
        nm = Path(tmp) / "node_modules"
        fakes = {
            "good-lib": "MIT",
            "dual-lib": "(MIT OR Apache-2.0)",
            "evil-nc-lib": "CC-BY-NC-4.0",
            "@scope/agpl-lib": "AGPL-3.0-only",
            "mystery-lib": "WTFPL-ish custom",
        }
        for name, lic in fakes.items():
            d = nm / name
            d.mkdir(parents=True)
            (d / "package.json").write_text(json.dumps({"name": name, "version": "1.0.0", "license": lic}))
        nested = nm / "good-lib" / "node_modules" / "nested-nc"
        nested.mkdir(parents=True)
        (nested / "package.json").write_text(
            json.dumps({"name": "nested-nc", "version": "0.1.0", "license": "Non-Commercial"})
        )
        py_fake = Dep("pypi", "fake-research-model", "0.0.1", "Research License (non-commercial)")
        ok, text, verdicts, _ = run_scan(
            policy, python=None, node_modules=nm, check_register=False, extra=[py_fake]
        )
        status = {v.dep.name: v.status for v in verdicts}
        expect = {
            "good-lib": "approved",
            "dual-lib": "approved",
            "evil-nc-lib": "denied",
            "@scope/agpl-lib": "denied",
            "mystery-lib": "unknown",
            "nested-nc": "denied",
            "fake-research-model": "denied",
        }
        failures = [
            f"{n}: expected {e}, got {status.get(n)}" for n, e in expect.items() if status.get(n) != e
        ]
        if ok:
            failures.append("scan passed although NC/AGPL dependencies are present")
        clean_ok, _, _, _ = run_scan(
            policy,
            python=None,
            node_modules=None,
            check_register=False,
            extra=[Dep("npm", "good-lib", "1", "MIT")],
        )
        if not clean_ok:
            failures.append("scan failed on a clean dependency set")
        print(text)
        if failures:
            print("SELF-TEST FAILED:\n  " + "\n  ".join(failures))
            return False
        print("SELF-TEST OK: the scan fails on a fake NC dependency (FR-PLT-10)")
        return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", type=Path, default=None, help="interpreter whose site-packages to scan")
    ap.add_argument("--node-modules", type=Path, default=ROOT / "frontend" / "node_modules")
    ap.add_argument("--skip-python", action="store_true")
    ap.add_argument("--skip-js", action="store_true")
    ap.add_argument("--no-register-check", action="store_true")
    ap.add_argument("--json", type=Path, default=None, help="write the full verdict list as JSON")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    policy = Policy.load()
    if args.self_test:
        return 0 if self_test(policy) else 1
    python = None
    if not args.skip_python:
        venv_py = ROOT / ".venv" / "bin" / "python"
        python = args.python or (venv_py if venv_py.exists() else Path(sys.executable))
    node_modules = None if args.skip_js else args.node_modules
    ok, text, verdicts, missing = run_scan(
        policy, python=python, node_modules=node_modules, check_register=not args.no_register_check
    )
    print(text)
    if args.json:
        args.json.write_text(
            json.dumps(
                {"ok": ok, "unregistered": missing, "verdicts": [asdict(v) for v in verdicts]}, indent=1
            )
            + "\n"
        )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
