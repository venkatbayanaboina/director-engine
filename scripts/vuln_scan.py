"""Dependency vulnerability scan (NFR-SEC-08).

Usage: .venv/bin/python scripts/vuln_scan.py [--strict] [--frontend]
- Python: runs `pip-audit` against the project environment when it is installed (it is NOT a project
  dependency; CI installs it in its own job — see docs/ops/ci-security.md). Without it, prints an
  advisory placeholder and exits 0 (or 2 with --strict) so local runs never download anything.
- Frontend (--frontend): runs `npm audit --omit=dev --audit-level=high` in frontend/ if npm exists.
Exit code: 0 clean / skipped, 1 vulnerabilities found, 2 scanner unavailable with --strict.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADVISORY = (
    "pip-audit is not installed in this environment — Python dependency scan SKIPPED.\n"
    "Advisory: run in CI (`pipx run pip-audit` or `uvx pip-audit`) against backend/uv.lock; "
    "see docs/ops/ci-security.md."
)


def scan_python(strict: bool) -> int:
    if importlib.util.find_spec("pip_audit") is None and shutil.which("pip-audit") is None:
        print(ADVISORY)
        return 2 if strict else 0
    cmd = [sys.executable, "-m", "pip_audit"] if importlib.util.find_spec("pip_audit") else ["pip-audit"]
    proc = subprocess.run(
        [*cmd, "--format", "json", "--progress-spinner", "off"], capture_output=True, text=True
    )
    try:
        report = json.loads(proc.stdout or "{}")
    except ValueError:
        print(proc.stdout + proc.stderr)
        return 1 if proc.returncode else 0
    deps = report.get("dependencies", []) if isinstance(report, dict) else report
    vulns = [(d["name"], d["version"], v["id"]) for d in deps for v in d.get("vulns", [])]
    for name, version, vid in vulns:
        print(f"VULN {name}=={version}: {vid}")
    print(f"pip-audit: {len(deps)} packages, {len(vulns)} known vulnerabilities")
    return 1 if vulns else 0


def scan_frontend(strict: bool) -> int:
    npm = shutil.which("npm")
    if npm is None:
        print("npm not found — frontend scan SKIPPED")
        return 2 if strict else 0
    proc = subprocess.run([npm, "audit", "--omit=dev", "--audit-level=high"], cwd=ROOT / "frontend")
    return 1 if proc.returncode else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strict", action="store_true", help="fail when a scanner is unavailable")
    ap.add_argument("--frontend", action="store_true", help="also run npm audit (needs network)")
    args = ap.parse_args(argv)
    codes = [scan_python(args.strict)]
    if args.frontend:
        codes.append(scan_frontend(args.strict))
    return max(codes)


if __name__ == "__main__":
    raise SystemExit(main())
