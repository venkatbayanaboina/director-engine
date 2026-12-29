"""Asset-library metadata check (FR-AST-04 CI check, docs/09 §4).

Fails (exit 1) if any index item lacks license / author / source_url / checked_on, uses a license that is
not an allowed asset license (licenses/allowlist.json `asset_licenses`), has a missing file, a content-hash
mismatch, an invalid GLB, a duplicate asset_id, a path outside the library, or if a .glb on disk is not
indexed. Warns on unknown categories.

Usage (repo root):
  .venv/bin/python scripts/check_assets.py [--root assets_library] [--allowlist licenses/allowlist.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    "asset_id",
    "name",
    "category",
    "license",
    "author",
    "source_url",
    "checked_on",
    "glb_path",
    "content_hash",
)
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _known_categories() -> set[str] | None:
    sys.path.insert(0, str(ROOT / "backend"))
    try:
        from app.schemas.categories import CATEGORIES
    except ImportError:  # pragma: no cover - backend not importable
        return None
    return set(CATEGORIES)


def _glb_ok(data: bytes) -> str | None:
    if len(data) < 20:
        return "file too small for a GLB"
    magic, version, total = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2:
        return "bad GLB magic/version"
    if total != len(data):
        return "GLB length header does not match the file size"
    jlen, jtype = struct.unpack_from("<II", data, 12)
    if jtype != 0x4E4F534A:
        return "first GLB chunk is not JSON"
    try:
        json.loads(data[20 : 20 + jlen].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "GLB JSON chunk does not parse"
    return None


def check(root: Path, allowlist: Path) -> tuple[list[str], list[str], dict[str, Any]]:
    errors: list[str] = []
    warnings: list[str] = []
    index_path = root / "index.json"
    if not index_path.exists():
        return [f"{index_path} not found"], [], {}
    index = json.loads(index_path.read_text(encoding="utf-8"))
    allowed = json.loads(allowlist.read_text(encoding="utf-8")).get("asset_licenses", {})
    cats = _known_categories()
    items = index.get("items", [])
    if not index.get("version"):
        errors.append("index.json has no version")
    seen: set[str] = set()
    indexed_paths: set[Path] = set()
    total = 0
    root_res = root.resolve()
    for n, it in enumerate(items):
        label = it.get("asset_id") or f"items[{n}]"
        for key in REQUIRED:
            if not str(it.get(key, "")).strip():
                errors.append(f"{label}: missing '{key}'")
        aid = str(it.get("asset_id", ""))
        if aid in seen:
            errors.append(f"{label}: duplicate asset_id")
        seen.add(aid)
        lic = str(it.get("license", ""))
        if lic and lic not in allowed:
            errors.append(f"{label}: license '{lic}' is not an allowed asset license {sorted(allowed)}")
        if (
            lic
            and allowed.get(lic) == "conditional"
            and not str(it.get("attribution", it.get("author", ""))).strip()
        ):
            errors.append(f"{label}: conditional license '{lic}' requires attribution")
        if it.get("checked_on") and not DATE_RE.match(str(it["checked_on"])):
            errors.append(f"{label}: checked_on '{it['checked_on']}' is not YYYY-MM-DD")
        if cats is not None and it.get("category") and it["category"] not in cats:
            warnings.append(f"{label}: unknown category '{it['category']}'")
        dims = it.get("dimensions")
        if not (
            isinstance(dims, list)
            and len(dims) == 3
            and all(isinstance(d, int | float) and d > 0 for d in dims)
        ):
            errors.append(f"{label}: dimensions must be 3 positive numbers")
        rel = str(it.get("glb_path", ""))
        if not rel:
            continue
        path = (root / rel).resolve()
        if root_res not in path.parents:
            errors.append(f"{label}: glb_path '{rel}' escapes the library root")
            continue
        indexed_paths.add(path)
        if not path.is_file():
            errors.append(f"{label}: file '{rel}' not found")
            continue
        data = path.read_bytes()
        total += len(data)
        digest = "sha256:" + hashlib.sha256(data).hexdigest()
        if it.get("content_hash") and it["content_hash"] != digest:
            errors.append(f"{label}: content_hash mismatch ({it['content_hash']} != {digest})")
        bad = _glb_ok(data)
        if bad:
            errors.append(f"{label}: {bad}")
    for glb in sorted(root.rglob("*.glb")):
        if glb.resolve() not in indexed_paths:
            errors.append(f"{glb.relative_to(root)}: .glb on disk is not in index.json (no license metadata)")
    stats = {
        "items": len(items),
        "categories": len({it.get("category") for it in items}),
        "total_bytes": total,
    }
    return errors, warnings, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT / "assets_library")
    ap.add_argument("--allowlist", type=Path, default=ROOT / "licenses" / "allowlist.json")
    args = ap.parse_args(argv)
    errors, warnings, stats = check(args.root, args.allowlist)
    for w in warnings:
        print(f"WARN  {w}")
    for e in errors:
        print(f"FAIL  {e}")
    print(
        f"asset check: {stats.get('items', 0)} items, {stats.get('categories', 0)} categories, "
        f"{stats.get('total_bytes', 0) / 1024:.1f} KiB; errors={len(errors)} warnings={len(warnings)} -> "
        + ("FAIL" if errors else "PASS")
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
