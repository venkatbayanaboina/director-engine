"""Generated / uploaded asset files (FR-AST-05..07): content-addressed .glb files in `workspace/assets/`.

Files are named by a sha256 hex digest (`{hash}.glb`): for generated assets the hash is the generation
cache key, for uploads the hash of the file bytes. Asset ids embed the first 24 hex characters:
`gen_<24 hex>` / `upl_<24 hex>`, so the Blender compiler can find a file from the scene graph alone
(`glb_path_for`) without a database handle. The API registers each workspace's asset directory with
`register_asset_dir` (idempotent).
"""

from __future__ import annotations

import re
import threading
from pathlib import Path

from app.schemas.scene import RefAsset

ASSET_DIR_NAME = "assets"
ID_RE = re.compile(r"^(gen|upl)_([0-9a-f]{24})$")
PREFIX = {"generated": "gen", "upload": "upl"}

_lock = threading.Lock()
_dirs: list[Path] = []


def asset_dir(workspace_root: Path) -> Path:
    return workspace_root / ASSET_DIR_NAME


def register_asset_dir(path: Path) -> None:
    with _lock:
        resolved = path.resolve()
        if resolved not in _dirs:
            _dirs.insert(0, resolved)


def make_asset_id(kind: str, hex_digest: str) -> str:
    return f"{PREFIX[kind]}_{hex_digest[:24]}"


def glb_path_for(asset_id: str, dirs: list[Path] | None = None) -> Path | None:
    """Path of a generated/uploaded asset's .glb, or None (unknown id / file missing)."""
    m = ID_RE.match(asset_id)
    if m is None:
        return None
    prefix = m.group(2)
    with _lock:
        search = list(dirs) if dirs is not None else list(_dirs)
    for d in search:
        for cand in sorted(d.glob(f"{prefix}*.glb")):
            if cand.is_file() and re.fullmatch(r"[0-9a-f]{64}\.glb", cand.name):
                return cand
    return None


def resolve_ref_asset(asset: RefAsset) -> Path | None:
    """.glb path of a library / generated / upload asset reference (None if it cannot be found)."""
    if asset.kind == "library":
        try:
            from app.assets import library

            path = library.glb_path(asset.asset_id)
        except (KeyError, ValueError, OSError, ImportError):
            return None
        return path if path.is_file() else None
    want = PREFIX.get(asset.kind)
    if want is None or not asset.asset_id.startswith(want + "_"):
        return None
    return glb_path_for(asset.asset_id)
