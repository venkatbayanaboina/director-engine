"""Workspace file layout (docs/02 §6.2) and safe path handling (NFR-SEC-02).

```
workspace/
  db.sqlite
  projects/{project_id}/
    scenes/{scene_id}/versions/{version}.json
    locks/{lock_id}/scene.json
    locks/{lock_id}/passes/{shot_id}/{depth|normal|edge|clay}/frame_0001.png …, camera.json, preview.mp4
    locks/{lock_id}/renders/{render_id}/video.mp4, side_by_side.mp4, render.json, score.json
```
Every path is built from server-generated ids or validated node ids, and is checked to stay inside the
workspace before use. Stored paths are workspace-relative POSIX strings.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")


class UnsafePathError(ValueError):
    """A path would leave the workspace (or contains an invalid segment)."""


class Workspace:
    def __init__(self, root: Path) -> None:
        root.mkdir(parents=True, exist_ok=True)
        self.root = root.resolve()

    # ------------------------------------------------------------ layout
    @property
    def db_path(self) -> Path:
        return self.root / "db.sqlite"

    @property
    def projects_root(self) -> Path:
        return self.root / "projects"

    def project_dir(self, project_id: str) -> Path:
        return self.join(self.projects_root, project_id)

    def scene_dir(self, project_id: str, scene_id: str) -> Path:
        return self.join(self.project_dir(project_id), "scenes", scene_id)

    def version_path(self, project_id: str, scene_id: str, version: int) -> Path:
        return self.join(self.scene_dir(project_id, scene_id), "versions", f"{int(version)}.json")

    def lock_dir(self, project_id: str, lock_id: str) -> Path:
        return self.join(self.project_dir(project_id), "locks", lock_id)

    def pass_dir(self, project_id: str, lock_id: str, shot_id: str) -> Path:
        return self.join(self.lock_dir(project_id, lock_id), "passes", shot_id)

    def render_dir(self, project_id: str, lock_id: str, render_id: str) -> Path:
        return self.join(self.lock_dir(project_id, lock_id), "renders", render_id)

    # ------------------------------------------------------------ safety
    def join(self, base: Path, *segments: str) -> Path:
        """`base / segments…` where every segment is a plain name (no separators, no `..`)."""
        for seg in segments:
            if not _SEGMENT_RE.match(seg) or seg in (".", ".."):
                raise UnsafePathError(f"invalid path segment {seg!r}")
        path = base.joinpath(*segments)
        self.ensure_inside(path)
        return path

    def ensure_inside(self, path: Path) -> Path:
        resolved = path.resolve()
        if resolved != self.root and not resolved.is_relative_to(self.root):
            raise UnsafePathError("path is outside the workspace")
        return resolved

    def rel(self, path: Path) -> str:
        return self.ensure_inside(path).relative_to(self.root).as_posix()

    def abs(self, rel: str) -> Path:
        """Workspace-relative (stored) path -> absolute path, containment-checked."""
        return self.ensure_inside(self.root / rel)

    def resolve_public(self, untrusted: str) -> Path | None:
        """Path from a `/files/...` URL. Only existing files under `projects/` are served."""
        if not untrusted or "\x00" in untrusted or untrusted.startswith(("/", "\\")):
            return None
        parts = [p for p in untrusted.replace("\\", "/").split("/") if p]
        if not parts or parts[0] != "projects" or any(p in (".", "..") for p in parts):
            return None
        try:
            path = self.ensure_inside(self.root.joinpath(*parts))
        except (UnsafePathError, OSError, ValueError):
            return None
        if not path.is_relative_to(self.projects_root.resolve()) or not path.is_file():
            return None
        return path

    def url(self, path: Path) -> str:
        return "/files/" + self.rel(path)

    def dir_url(self, path: Path) -> str:
        return self.url(path) + "/"

    # ------------------------------------------------------------ io
    def write_json(self, path: Path, data: Any) -> None:
        self.ensure_inside(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".partial")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    def remove_tree(self, path: Path) -> None:
        resolved = self.ensure_inside(path)
        if resolved == self.root or resolved == self.projects_root.resolve():
            raise UnsafePathError("refusing to delete the workspace root")
        if resolved.is_dir():
            shutil.rmtree(resolved, ignore_errors=True)
        elif resolved.exists():
            resolved.unlink()
