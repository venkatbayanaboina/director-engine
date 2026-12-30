"""Relative paths in settings resolve against the repo root, not the process cwd (2026-12-29: `make dev`
runs from backend/, so `DE_WORKSPACE=workspace` from .env.example silently used backend/workspace)."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.platform.settings import PlatformSettings
from app.settings import REPO_ROOT, Settings


def test_relative_paths_resolve_against_repo_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    s = Settings(workspace=Path("workspace"), web_dist=Path("frontend/dist"))
    assert s.workspace_dir == (REPO_ROOT / "workspace").resolve()
    assert s.web_dist == REPO_ROOT / "frontend" / "dist"
    p = PlatformSettings(c2pa_keys_dir=Path("keys"), c2pa_cert_path=Path("keys/cert.pem"))
    assert p.c2pa_keys_dir == REPO_ROOT / "keys"
    assert p.c2pa_cert_path == REPO_ROOT / "keys" / "cert.pem"
    assert p.c2pa_key_path is None


def test_absolute_and_home_paths_are_kept(tmp_path: Path) -> None:
    assert Settings(workspace=tmp_path).workspace_dir == tmp_path.resolve()
    assert Settings(workspace=Path("~/de-ws")).workspace == Path("~/de-ws").expanduser()
