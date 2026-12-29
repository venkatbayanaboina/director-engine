"""Store tests: ids, migrations, append-only versions, locks, workspace safety, redaction."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from app.ids import id_timestamp_ms, is_id, new_id
from app.logging_setup import JsonFormatter, redact
from app.schemas.report import ValidationReport
from app.schemas.scene import SceneGraph
from app.store import open_store
from app.store.db import MIGRATIONS, Database
from app.store.files import UnsafePathError, Workspace
from app.store.repo import NotFound, Store, VersionConflict


def scene(scene_id: str, x: float = 0.0) -> SceneGraph:
    return SceneGraph.model_validate(
        {
            "scene_id": scene_id,
            "objects": [
                {
                    "id": "box_1",
                    "name": "box",
                    "category": "prop.box",
                    "asset": {"kind": "primitive", "shape": "box"},
                    "position": [x, 0.5, 0.0],
                    "dimensions": [1.0, 1.0, 1.0],
                }
            ],
            "shots": [
                {
                    "id": "shot_1",
                    "order": 1,
                    "duration_s": 3.0,
                    "preset": "static",
                    "focus_target": "box_1",
                    "keyframes": [
                        {"t": 0.0, "position": [0, 1.6, 6], "look_at": [0, 0.5, 0]},
                        {"t": 3.0, "position": [0, 1.6, 6], "look_at": [0, 0.5, 0]},
                    ],
                }
            ],
        }
    )


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return open_store(tmp_path / "ws")


def test_ids_sortable_and_valid() -> None:
    ids = [new_id("job") for _ in range(2000)]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    assert all(is_id(i, "job") and len(i) == 30 for i in ids)
    assert not is_id(ids[0], "prj") and not is_id("job_../../x")
    assert abs(id_timestamp_ms(ids[0]) - id_timestamp_ms(ids[-1])) < 5000
    with pytest.raises(ValueError):
        new_id("bad")


def test_migrations_are_recorded_once(tmp_path: Path) -> None:
    db = Database(tmp_path / "db.sqlite")
    assert db.schema_version == len(MIGRATIONS)
    db.close()
    db2 = Database(tmp_path / "db.sqlite")
    assert db2.schema_version == len(MIGRATIONS)
    assert db2.one("PRAGMA journal_mode")[0] == "wal"  # type: ignore[index]


def test_versions_append_only_and_conflicts(store: Store) -> None:
    p = store.create_project("p")
    sid = new_id("scn")
    s, v1 = store.create_scene(p.id, scene(sid), ValidationReport(), source="generate", summary="g")
    assert s.current_version == 1 and v1.version == 1
    v2 = store.append_version(
        sid, scene(sid, 1.0), ValidationReport(), base_version=1, source="patch", summary="p"
    )
    assert v2.version == 2 and v2.parent_version == 1
    with pytest.raises(VersionConflict) as exc:
        store.append_version(
            sid, scene(sid, 2.0), ValidationReport(), base_version=1, source="patch", summary="x"
        )
    assert exc.value.latest == 2
    assert store.get_version(sid, 1).scene.objects[0].position == [0.0, 0.5, 0.0]
    assert store.get_version(sid).scene.objects[0].position == [1.0, 0.5, 0.0]
    path = store.ws.version_path(p.id, sid, 2)
    assert json.loads(path.read_text())["objects"][0]["position"] == [1.0, 0.5, 0.0]
    lock = store.create_lock(sid, 1)
    assert store.get_lock(lock.id).scene == store.get_version(sid, 1).scene
    assert (store.ws.lock_dir(p.id, lock.id) / "scene.json").is_file()
    store.delete_project(p.id)
    with pytest.raises(NotFound):
        store.get_scene(sid)
    with pytest.raises(NotFound):
        store.get_lock(lock.id)
    assert not store.ws.project_dir(p.id).exists()


def test_workspace_containment(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    with pytest.raises(UnsafePathError):
        ws.project_dir("../etc")
    with pytest.raises(UnsafePathError):
        ws.pass_dir("prj_a", "lck_b", "shot/../../x")
    with pytest.raises(UnsafePathError):
        ws.abs("../outside")
    with pytest.raises(UnsafePathError):
        ws.remove_tree(ws.root)
    assert ws.resolve_public("db.sqlite") is None
    assert ws.resolve_public("projects/../db.sqlite") is None


def test_redaction() -> None:
    text = (
        "key sk-ant-api03-abcdefghijklmnop and Bearer abc.def.ghijkl and api_key=SuperSecret99 "
        "AIzaSyA1234567890abcdefghij"
    )
    out = redact(text)
    assert "abcdefghijklmnop" not in out and "SuperSecret99" not in out and "AIzaSyA1234567890" not in out
    assert "ghijkl" not in out
    rec = logging.LogRecord("t", logging.INFO, "", 0, "token=%s", ("sk-abcdefghijklmnopqrstu",), None)
    line = json.loads(JsonFormatter().format(rec))
    assert "abcdefghijklmnopqrstu" not in line["msg"] and line["level"] == "info"
