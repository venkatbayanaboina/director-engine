"""API tests: error shapes (docs/06 §2), LLM errors, static files + path traversal, WebSocket events,
request ids, health, CORS."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.llm.errors import LLMOutputInvalid, LLMUnavailable
from app.llm.gateway import LLMProvider
from app.main import create_app
from app.settings import Settings
from tests.test_api_renders import short_scene_lock
from tests.test_api_scenes import API, generate, make_project


def assert_error(r: Any, status: int, code: str) -> dict[str, Any]:
    assert r.status_code == status, r.text
    body = r.json()
    assert set(body) == {"error"}
    err: dict[str, Any] = body["error"]
    assert set(err) == {"code", "message", "details", "request_id"}
    assert err["code"] == code and err["message"] and isinstance(err["details"], list)
    assert err["request_id"].startswith("req_") and r.headers["x-request-id"] == err["request_id"]
    return err


def test_error_shapes(client: TestClient) -> None:
    assert_error(client.get(f"{API}/projects/prj_missing"), 404, "not_found")
    assert_error(client.get(f"{API}/no/such/route"), 404, "not_found")
    assert_error(client.delete(f"{API}/projects"), 405, "method_not_allowed")
    err = assert_error(client.post(f"{API}/projects", json={"name": ""}), 400, "validation_failed")
    assert err["details"][0]["path"] == "name"
    pid = make_project(client)
    err = assert_error(
        client.post(f"{API}/projects/{pid}/scenes:generate", json={"prompt": "x" * 2001}),
        400,
        "validation_failed",
    )
    assert err["details"][0]["path"] == "prompt"
    err = assert_error(
        client.post(f"{API}/projects/{pid}/scenes:generate", json={"prompt": "a car", "bogus": 1}),
        400,
        "validation_failed",
    )
    assert err["details"][0]["path"] == "bogus"
    assert_error(client.get(f"{API}/scenes/scn_x", params={"version": 0}), 400, "validation_failed")
    r = client.post(f"{API}/projects", content=b"{not json", headers={"content-type": "application/json"})
    assert_error(r, 400, "validation_failed")


class _Failing:
    name = "failing"

    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def generate_json(self, *args: Any, **kwargs: Any) -> Any:
        raise self.exc


@pytest.mark.parametrize(
    ("exc", "status", "code"),
    [
        (LLMUnavailable("connection refused"), 503, "llm_unavailable"),
        (LLMOutputInvalid("not JSON"), 422, "llm_output_invalid"),
    ],
)
def test_llm_errors(api_settings: Settings, exc: Exception, status: int, code: str) -> None:
    def factory(name: str | None) -> LLMProvider:
        return _Failing(exc)

    app = create_app(api_settings, llm_factory=factory)
    try:
        with TestClient(app) as c:
            pid = make_project(c)
            err = assert_error(
                c.post(f"{API}/projects/{pid}/scenes:generate", json={"prompt": "a car"}), status, code
            )
            assert "try again" in err["message"].lower() or "retry" in err["message"].lower()
            calls = c.get(f"{API}/projects/{pid}/llm-calls").json()["items"]
            assert calls and all(not x["validation_ok"] for x in calls)
            assert c.get(f"{API}/projects/{pid}").json()["scenes"] == []  # nothing invalid persisted
    finally:
        app.state.ctx.runner.shutdown(wait=True)


def test_unexpected_error_is_500_without_traceback(api_app: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    store = api_app.state.ctx.store

    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("boom sk-ant-THISISASECRETKEY123456")

    monkeypatch.setattr(store, "list_projects", boom)
    with TestClient(api_app) as c:
        r = c.get(f"{API}/projects")
    err = assert_error(r, 500, "internal_error")
    assert "boom" not in r.text and "Traceback" not in r.text and "SECRET" not in r.text
    assert err["request_id"] in err["message"]


def test_files_route_and_path_traversal(client: TestClient, tmp_path: Path) -> None:
    pid, sid, *_ = short_scene_lock(client)
    ws = client.app.state.ctx.store.ws  # type: ignore[attr-defined]
    rel = ws.rel(ws.version_path(pid, sid, 1))
    r = client.get(f"/files/{rel}")
    assert r.status_code == 200 and r.json()["scene_id"] == sid
    secret = tmp_path / "outside.txt"
    secret.write_text("secret")
    os.symlink(secret, ws.project_dir(pid) / "link.txt")
    for bad in (
        "/files/db.sqlite",
        "/files/projects/../db.sqlite",
        "/files/projects/%2e%2e/db.sqlite",
        f"/files/projects/{pid}/..%2F..%2Fdb.sqlite",
        "/files/%2e%2e/%2e%2e/etc/passwd",
        "/files/projects/%2Fetc%2Fpasswd",
        f"/files/projects/{pid}/link.txt",
        f"/files/projects/{pid}",
        "/files/",
    ):
        r = client.get(bad)
        assert r.status_code == 404, bad
        assert "secret" not in r.text and "SQLite" not in r.text


def test_websocket_events(client: TestClient) -> None:
    pid = make_project(client)
    g = generate(client, pid, "a red car on a street")
    with client.websocket_connect(f"/ws/projects/{pid}") as ws:
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}
        op = {
            "op": "update",
            "target": "shot",
            "id": g["scene"]["shots"][0]["id"],
            "set": {"duration_s": 2.0},
        }
        r = client.post(f"{API}/scenes/{g['scene_id']}/patch", json={"base_version": 1, "ops": [op]})
        assert r.status_code == 200
        assert ws.receive_json() == {
            "type": "scene.updated",
            "scene_id": g["scene_id"],
            "version": 2,
            "source": "patch",
        }
        lock_id = client.post(f"{API}/scenes/{g['scene_id']}/locks", json={}).json()["lock_id"]
        shot = g["scene"]["shots"][0]["id"]
        job_id = client.post(f"{API}/locks/{lock_id}/shots/{shot}/passes", json={}).json()["job_id"]
        seen: list[dict[str, Any]] = []
        while True:
            ev = ws.receive_json()
            seen.append(ev)
            if ev["type"] == "job.completed":
                break
        assert all(e["job_id"] == job_id for e in seen)
        assert any(e["type"] == "job.progress" for e in seen)
        assert seen[-1]["status"] == "succeeded" and seen[-1]["result"]["pass_set_id"].startswith("pas_")
    with client.websocket_connect(f"/api/v1/ws/projects/{pid}") as ws2:
        ws2.send_json({"type": "ping"})
        assert ws2.receive_json()["type"] == "pong"


def test_websocket_unknown_project(client: TestClient) -> None:
    from starlette.websockets import WebSocketDisconnect

    with (
        pytest.raises(WebSocketDisconnect) as err,
        client.websocket_connect("/ws/projects/prj_missing") as ws,
    ):
        ws.receive_json()
    assert err.value.code == 4404  # a real close code, so the browser client stops reconnecting


def test_health_and_cors(client: TestClient) -> None:
    r = client.get(f"{API}/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    for origin in ("http://localhost:5173", "http://127.0.0.1:4173"):
        r = client.options(
            f"{API}/projects", headers={"Origin": origin, "Access-Control-Request-Method": "POST"}
        )
        assert r.headers.get("access-control-allow-origin") == origin
    r = client.options(
        f"{API}/projects", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"}
    )
    assert "access-control-allow-origin" not in r.headers


def test_serves_web_dist_when_present(api_settings: Settings, tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>director</html>")
    app = create_app(api_settings.model_copy(update={"web_dist": dist}))
    try:
        with TestClient(app) as c:
            assert "director" in c.get("/").text
            assert c.get(f"{API}/health").json()["status"] == "ok"
    finally:
        app.state.ctx.runner.shutdown(wait=True)
