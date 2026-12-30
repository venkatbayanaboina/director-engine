"""The whole app with DE_AUTH_ENABLED=true: authentication, per-resource authorization (FR-PLT-02
acceptance: user A can't read user B's project), workspaces/roles, API keys, signed media URLs,
quotas, idempotency, moderation, GDPR export/deletion, admin-only endpoints."""

from __future__ import annotations

import io
import time
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr
from starlette.websockets import WebSocketDisconnect

from app.platform.settings import PlatformSettings
from app.settings import Settings
from tests.conftest import fake_render_passes

API = "/api/v1"
PW = "correct horse battery"


def psettings(tmp_path: Path, **kw: Any) -> PlatformSettings:
    base: dict[str, Any] = {
        "auth_enabled": True,
        "admin_emails_raw": "admin@example.com",
        "signed_url_secret": SecretStr("test-signing-secret-0123456789"),
        "c2pa_keys_dir": tmp_path / "keys",
        "rate_limit_enabled_raw": False,
    }
    base.update(kw)
    return PlatformSettings(**base)


def make_app(api_settings: Settings, ps: PlatformSettings) -> FastAPI:
    from app.main import create_app

    app = create_app(api_settings, platform_settings=ps)
    app.state.ctx.services.pass_renderer = fake_render_passes
    return app


@pytest.fixture
def auth_client(api_settings: Settings, tmp_path: Path) -> Iterator[TestClient]:
    app = make_app(api_settings, psettings(tmp_path))
    with TestClient(app) as c:
        yield c
    app.state.ctx.runner.shutdown(wait=True)


def signup(c: TestClient, email: str) -> dict[str, str]:
    r = c.post(f"{API}/auth/signup", json={"email": email, "password": PW})
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['session']['token']}"}


def wait_job(c: TestClient, job_id: str, h: dict[str, str], timeout: float = 120.0) -> dict[str, Any]:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        job: dict[str, Any] = c.get(f"{API}/jobs/{job_id}", headers=h).json()
        if job.get("status") in ("succeeded", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def project_scene_lock(c: TestClient, h: dict[str, str]) -> tuple[str, str, str, str]:
    r = c.post(f"{API}/projects", json={"name": "A's film"}, headers=h)
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    r = c.post(f"{API}/projects/{pid}/scenes:generate", json={"prompt": "a red car on a street"}, headers=h)
    assert r.status_code == 201, r.text
    sid, shot = r.json()["scene_id"], r.json()["scene"]["shots"][0]["id"]
    op = {"op": "update", "target": "shot", "id": shot, "set": {"duration_s": 2.0}}
    assert (
        c.post(f"{API}/scenes/{sid}/patch", json={"base_version": 1, "ops": [op]}, headers=h).status_code
        == 200
    )
    r = c.post(f"{API}/scenes/{sid}/locks", json={}, headers=h)
    assert r.status_code == 201, r.text
    return pid, sid, r.json()["lock_id"], shot


def test_requires_auth_and_public_routes(auth_client: TestClient) -> None:
    c = auth_client
    r = c.get(f"{API}/projects")
    assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"
    assert r.headers["www-authenticate"].startswith("Bearer")
    assert c.get(f"{API}/health").status_code == 200
    assert c.get(f"{API}/plans").status_code == 200
    cfg = c.get(f"{API}/platform/config").json()
    assert cfg["auth_enabled"] is True and "C2PA" in cfg["disclosure"]
    assert c.get(f"{API}/projects", headers={"Authorization": "Bearer des_bogus"}).status_code == 401
    # sign-up / login / logout
    h = signup(c, "a@example.com")
    assert c.post(f"{API}/auth/signup", json={"email": "A@example.com", "password": PW}).status_code == 409
    assert (
        c.post(
            f"{API}/auth/login", json={"email": "a@example.com", "password": "wrong password!"}
        ).status_code
        == 401
    )
    r = c.post(f"{API}/auth/login", json={"email": "a@example.com", "password": PW})
    assert r.status_code == 200
    h2 = {"Authorization": f"Bearer {r.json()['session']['token']}"}
    me = c.get(f"{API}/me", headers=h2).json()
    assert me["user"]["email"] == "a@example.com" and me["workspaces"][0]["role"] == "owner"
    assert c.post(f"{API}/auth/logout", headers=h2).status_code == 204
    assert c.get(f"{API}/me", headers=h2).status_code == 401
    assert c.get(f"{API}/projects", headers=h).status_code == 200


def test_user_a_cannot_read_user_b_resources(auth_client: TestClient) -> None:
    c = auth_client
    ha, hb = signup(c, "a@example.com"), signup(c, "b@example.com")
    pid, sid, lock_id, shot = project_scene_lock(c, ha)
    for url in (
        f"/projects/{pid}",
        f"/scenes/{sid}",
        f"/locks/{lock_id}",
        f"/projects/{pid}/jobs",
        f"/scenes/{sid}/shots/{shot}/camera",
    ):
        assert c.get(API + url, headers=ha).status_code == 200, url
        r = c.get(API + url, headers=hb)
        assert r.status_code == 404 and r.json()["error"]["code"] == "not_found", url
    # writes too
    assert c.post(f"{API}/scenes/{sid}/locks", json={}, headers=hb).status_code == 404
    assert c.delete(f"{API}/projects/{pid}", headers=hb).status_code == 404
    # lists only show own projects
    assert [p["id"] for p in c.get(f"{API}/projects", headers=ha).json()["items"]] == [pid]
    assert c.get(f"{API}/projects", headers=hb).json()["items"] == []
    # websocket needs a token with access
    with pytest.raises(WebSocketDisconnect) as no_token, c.websocket_connect(f"/ws/projects/{pid}") as ws:
        ws.receive_json()
    assert no_token.value.code == 4401
    tok_b = hb["Authorization"].split()[1]
    with (
        pytest.raises(WebSocketDisconnect) as no_access,
        c.websocket_connect(f"/ws/projects/{pid}?access_token={tok_b}") as ws,
    ):
        ws.receive_json()
    assert no_access.value.code == 4404
    tok_a = ha["Authorization"].split()[1]
    with c.websocket_connect(f"/ws/projects/{pid}?access_token={tok_a}") as ws:
        ws.send_text("ping")
    # owner can delete
    assert c.delete(f"{API}/projects/{pid}", headers=ha).status_code == 204


def test_workspace_roles(auth_client: TestClient) -> None:
    c = auth_client
    ha, hb = signup(c, "owner@example.com"), signup(c, "viewer@example.com")
    ws = c.post(f"{API}/workspaces", json={"name": "Studio"}, headers=ha).json()
    assert ws["role"] == "owner"
    r = c.post(
        f"{API}/workspaces/{ws['id']}/members",
        json={"email": "viewer@example.com", "role": "viewer"},
        headers=ha,
    )
    assert r.status_code == 200, r.text
    hw = {**ha, "X-Workspace-ID": ws["id"]}
    pid = c.post(f"{API}/projects", json={"name": "Team"}, headers=hw).json()["id"]
    hbw = {**hb, "X-Workspace-ID": ws["id"]}
    assert c.get(f"{API}/projects/{pid}", headers=hb).status_code == 200  # viewer reads
    r = c.patch(f"{API}/projects/{pid}", json={"name": "renamed"}, headers=hbw)
    assert r.status_code == 403 and r.json()["error"]["code"] == "forbidden"
    # viewer cannot manage members; promote to editor -> can write but not delete the project
    assert (
        c.post(
            f"{API}/workspaces/{ws['id']}/members",
            json={"email": "owner@example.com", "role": "viewer"},
            headers=hb,
        ).status_code
        == 403
    )
    c.post(
        f"{API}/workspaces/{ws['id']}/members",
        json={"email": "viewer@example.com", "role": "editor"},
        headers=ha,
    )
    assert c.patch(f"{API}/projects/{pid}", json={"name": "renamed"}, headers=hbw).status_code == 200
    assert c.delete(f"{API}/projects/{pid}", headers=hbw).status_code == 403
    # the last owner cannot leave
    owner_id = c.get(f"{API}/me", headers=ha).json()["user"]["id"]
    assert c.delete(f"{API}/workspaces/{ws['id']}/members/{owner_id}", headers=ha).status_code == 409
    # foreign workspace header -> 404
    other = c.get(f"{API}/me", headers=hb).json()["workspaces"][0]["id"]
    assert c.get(f"{API}/projects", headers={**ha, "X-Workspace-ID": other}).status_code == 404


def test_api_keys(auth_client: TestClient) -> None:
    c = auth_client
    h = signup(c, "dev@example.com")
    r = c.post(f"{API}/keys", json={"name": "ci", "mode": "test"}, headers=h)
    assert r.status_code == 201
    key = r.json()["key"]
    assert key.startswith("de_test_") and r.json()["last4"] == key[-4:]
    listed = c.get(f"{API}/keys", headers=h).json()["items"]
    assert len(listed) == 1 and "key" not in listed[0] and listed[0]["prefix"] == "de_test_"
    hk = {"Authorization": f"Bearer {key}"}
    assert c.get(f"{API}/me", headers=hk).json()["auth"]["kind"] == "api_key"
    pid = c.post(f"{API}/projects", json={"name": "via key"}, headers=hk).json()["id"]
    assert c.get(f"{API}/projects/{pid}", headers=h).status_code == 200  # same user, same workspace
    # test keys may only use the fake backend
    _, _, lock_id, shot = project_scene_lock(c, hk)
    r = c.post(
        f"{API}/locks/{lock_id}/shots/{shot}/renders",
        json={"backend": "wan22_vace", "tier": "draft"},
        headers=hk,
    )
    assert r.status_code == 403
    assert c.delete(f"{API}/keys/{listed[0]['id']}", headers=h).status_code == 204
    assert c.get(f"{API}/me", headers=hk).status_code == 401
    assert c.delete(f"{API}/keys/key_missing", headers=h).status_code == 404


def test_render_quota_signed_urls_idempotency_usage(auth_client: TestClient) -> None:
    c = auth_client
    h = signup(c, "maker@example.com")
    _, _, lock_id, shot = project_scene_lock(c, h)
    url = f"{API}/locks/{lock_id}/shots/{shot}/renders"
    # free plan: only draft renders
    r = c.post(url, json={"backend": "fake_local", "tier": "high"}, headers=h)
    assert r.status_code == 429 and r.json()["error"]["code"] == "quota_exceeded"
    assert r.json()["error"]["retry_after_s"] > 0 and int(r.headers["retry-after"]) > 0
    body = {"backend": "fake_local", "tier": "draft", "seed": 7, "auto_retry": {"enabled": False}}
    r1 = c.post(url, json=body, headers={**h, "Idempotency-Key": "render-1"})
    assert r1.status_code == 202, r1.text
    r2 = c.post(url, json=body, headers={**h, "Idempotency-Key": "render-1"})
    assert r2.status_code == 202 and r2.json() == r1.json() and r2.headers["idempotent-replayed"] == "true"
    r3 = c.post(url, json={**body, "seed": 8}, headers={**h, "Idempotency-Key": "render-1"})
    assert r3.status_code == 409 and r3.json()["error"]["code"] == "idempotency_conflict"
    job = wait_job(c, r1.json()["job_id"], h, timeout=300)
    assert job["status"] == "succeeded", job
    rid = job["result"]["render_id"]
    render = c.get(f"{API}/renders/{rid}", headers=h).json()
    video_url = render["urls"]["video"]
    assert video_url.startswith("/files/_s/")
    assert c.get(video_url).status_code == 200  # signed: no bearer needed
    unsigned = "/files/" + video_url.split("/", 6)[6]
    assert c.get(unsigned).status_code == 401
    assert c.get(unsigned, headers=h).status_code == 200  # bearer with access also works
    assert c.get(unsigned, headers=signup(c, "other@example.com")).status_code == 404
    tampered = video_url.replace("/renders/", "/renderz/")
    assert c.get(tampered).status_code == 403
    # usage metering matches the render record (frames / fps)
    u = c.get(f"{API}/usage", headers=h).json()
    secs = render["frames"] / render["fps"]
    assert u["renders"] == 1 and abs(u["output_seconds"]["fast"] - secs) < 1e-3
    assert abs(u["credits"] - secs) < 1e-3 and u["plan"] == "free"
    assert u["quota"]["fast"]["remaining_seconds"] == pytest.approx(30 - secs, abs=1e-3)
    assert c.get(f"{API}/usage?period=2027-13", headers=h).status_code == 400
    # upgrade -> high tier allowed
    r = c.post(f"{API}/billing/subscription", json={"plan": "pro"}, headers=h)
    assert r.status_code == 200 and r.json()["plan"] == "pro"
    r = c.post(url, json={**body, "tier": "high"}, headers=h)
    assert r.status_code != 429, r.text
    # provenance endpoint works for the owner only
    assert c.get(f"{API}/renders/{rid}/provenance", headers=h).status_code == 200
    assert c.get(f"{API}/renders/{rid}/provenance", headers=signup(c, "x@example.com")).status_code == 404


def test_moderation_blocks_prompts(auth_client: TestClient) -> None:
    c = auth_client
    h = signup(c, "mod@example.com")
    pid = c.post(f"{API}/projects", json={"name": "p"}, headers=h).json()["id"]
    r = c.post(
        f"{API}/projects/{pid}/scenes:generate", json={"prompt": "a deepfake of a real politician"}, headers=h
    )
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["code"] == "content_blocked" and err["details"][0]["category"] == "real_person_deepfake"
    r = c.post(
        f"{API}/projects/{pid}/scenes:generate",
        json={"prompt": "shooting a film, kill the lights"},
        headers=h,
    )
    assert r.status_code == 201, r.text
    sid = r.json()["scene_id"]
    r = c.post(
        f"{API}/scenes/{sid}/chat-edit", json={"base_version": 1, "instruction": "add a beheading"}, headers=h
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "content_blocked"


def test_admin_metrics_gdpr(auth_client: TestClient) -> None:
    c = auth_client
    hu = signup(c, "user@example.com")
    ha = signup(c, "admin@example.com")
    assert c.get(f"{API}/admin/summary", headers=hu).status_code == 403
    s = c.get(f"{API}/admin/summary", headers=ha).json()
    assert s["users"]["total"] == 2 and s["users"]["admins"] == 1
    assert c.get("/metrics").status_code == 401
    assert c.get("/metrics", headers=hu).status_code == 403
    m = c.get("/metrics", headers=ha)
    assert m.status_code == 200 and "de_http_requests_total" in m.text
    # GDPR export + deletion
    pid, sid, _, _ = project_scene_lock(c, hu)
    assert c.patch(f"{API}/me", json={"training_opt_in": True}, headers=hu).json()["user"]["training_opt_in"]
    r = c.get(f"{API}/me/export", headers=hu)
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    names = zipfile.ZipFile(io.BytesIO(r.content)).namelist()
    assert "account.json" in names and f"projects/{pid}/project.json" in names
    assert any(n.startswith(f"projects/{pid}/scenes/{sid}/") for n in names)
    assert c.delete(f"{API}/me", headers=hu).status_code == 400  # needs confirm
    r = c.delete(f"{API}/me?confirm=true", headers=hu)
    assert r.status_code == 200 and pid in r.json()["deleted_projects"]
    assert c.get(f"{API}/me", headers=hu).status_code == 401
    assert c.get(f"{API}/projects/{pid}", headers=ha).status_code == 404  # gone for everyone
    assert c.post(f"{API}/auth/login", json={"email": "user@example.com", "password": PW}).status_code == 401


def test_rate_limits(api_settings: Settings, tmp_path: Path) -> None:
    app = make_app(
        api_settings, psettings(tmp_path, rate_limit_enabled_raw=True, anon_burst=3, anon_rate_per_s=0.01)
    )
    with TestClient(app) as c:
        codes = [c.get(f"{API}/health").status_code for _ in range(5)]
        assert codes[:3] == [200, 200, 200] and codes[-1] == 429
        r = c.get(f"{API}/health")
        assert r.json()["error"]["code"] == "rate_limited" and r.json()["error"]["retry_after_s"] > 0
    app.state.ctx.runner.shutdown(wait=True)


def test_openapi_documents_auth(auth_client: TestClient) -> None:
    doc = auth_client.get(f"{API}/openapi.json").json()
    assert doc["components"]["securitySchemes"]["bearerAuth"]["scheme"] == "bearer"
    assert doc["security"] == [{"bearerAuth": []}]
    assert doc["paths"]["/api/v1/health"]["get"]["security"] == []
    assert {t["name"] for t in doc["tags"]} >= {"auth", "billing", "provenance", "exports"}
    gen = doc["paths"]["/api/v1/projects/{project_id}/scenes:generate"]["post"]
    assert any(p["name"] == "Idempotency-Key" for p in gen["parameters"])
