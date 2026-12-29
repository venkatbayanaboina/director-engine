"""Platform endpoints with auth disabled (local dev default): existing behaviour unchanged, local
metering, admin summary, /metrics, moderation, idempotency, provenance endpoint after labelling."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.test_api_renders import short_scene_lock, wait_job
from tests.test_api_scenes import API, make_project


def test_local_mode_basics(client: TestClient) -> None:
    cfg = client.get(f"{API}/platform/config").json()
    assert cfg["auth_enabled"] is False and cfg["features"]["closed_api_tier"] is False
    assert client.get(f"{API}/me").json() == {"auth_enabled": False, "user": None}
    assert client.get(f"{API}/keys").status_code == 401  # keys need an account even locally
    plans = client.get(f"{API}/plans").json()["items"]
    assert [p["id"] for p in plans] == ["free", "creator", "pro", "api"]
    assert client.get(f"{API}/moderation/policy").json()["version"] == "policy-v1"
    assert client.get(f"{API}/platform/closed-api-tier").json()["enabled"] is False
    r = client.post(f"{API}/billing/webhooks/dev", content=b"{}")
    assert r.status_code == 503 and r.json()["error"]["code"] == "not_configured"
    assert client.post(f"{API}/billing/webhooks/stripe", content=b"{}").status_code == 404
    # accounts can still be created; a token is honoured for /me
    r = client.post(f"{API}/auth/signup", json={"email": "solo@example.com", "password": "local password"})
    tok = r.json()["session"]["token"]
    assert client.get(f"{API}/me", headers={"Authorization": f"Bearer {tok}"}).json()["user"]["email"]
    # unchanged core behaviour: projects listed without auth
    pid = make_project(client)
    assert pid in [p["id"] for p in client.get(f"{API}/projects").json()["items"]]


def test_moderation_and_idempotency_local(client: TestClient) -> None:
    pid = make_project(client)
    r = client.post(f"{API}/projects/{pid}/scenes:generate", json={"prompt": "graphic gore in a cellar"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "content_blocked"
    h = {"Idempotency-Key": "gen-1"}
    r1 = client.post(f"{API}/projects/{pid}/scenes:generate", json={"prompt": "a quiet beach"}, headers=h)
    r2 = client.post(f"{API}/projects/{pid}/scenes:generate", json={"prompt": "a quiet beach"}, headers=h)
    assert r1.status_code == 201 and r2.status_code == 201 and r1.json()["scene_id"] == r2.json()["scene_id"]
    assert r2.headers.get("idempotent-replayed") == "true"
    assert len(client.get(f"{API}/projects/{pid}").json()["scenes"]) == 1
    bad = client.post(
        f"{API}/projects/{pid}/scenes:generate", json={"prompt": "x"}, headers={"Idempotency-Key": ""}
    )
    assert bad.status_code in (400, 201)


def test_metering_admin_metrics_and_provenance(client: TestClient) -> None:
    _, _, lock_id, shot = short_scene_lock(client)
    r = client.post(
        f"{API}/locks/{lock_id}/shots/{shot}/renders",
        json={"backend": "fake_local", "tier": "draft", "auto_retry": {"enabled": False}},
    )
    job = wait_job(client, r.json()["job_id"], timeout=300)
    assert job["status"] == "succeeded", job
    rid = job["result"]["render_id"]
    render = client.get(f"{API}/renders/{rid}").json()
    u = client.get(f"{API}/usage").json()
    assert u["plan"] == "local" and u["renders"] == 1
    assert abs(u["output_seconds"]["fast"] - render["frames"] / render["fps"]) < 1e-3
    s = client.get(f"{API}/admin/summary").json()
    assert s["jobs"]["by_type"].get("render", 0) >= 1 and s["costs"]["all_time"]["renders"] == 1
    text = client.get("/metrics").text
    assert (
        'de_jobs{status="succeeded",type="render"}' in text
        and "de_http_request_duration_seconds_bucket" in text
    )
    assert 'route="/api/v1/renders/{render_id}"' in text
    # the render pipeline labels every delivered video after scoring (FR-PLT-06 / CMP-04)
    ctx = client.app.state.ctx  # type: ignore[attr-defined]
    plat = client.app.state.platform  # type: ignore[attr-defined]
    assert str(ctx.store.ws.root) in str(plat.settings.keys_dir(ctx.store.ws.root))
    p1 = client.get(f"{API}/renders/{rid}/provenance").json()
    assert p1["labelled"] is True and p1["provenance"]["c2pa"] is True
    assert ctx.store.get_render(rid).params["provenance"]["c2pa"] is True
    assert p1["verification"]["c2pa"]["trusted"] and p1["verification"]["watermark"]["matches_render"]
    assert client.get(render["urls"]["video"]).status_code == 200
    assert client.get(f"{API}/renders/rnd_missing/provenance").status_code == 404
