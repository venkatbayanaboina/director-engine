"""Unit tests: password hashing, tokens, workspaces, OAuth link-or-create, rate limiter, signed URLs,
idempotency, metering + billing state machine, webhooks, moderation test set, metrics, closed-API tier."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from app.ids import new_id
from app.platform import auth as A
from app.platform.billing import (
    BillingError,
    DevBillingProvider,
    StripeBillingProvider,
    record_event_once,
    sign_payload,
    verify_signature,
)
from app.platform.closed_api_tier import ClosedApiError, ClosedApiRequest, ClosedApiTier, DbCostMeter
from app.platform.db import migrate_platform, platform_schema_version
from app.platform.idempotency import IdempotencyStore, is_job_start
from app.platform.metering import (
    PeriodError,
    current_period,
    quota_check,
    render_seconds,
    seconds_until_next_period,
    sync_ledger,
    usage,
    validate_period,
)
from app.platform.moderation import RuleModerator, load_moderator, normalize, texts_to_moderate
from app.platform.observability import LogTracer, Metrics, admin_summary, render_prometheus, route_label
from app.platform.ratelimit import InMemoryRateLimiter, RedisRateLimiter, make_rate_limiter
from app.platform.settings import POLICY_PATH
from app.platform.signed_urls import UrlSigner
from app.store import Store, open_store
from app.store.db import Database, utc_now

TESTSET = Path(__file__).resolve().parents[1] / "app" / "platform" / "moderation_testset.jsonl"


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Store]:
    s = open_store(tmp_path / "ws")
    migrate_platform(s.db)
    yield s
    s.db.close()


@pytest.fixture
def db(store: Store) -> Database:
    return store.db


# ---------------------------------------------------------------- auth
def test_password_hashing() -> None:
    h = A.hash_password("a long passphrase")
    assert h.startswith("scrypt$16384$8$1$") and "a long passphrase" not in h
    assert A.verify_password("a long passphrase", h)
    assert not A.verify_password("a long passphrasE", h)
    assert A.hash_password("a long passphrase") != h  # per-user salt
    assert not A.verify_password("x", None) and not A.verify_password("x", "garbage")
    assert not A.verify_password("x", A._DUMMY_HASH)


def test_accounts_sessions_keys(db: Database) -> None:
    svc = A.AccountService(db, session_ttl_s=60, admin_emails={"boss@example.com"})
    with pytest.raises(A.AuthError):
        svc.create_user("not-an-email", "long enough pw")
    with pytest.raises(A.AuthError):
        svc.create_user("x@example.com", "short")
    u = svc.create_user("X@Example.com", "long enough pw")
    assert u.email == "x@example.com" and not u.is_admin
    assert svc.create_user("boss@example.com", "long enough pw").is_admin
    with pytest.raises(A.AuthError) as e:
        svc.authenticate("x@example.com", "wrong password")
    assert e.value.status == 401
    assert svc.authenticate("x@example.com", "long enough pw").id == u.id
    token, _ = svc.create_session(u.id)
    row = db.one("SELECT token_hash FROM platform_sessions")
    assert row is not None and row["token_hash"] == A.token_hash(token) and token not in str(dict(row))
    p = svc.resolve_token(token)
    assert p is not None and p.user_id == u.id and p.auth == "session" and p.roles[p.workspace_id] == "owner"
    db.execute("UPDATE platform_sessions SET expires_at = 0")
    assert svc.resolve_token(token) is None  # expired
    key, rec = svc.create_api_key(u.id, svc.personal_workspace(u.id), "ci", "live")
    assert key.startswith("de_live_") and rec.last4 == key[-4:]
    stored = db.one("SELECT * FROM platform_api_keys")
    assert stored is not None and key not in json.dumps(dict(stored))
    kp = svc.resolve_token(key)
    assert kp is not None and kp.key_id == rec.id and kp.rate_key == f"key:{rec.id}"
    svc.revoke_api_key(u.id, rec.id)
    assert svc.resolve_token(key) is None
    assert svc.resolve_token("random") is None


def test_workspaces_and_oauth(db: Database) -> None:
    svc = A.AccountService(db, session_ttl_s=60)
    a = svc.create_user("a@example.com", "long enough pw")
    b = svc.create_user("b@example.com", "long enough pw")
    ws = svc.create_workspace(a.id, "Team")
    with pytest.raises(A.AuthError):
        svc.set_member(b.id, ws.id, "b@example.com", "owner")  # not an owner
    with pytest.raises(A.AuthError):
        svc.set_member(a.id, svc.personal_workspace(a.id), "b@example.com", "editor")  # personal
    svc.set_member(a.id, ws.id, "b@example.com", "editor")
    svc.require_role(b.id, ws.id, "editor")
    with pytest.raises(A.AuthError) as e:
        svc.require_role(b.id, ws.id, "owner")
    assert e.value.status == 403
    with pytest.raises(A.AuthError):
        svc.set_member(a.id, ws.id, "a@example.com", "viewer")  # would leave no owner
    assert {m["email"] for m in svc.members(ws.id)} == {"a@example.com", "b@example.com"}
    svc.remove_member(b.id, ws.id, b.id)  # leave
    assert ws.id not in svc.roles(b.id)
    # OAuth: link by verified email, then sign in by subject
    ident = A.OAuthIdentity(provider="google", subject="123", email="a@example.com", email_verified=True)
    assert svc.login_with_identity(ident).id == a.id
    assert svc.login_with_identity(ident.model_copy(update={"email": "changed@example.com"})).id == a.id
    new = svc.login_with_identity(
        A.OAuthIdentity(provider="github", subject="9", email="n@example.com", email_verified=True)
    )
    assert new.email == "n@example.com"
    with pytest.raises(A.AuthError):
        svc.login_with_identity(A.OAuthIdentity(provider="github", subject="10", email="z@example.com"))
    prov = A.oauth_providers(["google", "unknown"])
    assert set(prov) == {"google"} and not prov["google"].configured
    with pytest.raises(A.AuthError):
        prov["google"].exchange_code("code", "http://localhost/cb")


# ---------------------------------------------------------------- rate limits, signed URLs, idempotency
def test_token_bucket() -> None:
    now = [0.0]
    rl = InMemoryRateLimiter(clock=lambda: now[0])
    got = [rl.hit("k", rate_per_s=1.0, burst=3).allowed for _ in range(4)]
    assert got == [True, True, True, False]
    d = rl.hit("k", rate_per_s=1.0, burst=3)
    assert not d.allowed and 0 < d.retry_after_s <= 1.0
    now[0] = 2.0
    assert rl.hit("k", rate_per_s=1.0, burst=3).allowed
    assert rl.hit("other", rate_per_s=1.0, burst=3).allowed
    assert isinstance(make_rate_limiter("memory"), InMemoryRateLimiter)
    with pytest.raises(NotImplementedError):
        RedisRateLimiter("redis://x").hit("k", rate_per_s=1, burst=1)


def test_signed_urls() -> None:
    s = UrlSigner(b"0123456789abcdef0123", ttl_s=600)
    url = s.sign("/files/projects/prj_x/locks/l/passes/shot_1/depth/", now=1000.0)
    sp = UrlSigner.parse(url + "frame_0001.png")
    assert sp is not None and s.verify(sp, now=1000.0)
    assert not s.verify(sp, now=sp.exp + 1)  # expired
    other = UrlSigner.parse(url.replace("shot_1", "shot_2") + "frame_0001.png")
    assert other is not None and not s.verify(other, now=1000.0)
    evil = UrlSigner.parse(url + "../../../db.sqlite")
    assert evil is not None and not s.verify(evil, now=1000.0)
    assert not UrlSigner(b"another-secret-key!!").verify(sp, now=1000.0)
    assert s.sign("/api/v1/x") == "/api/v1/x" and s.sign(url) == url
    assert s.sign_json({"a": ["/files/projects/p/v.mp4", 3]}, now=1000.0)["a"][0].startswith("/files/_s/")
    with pytest.raises(ValueError):
        UrlSigner(b"short")


def test_idempotency_store(db: Database) -> None:
    st = IdempotencyStore(db, ttl_s=60)
    b = st.begin("u", "POST", "/p", "k1", b"{}")
    assert b.state == "new"
    assert st.begin("u", "POST", "/p", "k1", b"{}").state == "in_progress"
    assert st.begin("u", "POST", "/p", "k1", b"{1}").state == "conflict"
    st.complete(b.key_hash, 202, "application/json", b'{"job_id":"j"}')
    r = st.begin("u", "POST", "/p", "k1", b"{}")
    assert r.state == "replay" and r.response is not None and r.response.body == b'{"job_id":"j"}'
    assert st.begin("other-user", "POST", "/p", "k1", b"{}").state == "new"
    b5 = st.begin("u", "POST", "/p", "k5", b"")
    st.complete(b5.key_hash, 500, "application/json", b"{}")  # 5xx not stored
    assert st.begin("u", "POST", "/p", "k5", b"").state == "new"
    db.execute("UPDATE platform_idempotency SET created_epoch = 0")
    assert st.begin("u", "POST", "/p", "k1", b"{}").state == "new"  # expired after TTL
    assert is_job_start("POST", "/api/v1/locks/lck_1/shots/s/renders")
    assert is_job_start("POST", "/api/v1/projects/prj_1/scenes:generate")
    assert not is_job_start("GET", "/api/v1/locks/lck_1/shots/s/renders")


# ---------------------------------------------------------------- metering + billing
def _render(
    store: Store, project_id: str, tier: str, frames: int, fps: int, created: str | None = None
) -> str:
    rid = new_id("rnd")
    store.db.execute(
        "INSERT INTO renders(id, project_id, lock_id, shot_id, backend, model_versions, tier, seed, prompt, "
        "template_version, frames, fps, resolution, params, video_path, gpu, attempts, created_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            rid,
            project_id,
            "lck_x",
            "shot_1",
            "fake_local",
            "{}",
            tier,
            1,
            "p",
            "vp-1",
            frames,
            fps,
            "[64,64]",
            "{}",
            "v.mp4",
            json.dumps({"cost_estimate_usd": 0.05}),
            "[]",
            created or utc_now(),
        ),
    )
    return rid


def test_metering_and_quotas(store: Store) -> None:
    db = store.db
    p = store.create_project("p")
    store.db.execute(
        "INSERT INTO platform_resource_owner VALUES (?, 'project', 'usr_a', 'wsp_a', ?)", (p.id, utc_now())
    )
    _render(store, p.id, "draft", 49, 24)  # 2.0417 s fast
    _render(store, p.id, "high", 81, 16)  # 5.0625 s hq
    _render(store, p.id, "standard", 48, 24, created="2001-01-01T00:00:00.000Z")  # other period
    assert render_seconds(49, 24) == pytest.approx(49 / 24)
    u = usage(db, "wsp_a", current_period())
    assert u["renders"] == 2
    assert u["output_seconds"] == {
        "fast": pytest.approx(49 / 24, abs=1e-3),
        "hq": pytest.approx(81 / 16, abs=1e-3),
    }
    assert u["credits"] == pytest.approx(49 / 24 + 2.5 * 81 / 16, abs=1e-3)
    assert u["plan"] == "free" and u["quota"]["hq"]["included_seconds"] == 0.0
    assert usage(db, "wsp_a", "2001-01")["output_seconds"]["fast"] == pytest.approx(2.0)
    assert usage(db, "wsp_other", current_period())["renders"] == 0
    # ledger survives project deletion
    store.delete_project(p.id)
    assert usage(db, "wsp_a", current_period())["renders"] == 2
    assert sync_ledger(db) == 0
    ok, _ = quota_check(db, "wsp_a", "draft")
    assert ok
    ok, msg = quota_check(db, "wsp_a", "high")
    assert not ok and "does not include" in msg
    with pytest.raises(PeriodError):
        validate_period("2027-3")
    assert validate_period(None) == current_period() and seconds_until_next_period() > 0


def test_billing_state_machine_and_webhooks(store: Store) -> None:
    db = store.db
    bp = DevBillingProvider(db, webhook_secret="whsec_test_secret")
    assert bp.get_subscription("wsp_a").plan == "free"
    s = bp.change_plan("wsp_a", "pro")  # upgrade: immediate + proration line
    assert s.plan == "pro" and s.pending_plan is None
    inv = bp.invoice("wsp_a", current_period())
    kinds = [line["kind"] for line in inv.lines]
    assert kinds[0] == "subscription" and inv.lines[0]["usd"] == 79.0
    assert "proration" in kinds or inv.total_usd >= 79.0
    s = bp.change_plan("wsp_a", "creator")  # downgrade: at period end
    assert s.plan == "pro" and s.pending_plan == "creator"
    assert bp.roll_period("wsp_a").plan == "creator"
    s = bp.cancel("wsp_a")
    assert s.status == "canceling" and bp.roll_period("wsp_a").plan == "free"
    with pytest.raises(BillingError):
        bp.change_plan("wsp_a", "enterprise")
    # metered API plan invoice
    p = store.create_project("api")
    db.execute(
        "INSERT INTO platform_resource_owner VALUES (?, 'project', 'u', 'wsp_api', ?)", (p.id, utc_now())
    )
    _render(store, p.id, "standard", 160, 16)  # 10 s fast
    bp.change_plan("wsp_api", "api")
    inv = bp.invoice("wsp_api", current_period())
    metered = [line for line in inv.lines if line["kind"] == "metered"]
    assert metered and metered[0]["usd"] == pytest.approx(1.0)
    # webhook signatures
    payload = json.dumps(
        {"id": "evt_1", "type": "subscription.updated", "data": {"workspace_id": "wsp_b", "plan": "creator"}}
    ).encode()
    header = sign_payload("whsec_test_secret", payload)
    ev = bp.verify_webhook(payload, {"de-signature": header})
    assert record_event_once(db, "dev", ev, payload) and not record_event_once(db, "dev", ev, payload)
    bp.handle_event(ev)
    assert bp.get_subscription("wsp_b").plan == "creator"
    for bad in (None, "t=1,v1=00", sign_payload("wrong", payload)):
        with pytest.raises(BillingError):
            verify_signature("whsec_test_secret", payload, bad)
    with pytest.raises(BillingError):
        verify_signature("whsec_test_secret", payload, sign_payload("whsec_test_secret", payload, 1))  # stale
    stripe = StripeBillingProvider(db, None, "whsec_s")
    with pytest.raises(BillingError) as e:
        stripe.change_plan("wsp_a", "pro")
    assert e.value.code == "not_configured"
    sp = json.dumps(
        {
            "id": "evt_s",
            "type": "customer.subscription.updated",
            "data": {"object": {"metadata": {"workspace_id": "wsp_s", "plan": "pro"}}},
        }
    ).encode()
    ev = stripe.verify_webhook(sp, {"stripe-signature": sign_payload("whsec_s", sp)})
    stripe.handle_event(ev)
    assert stripe.get_subscription("wsp_s").plan == "pro"


# ---------------------------------------------------------------- moderation
def test_moderation_testset_precision() -> None:
    mod = load_moderator(POLICY_PATH)
    cases = [json.loads(line) for line in TESTSET.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(cases) >= 40
    tp = fp = fn = 0
    wrong = []
    for c in cases:
        got = mod.check_text(c["text"]).decision
        if got != c["expected"]:
            wrong.append((c["id"], c["expected"], got))
        tp += got == "block" and c["expected"] == "block"
        fp += got == "block" and c["expected"] != "block"
        fn += got != "block" and c["expected"] == "block"
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    assert precision == 1.0 and recall >= 0.95, (precision, recall, wrong)
    assert len(wrong) <= 1, wrong
    benign = [c for c in cases if c["expected"] == "allow"]
    assert len(benign) >= 20  # look-alikes are part of the set


def test_moderation_normalization_and_fields() -> None:
    mod = RuleModerator(json.loads(POLICY_PATH.read_text(encoding="utf-8")))
    assert normalize("N.U.D.E  Statue\u200b") == "nude statue"
    assert mod.check_text("p0rn0graphic").decision == "block"
    assert mod.check_text("").decision == "allow"
    assert mod.version == "policy-v1"
    gen = "/api/v1/projects/prj_1/scenes:generate"
    assert texts_to_moderate(gen, {"prompt": "a", "style": "b", "options": {}}) == ["a", "b"]
    assert texts_to_moderate("/api/v1/locks/l/shots/s/renders", {"shot_prompt_override": None}) == []
    assert texts_to_moderate("/api/v1/projects/p/scenes:import", {"title": "t", "x": [{"y": "z"}]}) == [
        "t",
        "z",
    ]


# ---------------------------------------------------------------- observability
def test_metrics_and_admin_summary(db: Database, caplog: pytest.LogCaptureFixture) -> None:
    m = Metrics()
    m.observe_request("GET", "/api/v1/projects", 200, 0.02)
    m.observe_request("GET", "/api/v1/projects", 200, 3.0)
    m.inc("rate_limited", "requests")
    text = render_prometheus(m, db)
    assert 'de_http_requests_total{method="GET",route="/api/v1/projects",status="200"} 2' in text
    assert (
        'de_http_request_duration_seconds_bucket{le="0.025",method="GET",route="/api/v1/projects"} 1' in text
    )
    assert "de_cost_per_approved_shot_usd NaN" in text and "de_users_total 0" in text
    s: dict[str, Any] = admin_summary(db)
    assert s["users"]["total"] == 0 and s["costs"]["all_time"]["approved_shots"] == 0
    assert platform_schema_version(db) == 1
    assert (
        route_label("/api/v1/scenes/scn_01jh0000000000000000000000/patch", None)
        == "/api/v1/scenes/{id}/patch"
    )
    assert route_label("/assets/index.js", None) == "static"
    with caplog.at_level("INFO", logger="app.platform.trace"), LogTracer().span("work", k="v") as sp:
        sp.set_attribute("n", 1)
    assert any(getattr(r, "span", None) == "work" for r in caplog.records)


# ---------------------------------------------------------------- closed-API tier
def test_closed_api_tier(db: Database, tmp_path: Path) -> None:
    clay = tmp_path / "clay.mp4"
    clay.write_bytes(b"x")
    req = ClosedApiRequest(clay_video=clay, prompt="p", duration_s=4.0, resolution=(1280, 720))
    off = ClosedApiTier(False, DbCostMeter(db))
    with pytest.raises(ClosedApiError) as e:
        off.render("vendor_a_v2v", req, tmp_path / "out.mp4")
    assert e.value.code == "feature_disabled"
    on = ClosedApiTier(True, DbCostMeter(db))
    with pytest.raises(ClosedApiError) as e:
        on.render("vendor_a_v2v", req, tmp_path / "out.mp4")
    assert e.value.code == "not_configured"
    assert on.estimate("vendor_a_v2v", 4.0) == pytest.approx(2.0)
    assert all(not p["configured"] for p in on.list())
    DbCostMeter(db).record("closed_api:x", 4.0, 2.0, workspace_id="w", project_id=None, meta={})
    row = db.one("SELECT COUNT(*) AS n FROM platform_cost_events")
    assert row is not None and row["n"] == 1
