# Production operations (P8 platform)

Status: **local-first**. Every platform feature works on a laptop with dev implementations. Items
marked **PENDING** need an account, a certificate, a contract or a lawyer and are owned by the user.

## 1. Switches (environment)

| Variable | Default | Effect |
|---|---|---|
| `DE_AUTH_ENABLED` | `false` | Require `Authorization: Bearer` (session `des_…` or API key `de_live_…`/`de_test_…`) on every non-public route; per-project authorization; admin-only `/metrics` and `/admin/*`. |
| `DE_ADMIN_EMAILS` | — | Comma list; matching accounts get `is_admin`. |
| `DE_SIGNUP_ENABLED` | `true` | Allow `POST /auth/signup`. |
| `DE_SESSION_TTL_S` | 14 days | Session token lifetime. |
| `DE_RATE_LIMIT_ENABLED` / `DE_QUOTAS_ENABLED` / `DE_SIGNED_URLS` | follow `DE_AUTH_ENABLED` | Token buckets, plan quotas, signed `/files` URLs. |
| `DE_RATE_LIMIT_BACKEND` | `memory` | `redis` is **PENDING** (`RedisRateLimiter` stub). |
| `DE_SIGNED_URL_SECRET` | random per process | ≥ 16 bytes, from the secret manager. Without it signed URLs die on restart. |
| `DE_SIGNED_URL_TTL_S` | 3600 | Signed media URL lifetime (rounded to 15-min windows for caching). |
| `DE_BILLING_PROVIDER` | `dev` | `dev` (local state machine) or `stripe` (**PENDING** skeleton). |
| `DE_BILLING_WEBHOOK_SECRET`, `DE_STRIPE_SECRET_KEY` | — | Webhook HMAC secret / Stripe key. |
| `DE_MODERATION_ENABLED`, `DE_MODERATION_POLICY` | `true`, `app/platform/policy_v1.json` | Prompt moderation (400 `content_blocked`). |
| `DE_PROVENANCE_ENABLED`, `DE_WATERMARK_KEY`, `DE_WATERMARK_ISSUER` | `true` | Invisible watermark + C2PA. Set a private `DE_WATERMARK_KEY` in production. |
| `DE_C2PA_CERT`, `DE_C2PA_KEY`, `DE_C2PA_TSA_URL` | — | CA-issued signing chain (PEM), key, RFC 3161 TSA. Without them a self-signed dev CA + leaf is generated in `workspace/keys/`. |
| `DE_TRACING` | `none` | `log` emits span records; `otel` is **PENDING**. |
| `DE_OAUTH_PROVIDERS` + `DE_OAUTH_<NAME>_CLIENT_ID/_SECRET` | — | OAuth/OIDC providers. Code exchange **PENDING** (returns 501). |
| `DE_FEATURE_CLOSED_API_TIER` | `false` | Closed-API vendor tier (stubs only). |

## 2. Run the container

```bash
cp deploy/.env.example deploy/.env      # fill in secrets; never commit it
docker compose -f deploy/docker-compose.yml --env-file deploy/.env up --build
```

`deploy/Dockerfile` is multi-stage (node build → uv-resolved venv → slim runtime), runs as UID 10001
with a read-only root filesystem, `tini` as PID 1, and serves the built web UI from `/app/web`. State
lives in the `/data` volume (`DE_WORKSPACE=/data/workspace`). GPU workers and Blender are not part of
the image.

## 3. Managed services — PENDING

The compose file starts Postgres, MinIO and Redis so adapters can be developed, but the API still uses
SQLite + the local volume. To go multi-instance:

1. **Postgres** — port `app/store/db.py` (P6 owns it) and `app/platform/db.py` migrations; the
   platform SQL uses only portable types. Needs a managed Postgres account.
2. **S3 / R2** — media storage + presigned URLs (replaces `UrlSigner` for media). Needs a bucket.
3. **Redis** — `RedisRateLimiter`, idempotency store and job queue. Needs a managed Redis.
4. **OpenTelemetry** — `make_tracer("otel")` + a collector endpoint.
5. **Secrets** — `DE_SIGNED_URL_SECRET`, `DE_WATERMARK_KEY`, webhook secret, C2PA key in a secret
   manager; never in env files on disk in production.

## 4. Auth model

- Passwords: scrypt (N=2¹⁴, r=8, p=1, 16-byte salt). Tokens are 256-bit random; only SHA-256 hashes
  are stored. API keys keep `prefix` + `last4` for display.
- Every user gets a personal workspace (`owner`). Shared workspaces have `owner`/`editor`/`viewer`:
  GET → viewer, writes → editor, project DELETE / member management → owner. `X-Workspace-ID` selects
  the workspace for creates and lists.
- Ownership lives in `platform_resource_owner` (project → workspace). Child ids (scene, lock, render,
  job, pass) resolve to their project. Foreign resources return **404** (existence is not leaked).
- Projects created before auth was enabled have no owner row: admin-only until assigned with
  `POST /api/v1/admin/projects/{id}/owner`.
- `de_test_` keys may only use `backend=fake_local` (no GPU spend).

## 5. Plans, metering, billing

Plans (`GET /api/v1/plans`, docs/01 §7): free / creator $24 / pro $79 / api (metered $0.10 fast,
$0.25 hq per output second). Usage = `frames / fps` per render, recorded in `platform_usage_ledger`
(survives project deletion). `GET /api/v1/usage?period=YYYY-MM`. Quota or tier violations return 429
`quota_exceeded` with `retry_after_s` (seconds to the next period). Upgrades are immediate with a
proration line; downgrades/cancels apply at period end. Webhooks: `POST /api/v1/billing/webhooks/{dev|stripe}`
with `t=<unix>,v1=<hex HMAC-SHA256("t.payload")>` (300 s tolerance), deduplicated by event id.
**PENDING:** Stripe account, products/prices, real Checkout + Customer Portal.

## 6. Provenance

`label_output(video, render)` embeds a 64-bit spread-spectrum watermark (16-bit issuer ‖ 48-bit
render-id hash, CRC-16) in block-DCT luma, re-encodes, then signs a C2PA manifest
(`c2pa.created`, `trainedAlgorithmicMedia`, model versions, seed) into the MP4. If signing fails a
`<video>.c2pa.json` sidecar is written (`sidecar_pending`). `GET /api/v1/renders/{id}/provenance`
verifies both. Watermark survives MP4 re-encode and 0.5–1.3× resize at ≥ 480p; below the 128 px
canonical size (e.g. 320×180 at 0.5×) it is not reliable. **PENDING:** CA-issued C2PA signing
certificate (on the C2PA trust list) and a TSA.

## 7. Moderation

`RuleModerator` with versioned `policy_v1.json` (block: sexual content involving minors, sexual
violence, explicit sexual content, real-person deepfakes, graphic violence, hate; flag: nudity,
torture). Applied to generate/import/chat-edit/patch text and `shot_prompt_override`. Decisions are
logged with a SHA-256 of the text, never the text. Test set: `app/platform/moderation_testset.jsonl`
(precision 1.0 on 49 cases). **PENDING:** output (frame) moderation model, CSAM hash matching
(e.g. a hash-list partner), slur lexicon (`hashed_terms`), human review queue.

## 8. Observability

`GET /metrics` (Prometheus text; admin-only with auth): request counts and latency histograms by route
template, jobs by type/status, GPU seconds, cost estimates, renders, approved shots, cost per approved
shot, users, moderation blocks. `GET /api/v1/admin/summary` returns the same as JSON. Logs are JSON
with `request_id`.

## 9. GDPR

`GET /api/v1/me/export` → zip with account, workspaces, key metadata, sessions, subscriptions, usage,
moderation decisions and every owned project (scene versions, locks, renders, scores, jobs, LLM call
records). `DELETE /api/v1/me?confirm=true` deletes the account and projects in sole-owner workspaces;
projects in shared workspaces stay with the other members. The usage ledger is retained (billing
records) without the user id link.

## 10. Before launch checklist (user)

- [ ] Stripe account + webhook secret; tax settings
- [ ] CA-issued C2PA certificate + TSA URL
- [ ] OAuth app registrations (Google/GitHub) and redirect URIs
- [ ] Managed Postgres / S3 / Redis / queue, secret manager, OTel collector
- [ ] Output moderation vendor and CSAM hash-matching agreement
- [ ] Lawyer review of `docs/ops/terms-draft.md` (CMP-07)
- [ ] Closed-API vendor accounts and real prices (if the tier is enabled)
