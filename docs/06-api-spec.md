# 06 — API Specification (v1)

| | |
|---|---|
| **Version** | 1.0 (2026-12-28) |
| **Base URL** | `http://localhost:8000/api/v1` (dev) · `https://api.<domain>/v1` (P8) |
| **Format** | JSON (UTF-8). Media is returned as URLs. |
| **Contract** | FastAPI generates OpenAPI from the code. This document is the design intent; the generated OpenAPI is authoritative once implemented. |

---

## 1. Conventions

- **IDs:** prefixed ULIDs: `prj_…`, `scn_…`, `lck_…`, `job_…`, `rnd_…`, `ast_…`.
- **Versions:** scene versions are integers. Mutating calls take `base_version`. If it isn't the latest, the server returns **409 `version_conflict`** with the latest version, and the client re-applies its change on top.
- **Auth:** none in P1–P7 (localhost only). P8: `Authorization: Bearer <api_key or session token>`.
- **Idempotency (P8):** `Idempotency-Key` header on POSTs that start jobs.
- **Time:** ISO-8601 UTC.
- **Pagination:** `?limit=50&cursor=…` → `{ "items": [...], "next_cursor": "…" | null }`.

## 2. Errors

```json
{ "error": { "code": "validation_failed", "message": "Shot duration must be between 2 and 10 seconds.",
             "details": [ { "path": "shots[0].duration_s", "issue": "out_of_range" } ],
             "request_id": "req_…" } }
```

| HTTP | `code` examples |
|---|---|
| 400 | `bad_request`, `validation_failed`, `invalid_patch` |
| 401 / 403 | `unauthorized`, `forbidden` (P8) |
| 404 | `not_found` |
| 409 | `version_conflict`, `object_locked`, `lock_immutable` |
| 422 | `llm_output_invalid` (after retries), `unsupported_backend_params` |
| 429 | `rate_limited`, `quota_exceeded` (P8) |
| 502 / 503 | `llm_unavailable`, `gpu_unavailable` |

## 3. Projects (P1)

| Method | Path | Body → Response |
|---|---|---|
| POST | `/projects` | `{ "name" }` → `Project` |
| GET | `/projects` | → list of `Project` |
| GET | `/projects/{project_id}` | → `Project` with `scenes: [SceneSummary]` |
| PATCH | `/projects/{project_id}` | `{ "name" }` → `Project` |
| DELETE | `/projects/{project_id}` | → 204 (deletes files too) |

## 4. Scenes

### 4.1 Generate from prompt (P1) — FR-SCN-01..06
`POST /projects/{project_id}/scenes:generate`
```json
{ "prompt": "a rainy neon alley with a car and two streetlamps",
  "style": "cinematic photoreal",          // optional
  "camera_preset": "dolly_in",             // optional; else the LLM chooses
  "options": { "llm_provider": "default" } }
```
→ 201
```json
{ "scene_id": "scn_…", "version": 1,
  "scene": { /* SceneGraph, see 05 */ },
  "validation_report": { "fixes": [ { "rule": "V2", "id": "car_1", "before": [0.8,0.9,-2], "after": [0.8,0.7,-2] } ],
                         "warnings": [], "errors": [] },
  "timings_ms": { "llm": 1840, "validate": 12, "total": 1902 } }
```

### 4.2 Read
| Method | Path | Notes |
|---|---|---|
| GET | `/scenes/{scene_id}` | Latest version; `?version=N` for a specific one |
| GET | `/scenes/{scene_id}/versions` | `[ { version, source, parent_version, created_at, summary } ]` |

### 4.3 Patch (P2) — FR-EDT-02, 04, 07, 08
`POST /scenes/{scene_id}/patch`
```json
{ "base_version": 7, "ops": [ { "op": "update", "target": "object", "id": "car_1", "set": { "position": [-0.5, 0.7, -2] } } ] }
```
→ 200 `{ "version": 8, "scene": {…}, "validation_report": {…} }`

### 4.4 Chat edit (P2) — FR-EDT-03
`POST /scenes/{scene_id}/chat-edit`
```json
{ "base_version": 8, "instruction": "move the car left and make the camera push in faster" }
```
→ 200 `{ "version": 9, "ops": [ … ], "scene": {…}, "validation_report": {…}, "assistant_message": "Moved the car 1.3 m left and shortened the dolly to 3.5 s." }`

The response always includes the **ops** the LLM produced, so the UI can show what changed and undo can revert exactly.

### 4.5 Other scene operations
| Method | Path | Body → Response | Phase |
|---|---|---|---|
| POST | `/scenes/{scene_id}/validate` | `{ "scene" }` (unsaved) → `{ scene, validation_report }` | P1 |
| POST | `/scenes/{scene_id}/revert` | `{ "to_version" }` → new version | P2 |
| POST | `/scenes/{scene_id}/shots/{shot_id}/preset` | `{ "preset", "preset_params" }` → new version | P1 |
| GET | `/scenes/{scene_id}/export` | `?version=N&format=json\|glb` → file | P1 (json), P2 (glb) |
| POST | `/projects/{project_id}/scenes:import` | scene JSON → new scene | P1 |
| DELETE | `/scenes/{scene_id}` | → 204 | P1 |

## 5. Locks, passes and renders

### 5.1 Lock (P3/P4) — FR-VID-01
`POST /scenes/{scene_id}/locks` `{ "version": 9 }` → 201 `{ "lock_id": "lck_…", "scene_id", "version", "scene_hash" }`

`GET /locks/{lock_id}` → lock + snapshot. Locks cannot be modified (409 `lock_immutable`).

### 5.2 Passes (P3) — FR-PAS-*
`POST /locks/{lock_id}/shots/{shot_id}/passes`
```json
{ "passes": ["depth", "normal", "edge", "clay"], "resolution": [1280, 720], "preview_mp4": true }
```
→ 202 `{ "job_id": "job_…" }`. On success the job's `result` is:
```json
{ "pass_set_id": "pas_…", "cached": false, "frame_count": 121, "fps": 24,
  "urls": { "depth": ".../depth/", "normal": ".../normal/", "edge": ".../edge/", "clay": ".../clay/",
            "camera": ".../camera.json", "preview_mp4": ".../preview.mp4", "zip": ".../passes.zip" } }
```

### 5.3 Render (P4) — FR-VID-*
`POST /locks/{lock_id}/shots/{shot_id}/renders`
```json
{ "backend": "wan22_vace",                 // "wan22_vace" | "wan22_fun_camera" | "ltx098_depth" | "cosmos_transfer25"
  "tier": "standard",                      // "draft" | "standard" | "high"
  "controls": ["depth"],                   // ["depth"] | ["depth","edge"]
  "seed": 1234,                            // optional; random if omitted, always recorded
  "shot_prompt_override": null,
  "auto_retry": { "enabled": true, "max_retries": 2 },   // P5, uses Camera Lock threshold
  "side_by_side": true }
```
→ 202 `{ "job_id": "job_…" }`. Result: `{ "render_id": "rnd_…" }`.

`GET /renders/{render_id}`
```json
{ "render_id": "rnd_…", "lock_id": "lck_…", "shot_id": "shot_1",
  "backend": "wan22_vace", "model_versions": { "base": "Wan2.2-VACE-Fun-A14B@<rev>", "distill": "<lightning rev>" },
  "tier": "standard", "seed": 1234, "prompt": "…", "template_version": "vp-1",
  "input_hash": "sha256:…", "frames": 81, "fps": 16, "resolution": [1280, 720],
  "urls": { "video": "…/video.mp4", "side_by_side": "…/sbs.mp4" },
  "gpu": { "type": "H100", "seconds": 104.2, "cost_estimate_usd": 0.124, "cold_start_s": 9.1 },
  "camera_lock": { "score": 83.4, "formula_version": "cls-0.1",
                   "edge_f1": 0.71, "depth_absrel": 0.09, "rot_err_deg": 1.8, "trans_err": 0.04,
                   "passed": true } }        // P5; null before scoring
```

| Method | Path | Notes | Phase |
|---|---|---|---|
| GET | `/locks/{lock_id}/renders` | List renders | P4 |
| POST | `/renders/{render_id}/score` | (Re)compute Camera Lock → job | P5 |
| POST | `/locks/{lock_id}/sequence` | `{ "shot_ids": [...], "render_ids": {...} }` → stitch job | P6 |
| GET | `/backends` | Backend capabilities (fps, frame rule, tiers, controls) | P4 |
| POST | `/locks/{lock_id}/shots/{shot_id}/look-drafts` | Q6. `{backend, tier = "draft", controls, control_profile, count = 4 (1–8), seed?}` → 202 `{job_id, seeds, remote}` (job type `look`). Renders **only the first frame**, once per seed (`seed`, `seed+1`, …). Result: `{draft_set_id, drafts: [{seed, url, resolution, gpu_seconds, cost_estimate_usd}], cost_estimate_usd}`. 422 for a backend that cannot start from an image (`supports_reference_image`) | P9 |
| GET | `/locks/{lock_id}/shots/{shot_id}/look` | `{look \| null, draft_sets: [... newest 5]}` | P9 |
| PUT | `/locks/{lock_id}/shots/{shot_id}/look` | `{draft_set_id, seed}` → `{look: {sha256, seed, draft_set_id, url, …}}`; 404 for an unknown set or seed | P9 |
| DELETE | `/locks/{lock_id}/shots/{shot_id}/look` | Clear the look (204) | P9 |

**Picked look (Q6).** A render of a shot with a picked look starts from it: the backend keeps the image as frame 0 (Wan VACE `video[0]` = the image, `mask[0]` = black; the fake backend copies it). It applies when the backend has `supports_reference_image` and the body's `use_look` is true (default); an enabled `first_frame_anchor` wins over the look. With no `seed` in the body, the render takes the look's seed. The look's sha256 is part of the render's `input_hash`, and the render JSON gains `look {sha256, seed, draft_set_id, url}` (null without one) and `segments` (Q5: the chained clips of a long shot, `[]` for one piece). The `POST …/renders` response also returns `look`.

**First-frame check (`look-2`, `f0-1`, `backend/app/video/first_frame.py`).** A look draft renders only frame 0, but the shot prompt describes the whole shot, so the model can invent something that only comes into view later (a car that enters at 1 s); a render that starts from such a draft contradicts its own depth control and cuts away right after frame 0. Before drafting, the job reads the seg pass and lists the scene's objects in view at frame 0 (≥ 0.1 % of the pixels) and those not in view, with `enters_later` from 8 sampled frames. The hidden objects' names and category leaves (`vehicle.car` → `car`) go into the drafts' negative prompt, except a name or category that something in view shares. `drafts.json` records it as `first_frame {version, visible, not_in_view, negative_terms}` (null without a seg pass), and the look panel names what is left out. The check is advice: if it fails the drafts still run.

**Step floor (Wan VACE).** Without the Lightning LoRA (steps > 8 or tier `high`), a video render gets at least 20 steps (`MIN_UNDISTILLED_VIDEO_STEPS`); look drafts keep the steps they ask for. At 10 steps on the Wan 2.1 base (2026-12-30 GPU check) anything close to the camera smeared and the scene was lost within a second; 20 steps held it.

## 6. Jobs — FR-PLT-01

| Method | Path | Notes |
|---|---|---|
| GET | `/jobs/{job_id}` | `{ id, type, status, progress, created_at, started_at, finished_at, result, error }` |
| GET | `/projects/{project_id}/jobs` | `?status=running` |
| POST | `/jobs/{job_id}/cancel` | → 202. GPU work is stopped within 30 s |
| POST | `/jobs/{job_id}/retry` | Failed jobs only → new job |

`status` ∈ `queued | running | succeeded | failed | cancelled`. `type` ∈ `passes | render | score | asset | sequence`.

## 7. Assets

| Method | Path | Notes | Phase |
|---|---|---|---|
| GET | `/assets` | `?category=vehicle.car&q=sedan` → library items with license metadata | P2 |
| GET | `/assets/{asset_id}` | Includes `license`, `author`, `source_url`, `glb_url` | P2 |
| POST | `/assets:generate` | `{ "object_name", "category", "dimensions", "image_ref"? }` → job | P6 |
| POST | `/assets:upload` | multipart .glb ≤ 50 MB + declared license | P6 |

## 8. WebSocket events (P2+)

`GET /ws/projects/{project_id}` (upgrade). The server sends:
```json
{ "type": "job.progress",  "job_id": "job_…", "progress": 42, "stage": "denoising" }
{ "type": "job.completed", "job_id": "job_…", "status": "succeeded", "result": { … } }
{ "type": "scene.updated", "scene_id": "scn_…", "version": 10, "source": "chat" }
```
The client sends nothing in v1 apart from pings. Polling `GET /jobs/{id}` is always a valid fallback.

## 9. Public API additions (P8)

- API keys (`POST /keys`, `DELETE /keys/{id}`), usage (`GET /usage?period=2027-03`), plans and billing webhooks.
- Rate limits per key; quota errors return 429 with `retry_after_s`.
- Every render response includes `provenance: { "c2pa": true, "watermark": "…" }`.
- An MCP server wraps `scenes:generate`, `chat-edit`, `locks`, `renders` and `jobs` for agent platforms (FR-PLT-11).

## 10. As built (2026-12-29)

The implementation follows §1–§8. FastAPI's live OpenAPI document is at `/api/v1/openapi.json`, with interactive docs at `/api/v1/docs`. Differences from the spec above:

**Added endpoints (P0–P5)**

| Method + path | Purpose |
|---|---|
| `GET /api/v1/health` | Liveness: version, DB schema version, LLM provider, video executor |
| `GET /projects/{id}/llm-calls` | FR-SCN-06 call log (prompt hash, model, raw output, validation, tokens, latency; never keys) |
| `GET /scenes/{id}/locks` | List the locks of a scene |
| `PUT / PATCH / DELETE /locks/{id}` | Always **409 `lock_immutable`** (locks are snapshots) |
| `GET /pass-sets/{id}`, `GET /pass-sets/{id}/zip` | Pass-set record; zip of passes + `camera.json`, built lazily on first request (FR-PRJ-04) |
| `GET /locks/{id}/renders`, `POST /renders/{id}/score` | List renders of a lock; re-score a render |
| `POST /jobs/{id}/retry` | Re-run a failed or cancelled job with the same inputs |
| `GET /assets/{id}/glb` | Serve a library/generated asset file |
| `GET /files/{path}` | Workspace media (passes, videos). Path-checked to stay inside `workspace/` |
| `WS /api/v1/ws/projects/{id}` (alias `/ws/projects/{id}`) | Scene and job events (§8) |

**Behaviour that differs from or refines the spec**
- Pydantic validation errors return **400 `validation_failed`** (not FastAPI's default 422), with `details[].path` in scene-graph notation.
- All lists use `{items, next_cursor}`, including small lists.
- Renders: `auto_retry` defaults to **on** with `max_retries: 2` (FR-LCK-04). Pending founder confirmation; set `"auto_retry": {"enabled": false}` to opt out.
- Passes: a request whose input hash is already rendered returns **200** with `{pass_set_id, cached: true}` instead of starting a job (202).
- A real video backend selected while Modal is not configured returns **503 `gpu_unavailable`**, pointing to `docs/phase-reports/P4.md`.
- Per backend, `GET /backends` reports `fps`, `frame_rule` (`4n+1` / `8n+1`), max frames, tiers and `available`.

**Added endpoints (P6)**

| Method + path | Purpose |
|---|---|
| `POST /assets:generate {object_name, category, dimensions, image_ref?, scene_id?, object_id?}` | 202 job `asset` (TripoSG on Modal when configured, else the local procedural generator); 200 `{cached: true}` on a content-hash hit. With `scene_id`+`object_id`, swaps the object's asset in a new version (FR-AST-05/06) |
| `POST /assets:upload` (multipart: `file`, `license`, `author`, `source_url`, `name`, `category`, `project_id`) | 201, or 200 `{deduplicated: true}`. Validated in an isolated child process. Errors 413 / 415 / 422 `license_not_allowed`, `external_reference`, `glb_too_complex`, `invalid_glb` (FR-AST-07, NFR-SEC-04) |
| `GET /assets/{id}`, `/assets/{id}/glb` | Also serve `gen_*` / `upl_*` assets |
| `POST` / `GET /projects/{id}/references` | Identity reference images (png/jpg ≤ 10 MB) → `{image_id, url}` (FR-VID-11) |
| `POST /locks/{id}/sequence {shot_ids, render_ids?}`; `GET /locks/{id}/sequences`; `GET /sequences/{id}` | Stitch shot renders in timeline order (FR-VID-13) |
| `POST /locks/{id}/rerender {base_lock_id, render?}` | Compare per-shot input hashes (frustum-visible objects only) → `{changed, unchanged, hashes, jobs}` (FR-VID-12) |

Render body gains `first_frame_anchor {enabled, model}` (FR-VID-10). Render JSON gains `first_frame_anchor`, `identity` and `provenance`. Optional pass `seg`; `camera.json` gains `segmentation {object_id: "#rrggbb"}` (FR-PAS-09). Cache versions bumped: shot hash `sih-2`, render `render-2`, compiler `bpy-2`.

**Added endpoints (P8)** (full list in `docs/openapi.json`, regenerated by `scripts/export_openapi.py`)

| Area | Endpoints |
|---|---|
| Config | `GET /platform/config`, `/plans`, `/moderation/policy`, `/platform/closed-api-tier` |
| Auth | `POST /auth/signup`, `/auth/login`, `/auth/logout`; `GET /auth/oauth/providers`, `/auth/oauth/{p}/start`, `POST /auth/oauth/{p}/callback` (501 until OAuth apps exist) |
| Account | `GET` / `PATCH` / `DELETE /me` (`?confirm=true`), `GET /me/export` (zip) (NFR-PRIV-02) |
| API keys | `POST` / `GET /keys`, `DELETE /keys/{id}` (`de_live_…` / `de_test_…`; only hash + last 4 stored; test keys limited to `fake_local`) |
| Workspaces | `GET` / `POST /workspaces`, `GET /workspaces/{id}`, `POST /workspaces/{id}/members`, `DELETE /workspaces/{id}/members/{uid}` (FR-PLT-12) |
| Usage + billing | `GET /usage?period=YYYY-MM`; `GET` / `POST /billing/subscription`, `POST /billing/subscription:cancel`, `GET /billing/invoice`, `POST /billing/webhooks/{dev,stripe}` (HMAC-signed) |
| Media | `GET /renders/{id}/provenance`; `GET /scenes/{id}/shots/{shot}/camera?format=chan\|usda\|fbx_ascii\|json&version=N` (FR-PRJ-06) |
| Admin | `GET /admin/summary`, `POST /admin/projects/{id}/owner`; `GET /metrics` (Prometheus; admin-only when auth is on) |

**Upscale stage (ADR-018)**

| Method + path | Purpose |
|---|---|
| `GET /upscalers` | `{items: [{id, display_name, license, remote, gpu_type, available, simulated, targets, notes}]}` |
| `POST /renders/{id}/upscale {target: "1080p"\|"1440p"\|"2160p", model}` | 202 `{job_id, cached: false}` (job type `upscale`), or 200 `{cached: true, upscale}` when the variant exists. 422 for an unknown target or model, or a target no larger than the render; 503 `gpu_unavailable` with `DE_VIDEO_EXECUTOR=modal` and no token |
| `GET /renders/{id}/provenance?upscale=<target>_<model>` | Verify an upscaled variant's C2PA and watermark |

The render body gains `upscale {target, model = "seedvr2_3b", only_if_passed = true}`, which upscales the take after scoring. With `only_if_passed`, a take that fails Camera Lock is skipped (`result.upscale = {skipped: "camera_lock_failed"}`). Render JSON gains `upscales` (each variant has `key`, `target`, `model`, `simulated`, `resolution`, `source_resolution`, `frames`, `fps`, `gpu` including `projected_cost_usd`, `provenance` and `url`) and `urls.upscaled {key: url}`. `resolution` and `camera_lock` always describe the scored take.

Platform middleware, active when `DE_AUTH_ENABLED=true` (default false for local use): bearer auth (session or API key); other users' resources return 404, insufficient role 403; 429 `rate_limited` / `quota_exceeded` with `retry_after_s`; `Idempotency-Key` replay for 24 h on job-starting POSTs; signed `/files` URLs and WebSocket token checks. Moderation runs regardless of auth: 400 `content_blocked` on generate, import, chat-edit, patch and `shot_prompt_override`.

**MCP server (FR-PLT-11):** `python -m app.mcp` (stdio JSON-RPC 2.0) with 8 tools that call this API. See `docs/ops/mcp.md`.
