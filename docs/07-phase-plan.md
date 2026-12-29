# 07 — Phase Plan (Build first, then scale)

| | |
|---|---|
| **Version** | 1.0 (2026-12-28) |
| **Assumptions** | One full-time developer (open issue OI-05). Effort is in **focused working weeks** and is an estimate. Costs are research estimates, to be replaced by measurements. |

**Strategy:** Phases P0–P5 build the **MVP**: the full loop (text → 3D → edit → passes → video → Camera Lock Score), plus the thesis test that proves the differentiation. P6–P7 deepen the product and build the moat. P8 makes it production-ready. Production infrastructure is deliberately postponed, but the interfaces it needs exist from the start.

```text
P0 ─▶ P1 ─▶ P2 ─▶ P3 ─▶ P4 ─▶ P5 ══▶ MVP complete ─▶ P6 ─▶ P7 ─▶ P8 (production)
setup  3D    edit  passes video  lock                    multi  own    scale
                                 score                   shot   models
```

| Phase | Goal | Effort (est.) | Cash cost (est.) | Hardware |
|---|---|---|---|---|
| P0 | Foundations | 2–3 days | $0 | Mac |
| P1 | Text → interactive 3D blockout | 1.5–2 wk | < $5 LLM API | Mac |
| P2 | Editing loop | 1.5–2 wk | < $10 LLM API | Mac |
| P3 | Blender control passes | 1–1.5 wk | $0 | Mac |
| P4 | Controlled video + backend bake-off | 2 wk | ~$30–150 GPU | Mac + Modal |
| P5 | Camera Lock Score + thesis test | 1.5–2 wk | ~$50–200 GPU + closed-API renders | Mac + Modal |
| **MVP total** | | **~8–10 weeks** | **~$100–370** | |
| P6 | Multi-shot, assets, identity | 3–4 wk | ~$50–150 | Mac + Modal |
| P7 | Own models (Scene-Director, adherence LoRA) | 4–6 wk | ~$200–1,000 GPU | Rented GPUs |
| P8 | Production and scale | 6–8 wk+ | Infra + legal review | Cloud |

---

## P0 — Foundations

**Goal:** a clean, reproducible project skeleton and the decisions needed to start coding.

| # | Task | Output |
|---|---|---|
| 0.1 | `git init`, `.gitignore` (workspace/, .venv/, node_modules/, .env), README | Repo |
| 0.2 | Resolve OI-01 (LLM provider) and OI-05 (team size); store the API key in `.env` (never committed) | Decision log entry |
| 0.3 | Python 3.12 venv (`uv`), backend skeleton (FastAPI hello, health endpoint), ruff + mypy + pytest | `backend/` |
| 0.4 | Install Node.js LTS; Vite + React + TS + R3F skeleton showing a cube | `frontend/` |
| 0.5 | Install Blender 4.2 LTS; verify `blender --background --version` | Note in README |
| 0.6 | License scanner (FR-PLT-10) + allow-list from `09-licensing-and-compliance.md` | CI script |
| 0.7 | CI: lint, type-check, tests (GitHub Actions or local pre-commit) | CI config |
| 0.8 | Create `eval/` with EV-1 (100 prompts) and EV-2 (100 edit instructions) drafts | `eval/*.jsonl` |

**Exit criteria:** backend and frontend skeletons run locally; tests and lint pass; secrets are not in git; eval sets drafted.

---

## P1 — Text → interactive 3D blockout

**Goal:** type a prompt and get an instant 3D flythrough in the browser.
**Requirements:** FR-SCN-01..06, FR-VAL-01..04/06/07, FR-VWR-01..05, FR-CAM-01 (static, orbit, dolly_in, pan), FR-AST-01, FR-PRJ-01/02, FR-MDL-01; NFR-PERF-01/03/04, NFR-QUAL-01/02, NFR-SEC-02/03, NFR-MNT-03/04, NFR-OBS-01.

| # | Task |
|---|---|
| 1.1 | Pydantic models for schema v1 (`05-scene-graph-spec.md`) + JSON Schema export + generated TS types |
| 1.2 | Canonical transform and camera math (Python + TS) with shared golden test vectors |
| 1.3 | Validator V1–V5, V7–V9 with unit tests (determinism test included) |
| 1.4 | LLM gateway + hosted-API provider + mock provider; structured output; retry-with-error |
| 1.5 | Planner prompt (system prompt with schema, category vocabulary, dimension norms, 3 examples); prompt files versioned |
| 1.6 | Camera presets (static, orbit, dolly_in, pan) → keyframes around the focus target |
| 1.7 | SQLite store + workspace files; projects and scene versions |
| 1.8 | API: projects, `scenes:generate`, get, validate, export JSON, import |
| 1.9 | Viewport: primitives, labels, grid, lights, orbit vs shot-camera, play/scrub |
| 1.10 | Prompt panel + validation-report toast + project list |
| 1.11 | Offline scorer (FR-MDL-01) and first EV-1 run; iterate the prompt until targets are met |

**Deliverables:** demo video of "a rainy neon alley with a car and two streetlamps" → flythrough; EV-1 report.
**Exit criteria:** NFR-PERF-01 met (p50 < 3 s); JSON validity ≥ 99%; spatial validity ≥ 95%; object recall ≥ 80% on EV-1.

---

## P2 — Editing loop

**Goal:** direct manipulation and chat edits, with undo and versions.
**Requirements:** FR-EDT-01..09, FR-VAL-05/08, FR-CAM-01 (remaining presets) /02/03/04, FR-AST-02/03/04, FR-VWR-06, FR-PRJ-03, FR-SCN-07; NFR-PERF-02, NFR-USE-01.

| # | Task |
|---|---|
| 2.1 | Patch engine (ops in `05` §9), atomic apply, version conflict handling (409) |
| 2.2 | Selection, outliner, transform gizmos → patch on release; properties panel |
| 2.3 | Undo/redo stack (client) mapped to versions; history panel and revert |
| 2.4 | Chat-edit: compact scene summary + instruction → ops; EV-2 evaluation |
| 2.5 | Validator V6 (line of sight) and locked-object handling |
| 2.6 | Remaining camera presets; keyframe editing on the timeline; focal length and easing |
| 2.7 | CC0 asset library (Kenney/Quaternius) with `index.json` (tags, license, author); category matching |
| 2.8 | GLB export with camera |
| 2.9 | WebSocket channel for scene events |
| 2.10 | Usability test with ≥ 3–5 people |

**Exit criteria:** EV-2 edit accuracy ≥ 85%; chat-edit p50 < 1.5 s; undo/redo reliable across 100 steps; NFR-USE-01 observed.

---

## P3 — Blender control passes

**Goal:** frame-accurate depth, normal, edge and clay passes plus camera data, matching the browser exactly.
**Requirements:** FR-PAS-01..08, FR-VWR-07, FR-PRJ-04; NFR-PERF-05. Resolve OI-07 (light units).

| # | Task |
|---|---|
| 3.1 | Lock endpoint + immutable snapshots |
| 3.2 | `compile_bpy.py`: primitives, library GLBs, materials (clay), lights, world matrices, per-frame camera from pre-sampled values |
| 3.3 | Render settings per pass; depth normalization + metadata; normal pass; clay (EEVEE/Workbench) |
| 3.4 | Edge pass via OpenCV from depth/normal discontinuities |
| 3.5 | `camera.json` (intrinsics/extrinsics per frame) and reprojection test |
| 3.6 | Golden tests: 5 reference scenes, browser vs Blender ≤ 2 px reprojection difference |
| 3.7 | Job runner (in-process) + passes job + caching by input hash |
| 3.8 | Preview MP4 + zip export; pass viewer in UI |
| 3.9 | Measure pass time per shot (CPU) → update NFR-PERF-05 |

**Exit criteria:** all FR-PAS Musts pass their acceptance tests; a 5 s 720p shot's passes complete in < 60 s on the Mac (or measured and documented).

---

## P4 — Controlled video + backend bake-off

**Goal:** first geometry-locked videos, and measured speed and cost for each candidate backend.
**Requirements:** FR-VID-01..09, FR-CAM-06, FR-PRJ-05, FR-PLT-01 (in-process); NFR-PERF-06, NFR-COST-01/03, NFR-REL-01/02, NFR-OBS-02, CMP-06. Resolve OI-04 (GPU provider and budget).

| # | Task |
|---|---|
| 4.1 | Modal account; GPU function skeleton; weights cached in a volume; scale to zero |
| 4.2 | `VideoBackend` interface + capabilities; frame resampling to native grids |
| 4.3 | Wan 2.2 VACE / Fun-Control depth backend (distilled Lightning 4-step default); verify Lightning/VideoX-Fun weight licenses first |
| 4.4 | LTX-Video 13B 0.9.8 distilled + 0.9.7 depth IC-LoRA backend (LTXV 0.X license only) |
| 4.5 | (Could) Cosmos-Transfer2.5 backend, guardrails on |
| 4.6 | Prompt composer (template `vp-1`) from style/environment/objects/shot prompt |
| 4.7 | Render job + gallery UI + side-by-side via FFmpeg (LGPL build) |
| 4.8 | Reproducibility record (FR-VID-09); GPU seconds and cost per job |
| 4.9 | **Bake-off part 1:** the 20-scene EV-3 set through every backend at 720p on H100 (and L40S) → speed, cost, visual quality |

**Deliverables:** first split-screen demo (blockout | render); bake-off cost/speed table replacing research estimates.
**Exit criteria:** end-to-end render works for ≥ 2 backends; measured cost per 5 s shot recorded; default backend chosen by data.

---

## P5 — Camera Lock Score + thesis test (MVP complete)

**Goal:** prove the differentiation with numbers.
**Requirements:** FR-LCK-01..07; NFR-PERF-07, NFR-QUAL-03. Resolve OI-06 (weights/threshold) and OI-03 (beta segment).

| # | Task |
|---|---|
| 5.1 | Scoring worker: depth estimation on video frames, edge F1, AbsRel (definitions in `08`) |
| 5.2 | Pose re-estimation (license-clean SfM or estimator) + Sim(3) alignment + RotErr/TransErr |
| 5.3 | CLS formula `cls-0.1`; calibrate weights against blind human ratings on ≥ 100 renders |
| 5.4 | Auto-reject and retry (FR-LCK-04); log re-roll counts and cost per approved shot |
| 5.5 | Benchmark harness (FR-LCK-06) on EV-3 and applicable PrevisWorld tasks |
| 5.6 | **Thesis test (FR-LCK-07):** the same EV-3 shots rendered the competitor way (clay flythrough as reference video to ≥ 1 closed model) vs our depth-conditioned renders; compare CLS + blind preference |
| 5.7 | Test 4-bit / 4-step Wan with depth control (cost experiment) |
| 5.8 | Write the MVP results report; update pricing hypotheses with measured COGS |

**Exit criteria (MVP):** CLS implemented and shown in the UI; thesis-test report complete.
- **If** depth-conditioned renders beat clay references by a clear margin → proceed to P6 with this positioning.
- **If not** → decision point: pivot toward backend-agnostic orchestration + verification (see `10-risks-and-decisions.md` R-02).

---

## P6 — Multi-shot, assets, identity

**Goal:** real productions: several shots, better-looking assets, consistent characters.
**Requirements:** FR-CAM-05, FR-AST-05..07, FR-VID-10..13, FR-PAS-09; NFR-SEC-04.

| # | Task |
|---|---|
| 6.1 | Multi-shot timeline UI; per-shot passes and renders; sequence stitching |
| 6.2 | Frustum-based visibility for shot input hashes; re-render only changed shots |
| 6.3 | Hero-asset generation job (TripoSG/TripoSR, or TRELLIS.2 core with RMBG-2.0 and nvdiffrast replaced), fitted to the bounding box; cache by hash |
| 6.4 | User GLB upload with validation and declared license |
| 6.5 | Identity references for `character.*` objects (backend-dependent); identity consistency test set |
| 6.6 | First-frame anchor via Qwen-Image + Qwen ControlNet Union (or FLUX.2 [klein] 4B) |
| 6.7 | Segmentation pass (optional) |

**Exit criteria:** a 30 s, 6-shot sequence renders with consistent world and lighting; editing one object re-renders only affected shots.

---

## P7 — Own models (the moat)

**Goal:** a cheaper, faster Scene-Director and better geometric adherence than stock models.
**Requirements:** FR-MDL-02..05; CMP-03.

| # | Task |
|---|---|
| 7.1 | Synthetic data generator: procedural scenes + license-clean teacher (Qwen3-Coder-30B-A3B / DeepSeek-V3.2); validator filtering; ≥ 10k pairs; provenance per sample |
| 7.2 | QLoRA fine-tune of an Apache base (Qwen3-8B / Qwen3.5-9B / Qwen2.5-Coder-7B / Gemma 4) on a rented GPU |
| 7.3 | Evaluate vs MVP API on EV-1/EV-2 (validity, recall, framing, latency, cost); optional preference tuning / RL with validator reward |
| 7.4 | Serve via vLLM (OpenAI-compatible) behind the LLM gateway |
| 7.5 | Adherence LoRA for Wan 2.2: render (pass, target) pairs from Blender scenes with textured assets; train; measure ΔCLS on EV-3 |
| 7.6 | Model registry with data hash, config and eval report |

**Exit criteria:** own Scene-Director ≥ API on validity with lower latency or cost; adherence LoRA raises mean CLS without lowering human preference.

---

## P8 — Production and scale

**Goal:** paying customers, safely.
**Requirements:** FR-PLT-01 (durable) /02..09/11/12, FR-VID-14, FR-PRJ-06; NFR-REL-03, NFR-SEC-05/06, NFR-PRIV-01/02; CMP-04/05/07.

| # | Task |
|---|---|
| 8.1 | **Legal review** of the checklist in `09` §5 (before the first paid customer) |
| 8.2 | Accounts + auth; per-resource authorization; workspaces |
| 8.3 | PostgreSQL + object storage + durable job queue; containerized API; CPU and GPU worker pools |
| 8.4 | C2PA signing + invisible watermark on all outputs; UI and ToS disclosure (EU AI Act Art. 50) |
| 8.5 | Moderation of prompts and outputs |
| 8.6 | Metering, plans, payments; public API keys, rate limits, quotas; OpenAPI docs |
| 8.7 | Observability: logs, metrics, traces, cost per approved shot dashboard; alerts |
| 8.8 | Security hardening: signed URLs, dependency scanning, secret manager, backups |
| 8.9 | MCP server for agent platforms; camera export to DCC tools |
| 8.10 | Load test; beta → GA |

**Exit criteria:** paid plans live; ≥ 60% measured gross margin; EU-compliant labelling verified; legal sign-off; 99.5% API availability over a month.

---

## Phase gate checklist (every phase)

- [ ] All **Must** requirements of the phase meet their acceptance criteria (`02-srs.md`)
- [ ] Metrics for the phase recorded (`08-metrics-and-evaluation.md`)
- [ ] New dependencies on the license register (`09`)
- [ ] Risks and decisions updated (`10`)
- [ ] Docs updated (SRS change log)
- [ ] Demo recorded
