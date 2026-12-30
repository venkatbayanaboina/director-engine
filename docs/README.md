# Director Engine — Documentation

**Director Engine** turns a text prompt into an editable 3D scene with a planned camera move, then renders photorealistic video locked to that scene's geometry and camera. It **measures** how closely every render follows the layout (the *Camera Lock Score*).

Status: **documentation phase complete (v1.0, 2026-12-28)**; no code yet. The next step is Phase 0 (Foundations) in `07-phase-plan.md`.

## Documents

| # | Document | What it answers | Read if you are… |
|---|---|---|---|
| 01 | [Product vision](01-product-vision.md) | Why this product, for whom, how it wins, business model | Everyone (start here) |
| 02 | [Software Requirements Specification](02-srs.md) | Every functional and non-functional requirement, with acceptance criteria and traceability | Building or testing anything |
| 03 | [Feature catalog](03-feature-catalog.md) | The complete feature list by module, priority (MoSCoW) and phase | Planning work |
| 04 | [Architecture](04-architecture.md) | Components, flows, interfaces, deployment, repo layout | Designing or coding |
| 05 | [Scene graph spec](05-scene-graph-spec.md) | The JSON data model, coordinate conventions, patch format, validation rules | Touching scenes, LLM prompts, the viewer or Blender |
| 06 | [API spec](06-api-spec.md) | REST and WebSocket endpoints, errors, jobs | Frontend/backend integration |
| 07 | [Phase plan](07-phase-plan.md) | P0–P8 tasks, deliverables, exit criteria, effort and cost | Managing the project |
| 08 | [Metrics and evaluation](08-metrics-and-evaluation.md) | Exact metric definitions (incl. Camera Lock Score), eval datasets, targets | Measuring progress |
| 09 | [Licensing and compliance](09-licensing-and-compliance.md) | Approved/blocked components, regulation, lawyer checklist | Adding any dependency, model or asset |
| 10 | [Risks and decisions](10-risks-and-decisions.md) | Risk register, architecture decision records, open questions | Making or revisiting decisions |

## Background material

- [Original spec v0](../director_engine_complete_setup_q_a_implementation_plan.md): the starting blueprint, superseded where these docs differ.
- [Research: competitors, licenses, costs](../reports/Director%20Engine%20competitors%20licenses%20costs.md): the evidence behind the positioning, license register and cost model.
- [Research: small on-device agentic LLMs](../reports/On%20device%20agentic%20small%20LLM.md): earlier research; relevant to the Scene-Director model (structured-output fine-tuning, validator-as-reward).

## Phases at a glance

| Phase | Goal | Est. effort |
|---|---|---|
| P0 | Foundations (repo, tooling, decisions) | 2–3 days |
| P1 | Text → interactive 3D blockout | 1.5–2 wk |
| P2 | Editing loop (gizmos, chat edits, undo, versions) | 1.5–2 wk |
| P3 | Blender control passes (depth, normal, edge, clay, camera) | 1–1.5 wk |
| P4 | Controlled video + backend bake-off | 2 wk |
| P5 | Camera Lock Score + thesis test → **MVP complete** | 1.5–2 wk |
| P6 | Multi-shot, assets, identity | 3–4 wk |
| P7 | Own models (Scene-Director LLM, adherence LoRA) | 4–6 wk |
| P8 | Production and scale (accounts, billing, API, compliance) | 6–8 wk+ |

## Changes from the original spec (v0)

| Area | v0 | Now | Why |
|---|---|---|---|
| Positioning | "Pre-vis first, render once" | + **measured Camera Lock guarantee**, API-first | The workflow already ships elsewhere; measurement doesn't |
| Coordinates | Z-up wording | Y-up canonical (glTF), Blender converts | three.js/glTF are Y-up (ADR-002) |
| Video backend | LTX-Video (12 GB) → Wan 2.2 | Wan 2.2 VACE primary; LTX 0.9.8 fast tier; LTX-2.x blocked | Licenses; VRAM figures were outdated |
| First-frame image | Flux/SDXL + ControlNet | Qwen-Image / FLUX.2 klein / SDXL | FLUX [dev] is non-commercial |
| 3D assets | TripoSR / TRELLIS.2 / Hunyuan3D | TripoSG/TripoSR; TRELLIS.2 with NC deps replaced; no Hunyuan | Hidden NC deps; territory limits |
| Scene LLM | Qwen2.5-Coder-3B/7B | Hosted API for MVP → Qwen3-8B-class Apache model | The 3B is non-commercial |
| Workflow runner | ComfyUI or diffusers | diffusers in production; ComfyUI for R&D | GPL + unaudited nodes |
| Frontend | Next.js | Vite SPA | No SSR need (ADR-004) |
| Plan | 4 weeks | ~8–10 weeks to MVP (P0–P5), then P6–P8 | Adds measurement, thesis test, golden tests |
| Compliance | — | C2PA + watermark, license register, lawyer checklist | EU AI Act Art. 50 is in force |

## Open questions blocking P0

1. ~~**OI-01:** which LLM provider and API key for the MVP?~~ Resolved: Google Gemini (ADR-019). Put `GEMINI_API_KEY` in `.env`.
2. **OI-05:** team size (estimates assume one developer).

See `10-risks-and-decisions.md` §3 for all open questions.
