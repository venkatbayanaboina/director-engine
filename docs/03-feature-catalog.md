# 03 — Feature Catalog

| | |
|---|---|
| **Version** | 1.0 (2026-12-28) |
| **Purpose** | The complete list of product features, grouped by module, with priority and delivery phase. Each row's ID matches a functional requirement in `02-srs.md` §4, where the detailed "shall" statement and acceptance criteria live. |

**Priority (MoSCoW):** **M** = Must (the phase fails without it) · **S** = Should · **C** = Could · **W** = Won't for now (explicitly out of scope)

**Phases** (see `07-phase-plan.md`): **P0** Foundations · **P1** Text → 3D blockout · **P2** Editing loop · **P3** Blender passes · **P4** Controlled video · **P5** Camera Lock + thesis test (**MVP complete**) · **P6** Multi-shot, assets, identity · **P7** Own models · **P8** Production and scale

---

## Module SCN — Scene generation (prompt → scene graph)

| ID | Feature | Pri | Phase |
|---|---|---|---|
| FR-SCN-01 | Generate a complete scene graph (objects, lights, environment, one shot) from a text prompt | M | P1 |
| FR-SCN-02 | Schema-constrained LLM output with automatic repair/retry on invalid JSON | M | P1 |
| FR-SCN-03 | Environment from the prompt: time of day, weather, sky, ground | S | P1 |
| FR-SCN-04 | Default camera shot chosen from the prompt (preset + keyframes + focus target) | M | P1 |
| FR-SCN-05 | Provider-agnostic LLM gateway (hosted API now, self-hosted model later) | M | P1 |
| FR-SCN-06 | Log every prompt, raw LLM output, validation report and latency for evaluation | S | P1 |
| FR-SCN-07 | Example prompt gallery in the UI | C | P2 |
| FR-SCN-08 | Generate from a reference image (layout hints from a photo) | W | — |

## Module VAL — Spatial validation

| ID | Feature | Pri | Phase |
|---|---|---|---|
| FR-VAL-01 | Strict schema validation of every scene and patch | M | P1 |
| FR-VAL-02 | Ground-snap for grounded objects | M | P1 |
| FR-VAL-03 | Overlap (AABB) detection and push-apart resolution | M | P1 |
| FR-VAL-04 | Scene-bounds check and clamping | S | P1 |
| FR-VAL-05 | Camera line-of-sight check to the focus target, with auto-fix | S | P2 |
| FR-VAL-06 | Validation report (fixes applied, warnings, errors) returned with every scene | M | P1 |
| FR-VAL-07 | Deterministic validator (same input → same output) | M | P1 |
| FR-VAL-08 | Respect user-locked objects (never moved by the validator or LLM) | S | P2 |

## Module VWR — 3D viewer

| ID | Feature | Pri | Phase |
|---|---|---|---|
| FR-VWR-01 | Render the scene graph in the browser (primitives, colors, labels) | M | P1 |
| FR-VWR-02 | Play / pause / scrub the camera path at the scene frame rate | M | P1 |
| FR-VWR-03 | Switch between a free orbit view and the shot-camera view | M | P1 |
| FR-VWR-04 | Floor grid, object labels and bounding-box overlay toggles | S | P1 |
| FR-VWR-05 | Approximate light preview (sun, point, area) | S | P1 |
| FR-VWR-06 | Show library/generated .glb assets in place of primitives | S | P2 |
| FR-VWR-07 | In-browser depth-preview mode | C | P3 |
| FR-VWR-08 | Photoreal real-time preview in the browser | W | — |

## Module EDT — Editing

| ID | Feature | Pri | Phase |
|---|---|---|---|
| FR-EDT-01 | Select objects by clicking or from an outliner list | M | P2 |
| FR-EDT-02 | Translate / rotate / scale gizmos writing back to the scene graph | M | P2 |
| FR-EDT-03 | Chat-to-edit: natural-language instruction → scene patch | M | P2 |
| FR-EDT-04 | Every patch is applied, then re-validated | M | P2 |
| FR-EDT-05 | Undo / redo | M | P2 |
| FR-EDT-06 | Version history with revert | S | P2 |
| FR-EDT-07 | Add, delete and duplicate objects from the UI | S | P2 |
| FR-EDT-08 | Properties panel (numeric transform, color, light settings) | S | P2 |
| FR-EDT-09 | Lock / unlock objects | S | P2 |
| FR-EDT-10 | Multi-user real-time co-editing | W | — |

## Module CAM — Camera and shots

| ID | Feature | Pri | Phase |
|---|---|---|---|
| FR-CAM-01 | Camera presets: static, orbit, dolly in/out, pan, tilt, truck, crane, flythrough | M | P1 (static, orbit, dolly_in, pan) / P2 (rest) |
| FR-CAM-02 | Keyframe editing: add, move, delete; set a keyframe from the current view | M | P2 |
| FR-CAM-03 | Focal length and interpolation (linear, ease-in-out) per keyframe | S | P2 |
| FR-CAM-04 | Focus target and framing guides (rule-of-thirds overlay) | C | P2 |
| FR-CAM-05 | Multi-shot timeline: several shots in one persistent world | S | P6 |
| FR-CAM-06 | Shot duration and frame rate constrained to video-backend limits | M | P4 |

## Module AST — Assets

| ID | Feature | Pri | Phase |
|---|---|---|---|
| FR-AST-01 | Primitive library (box, plane, cylinder, sphere, cone, room shell, stairs) | M | P1 |
| FR-AST-02 | Tagged CC0 low-poly .glb library (Kenney, Quaternius) | S | P2 |
| FR-AST-03 | Automatic category → library-asset matching | S | P2 |
| FR-AST-04 | License and author metadata stored per asset and carried into exports | M | P2 |
| FR-AST-05 | Hero-asset generation (image/text → .glb) fitted to the object's bounding box | S | P6 |
| FR-AST-06 | Asset cache keyed by content hash | S | P6 |
| FR-AST-07 | User .glb upload | C | P6 |

## Module PAS — Blender control passes

| ID | Feature | Pri | Phase |
|---|---|---|---|
| FR-PAS-01 | Deterministic compiler: scene graph → headless Blender scene | M | P3 |
| FR-PAS-02 | 16-bit depth pass per frame | M | P3 |
| FR-PAS-03 | Normal pass per frame | M | P3 |
| FR-PAS-04 | Edge (canny/line) pass per frame | S | P3 |
| FR-PAS-05 | Clay pass per frame | M | P3 |
| FR-PAS-06 | Per-frame camera metadata (intrinsics + extrinsics) | M | P3 |
| FR-PAS-07 | Preview MP4 of passes | S | P3 |
| FR-PAS-08 | Browser preview and Blender output frame-aligned (golden tests) | M | P3 |
| FR-PAS-09 | Segmentation / object-ID pass | C | P6 |

## Module VID — Controlled video rendering

| ID | Feature | Pri | Phase |
|---|---|---|---|
| FR-VID-01 | "Lock & Render": freeze an immutable scene version for rendering | M | P4 |
| FR-VID-02 | Pluggable video-backend interface | M | P4 |
| FR-VID-03 | Wan 2.2 VACE / Fun-Control depth backend (primary) | M | P4 |
| FR-VID-04 | LTX-Video 13B 0.9.8 distilled + depth IC-LoRA backend (fast tier) | S | P4 |
| FR-VID-05 | Cosmos-Transfer2.5 backend (alternative) | C | P4 |
| FR-VID-06 | Per-shot text prompt composed from scene style, environment and objects | M | P4 |
| FR-VID-07 | Quality tiers (draft / standard / high) | S | P4 |
| FR-VID-08 | Side-by-side output (blockout \| render) | S | P4 |
| FR-VID-09 | Seed control and reproducible renders | M | P4 |
| FR-VID-10 | First-frame anchor image (license-clean image model + ControlNet) | C | P6 |
| FR-VID-11 | Character / identity reference conditioning | S | P6 |
| FR-VID-12 | Re-render only shots whose inputs changed (node hashing) | S | P6 |
| FR-VID-13 | Stitch shots into one sequence video | S | P6 |
| FR-VID-14 | Closed-API "look" tier using a clay reference video | C | P8 |
| FR-VID-15 | Audio / sound generation | W | — |

## Module LCK — Camera Lock scoring and QA

| ID | Feature | Pri | Phase |
|---|---|---|---|
| FR-LCK-01 | Depth-edge alignment score per shot | M | P5 |
| FR-LCK-02 | Camera pose re-estimation with rotation/translation error | M | P5 |
| FR-LCK-03 | Combined Camera Lock Score (0–100) | M | P5 |
| FR-LCK-04 | Auto-reject below threshold and retry with a new seed | S | P5 |
| FR-LCK-05 | Score shown in the UI and returned by the API | M | P5 |
| FR-LCK-06 | Benchmark harness (20-scene bake-off set, PrevisWorld) | S | P5 |
| FR-LCK-07 | Thesis test: compare against the clay-reference method | M | P5 |

## Module PRJ — Projects, versions and export

| ID | Feature | Pri | Phase |
|---|---|---|---|
| FR-PRJ-01 | Create, save, open and delete projects | M | P1 |
| FR-PRJ-02 | Export the scene graph as JSON | M | P1 |
| FR-PRJ-03 | Export the scene as .glb | S | P2 |
| FR-PRJ-04 | Export pass sequences and camera data (zip) | S | P3 |
| FR-PRJ-05 | Download rendered videos | M | P4 |
| FR-PRJ-06 | Export the camera to DCC tools (FBX / USD / Nuke .chan) | C | P8 |

## Module MDL — Own models (R&D)

| ID | Feature | Pri | Phase |
|---|---|---|---|
| FR-MDL-01 | Automated spatial-evaluation scorer (used from P1 onward) | M | P1 |
| FR-MDL-02 | Synthetic dataset generator (procedural + license-clean teacher model) | M | P7 |
| FR-MDL-03 | Fine-tuned Scene-Director LLM (Apache-licensed base) | S | P7 |
| FR-MDL-04 | Adherence LoRA for Wan 2.2 trained on Blender pairs | S | P7 |
| FR-MDL-05 | Model registry and versioned evaluation reports | S | P7 |

## Module PLT — Platform (jobs, accounts, API, compliance)

| ID | Feature | Pri | Phase |
|---|---|---|---|
| FR-PLT-01 | Asynchronous jobs: submit, status, progress, cancel, retry | M | P4 (in-process) / P8 (queue) |
| FR-PLT-02 | User accounts and authentication | M | P8 |
| FR-PLT-03 | Usage metering in output seconds and credits | M | P8 |
| FR-PLT-04 | Billing and plans | S | P8 |
| FR-PLT-05 | Public REST API with API keys and rate limits | M | P8 |
| FR-PLT-06 | C2PA signing + invisible watermark on every generated video | M | P8 (before any public release) |
| FR-PLT-07 | Prompt and output moderation | M | P8 |
| FR-PLT-08 | Observability: logs, metrics, traces, GPU utilization, cost per shot | S | P8 |
| FR-PLT-09 | Admin dashboard | C | P8 |
| FR-PLT-10 | License scanner in CI blocking NC / AGPL / SSPL dependencies | S | P0 |
| FR-PLT-11 | Agent integration (MCP server) | C | P8 |
| FR-PLT-12 | Team workspaces and sharing | C | P8 |
| FR-PLT-13 | On-premise / desktop distribution | W | — |

---

## Counts by phase

| Phase | Must | Should | Could |
|---|---|---|---|
| P0 | 0 | 1 | 0 |
| P1 | 17 | 5 | 0 |
| P2 | 7 | 11 | 2 |
| P3 | 6 | 3 | 1 |
| P4 | 8 | 3 | 1 |
| P5 | 5 | 2 | 0 |
| P6 | 0 | 6 | 3 |
| P7 | 1 | 3 | 0 |
| P8 | 5 | 2 | 5 |

The two split-phase features count once, in their first phase: FR-CAM-01 under P1 and FR-PLT-01 under P4. Won't-for-now items (W) are not counted.
