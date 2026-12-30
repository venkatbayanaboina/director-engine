# 02 — Software Requirements Specification (SRS)

| | |
|---|---|
| **Product** | Director Engine |
| **Document** | Software Requirements Specification |
| **Version** | 1.0 (2026-12-28) |
| **Status** | Draft for review |
| **Structure** | Follows the outline of ISO/IEC/IEEE 29148 (successor to IEEE 830) |

---

## 1. Introduction

### 1.1 Purpose
This document specifies the functional and non-functional requirements of Director Engine, a system that turns text prompts into editable 3D scenes and renders geometry-locked AI video from them. It is the contract for design, implementation, testing and acceptance across all delivery phases (P0–P8).

**Audience:** founders, developers, testers, future team members and investors doing technical due diligence.

### 1.2 Scope
Director Engine will:
- generate a validated 3D scene graph (objects, lights, environment, camera shots) from natural language;
- show it as an interactive, editable 3D blockout in a web browser;
- accept edits through direct manipulation and natural-language chat;
- render frame-accurate control passes (depth, normals, edges, clay) and camera data with headless Blender;
- generate photorealistic video conditioned on those passes using open-weight video diffusion models;
- measure each video's adherence to the 3D layout and camera (the **Camera Lock Score**) and reject failures automatically;
- later, offer a metered public API, paid plans and license-compliant, provenance-labelled output.

**Out of scope (this version):** in-browser photoreal rendering, audio generation, real-time multi-user co-editing, on-premise distribution, and a full DCC (Blender-like) editor.

### 1.3 Definitions
See Appendix A.

### 1.4 References
| Ref | Document |
|---|---|
| [R1] | `../director_engine_complete_setup_q_a_implementation_plan.md`: original spec (v0) |
| [R2] | `../reports/Director Engine competitors licenses costs.md`: market, license and cost research |
| [R3] | `01-product-vision.md` |
| [R4] | `03-feature-catalog.md` |
| [R5] | `04-architecture.md` |
| [R6] | `05-scene-graph-spec.md` |
| [R7] | `06-api-spec.md` |
| [R8] | `07-phase-plan.md` |
| [R9] | `08-metrics-and-evaluation.md` |
| [R10] | `09-licensing-and-compliance.md` |
| [R11] | `10-risks-and-decisions.md` |

### 1.5 Overview
§2 describes the product context. §3 covers external interfaces. §4 lists functional requirements by module. §5 gives non-functional requirements. §6 covers data. §7 covers compliance. §8 covers verification and traceability.

**Requirement language:** "shall" = mandatory for the stated phase; "should" = expected unless justified; "may" = optional.

---

## 2. Overall description

### 2.1 Product perspective
Director Engine is a new, self-contained system. It combines a web client, a Python API server, an LLM gateway, a deterministic spatial validator, a headless Blender pass renderer, GPU video workers and a scoring service. It depends on external LLM APIs (MVP), open-weight models, and serverless GPU infrastructure. See [R5].

```text
 Browser (React + Three.js)  ⇄  API server (FastAPI)  ⇄  LLM gateway (API / self-hosted)
                                      │
            ┌─────────────────────────┼──────────────────────────┐
            ▼                         ▼                          ▼
   Spatial validator          Blender pass worker          GPU video worker
   (deterministic)            (depth/normal/edge/clay)     (Wan 2.2 / LTX)
                                      │                          │
                                      └──────────► Camera Lock scorer ◄┘
```

### 2.2 Product functions (summary)
1. Prompt → scene graph (SCN)
2. Spatial validation and auto-fix (VAL)
3. Interactive 3D viewing (VWR)
4. Direct and chat-based editing with versioning (EDT)
5. Camera paths and shots (CAM)
6. Asset library and generation (AST)
7. Control-pass rendering (PAS)
8. Controlled video generation (VID)
9. Camera Lock scoring and auto-QA (LCK)
10. Projects, versions and export (PRJ)
11. Own model training (MDL)
12. Platform: jobs, accounts, billing, API, provenance (PLT)

### 2.3 User classes
| Class | Description | Main functions | Phase available |
|---|---|---|---|
| **Creator** | Individual making clips; low 3D skill | Prompt, chat-edit, render | P1 (local), P8 (hosted) |
| **Previs artist** | Film/ad professional; understands lenses and blocking | Gizmos, keyframes, focal length, exports | P2+ |
| **Studio team** | Several users sharing projects | Workspaces, exports, multi-shot | P8 |
| **Developer / agent platform** | Integrates programmatically | REST API, MCP | P8 |
| **Operator (internal)** | Runs the service | Admin, monitoring, model rollout | P8 |

Until P8 the only user is the internal development team, running the system locally.

### 2.4 Operating environment
| Component | Environment |
|---|---|
| Web client | Latest Chrome, Edge, Safari and Firefox on desktop; WebGL 2 required. Mobile browsers are not supported. |
| Development machine | macOS on Apple M2, 8 GB RAM. Runs the API server, web client, Blender (CPU/Metal) and tests. |
| API server | Python 3.12; macOS (dev) and Linux x86-64 (production) |
| Blender worker | Blender 4.2 LTS or later, headless (`blender --background`); CPU acceptable for passes |
| GPU video worker | Linux + NVIDIA CUDA; H100 80 GB or L40S 48 GB class; serverless (Modal) in MVP |
| LLM | Hosted API (MVP), then a self-hosted Apache-licensed model on an L4/L40S-class GPU (P7) |

### 2.5 Design and implementation constraints
- **C-01** The scene graph [R6] is the single source of truth. All views, exports and renders derive from a specific scene version.
- **C-02** The LLM shall emit only schema-validated JSON (scene graphs or patches). The system shall never execute LLM-generated code.
- **C-03** Only components on the approved list in [R10] may be used. Non-commercial, AGPL/SSPL and territory-restricted components are prohibited unless cleared.
- **C-04** Blender runs as a separate headless process, invoked by command line with a JSON input file. No proprietary service code runs inside Blender's interpreter beyond the scene compiler script.
- **C-05** Canonical coordinate system: right-handed, **Y-up**, meters, glTF conventions [R6 §2].
- **C-06** Video frame counts must match backend constraints (e.g. 4n+1 frames for Wan, 8n+1 for LTX) [R6 §6].
- **C-07** Build first, scale later: production infrastructure (accounts, billing, distributed queue) is deferred to P8. Interfaces (job abstraction, video-backend interface, LLM gateway) are built early so nothing is rewritten.
- **C-08** The development machine (8 GB RAM) cannot run video diffusion or large-model training; those run on rented GPUs.

### 2.6 Assumptions and dependencies
- **A-01** A hosted LLM API with structured (JSON-schema) output is available for the MVP. The provider is chosen in P0.
- **A-02** Wan 2.2 VACE/Fun-Control weights stay available under Apache-2.0.
- **A-03** Serverless GPU capacity (H100/L40S) is available at roughly the prices in [R2] (Modal H100 ≈ $0.00119/s).
- **A-04** Research cost and timing figures are estimates. Phases P4–P5 replace them with measurements.
- **A-05** Legal review of the items in [R10 §5] happens before any public, paid release.

### 2.7 Release phases
P0 Foundations → P1 Text→3D blockout → P2 Editing → P3 Blender passes → P4 Controlled video → **P5 Camera Lock + thesis test = MVP complete** → P6 Multi-shot/assets/identity → P7 Own models → P8 Production and scale. Details are in [R8].

---

## 3. External interface requirements

### 3.1 User interfaces
- **UI-01** Single-page web app with five areas: (a) 3D viewport, (b) prompt/chat panel, (c) outliner (object list), (d) properties panel, (e) camera/shot timeline bar. The side columns are tabbed (Scenes / In this scene; Director / Inspect — selecting a node opens Inspect); below 960 px the left column becomes an overlay and below 720 px the layout stacks.
- **UI-02** The viewport has orbit/pan/zoom navigation, a toggle to "shot camera" view, and play/pause/scrub of the camera path.
- **UI-03** Every LLM action shows a progress state. Validation fixes appear as a dismissible summary (e.g. "2 objects snapped to ground, 1 overlap resolved").
- **UI-04** Long-running jobs (passes, renders) show progress and can be cancelled. Results appear in a render gallery with the Camera Lock Score.
- **UI-05** Keyboard shortcuts: W/E/R (move/rotate/scale), Ctrl/Cmd+Z / Shift+Ctrl/Cmd+Z (undo/redo), Space (play/pause), F (frame selection), Delete.
- **UI-06** Layout usable at ≥ 1280×720 resolution.

### 3.2 Software interfaces
| ID | Interface | Purpose |
|---|---|---|
| SI-01 | Director Engine REST + WebSocket API [R7] | Client ↔ server; later the public API |
| SI-02 | LLM provider API (JSON-schema structured output) | Scene generation and editing |
| SI-03 | Blender CLI (`blender --background --python compile_bpy.py -- <scene.json> <out_dir>`) | Control passes |
| SI-04 | GPU worker invocation (Modal function / HTTP) | Video rendering and scoring |
| SI-05 | Hugging Face diffusers / model weights | Video and image models |
| SI-06 | FFmpeg (LGPL build) | Encoding and stitching |
| SI-07 | Object storage (local filesystem in MVP; S3-compatible in P8) | Assets, passes, videos |
| SI-08 | Database (SQLite in MVP; PostgreSQL in P8) | Projects, versions, jobs, scores |

### 3.3 Hardware interfaces
None directly. GPU access goes through the serverless provider.

### 3.4 Communications
HTTPS (TLS 1.2+) in production; HTTP on localhost in development. WebSocket for job and scene events. JSON (UTF-8) for all payloads. Media is delivered by URL (signed URLs in P8).

---

## 4. Functional requirements

Each requirement lists ID · statement · priority (M/S/C) · phase · acceptance criteria. IDs match [R4].

### 4.1 SCN — Scene generation

| ID | Requirement | Pri | Ph | Acceptance criteria |
|---|---|---|---|---|
| FR-SCN-01 | The system shall generate a complete scene graph (environment, ≥1 object, ≥1 light, exactly one shot) from a text prompt of 1–2,000 characters. | M | P1 | On the EV-1 prompt suite, ≥ 95% of prompts return a schema-valid scene; mentioned key objects appear (object recall ≥ 80% by LLM judge). |
| FR-SCN-02 | The system shall request schema-constrained output and, if output fails validation, retry with the error message appended, up to 2 retries. | M | P1 | Invalid outputs never reach the client; final JSON validity ≥ 99% on EV-1. |
| FR-SCN-03 | The system shall infer environment settings (time of day, weather, sky, ground material) from the prompt, with defaults when unstated. | S | P1 | "rainy neon alley at night" yields `time_of_day: night`, `weather: rain`. |
| FR-SCN-04 | The system shall create a default shot: a camera preset, keyframes, a focus target and a duration (default 5 s). | M | P1 | The shot plays immediately; the focus target is a real object ID. |
| FR-SCN-05 | All LLM calls shall go through a gateway interface with pluggable providers (hosted API, self-hosted vLLM), configured by environment variables. | M | P1 | Switching providers needs only configuration; a mock provider exists for tests. |
| FR-SCN-06 | The system shall log prompt, model ID, raw output, validation report, token counts and latency for every LLM call. | S | P1 | Logs are queryable per project; secrets and API keys are never logged. |
| FR-SCN-07 | The UI should offer a gallery of example prompts. | C | P2 | ≥ 10 examples; clicking one fills the prompt box. |

### 4.2 VAL — Spatial validation

| ID | Requirement | Pri | Ph | Acceptance criteria |
|---|---|---|---|---|
| FR-VAL-01 | Every scene and patch shall be validated against the versioned schema [R6] before storage. | M | P1 | Malformed input is rejected with field-level errors; nothing invalid is persisted. |
| FR-VAL-02 | Grounded objects shall be snapped so their bounding-box bottom equals the floor height (±1 mm); objects flagged `hanging` or `flying` are exempt. | M | P1 | Unit tests on floating and sunken objects. |
| FR-VAL-03 | Solid objects whose AABBs overlap by more than 1 cm penetration shall be pushed apart along the minimum-penetration horizontal axis. Locked and larger objects keep their position. Up to 20 iterations. | M | P1 | On EV-1, 0 residual overlaps > 1 cm in ≥ 95% of scenes. |
| FR-VAL-04 | Objects outside the scene bounds (default 200 m cube) shall be clamped inside, with a warning. | S | P1 | Unit tests. |
| FR-VAL-05 | For each camera keyframe, a ray from camera to focus-target center shall be checked. If occluded by a solid object, the camera shall be raised or offset (bounded search) until clear, or a warning emitted. | S | P2 | Focus target unoccluded at all keyframes in ≥ 90% of EV-1 scenes. |
| FR-VAL-06 | Validation shall return a report: list of fixes (type, object ID, before/after), warnings and errors. | M | P1 | Report shown in the UI and stored with the version. |
| FR-VAL-07 | The validator shall be deterministic. | M | P1 | Same input → byte-identical output across runs (test). |
| FR-VAL-08 | Objects with `locked: true` shall not be moved by the validator or by LLM patches; conflicting patches are rejected with a message. | S | P2 | Tests with locked objects. |

### 4.3 VWR — 3D viewer

| ID | Requirement | Pri | Ph | Acceptance criteria |
|---|---|---|---|---|
| FR-VWR-01 | The client shall render every scene object as its primitive or asset, with its color and a text label, using the canonical transform math [R6 §2]. | M | P1 | Visual check on EV-1 samples; transform golden tests. |
| FR-VWR-02 | The client shall play, pause and scrub the active shot's camera path at the scene frame rate, interpolating keyframes as specified. | M | P1 | Frame N in the browser matches the Blender camera at frame N (tested in P3). |
| FR-VWR-03 | The user shall switch between free orbit navigation and the shot-camera view. | M | P1 | Toggle works while playing. |
| FR-VWR-04 | The user may toggle a floor grid, labels and bounding boxes. | S | P1 | Toggles persist per session. |
| FR-VWR-05 | Lights shall be previewed approximately (sun, point, area) with shadows. | S | P1 | Changing a light updates the view within 100 ms. |
| FR-VWR-06 | Objects with a library or generated asset shall show the .glb, scaled to the object's dimensions. | S | P2 | The asset's bounding box matches the object's dimensions (±1%). |
| FR-VWR-07 | The viewer may show a depth visualization approximating the Blender depth pass. | C | P3 | Toggle available. |

### 4.4 EDT — Editing

| ID | Requirement | Pri | Ph | Acceptance criteria |
|---|---|---|---|---|
| FR-EDT-01 | The user shall select objects by clicking in the viewport or in the outliner. | M | P2 | The selection is highlighted in both. |
| FR-EDT-02 | Gizmos shall translate, rotate and scale the selected object. On release, the change is committed as a patch. | M | P2 | One undo step per drag; the scene graph is updated. |
| FR-EDT-03 | The user shall type an edit instruction. The system shall return a scene patch (operations on object/light/shot IDs) generated by the LLM from the current scene and the instruction. | M | P2 | On EV-2, ≥ 85% of edits judged correct; untouched nodes remain byte-identical. |
| FR-EDT-04 | Every patch (gizmo, panel or chat) shall be applied and re-validated, creating a new scene version. | M | P2 | The version number increments; the report is returned. |
| FR-EDT-05 | Undo and redo shall work across all edit types within a session (≥ 100 steps). | M | P2 | Tests. |
| FR-EDT-06 | The system should keep the full version history and allow revert to any version. | S | P2 | Revert creates a new version equal to the target. |
| FR-EDT-07 | The user should add (from primitives or library), delete and duplicate objects. | S | P2 | Duplicates get new unique IDs. |
| FR-EDT-08 | A properties panel should allow numeric edits to transform, dimensions, color, light type/color/intensity and grounded/locked flags. | S | P2 | Edits are reflected immediately. |
| FR-EDT-09 | The user should lock and unlock objects. | S | P2 | See FR-VAL-08. |

### 4.5 CAM — Camera and shots

| ID | Requirement | Pri | Ph | Acceptance criteria |
|---|---|---|---|---|
| FR-CAM-01 | The system shall provide camera presets that generate keyframes around the focus target: `static`, `orbit`, `dolly_in`, `pan` (P1); `dolly_out`, `tilt`, `truck`, `crane`, `flythrough` (P2). | M | P1/P2 | Each preset produces a smooth, collision-free path in the test scenes. |
| FR-CAM-02 | The user shall add, move and delete keyframes, and set a keyframe from the current viewport camera. | M | P2 | The timeline reflects the changes. |
| FR-CAM-03 | Each keyframe shall carry a focal length (10–300 mm, 36 mm-wide sensor), and each segment an interpolation (`linear`, `ease_in_out`). | S | P2 | The browser FOV equals the Blender FOV (golden test). |
| FR-CAM-04 | The user may set the focus target and show a rule-of-thirds overlay. | C | P2 | Overlay toggle. |
| FR-CAM-05 | A scene should hold multiple shots (≤ 48) sharing the same world, ordered on a timeline. | S | P6 | Shots render independently and stitch in order. |
| FR-CAM-06 | Shot duration (2–60 s) and frame rate shall be constrained to the selected backend's limits; the system resamples to the backend's native frame count. A shot longer than the backend's clip is rendered as chained segments that share one frame when the backend supports it (P9, Q5). | M | P4 | Invalid durations are rejected with a message; a 7 s Wan shot renders as 2 segments and stitches to 113 frames. |
| FR-CAM-07 | Objects should be able to move during a shot (`Shot.object_motion`: keyed position/rotation/scale in shot time); children and attached lights follow, the passes show the motion, and Camera Lock scoring ignores moving objects. | S | P9 | A keyed object is at its key poses in the viewer and in every pass; the validator warns about moving collisions. |

### 4.6 AST — Assets

| ID | Requirement | Pri | Ph | Acceptance criteria |
|---|---|---|---|---|
| FR-AST-01 | Built-in primitives shall include box, plane, cylinder, sphere, cone, room shell (floor + walls with optional openings) and stairs. | M | P1 | Each renders identically in the browser and Blender. |
| FR-AST-02 | The system should ship a tagged library of CC0 low-poly .glb assets (≥ 100 items across ≥ 20 categories). | S | P2 | Library index with tags. |
| FR-AST-03 | When an object's category matches a library tag, the system should offer or apply the best-matching asset. | S | P2 | The user can switch back to the primitive. |
| FR-AST-04 | Every asset shall store source, author, license and URL. Exports shall include the required attributions. | M | P2 | CI check: no asset without license metadata. |
| FR-AST-05 | The system should generate a hero asset (.glb) for a selected object using a license-clean image/text-to-3D model, fitted to the object's bounding box, asynchronously. | S | P6 | Generation is a job; the result is swapped in without changing the transform. |
| FR-AST-06 | Generated and converted assets should be cached by content hash. | S | P6 | A repeat request returns the cached asset. |
| FR-AST-07 | The user may upload .glb files (≤ 50 MB) with a declared license. | C | P6 | Validation of file type and size. |

### 4.7 PAS — Blender control passes

| ID | Requirement | Pri | Ph | Acceptance criteria |
|---|---|---|---|---|
| FR-PAS-01 | A deterministic compiler shall build the Blender scene from a locked scene version (geometry, materials, lights, camera animation). Transforms are set as world matrices, never re-interpreted Euler orders. | M | P3 | Same input → identical passes (pixel-exact or ≤ 1 LSB). |
| FR-PAS-02 | The worker shall export a per-frame 16-bit PNG depth pass, with near/far planes recorded in metadata. | M | P3 | Depth values verified against known geometry in test scenes (≤ 1% error). |
| FR-PAS-03 | The worker shall export a per-frame normal pass (camera-space, 8-bit PNG). | M | P3 | Visual + numeric test on a cube. |
| FR-PAS-04 | The worker should export a per-frame edge pass (derived from depth/normal discontinuities or line rendering). | S | P3 | Edges present on all silhouettes in test scenes. |
| FR-PAS-05 | The worker shall export a per-frame clay pass (uniform material, scene lighting). | M | P3 | Visual check. |
| FR-PAS-06 | The worker shall export camera metadata per frame: intrinsics (focal length in mm and px, sensor, resolution) and extrinsics (4×4 camera-to-world in canonical coordinates). | M | P3 | Re-projecting a known 3D point matches its pixel within 1 px. |
| FR-PAS-07 | The worker should produce an MP4 preview of the depth and clay passes. | S | P3 | Playable file. |
| FR-PAS-08 | Golden tests shall confirm that browser and Blender camera views match. | M | P3 | Object-center reprojection difference ≤ 2 px at 720p on 5 reference scenes. |
| FR-PAS-09 | The worker may export an object-ID segmentation pass. | C | P6 | Per-object unique colors. |

### 4.8 VID — Controlled video rendering

| ID | Requirement | Pri | Ph | Acceptance criteria |
|---|---|---|---|---|
| FR-VID-01 | "Lock & Render" shall create an immutable snapshot (lock) of the current scene version. Renders reference the lock, never a mutable scene. | M | P4 | Editing after locking does not affect queued renders. |
| FR-VID-02 | Video generation shall use a backend interface (`render(shot_inputs, params) → video + metadata`) so backends can be added or swapped. | M | P4 | ≥ 2 backends implemented behind the interface by end of P4 (if FR-VID-04 is delivered). |
| FR-VID-03 | The primary backend shall be Wan 2.2 VACE / Fun-Control conditioned on the depth pass (and optionally edges), using a step-distilled configuration by default. | M | P4 | 5 s 720p shot rendered end-to-end; GPU time recorded. |
| FR-VID-04 | A fast-tier backend should use LTX-Video 13B 0.9.8 distilled with the 0.9.7 depth IC-LoRA (LTXV 0.X license only; not LTX-2.x). | S | P4 | Same as FR-VID-03. |
| FR-VID-05 | An alternative backend may use NVIDIA Cosmos-Transfer2.5 with depth/edge control, with its guardrails left enabled. | C | P4 | Included in the bake-off. |
| FR-VID-06 | Each shot's text prompt shall be composed from scene style, environment, object names and the user's optional shot prompt, using a versioned template. | M | P4 | The template version is stored with every render. |
| FR-VID-07 | Quality tiers should map to resolution and steps: draft (480p), standard (720p fast tier), high (720p HQ backend). | S | P4 | Tier stored with every render. |
| FR-VID-08 | The system should output a side-by-side video (blockout/clay \| render). | S | P4 | Generated with FFmpeg. |
| FR-VID-09 | Every render shall record the seed, backend, model versions, parameters and input hashes so it can be reproduced. | M | P4 | Re-running with the same record on the same hardware reproduces the output within numeric tolerance. |
| FR-VID-10 | The system may generate a first-frame anchor image with a license-clean image model plus ControlNet (e.g. Qwen-Image + Qwen ControlNet Union) and use image-to-video. | C | P6 | Included as an option in render params. |
| FR-VID-15 | The user should be able to pick a shot's look before the full render: render only the first frame with several seeds (look drafts), pick one, and later renders of that shot start from it (P9, Q6). | S | P9 | Drafts cost about one frame each; a render with a picked look starts on that image and records its hash. |
| FR-VID-11 | The user should attach character/identity reference images to objects of category `character`; supporting backends use them. | S | P6 | Identity consistency measured on a test set. |
| FR-VID-12 | When re-rendering a sequence, only shots whose input hash (scene nodes visible in the shot + camera + params) changed should be re-rendered. | S | P6 | Changing one object re-renders only shots where it is visible. |
| FR-VID-13 | Shots should be stitched into one sequence video in timeline order. | S | P6 | Output MP4 duration = sum of shots. |
| FR-VID-14 | A closed-API "look" tier may send the clay pass as a reference video to a commercial API. | C | P8 | Behind a feature flag; costs metered. |

### 4.9 LCK — Camera Lock scoring

| ID | Requirement | Pri | Ph | Acceptance criteria |
|---|---|---|---|---|
| FR-LCK-01 | For each rendered shot, the system shall compute depth-edge alignment between the ground-truth depth pass and depth estimated from the video [R9 §3]. | M | P5 | Score stored per render. |
| FR-LCK-02 | The system shall re-estimate camera poses from the video, align them to the ground-truth path, and compute rotation error (°) and translation error [R9 §3]. | M | P5 | Errors stored per render. |
| FR-LCK-03 | The system shall combine the metrics into a Camera Lock Score of 0–100 using the versioned formula in [R9]. | M | P5 | Formula version stored with the score. |
| FR-LCK-04 | Renders below the reject threshold should be retried with a new seed, up to N times (default 2); the best-scoring take is kept. | S | P5 | Retries and costs logged. |
| FR-LCK-05 | The score and its components shall be shown in the UI and returned by the API. | M | P5 | Visible in the render gallery. |
| FR-LCK-06 | A benchmark harness should run any backend on the 20-scene bake-off set (and PrevisWorld where applicable) and produce a comparison report. | S | P5 | One command produces a report. |
| FR-LCK-07 | The thesis test shall compare our depth-conditioned renders with clay-reference renders from ≥ 1 closed model on the same scenes. | M | P5 | Report with scores and blind human preference. |

### 4.10 PRJ — Projects and export

| ID | Requirement | Pri | Ph | Acceptance criteria |
|---|---|---|---|---|
| FR-PRJ-01 | The user shall create, rename, open and delete projects. A project holds scenes, versions, locks, jobs and renders. | M | P1 | Persisted across restarts. |
| FR-PRJ-02 | The user shall export a scene version as JSON. | M | P1 | Re-import produces an identical scene. |
| FR-PRJ-03 | The user should export a scene version as .glb (with camera). | S | P2 | Opens correctly in Blender. |
| FR-PRJ-04 | The user should download passes and camera data as a zip. | S | P3 | Contains frames + metadata JSON. |
| FR-PRJ-05 | The user shall download rendered videos (MP4). | M | P4 | — |
| FR-PRJ-06 | The user may export the camera as FBX, USD or Nuke `.chan`. | C | P8 | Opens in the target tool. |

### 4.11 MDL — Own models

| ID | Requirement | Pri | Ph | Acceptance criteria |
|---|---|---|---|---|
| FR-MDL-01 | An offline scorer shall compute JSON validity, spatial validity, object recall and framing metrics for any scene-generation model on EV-1/EV-2. | M | P1 | One command → report; used on every prompt-template change. |
| FR-MDL-02 | A synthetic data generator shall produce (prompt, current scene, edit) → valid scene/patch pairs, filtered by the validator, using procedural generation and only license-clean teacher models (no closed-API outputs). | M | P7 | ≥ 10k validated pairs; provenance recorded per sample. |
| FR-MDL-03 | A fine-tuned Scene-Director model should be trained from an Apache-licensed base (e.g. Qwen3-8B, Qwen3.5-9B, Qwen2.5-Coder-7B or Gemma 4). | S | P7 | Matches or beats the MVP API on EV-1/EV-2 validity, with lower latency or cost. |
| FR-MDL-04 | An adherence LoRA for Wan 2.2 should be trained on Blender-rendered (pass, target) pairs. | S | P7 | Raises the mean Camera Lock Score on the bake-off set without lowering human preference. |
| FR-MDL-05 | Every model version should be registered with its training data hash, config and evaluation report. | S | P7 | Registry entry per model. |

### 4.12 PLT — Platform

| ID | Requirement | Pri | Ph | Acceptance criteria |
|---|---|---|---|---|
| FR-PLT-01 | Long operations (passes, renders, asset generation, scoring) shall run as jobs with states `queued → running → succeeded / failed / cancelled`, progress (0–100), cancel and retry. P4: in-process runner. P8: durable queue. | M | P4/P8 | The UI shows progress; cancel stops GPU billing within 30 s. |
| FR-PLT-02 | Users shall sign up and sign in (email + OAuth); every resource is scoped to a user or workspace. | M | P8 | Authorization tests. |
| FR-PLT-03 | Usage shall be metered in output seconds per tier and in credits. | M | P8 | Metering matches job records. |
| FR-PLT-04 | Plans and payments should be handled by a payment provider. | S | P8 | Upgrade/downgrade flows. |
| FR-PLT-05 | A public versioned REST API with API keys, rate limits and quotas shall be offered. | M | P8 | Documented in OpenAPI. |
| FR-PLT-06 | Every generated video shall carry signed C2PA content credentials and an invisible watermark before any public release. | M | P8 | Verification tool confirms both. |
| FR-PLT-07 | Prompts and outputs shall be moderated against the content policy; violations are blocked and logged. | M | P8 | Policy test set. |
| FR-PLT-08 | The system should export logs, metrics and traces, including GPU seconds, cost per shot and cost per approved shot. | S | P8 | Dashboard. |
| FR-PLT-09 | An admin dashboard may show users, jobs, failures and costs. | C | P8 | — |
| FR-PLT-10 | CI should run a dependency license scanner that fails on NC, AGPL or SSPL licenses not on the allow-list. | S | P0 | CI fails on a test NC dependency. |
| FR-PLT-11 | An MCP server may expose scene and render tools to AI agents. | C | P8 | Works with ≥ 1 agent client. |
| FR-PLT-12 | Team workspaces with roles (owner, editor, viewer) may be offered. | C | P8 | — |

---

## 5. Non-functional requirements

Targets marked † are provisional and must be confirmed by measurement in the stated phase.

### 5.1 Performance
| ID | Requirement | Phase |
|---|---|---|
| NFR-PERF-01 | Time to first blockout (prompt submitted → interactive 3D shown): p50 < 3 s, p95 < 6 s with a Flash-class API. | P1 |
| NFR-PERF-02 | Chat-edit latency (instruction → updated view): p50 < 1.5 s, p95 < 3 s. | P2 |
| NFR-PERF-03 | Viewer frame rate ≥ 30 fps on an M2 laptop for scenes of ≤ 200 objects (scatter groups are drawn instanced: up to 20 000 instances); gizmo interaction ≥ 60 fps for ≤ 50 objects. Scenes may hold up to 500 objects, 64 lights and 48 shots (schema 1.1). | P1–P2 |
| NFR-PERF-04 | Validator run time < 100 ms for ≤ 200 objects (a scatter group counts as one). | P1 |
| NFR-PERF-05† | Blender passes for one 5 s shot (≤ 121 frames, 720p): < 60 s on a 4-core CPU worker. | P3 |
| NFR-PERF-06† | Video render, one 5 s 720p shot: fast tier ≤ 60 s, HQ tier ≤ 180 s of GPU time on H100 (excluding cold start). | P4 |
| NFR-PERF-07† | Camera Lock scoring of one 5 s shot ≤ 60 s of GPU time. | P5 |

### 5.2 Cost
| ID | Requirement | Phase |
|---|---|---|
| NFR-COST-01† | Compute cost (COGS) ≤ $0.03 per output second on the fast tier and ≤ $0.08 on the HQ tier, including re-rolls and overhead. | P4–P5 |
| NFR-COST-02 | LLM cost ≤ $0.02 per scene generation and ≤ $0.005 per chat edit (MVP API). | P1–P2 |
| NFR-COST-03 | Idle GPU cost in development = $0 (scale-to-zero serverless). | P4 |

### 5.3 Quality
| ID | Requirement | Phase |
|---|---|---|
| NFR-QUAL-01 | JSON validity after retries ≥ 99% (EV-1). | P1 |
| NFR-QUAL-02 | Spatial validity after validation ≥ 95% (EV-1) [R9 §2]. | P1 |
| NFR-QUAL-03† | Mean Camera Lock Score of the default backend ≥ the clay-reference baseline + a margin set in P5. | P5 |

### 5.4 Reliability and availability
| ID | Requirement | Phase |
|---|---|---|
| NFR-REL-01 | Failed jobs retry automatically once for infrastructure errors; model errors are reported, not retried silently. | P4 |
| NFR-REL-02 | No accepted job result is lost: outputs are written to storage before the job is marked `succeeded`. | P4 |
| NFR-REL-03 | Production availability target 99.5% monthly for the API (excluding GPU-provider outages, which degrade to queued state). | P8 |

### 5.5 Security
| ID | Requirement | Phase |
|---|---|---|
| NFR-SEC-01 | Secrets (API keys) only in environment variables or a secret manager; never in the repo or logs. | P0 |
| NFR-SEC-02 | LLM output is treated as untrusted data: schema-validated, never executed, never used to build shell commands or file paths. | P1 |
| NFR-SEC-03 | Prompt-injection containment: user text is passed to the LLM as data; LLM output can only produce scene/patch JSON. | P1 |
| NFR-SEC-04 | Uploaded files are validated (type, size) and processed in isolated workers. | P6 |
| NFR-SEC-05 | Authentication, authorization per resource, signed time-limited media URLs, rate limiting. | P8 |
| NFR-SEC-06 | Dependency vulnerability scanning in CI. | P8 |

### 5.6 Privacy
| ID | Requirement | Phase |
|---|---|---|
| NFR-PRIV-01 | User prompts, scenes and media are not used to train models without explicit opt-in. | P8 (policy in P0) |
| NFR-PRIV-02 | GDPR basics: data export and deletion on request; data-processing records; EU data handled per policy. | P8 |

### 5.7 Usability
| ID | Requirement | Phase |
|---|---|---|
| NFR-USE-01 | A new user can go from prompt to an edited shot in < 2 minutes without documentation (usability test, 5 users). | P2 |
| NFR-USE-02 | All error messages say what happened and what to do next. | P1 |

### 5.8 Maintainability and portability
| ID | Requirement | Phase |
|---|---|---|
| NFR-MNT-01 | Typed code (Python type hints + mypy; TypeScript strict). Linting and formatting enforced in CI. | P0 |
| NFR-MNT-02 | Unit-test coverage ≥ 80% for the validator, schema, patch engine and compilers; golden tests for browser/Blender alignment. | P1–P3 |
| NFR-MNT-03 | The scene schema is versioned (`schema_version`), with forward migrations for stored scenes. | P1 |
| NFR-MNT-04 | Shared schema: TypeScript types are generated from the Pydantic models (JSON Schema), never hand-maintained. | P1 |
| NFR-MNT-05 | The core runs on macOS (dev) and Linux (prod). GPU code runs on Linux/CUDA only. | P0 |

### 5.9 Observability
| ID | Requirement | Phase |
|---|---|---|
| NFR-OBS-01 | Structured JSON logs with request/job IDs from P1. | P1 |
| NFR-OBS-02 | Per-job record of GPU type, GPU seconds, cost estimate and cold-start time. | P4 |

---

## 6. Data requirements

### 6.1 Main entities
| Entity | Key fields | Notes |
|---|---|---|
| Project | id, name, created_at, owner (P8) | Container |
| Scene | id, project_id, current_version | Logical scene |
| SceneVersion | scene_id, version (int), scene_json, schema_version, parent_version, source (`generate`, `patch`, `chat`, `revert`), validation_report, created_at | Append-only |
| Lock | id, scene_id, version, created_at | Immutable snapshot for rendering |
| Job | id, type (`passes`, `render`, `asset`, `score`), status, progress, params, error, gpu_type, gpu_seconds, cost_estimate, timestamps | — |
| PassSet | id, lock_id, shot_id, frame_count, resolution, paths, camera_metadata_path | Cached by input hash |
| Render | id, lock_id, shot_id, backend, model_versions, tier, seed, prompt, template_version, input_hash, video_path, side_by_side_path | — |
| Score | render_id, formula_version, edge_f1, depth_absrel, rot_err_deg, trans_err, camera_lock_score | — |
| Asset | id, source, license, author, url, tags, glb_path, content_hash | — |
| LLMCallLog | id, project_id, purpose, model, prompt_hash, output, tokens, latency_ms, validation_ok | Secrets excluded |

### 6.2 Storage layout (MVP)
```text
workspace/
  db.sqlite
  projects/{project_id}/
    scenes/{scene_id}/versions/{version}.json
    locks/{lock_id}/
      passes/{shot_id}/{depth|normal|edge|clay}/frame_0001.png …
      passes/{shot_id}/camera.json
      renders/{render_id}/video.mp4, side_by_side.mp4, score.json
  assets/{content_hash}.glb
```

### 6.3 Retention
MVP: keep everything locally. P8: free-tier renders deleted after 30 days; paid kept while the subscription is active plus 90 days; deletion on request within 30 days.

---

## 7. Compliance and licensing requirements

| ID | Requirement | Phase |
|---|---|---|
| CMP-01 | Every third-party model, library and asset is on the approved register in [R10] with license, version and conditions. | P0 onward |
| CMP-02 | Prohibited until legally cleared: LTX-2/2.x, HunyuanVideo, Hunyuan3D, Hi3D, FLUX [dev] and its ControlNets, SD 3.5 / SF3D, RMBG-2.0, nvdiffrast, Qwen2.5 3B/72B. | P0 onward |
| CMP-03 | No closed-API outputs (OpenAI, Anthropic, Google) are used to train our own models. | P7 |
| CMP-04 | EU AI Act Art. 50: machine-readable marking (C2PA + watermark) on all generated video; disclosure in the UI and terms of service. | Before public release |
| CMP-05 | Terms of service include the use restrictions required by the LTXV 0.X license if LTX is used, and the content policy. | P8 |
| CMP-06 | FFmpeg: use an LGPL build (no `--enable-gpl`, no libx264) for anything distributed. Check H.264 patent licensing, or use AV1/VP9. | P4 |
| CMP-07 | Lawyer review of the checklist in [R10 §5] before the first paid customer. | Before P8 launch |

---

## 8. Verification and traceability

### 8.1 Verification methods
**T** = automated test · **D** = demonstration · **I** = inspection/review · **A** = analysis/measurement

### 8.2 Traceability matrix (summary)
| Module | Requirements | Phase | Method | Evidence |
|---|---|---|---|---|
| SCN | FR-SCN-01…07 | P1–P2 | T, A | EV-1 report (validity, recall, latency) |
| VAL | FR-VAL-01…08 | P1–P2 | T | Unit tests; EV-1 spatial validity |
| VWR | FR-VWR-01…07 | P1–P3 | D, T | Demo; transform golden tests |
| EDT | FR-EDT-01…09 | P2 | T, D, A | EV-2 edit accuracy; undo tests; usability test |
| CAM | FR-CAM-01…07 | P1–P9 | T, D | Preset path tests; FOV golden test; motion golden test |
| AST | FR-AST-01…07 | P1–P6 | T, I | License-metadata CI check |
| PAS | FR-PAS-01…09 | P3 | T | Depth accuracy, reprojection and alignment golden tests |
| VID | FR-VID-01…15 | P4–P9 | D, A | End-to-end render; reproducibility record |
| LCK | FR-LCK-01…07 | P5 | A | Bake-off and thesis-test reports |
| PRJ | FR-PRJ-01…06 | P1–P8 | T | Round-trip export tests |
| MDL | FR-MDL-01…05 | P1, P7 | A | Model evaluation reports |
| PLT | FR-PLT-01…12 | P0, P4, P8 | T, I | Job tests; C2PA verification; license scan |
| NFR | §5 | per row | A | Latency/cost dashboards; benchmark reports |
| CMP | §7 | per row | I | License register review; legal sign-off |

The phase exit criteria in [R8] reference these IDs.

---

## Appendix A — Glossary

| Term | Meaning |
|---|---|
| **AABB** | Axis-aligned bounding box: the smallest box, aligned with the world axes, that contains an object. |
| **Blockout** | A rough 3D version of a scene made of simple shapes, used to plan layout and camera. |
| **C2PA** | Open standard for signed "content credentials" metadata describing how media was made. |
| **Camera Lock Score (CLS)** | Our 0–100 metric of how closely a rendered video follows the ground-truth depth and camera path [R9]. |
| **Clay pass** | A render of the scene with one uniform material, showing only shape and lighting. |
| **Control pass** | A per-frame image (depth, normal, edge, clay) used to condition a video model. |
| **ControlNet / IC-LoRA / VACE** | Add-on mechanisms that let a diffusion model follow control images. |
| **Distilled model** | A model retrained to produce output in few steps (4–8), making it much faster and cheaper. |
| **Extrinsics / intrinsics** | Camera position/orientation (extrinsics) and lens/sensor properties (intrinsics). |
| **Focus target** | The object a shot is framed around. |
| **GLB / glTF** | Standard 3D file format (binary/JSON). |
| **Lock** | An immutable snapshot of a scene version used for rendering. |
| **LoRA** | A small set of add-on weights that fine-tunes a large model cheaply. |
| **Patch** | A list of operations that changes specific nodes of a scene graph. |
| **Previs** | Previsualization: planning shots in rough 3D before production. |
| **RotErr / TransErr** | Rotation and translation error between estimated and true camera poses. |
| **Scene graph** | Our JSON description of a scene: objects, lights, environment and shots. |
| **Shot** | A continuous camera move of 2–10 s within the scene. |
| **TTFB** | Time to first blockout: prompt submitted → interactive 3D view shown. |
| **Validator** | Deterministic code that checks and fixes spatial problems in a scene graph. |

## Appendix B — Open issues (decisions needed)

| ID | Issue | Needed by |
|---|---|---|
| OI-01 | Which hosted LLM provider for the MVP, and API key setup | P0 |
| OI-02 | Final product name and domain | P8 |
| OI-03 | First customer segment for beta (previs studios vs. agencies vs. API) | P5 |
| OI-04 | GPU provider confirmation (Modal assumed) and monthly R&D GPU budget | P4 |
| OI-05 | Team size (effort estimates assume one developer) | P0 |
| OI-06 | Camera Lock Score weights and reject threshold calibration | P5 |
| OI-07 | Light-intensity units and conversion between Three.js and Blender | P3 |

## Appendix C — Change log

| Version | Date | Change |
|---|---|---|
| 1.0 | 2026-12-28 | First complete SRS, derived from spec v0 and the research report |
| 1.1 | 2026-12-29 | Build notes, no requirement changed: OI-07 resolved (three.js physical light units; Blender sun = I, point/spot = 4πI W, area = πI·w·h; see docs/10). Camera sampling clarified in docs/05 §4.4 (easing on focal and roll; `cam-2` framing). CLS implementation notes in docs/08 §3.5. API additions in docs/06. Gate reports in `docs/phase-reports/`. |
