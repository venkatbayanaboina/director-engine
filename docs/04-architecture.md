# 04 — System Architecture

| | |
|---|---|
| **Version** | 1.0 (2026-12-28) |
| **Related** | `02-srs.md` (requirements), `05-scene-graph-spec.md` (data model), `06-api-spec.md` (interfaces), `10-risks-and-decisions.md` (ADRs) |

---

## 1. Architectural principles

1. **One source of truth.** The scene graph JSON (versioned, append-only) drives the browser view, Blender passes, video prompts, exports and scoring.
2. **LLM proposes, code decides.** The LLM emits JSON only. Deterministic code validates, fixes and compiles it.
3. **Cheap things local, expensive things remote.** Planning, editing and previews run on the laptop and in the browser. Video diffusion, 3D generation and scoring run on rented GPUs that scale to zero.
4. **Interfaces before infrastructure.** The LLM gateway, video-backend interface and job abstraction exist from day one; their production implementations arrive in P8.
5. **Immutable inputs for expensive work.** Renders always reference an immutable *lock* plus an input hash, which makes caching and reproduction trivial.

## 2. Context

```text
              ┌──────────────┐        ┌─────────────────────┐
  User ──────▶│ Web client   │◀──────▶│ Director Engine     │──────▶ LLM provider API (MVP)
 (browser)    │ React + R3F  │  HTTP  │ API server          │
              └──────────────┘  + WS  │ (FastAPI, Python)   │──────▶ Serverless GPU (Modal)
                                      └─────────┬───────────┘           ├─ video workers
                                                │                       ├─ asset workers
                                     SQLite + workspace/ files          └─ scoring workers
                                                │
                                      Blender (headless, local CPU in MVP)
```

## 3. Components

| # | Component | Responsibility | Tech | Runs on (MVP → prod) |
|---|---|---|---|---|
| C1 | **Web client** | Viewport, gizmos, chat, outliner, properties, timeline, render gallery | React 18, TypeScript, Vite, three.js, @react-three/fiber, @react-three/drei, Zustand | Browser |
| C2 | **API server** | REST + WebSocket, orchestration, persistence | Python 3.12, FastAPI, Pydantic v2, Uvicorn | Laptop → container |
| C3 | **Scene service** | Planner (prompt → scene), editor (instruction → patch), patch engine, versioning | Python module in C2 | In C2 |
| C4 | **LLM gateway** | Provider-agnostic structured-output calls, retries, logging | Python; provider adapters (hosted API, OpenAI-compatible vLLM, mock) | In C2 → separate self-hosted model server (P7) |
| C5 | **Spatial validator** | Schema checks, ground-snap, AABB resolution, bounds, line of sight | numpy, trimesh | In C2 |
| C6 | **Camera module** | Preset → keyframes, interpolation, FOV math (shared spec with C1 and C7) | Python + identical TS implementation, golden-tested | C2 + C1 |
| C7 | **Pass worker** | Compile a locked scene to Blender; render depth/normal/edge/clay; camera metadata | Blender 4.2+ headless, bpy compiler script | Laptop CPU → CPU/L4 workers |
| C8 | **Video worker** | Backend interface; Wan 2.2 VACE / LTX 0.9.8 / Cosmos-Transfer adapters | diffusers, PyTorch, CUDA | Modal H100/L40S |
| C9 | **Scoring worker** | Camera Lock Score: depth estimation, edge F1, pose re-estimation | PyTorch, OpenCV, COLMAP/GLOMAP (licenses to verify) | Modal GPU |
| C10 | **Asset service** | Primitive builder, CC0 library index, hero-asset generation (P6) | trimesh, TripoSG/TripoSR | In C2 + GPU worker |
| C11 | **Job runner** | Submit, track, cancel, retry long jobs | In-process asyncio runner (P4) → durable queue (P8) | In C2 → queue service |
| C12 | **Storage** | Metadata DB + files | SQLite + `workspace/` → PostgreSQL + S3-compatible storage | Laptop → managed |
| C13 | **Media tools** | Encoding, stitching, side-by-side | FFmpeg (LGPL build) | Workers |
| C14 | **Platform (P8)** | Auth, metering, billing, API keys, moderation, C2PA signing | To be chosen in P8 | Cloud |

## 4. Key flows

### 4.1 Generate (P1)
```text
Client            API/Scene svc         LLM gateway        Validator         Store
  │ POST generate    │                       │                  │               │
  │─────────────────▶│ build prompt (schema, │                  │               │
  │                  │  presets, examples)   │                  │               │
  │                  │──────────────────────▶│ structured call  │               │
  │                  │◀──────────────────────│ JSON (retry ≤2)  │               │
  │                  │ apply camera preset   │                  │               │
  │                  │─────────────────────────────────────────▶│ fix + report  │
  │                  │◀─────────────────────────────────────────│               │
  │                  │──────────────────────────────────────────────────────────▶ v1
  │◀─────────────────│ scene v1 + report     │                  │               │
  │ render in R3F    │                       │                  │               │
```
Latency budget for p50 < 3 s: LLM ≈ 1.5–2.2 s, validation < 0.1 s, network and render ≈ 0.5 s.

### 4.2 Edit (P2)
- **Gizmo / panel:** the client builds patch ops locally, applies them optimistically, and sends `POST /patch` with `base_version`. The server validates and returns the new version and report. The client reconciles (applies validator fixes).
- **Chat:** the client sends the instruction and `base_version`. The server sends the LLM a compact scene summary (IDs, names, categories, positions, dimensions) plus the instruction, and asks for **patch ops only**. The patch engine applies the ops, the validator runs, and a new version is stored. A version conflict returns 409; the client rebases.

### 4.3 Lock & passes (P3)
1. `POST /lock` creates an immutable snapshot.
2. `POST /passes` creates a job. The pass worker writes `scene.json` to a temp dir and runs `blender --background --factory-startup --python compile_bpy.py -- scene.json out/ --shot S1`.
3. The compiler builds geometry from primitives and assets, sets world matrices, creates the camera animation from the canonical keyframes (pre-sampled per frame by C6, so interpolation is identical), then renders:
   - **depth:** Z pass → normalized 16-bit PNG + near/far in metadata;
   - **normal:** camera-space normals → 8-bit PNG;
   - **clay:** a uniform diffuse material with scene lights (EEVEE or Workbench);
   - **edge:** computed afterwards from depth/normal discontinuities with OpenCV;
   - **camera.json:** per-frame intrinsics and 4×4 camera-to-world (canonical Y-up).
4. Outputs are cached by `input_hash = sha256(lock scene nodes visible to shot + shot + render settings + compiler version)`.

### 4.4 Render (P4)
1. `POST /render` → job → `VideoBackend.render(inputs, params)` on a Modal GPU function.
2. Inputs: the depth (and optionally edge) frames resampled to the backend's native frame count and fps, the composed prompt, seed, tier and optional reference image.
3. Output: an MP4 plus a metadata record (model versions, parameters, seed, GPU seconds). FFmpeg builds the side-by-side video.

### 4.5 Score (P5)
The scoring worker loads the render plus the ground-truth passes and camera. It estimates per-frame depth, computes edge F1 and AbsRel, re-estimates camera poses, aligns them to ground truth, and computes RotErr/TransErr and the CLS. If CLS < threshold and the retry budget remains, it re-renders with a new seed; the best take is kept. Definitions are in `08-metrics-and-evaluation.md`.

## 5. Interfaces inside the code

```python
# LLM gateway (C4)
class LLMProvider(Protocol):
    def generate_json(self, system: str, user: str, json_schema: dict,
                      *, max_tokens: int, temperature: float) -> LLMResult: ...

# Video backend (C8)
class VideoBackend(Protocol):
    name: str
    def capabilities(self) -> BackendCaps: ...      # fps, frame rule (4n+1 / 8n+1), max frames, resolutions, controls
    def render(self, inputs: ShotInputs, params: RenderParams) -> RenderResult: ...

# Job runner (C11)
class JobRunner(Protocol):
    def submit(self, job_type: str, payload: dict) -> JobId: ...
    def status(self, job_id: JobId) -> JobStatus: ...
    def cancel(self, job_id: JobId) -> None: ...
```

## 6. Deployment views

### 6.1 MVP (P1–P5)
| Piece | Where |
|---|---|
| Web client | Vite dev server → static build served by FastAPI |
| API server, scene service, validator, SQLite, workspace | Developer laptop (M2, 8 GB) |
| Blender pass worker | Laptop (CPU/Metal), as a subprocess |
| Video and scoring workers | Modal serverless GPU functions (scale to zero) |
| LLM | Hosted API |

Memory budget on the 8 GB laptop: browser ~1 GB, API server < 300 MB, Blender passes ~1–2 GB for blockout scenes. Run Blender jobs one at a time.

### 6.2 Production (P8, indicative)
- Containers for the API server (stateless, horizontally scaled) behind HTTPS and a CDN for the static client and media.
- PostgreSQL (managed); S3-compatible object storage; Redis-backed (or equivalent) durable job queue.
- CPU worker pool for Blender passes; GPU pool (serverless or reserved L40S/H100) for video and scoring; self-hosted Scene-Director model on an L4/L40S.
- Observability stack (logs, metrics, traces); secret manager; C2PA signing service with key management.

## 7. Repository layout (target)

```text
modelagera/                         # repo root (product: Director Engine)
├── docs/                           # this documentation set
├── reports/  research_notes/       # research inputs
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI app, routers, WebSocket
│   │   ├── api/                    # routers: projects, scenes, locks, jobs, renders, assets
│   │   ├── schemas/scene.py        # Pydantic scene graph (source of JSON Schema)
│   │   ├── schemas/patch.py        # patch operations
│   │   ├── scene/planner.py        # prompt → scene
│   │   ├── scene/editor.py         # instruction → patch
│   │   ├── scene/patch_engine.py
│   │   ├── scene/camera.py         # presets, interpolation, FOV (golden-tested)
│   │   ├── validate/validator.py   # ground-snap, AABB, bounds, LOS
│   │   ├── llm/gateway.py  llm/providers/*.py  llm/prompts/*.md
│   │   ├── blender/compile_bpy.py  # runs INSIDE Blender
│   │   ├── blender/runner.py       # spawns Blender (outside)
│   │   ├── video/backends/{wan_vace,ltx_098,cosmos_transfer}.py
│   │   ├── scoring/camera_lock.py
│   │   ├── assets/library.py  assets/primitives.py
│   │   ├── jobs/runner.py
│   │   └── store/                  # DB models, file store
│   ├── gpu/                        # Modal app definitions (video, scoring)
│   └── tests/                      # unit, golden, integration
├── frontend/
│   └── src/{components,viewport,state,api,camera,schema-types}/
├── eval/                           # EV-1 prompts, EV-2 edits, EV-3 bake-off scenes, scorers
├── training/                       # P7: dataset_gen.py, train_qlora.py, adherence_lora/
├── assets_library/                 # CC0 .glb + index.json (with license metadata)
└── workspace/                      # runtime data (git-ignored)
```

## 8. Cross-cutting concerns

| Concern | Approach |
|---|---|
| **Schema sharing** | Pydantic → JSON Schema → generated TypeScript types and LLM structured-output schema. One definition. |
| **Camera math parity** | Camera interpolation and FOV are implemented in Python and TS against one spec, with golden tests (FR-PAS-08). Blender receives **pre-sampled per-frame camera matrices**, so it never re-interpolates. |
| **Caching** | Node hashes (SHA-256 of canonical JSON) → pass/render input hashes → skip unchanged work. |
| **Reproducibility** | Every render stores model versions, params, seed, template version and input hash. |
| **Security** | LLM output is data only; Blender gets JSON, not code; file paths are built by the server only; secrets in env. |
| **Licensing** | Allow-list in `09-licensing-and-compliance.md`; CI license scanner; asset license metadata. |
| **Errors** | One error shape (`06-api-spec.md` §2); user-facing messages say what to do next. |
