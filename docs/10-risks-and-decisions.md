# 10 — Risks and Decisions

| | |
|---|---|
| **Version** | 1.0 (2026-12-28) |
| **Purpose** | The risk register (what could kill or delay the product) and the decision log (ADRs: why the architecture is the way it is). Update both at every phase gate. |

---

## 1. Risk register

**Likelihood / Impact:** L = low · M = medium · H = high

| ID | Risk | L | I | Mitigation | Trigger / check | Phase |
|---|---|---|---|---|---|---|
| R-01 | **Incumbents add depth conditioning** (Autodesk Flow Studio, Krea, Intangible): technically easy for them | M | H | Compete on *measured* adherence (CLS), the adherence LoRA, an API for agents/studios, and cost per approved shot; publish benchmark numbers early | Competitor release notes | P5+ |
| R-02 | **Thesis fails:** closed models follow clay references nearly as well as our depth-conditioned renders | M | H | Thesis test in P5 *before* heavy investment. Fallback: become a backend-agnostic orchestration + verification layer (CLS scoring of any model, including closed ones) | P5 thesis-test result | P5 |
| R-03 | **Open-weight supply dries up** (Wan 3.0 is closed; LTX-2.x restrictive) | M | H | Wan 2.2 Apache base + our own adherence LoRA; backend interface; Cosmos-Transfer as an alternative; monitor new open releases | New releases | P4–P7 |
| R-04 | **License violation** through a hidden dependency or clause | M | H | Allow-list, CI scanner, dependency audits, lawyer review before revenue (`09`) | Any new dependency | All |
| R-05 | **GPU cost/latency higher than estimated** (all timings except distilled baselines are extrapolated) | M | M | Bake-off in P4 replaces estimates; distilled models by default; 4-bit/4-step experiment; L40S pods at steady load | P4 bake-off | P4 |
| R-06 | **Faces/identity inconsistent across shots**: depth doesn't fix identity | H | M | Identity references (P6); first-frame anchors; clear positioning (geometry lock, not identity) | EV-5 | P6 |
| R-07 | **LLM layouts are poor** (collisions, odd scale, weak camera framing) | M | M | Validator + category dimension norms + few-shot examples + EV-1 iteration; later own fine-tuned model | EV-1 metrics | P1, P7 |
| R-08 | **Scope creep** into a full Blender clone in the browser | H | M | Minimal editor (spec Q10); Won't-list in the feature catalog; phase gates | Feature requests | P2+ |
| R-09 | **Single-developer bandwidth** | H | M | Strict MVP scope (P0–P5); reuse libraries; postpone production infra; consider a co-founder or contractor for frontend | Slipping phase gates | All |
| R-10 | **Browser ↔ Blender mismatch** (axes, Euler order, FOV, interpolation) | M | H | Canonical conventions (`05` §2), pre-sampled camera, world matrices, golden tests | FR-PAS-08 tests | P1–P3 |
| R-11 | **8 GB dev machine limits** | H | L | GPU work on Modal; run one Blender job at a time; no local diffusion | Memory pressure | All |
| R-12 | **EU AI Act / content-safety non-compliance** at launch | L | H | C2PA + watermark + moderation are P8 Musts and gate public release | P8 gate | P8 |
| R-13 | **Camera Lock Score doesn't match human judgment** | M | M | Calibrate on ≥ 100 human-rated renders; version the formula; report components, not just the total | Spearman ρ < 0.5 | P5 |
| R-14 | **Pose re-estimation fails** on low-texture or fast-motion renders | M | M | Fallback to depth metrics; track the failure rate; try a learned estimator (license-checked) | Failure rate > 20% | P5 |
| R-15 | **LLM provider changes price or terms** | L | M | Provider-agnostic gateway; own model in P7 | Provider notices | P1+ |
| R-16 | **Distribution:** free bundled tiers (Autodesk) win creators | H | M | B2B/API-first; the creator canvas as demo; publish CLS benchmarks as marketing | Beta sign-ups | P5–P8 |

## 2. Decision log (ADRs)

Format: **context → decision → consequences**. Status: *Accepted* unless noted.

**ADR-001: Scene graph JSON is the single source of truth; the LLM never emits executable code.**
The spec (Q2) rejected raw bpy generation as brittle and hard to edit. Decision: all producers emit or modify validated JSON; deterministic compilers produce three.js objects and Blender scenes. Consequences: safer (no code execution of LLM output), editable, cacheable and testable. Expressiveness is limited to the schema, which is acceptable.

**ADR-002: Canonical coordinates are right-handed, Y-up, meters (glTF conventions).**
The spec used Z-up wording; three.js and glTF are Y-up, Blender is Z-up. Decision: store Y-up; only the Blender compiler converts. Transforms are set as matrices, never re-interpreted Euler orders. Consequences: the browser and assets need no conversion; Blender conversion is tested by golden tests.

**ADR-003: ID-addressed custom patch ops instead of RFC 6902 JSON Patch.**
JSON Patch addresses array indexes, which shift under edits and are error-prone for LLMs. Decision: `add/update/remove/set_environment/apply_preset` by ID (`05` §9). Consequences: robust to concurrent edits; easy for LLMs; we maintain our own small patch engine.

**ADR-004: Frontend is React + Vite + TypeScript + react-three-fiber (not Next.js).**
The product is a single-page editor; server rendering adds nothing in the MVP. Consequences: simpler build; the static bundle is served by FastAPI. Revisit if a marketing site is needed (that can be separate).

**ADR-005: Backend is Python 3.12 + FastAPI + Pydantic v2; SQLite + filesystem for the MVP.**
The ML ecosystem is in Python; Pydantic gives the JSON Schema for the LLM and TS types. Consequences: one language for backend and ML; migrate to PostgreSQL + object storage in P8 behind a store interface.

**ADR-006: Provider-agnostic LLM gateway; hosted API for the MVP; own model in P7.**
Speed to MVP matters more than owning the model; research shows a small fine-tune alone is a weak moat. Consequences: P1 needs an API key and has a small per-call cost. Closed-API outputs are not used as training data (license risk).

**ADR-007: Wan 2.2 VACE/Fun-Control is the primary video backend; LTX 0.9.8 is the fast tier; LTX-2.x is blocked.**
Wan 2.2 is the only frontier open model under Apache-2.0. LTX-2.x has a non-compete clause aimed at products like ours. Consequences: possibly slower/costlier HQ renders (mitigated by distillation); the adherence LoRA is trained on Wan.

**ADR-008: diffusers in production; ComfyUI only for R&D.**
ComfyUI is GPL-3.0 with unaudited custom nodes and is awkward to run as a service. Consequences: more glue code per backend, but full control and a clean license.

**ADR-009: Serverless GPUs (Modal) for the MVP.**
Scale to zero means $0 idle cost; per-second billing; Python-native. Consequences: cold starts (measured in P4); revisit reserved L40S/H100 pools once utilization is steady (P8).

**ADR-010: Build first, scale later.**
The user's direction is to build a working product first. Decision: no accounts, billing or distributed queue before P8, but job, backend and LLM interfaces exist from P1–P4, and only license-clean components are used. Consequences: fast MVP; P8 adds infrastructure without rewriting the core.

**ADR-011: Blender runs as a separate headless process with JSON input.**
This keeps the GPL boundary clean, isolates crashes and memory use, and lets passes move to CPU workers later. Consequences: process start-up cost per job (~seconds); acceptable.

**ADR-012: Blender receives pre-sampled per-frame camera matrices.**
Interpolation implemented twice (TS and Blender F-curves) would drift. Decision: the camera module samples every frame once; the browser and Blender both consume the samples. Consequences: exact alignment; Blender camera F-curves are linear between samples.

**ADR-013: Weather and atmosphere are prompt conditioning, not geometry.**
Rain, fog and snow are hard to model as blockout geometry and are handled well by video models. Consequences: weather affects the video prompt (and optionally a preview tint) only; the depth passes stay clean.

**ADR-014: Blender 5.2 LTS instead of 4.2 LTS (2026-12-28).**
Homebrew's `blender@lts` cask now ships 5.2.6 LTS; the spec requires "4.2 LTS or later". Decision: target 5.2 LTS and avoid APIs that changed after 4.2, notably the compositor (node trees became node groups in 5.0); passes are produced with material overrides and post-processed in Python. Consequences: one supported Blender version on dev and workers; pin the same version in production workers.

**ADR-015: Deterministic rule-based mock LLM provider (2026-12-28).**
OI-01 (provider and key) is still open, and FR-SCN-05 requires a mock for tests. Decision: the gateway ships a deterministic, offline, rule-based "mock" provider that parses prompts and edit instructions into scenes and patch ops. It is the default (`DE_LLM_PROVIDER=mock`) until the user picks a hosted provider. Consequences: P1–P3 can be built, demoed and tested with no key or cost; EV-1/EV-2 metrics are reported per provider, so mock numbers are a baseline, not the product target.

**ADR-016: Original procedural low-poly asset library (2026-12-28).**
FR-AST-02 calls for a CC0 library (Kenney/Quaternius). Downloading third-party packs was not possible in this build (disk space; no download approval). Decision: generate an original procedural low-poly library from primitives, authored by us and released as CC0, with full license metadata. Consequences: license-clean by construction; lower visual quality than artist packs. Kenney/Quaternius packs can be added later through the same index and CI checks.

**ADR-017: Light units — three.js physical units as the source of truth (2026-12-29, resolves OI-07).**
Light `intensity` in the scene graph is in three.js r155+ physical units (candela for point/spot, lux for sun, nits for area) and is used unchanged by the viewer. Blender conversion in the compiler: sun strength = I; point/spot power = 4πI W; area power = πI·w·h; world ambient 0.5/π, matching the viewer's AmbientLight(0.5). Both use no tone mapping with sRGB output. Default sun 2.5 along (−0.4, −1, −0.3). Consequences: preview and clay pass agree in relative brightness; absolute exposure is not matched to a camera model.

**ADR-018: Optional upscale stage to 1080p / 1440p / 4K after scoring (2026-12-29).**
The video backends generate at most about 720p (Wan 2.2 1280×720, LTX 1280×704, Cosmos 1280×704), while customers want 1080p–4K deliverables. Generating natively at 4K is out of reach for these models and cost. Decision: an optional `upscale` stage runs **after** Camera Lock scoring, so CLS is always measured at render resolution and the scored take is never replaced. Targets are boxes (1920×1080, 2560×1440, 3840×2160); output keeps the source aspect in multiples of 8 (1280×704 → 3840×2112). Upscalers:
- `seedvr2_3b`, the default: ByteDance-Seed/SeedVR2-3B, one-step diffusion video restoration, Apache-2.0 per its model card. The card warns it can over-sharpen lightly degraded input such as 720p AI video. This must be checked on real renders before it ships.
- `seedvr2_7b`: higher quality, slower.
- `flashvsr`: JunhaoZhuang/FlashVSR on Wan 2.1 1.3B, Apache-2.0, fastest.
- `lanczos`: CPU resize plus a light unsharp mask, the local and offline stand-in.

All three model upscalers are "approved pending dependency audit" in docs/09. Remote models run on Modal (`backend/gpu/upscale_app.py`, not yet run). Under the fake executor they are simulated with Lanczos and labelled `simulated`.

Frames stream through decode → upscale → encode, and 4K frames are never all held in memory (measured: 81-frame 720p → 4K at 1.07 GB peak RSS). The invisible watermark of the 720p source survives resampling (measured detection confidence ≈ 0.87 at 1080p, 1440p and 2160p). It is re-embedded only when it does not, because a second embed at 4K leaves faint blotches on flat areas. Each variant gets its own C2PA manifest with a `c2pa.resized` action.

Variants are cached per (render, target, model) as `video_<target>_<model>.mp4` beside the render and recorded in the render's `params.upscales`.

Consequences:
- one extra GPU job per delivered take, at estimated 4K costs of ≈ $0.10–0.65 for 81 frames on an H100 (P4 report);
- upscale minutes are metered as GPU seconds on the job;
- plan pricing for 4K output is a founder decision (OI-08).

**ADR-019: Google Gemini as the MVP LLM provider (2026-12-29, resolves OI-01).**
The founder chose Gemini, and the key lives only in the git-ignored `.env`. Live checks on 2026-12-29 found three problems with the original integration:
1. `gemini-2.5-flash`, the old default, returns 404 for new keys.
2. Gemini's constrained decoding rejects the full SceneGraph schema as having "too many states for serving" (3.1-flash-lite, 3.5-flash, 3.6-flash).
3. At the model's default thinking depth, scene generation exceeded the 30 s timeout. The 3.7/3.8 Flash models also returned transient 503 "high demand".

Decision:
- **Schema mode:** `DE_LLM_GEMINI_SCHEMA=prompt` (default) appends the JSON Schema to the system instruction, with JSON output mode. The planner and editor already validate and repair (up to 3 attempts). `strict` keeps `responseJsonSchema` for small schemas.
- **Thinking:** Gemini 3+ get `thinkingLevel` from `DE_LLM_EFFORT` (default `low`).
- **Retries and timeout:** Gemini retries 429/5xx twice with doubling backoff, and the default timeout is 90 s.
- **Default model:** `gemini-3.5-flash-lite` (Google's suggested replacement), pinned rather than `gemini-flash-latest` for reproducibility.

Measured on 6 probe prompts:
- 6/6 valid on the first attempt, with 0 validator issues;
- about 2.3–5.3 s per scene and 1.7 s for a chat edit;
- about 5.2k input and 0.6–1.1k output tokens per scene.

Unknown nouns now map to sized objects (a giraffe about 5 m tall, an elephant, a waterhole, a castle), where the mock produced a generic box.

Consequences:
- EV-1 and EV-2 must be re-measured with Gemini to close P1/P2.
- Tests force `DE_LLM_PROVIDER=mock` and blank keys, so they never call the real API.
- Check whether the key is on a paid or unpaid tier: on unpaid tiers Google may use prompts to improve its products (docs/09).

## 3. Open questions for the founder

| ID | Question | Why it matters | Needed by |
|---|---|---|---|
| ~~OI-01~~ | ~~Which LLM provider (and API key) for the MVP?~~ — **resolved by ADR-019 (Google Gemini)** | P1 cannot start without it | P0 |
| OI-02 | Final product name and domain | Branding, repo name | P8 |
| OI-03 | First beta segment: previs studios, ad agencies, or API/agent platforms? | Shapes P6 priorities and demos | P5 |
| OI-04 | GPU provider confirmation and monthly R&D GPU budget | P4–P5 spending | P4 |
| OI-05 | Team size and roles | All effort estimates assume one developer | P0 |
| OI-06 | Camera Lock Score weights and threshold | Calibrated with human ratings | P5 |
| ~~OI-07~~ | ~~Light-intensity units between three.js and Blender~~ — **resolved by ADR-017** | Preview vs clay-pass consistency | P3 |
| OI-08 | Which plans include 1080p/1440p/4K upscaling, and at what price (ADR-018)? | Upscale costs GPU time per take | Before 4K is offered |
