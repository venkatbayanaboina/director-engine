# 01 — Product Vision

| | |
|---|---|
| **Product** | Director Engine (working name) |
| **Document** | Product vision and positioning |
| **Version** | 1.0 (2026-12-28) |
| **Status** | Draft for review |
| **Sources** | Original spec `../director_engine_complete_setup_q_a_implementation_plan.md` (v0); research report `../reports/Director Engine competitors licenses costs.md` |

---

## 1. One-line summary

Director Engine turns a text prompt into an **editable 3D scene with a planned camera move**, then renders **photorealistic video that is locked to that scene's geometry and camera**. It **measures and guarantees** how closely each render follows the layout.

## 2. The problem

1. **Text-to-video is a slot machine.** Tools like Runway, Kling, Luma and Veo produce beautiful pixels, but objects morph, rooms change shape mid-pan and the camera does roughly what you asked. Professionals re-roll many times to get one usable shot, and pay for every failed take.
2. **"Camera control" in today's tools is a hint, not a contract.** Big vendors steer motion with presets, keyframe images and reference videos. None accepts an exact per-frame camera path or depth geometry (research report §1).
3. **3D software gives total control but is slow.** Blocking out a scene in Blender or Unreal takes hours to days and needs specialist skills.
4. **The new "previs-to-video" tools don't prove anything.** Autodesk Flow Studio, Krea Seedance Studio, Intangible and others build a clay 3D scene and pass it to a closed video model as a loose reference. None publishes how closely the output follows the layout.

## 3. The solution: pre-vis first, render once, prove it

| Stage | What happens | Why it matters |
|---|---|---|
| **1. Plan** | An LLM turns the prompt into a validated **JSON scene graph**: objects, lights and camera shots. | Structured, editable and checkable, never free-form code. |
| **2. Block out** | The browser renders the scene instantly as an editable 3D blockout with a live camera flythrough. | Iterating costs seconds and almost no compute. |
| **3. Edit** | Drag objects with gizmos, or type "move the car left and zoom in faster". | Only the changed parts of the scene graph update. |
| **4. Lock** | The approved scene version is frozen. Headless Blender renders frame-accurate **depth, normal, edge and clay passes** plus exact camera data. | The ground truth the video must obey. |
| **5. Render** | An open video model (Wan 2.2 VACE, LTX) generates photorealistic video conditioned on those passes. | Geometry and camera come from 3D, not from the model's guess. |
| **6. Prove** | The **Camera Lock Score** compares the video against the known depth and camera, and rejects bad takes automatically. | A measurable quality guarantee nobody else offers. |

## 4. Positioning

**Pitch:** *geometry-locked AI video with a measured Camera Lock guarantee.*

The workflow (text → 3D → video) is no longer unique; at least six products ship a version of it. Our differentiation is:

1. **Ground-truth measurement.** We rendered the depth and camera ourselves, so we can score every output exactly and auto-reject failures before the customer sees them.
2. **Per-frame geometric conditioning on open models**, not a loose clay reference to a closed model.
3. **The scene graph as the system of record.** Per-object edits, re-rendering only changed shots, multi-shot continuity, and GLB export.
4. **A trained adherence adapter (later):** a LoRA for Wan 2.2 trained on synthetic Blender pairs. Competitors built on closed APIs cannot train one.
5. **API-first distribution** to studios, game teams and AI-agent platforms. The browser editor is the demo and the creator product.

**Economic pitch:** lowest *cost per approved shot*, with one locked render instead of five to ten re-rolls. We don't compete on raw price per second; Veo 3.1 Lite at $0.05/s is cheaper.

## 5. Target users

| Segment | Need | Product surface | Priority |
|---|---|---|---|
| **Previs artists and small studios** | Fast shot planning, then a usable render that matches the plan | Web editor + exports | Primary (beta) |
| **Ad agencies and content studios** | Consistent multi-shot product videos without re-roll waste | Web editor, later team workspaces | Primary |
| **Game and real-time teams** | Concept trailers and cinematics from blockouts | Web editor + GLB import/export | Secondary |
| **Developers and AI-agent platforms** | Programmatic, verifiable scene-to-video rendering | REST API / SDK / MCP | Primary for revenue (Phase 8) |
| **Solo creators** | Easy, controllable cinematic clips | Web editor, free tier | Secondary (top of funnel) |

## 6. Competitive landscape (summary, late 2026)

| Group | Examples | Threat |
|---|---|---|
| Previs-to-video tools | Autodesk Flow Studio (free tier, 3D editor), Intangible (studio customers), Krea Seedance Studio, Imaginode, BudgetPixel, Bloomway | **High.** Same workflow. Could add depth conditioning quickly. |
| Big video labs | Runway, Kling 4.0, Luma Ray3.2, Google Veo/Flow, Seedance, Adobe Firefly | Medium. Image-space control keeps improving. |
| World models | World Labs Marble, Genie 3, Odyssey, Decart, HunyuanWorld | Medium-low. Weak per-object editing and no deterministic camera. |
| Model makers | Lightricks (LTX-2.5 "Layout-To-Render" adapter), NVIDIA Cosmos-Transfer | Medium. They supply backends but may move up the stack. |

Full analysis: research report §"Six shipping products…".

## 7. Business model (initial hypothesis)

The figures are research estimates, to be replaced with measured numbers in Phase 4–5.

| Tier | Price (hypothesis) | Contents | Est. gross margin |
|---|---|---|---|
| Free | $0 | Unlimited 3D blockouts; watermarked low-res draft renders | — |
| Creator | ~$24/mo | ~300 s of fast-tier 720p video | ~66% |
| Pro | ~$79/mo | ~600 s fast + ~200 s high-quality | ~60% |
| API / Studio | $0.10/s fast, $0.25/s high quality | Metered, with Camera Lock Score in every response | ~70% |

Estimated compute (COGS) per finished video: **~$0.13 per 5 s and ~$0.70–0.80 per 30 s** on the fast tier; **~$0.35–0.65 / ~$2.0–2.3** on the high-quality tier. Blockout iteration runs in the user's browser, so it costs us almost nothing.

## 8. Guiding principles

1. **Build first, scale later.** Prove the core loop and the Camera Lock thesis before building production infrastructure. Never pick a component that blocks going commercial.
2. **The scene graph is the single source of truth.** Every view, export and render derives from it.
3. **The LLM never writes executable code.** It emits validated JSON only; deterministic compilers do the rest.
4. **Measure everything that matters:** latency, spatial validity, Camera Lock Score, and cost per approved shot.
5. **License-clean by default.** Every component is on the approved list in `09-licensing-and-compliance.md`.
6. **Minimal editor.** We are not building a Blender clone in the browser (spec Q10).

## 9. Success criteria

| Milestone | Criterion |
|---|---|
| End of Phase 1 | A prompt produces an interactive 3D flythrough in < 3 s (p50) |
| End of Phase 4 | The first end-to-end video, locked to a Blender depth pass |
| **End of Phase 5 (MVP complete)** | Camera Lock Score implemented. Thesis test done: our depth-conditioned renders score measurably higher than clay-reference renders from closed models |
| End of Phase 7 | Own Scene-Director model ≥ frontier-API spatial validity at lower latency and cost; adherence LoRA improves Camera Lock Score |
| End of Phase 8 | Public API and paid plans live, EU-compliant labelling, ≥ 60% gross margin measured |
