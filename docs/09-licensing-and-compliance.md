# 09 — Licensing and Compliance

| | |
|---|---|
| **Version** | 1.0 (2026-12-28) |
| **Source** | `../reports/Director Engine competitors licenses costs.md` (license texts read 2026-12-28) |
| **Disclaimer** | **Not legal advice.** This is an engineering register to keep the build commercially clean. Every "conditional" item and the §5 checklist need review by a qualified lawyer before the first paid customer. |

---

## 1. Policy

1. **Allow-list only.** A model, library, dataset or asset may be used only if it appears in §2 as *Approved* or *Conditional* (with its conditions met).
2. **Blocked by default:** non-commercial (NC) licenses, AGPL/SSPL, territory-restricted licenses, revenue-capped licenses we expect to outgrow soon, and anything whose dependencies were not audited.
3. **Check dependencies, not just headline labels.** A repo labelled MIT can load non-commercial weights at run time (e.g. TRELLIS.2 → RMBG-2.0, nvdiffrast).
4. **Record it.** Every addition gets a register row: name, version/revision, license, URL, date checked, conditions, owner.
5. **Automate it.** CI runs a license scanner on Python/JS dependencies (FR-PLT-10). Asset metadata is checked in CI (FR-AST-04).
6. **No closed-API outputs in training data** for our own models (CMP-03).

## 2. Component register

### 2.1 Approved / conditional

| Layer | Component | License | Status | Conditions |
|---|---|---|---|---|
| Scene LLM (MVP) | Google Gemini API (ADR-019; default `gemini-3.5-flash-lite`) | Gemini API terms; customer owns outputs | Conditional | Do not use its outputs to train our models. Use a **paid** tier for customer prompts: unpaid-tier content may be used by Google to improve its products (verify current terms) |
| Scene LLM (own) | Qwen3-8B, Qwen3.5-9B, Qwen2.5-Coder-7B, Gemma 4 | Apache-2.0 | Approved | Check each size's license file |
| Synthetic-data teacher | Qwen3-Coder-30B-A3B (Apache-2.0), DeepSeek-V3.2 (MIT) | Apache / MIT | Approved | Plus procedural generators |
| Video (primary) | Wan 2.1 / VACE / **Wan 2.2** (incl. Fun-Control/VACE-Fun) | Apache-2.0 | Approved | Verify the VideoX-Fun and Lightning distillation weight licenses individually |
| Video (fast tier) | LTX-Video 0.9.6–0.9.8 (incl. 13B distilled) + 0.9.7 depth IC-LoRA | LTXV Open Weights License 0.X | Conditional | Free while group annual revenue < $10M; copy use restrictions into ToS; disclose machine-generated content; **not** LTX-2/2.x |
| Video (alternative) | NVIDIA Cosmos-Transfer2.5 | NVIDIA Open Model License | Conditional | Never bypass or weaken the guardrails (auto-termination); check sanctions clauses |
| Video speed-up (2026-12-30) | lightx2v **Wan2.1-T2V-14B-StepDistill-CfgDistill-Lightx2v** (LoRA rank 64, 631 MB) @ f683105 | Apache-2.0 (model card + LICENSE) | Approved for use by the user (2026-12-30) | 4 steps without CFG on the Wan 2.1 VACE base; downloaded with `download_wan21_lightning`. First check: the moon shot at 480p in 99 GPU-s ($0.12, 66 s of that cold start). |
| Video, camera-only (2026-12-30) | alibaba-pai **Wan2.2-Fun-A14B-Control-Camera** + VideoX-Fun code (github.com/aigc-apps/VideoX-Fun @ dca3c6d) | Apache-2.0 (model card; code LICENSE) | Conditional | Deployed and run once (2026-12-30), then **parked**: the user chose to keep VACE depth control. Weights pinned at da1f119 stay on the volume. See docs/research/camera-only-control.md |
| Video upscale (ADR-018) | ByteDance-Seed **SeedVR2-3B / 7B** (code: github.com/ByteDance-Seed/SeedVR) | Apache-2.0 (model card) | Conditional | Approved pending dependency audit: read the repo LICENSE and its apex/flash-attn wheels; pin commits |
| Video upscale (fast) | **FlashVSR** (JunhaoZhuang/FlashVSR; based on Wan 2.1 1.3B) | Apache-2.0 (model card) | Conditional | Approved pending dependency audit of the inference repo; pin commits |
| First-frame image | Qwen-Image + InstantX Qwen ControlNet Union; FLUX.2 [klein] 4B; SDXL + xinsir ControlNet Union | Apache-2.0 / OpenRAIL++-M | Approved | — |
| 3D drafts | TripoSR, TripoSG, TripoSF | MIT | Approved | Audit dependencies |
| 3D quality | TRELLIS.2 core weights/code | MIT | Conditional | **Replace RMBG-2.0 and nvdiffrast**; clarify DINOv3 and FlexGEMM/CuMesh/O-Voxel licenses |
| 3D quality (alt) | Step1X-3D, InstantMesh | Apache-2.0 | Conditional | Dependencies not yet audited |
| Pass rendering | Blender 4.2+ (headless, separate process) | GPL-2.0+/3 | Approved for SaaS | Not distributed → no source obligation. On-prem/desktop needs review (§5 #8) |
| Orchestration | Hugging Face diffusers | Apache-2.0 | Approved | Production path |
| Orchestration (R&D) | ComfyUI | GPL-3.0 | Conditional | R&D only; audit every custom node |
| Backend | FastAPI, Pydantic, Uvicorn, numpy, trimesh, OpenCV | MIT / BSD / Apache-2.0 | Approved | — |
| Frontend | React, three.js, @react-three/fiber, drei, Zustand, Vite | MIT | Approved | — |
| Encoding | FFmpeg **LGPL build** (no `--enable-gpl`, no libx264), or AV1/VP9 | LGPL-2.1 / BSD | Conditional | H.264/HEVC patent pools (§5 #9) |
| Scoring | COLMAP / GLOMAP; Depth Anything V2 Small / Video Depth Anything Small | BSD / Apache-2.0 (verify) | Conditional | Larger depth-model variants are NC: do not use |
| Assets | Kenney, Quaternius | CC0 | Approved | Keep source metadata |
| Assets | Poly Pizza (CC0 and CC-BY items) | CC0 / CC-BY | Conditional | CC-BY needs attribution carried into exports |
| Datasets | Objaverse (per-object licenses) | Mixed | Conditional | Exclude NC/NC-SA objects (~77K) |
| Provenance | C2PA SDK + invisible watermark | Open | Required | EU AI Act Art. 50 |

### 2.2 Blocked (until a lawyer clears them)

| Component | Reason |
|---|---|
| LTX-2 / LTX-2.x (incl. LTX-2.5 and its adapters) | Non-compete clause (Attachment A item 20) vs LTX Studio; LoRA transfer and training/distillation restrictions |
| HunyuanVideo / 1.5, Hunyuan3D 2.x, Hi3D | License "does not apply" in EU, UK, South Korea; MAU caps; output-use restrictions |
| FLUX.1/2 [dev], Kontext [dev], Krea [dev] and their ControlNets (InstantX/XLabs/Shakker Flux) | Non-commercial; BFL paid tiers forbid direct API exposure |
| Stable Diffusion 3.5, Stable Fast 3D, SPAR3D | Free only under $1M group revenue |
| RMBG-2.0 | CC BY-NC 4.0 |
| nvdiffrast (and assume nvdiffrec) | NVIDIA non-commercial source license |
| TRELLIS v1 rasterizer (Inria-derived) | Non-commercial |
| Qwen2.5 / Qwen2.5-Coder **3B** | Qwen Research License (non-commercial) |
| Qwen2.5 72B, Llama 3/4 | Extra license terms (MAU caps, naming, EU restrictions for Llama 4 multimodal); avoid unless needed |
| MobileLLM, xLAM, Hammer and other NC research models | Non-commercial |
| Any AGPL/SSPL service component | Copyleft over network use |

## 3. Regulatory requirements

| Area | Requirement | Implementation | When |
|---|---|---|---|
| EU AI Act Art. 50 (transparency) | Generated video must carry machine-readable marking; deployers must disclose deepfakes | C2PA signed manifest + invisible watermark on every output; disclosure in UI and ToS; tools for customers to label content | Before any public release (P8) |
| LTXV 0.X license | Use restrictions passed through to users; machine-generated disclosure | ToS clause; output labelling | When LTX is used publicly |
| NVIDIA Open Model License | Guardrails must remain | No guardrail removal in the Cosmos backend | Whenever Cosmos is used |
| Copyright (US) | Purely AI output may not be copyrightable | ToS assigns whatever rights exist to users; no promise of copyrightability. The user-authored 3D layout and camera may strengthen human-authorship claims (lawyer to assess) | P8 |
| GDPR | Lawful processing, export and deletion, DPAs | Privacy policy, deletion tooling, processor agreements | P8 |
| Content safety | Prevent illegal and abusive content | Prompt and output moderation (FR-PLT-07) | P8 |

## 4. Engineering controls

- `licenses/register.csv`: the machine-readable version of §2 (added in P0).
- CI license scan: Python (`pip-licenses` or equivalent) + JS (`license-checker` or equivalent), failing on licenses not in the allow-list.
- Model download script pins **revision hashes** and records license file hashes.
- Asset index fields: `license`, `author`, `source_url`, `checked_on`; CI fails if any is missing.
- glTF exports write attribution into `asset.extras.attributions`.

## 5. Questions for a lawyer (before the first paid customer)

1. Does Director Engine "directly compete" with LTX Studio under LTX-2/2.x Attachment A item 20? Get Lightricks' written position and a price for the $10M+ Commercial Use Agreement before building on LTX-2.x.
2. How LTX's "annual revenues… under common Control" are counted (parents, affiliates, investor-controlled entities); how to pass Attachment A into our ToS; exposure to the double-fee liquidated damages.
3. Whether LTX-2.x §2.2(c) (commercial fine-tuning/distillation) restricts training our adherence LoRA, and §3.5's effect on enterprise customers who receive LoRAs.
4. Whether serving EU/UK/Korean users from non-EU servers breaches Hunyuan's territory clause, and whether Hi3D inherits it.
5. Whether server-side nvdiffrast use is "indirect monetary gain"; the commercial status of DINOv3; licenses for FlexGEMM, CuMesh and O-Voxel, Wan Lightning / VideoX-Fun weights, and each LTX IC-LoRA repo.
6. What counts as an "equivalent guardrail" under NVIDIA's auto-termination clause.
7. Whether training our Scene-Director on GPT/Claude/Gemini outputs would violate their "competing model" clauses (we plan not to), and how API-sold models affect that.
8. The GPL boundary for a future on-prem product: bpy scripts, ComfyUI custom nodes, shipping Blender vs customer-installed Blender.
9. H.264/HEVC patent-pool exposure for hosted encoding.
10. EU AI Act Art. 50(2) provider obligations at launch; whether to adhere to the Code of Practice; deployer labelling tools; whether fine-tuning makes us a general-purpose AI model provider.
11. ToS language that assigns output rights without promising copyrightability; whether the user-authored 3D layout strengthens human-authorship claims.
12. Enterprise requests for training-data indemnity, given no upstream license indemnifies us; Objaverse NC exclusion; CC-BY attribution in exported scenes.
13. Sanctions and export-control clauses in LTX-2, NVIDIA and DINOv3 terms, for global sign-ups.
