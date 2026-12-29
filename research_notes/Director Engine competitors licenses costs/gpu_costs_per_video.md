# GPU compute requirements and cloud cost per finished video: Director Engine (as of Dec 2026)

Conventions: **[S]** = sourced fact (URL inline). **[E]** = my estimate, with the arithmetic shown. All $ in USD. "Shot" = one 5 s clip (LTX: 121 frames @ 24 fps; Wan: 81 frames @ 16 fps). Research date 2026-12-28. Prices change often, so re-check them before committing to a budget.

---

## Q1. Video diffusion: VRAM and seconds per 5 s clip (LTX-Video / LTX-2.x, Wan 2.2, VACE/Fun-Control)

### Takeaway
Step distillation decides whether the economics work. Distilled LTX-Video 13B produces an HD clip in about 10 s on an H100, and 4-step "Lightning" Wan 2.2 A14B takes about 79 s per 720p clip on an H200. Undistilled Wan 2.2 A14B takes 10–45 minutes per 720p clip, which costs more per clip than buying Veo 3.1 at retail. Plan production on distilled checkpoints with FP8 (or NVFP4 on Blackwell). Use undistilled models only for a premium "final render" tier, if at all.

### Cited Findings
**LTX-Video (v0.9.x; the repo is now in maintenance mode)**
- [S] The LTX-Video repo is "no longer under active development". LTX-2.5 (released Aug 11, 2026) is recommended for new projects, with code and weights at github.com/Lightricks/LTX-2 — [LTX-Video README](https://github.com/Lightricks/LTX-Video)
- [S] Variants: ltxv-13b-0.9.8-dev (highest quality, most VRAM), 13b-0.9.8-mix, 13b-0.9.8-distilled, 2b-0.9.8-distilled, and FP8 versions of 13B dev, 13B distilled and 2B distilled — [LTX-Video README](https://github.com/Lightricks/LTX-Video)
- [S] Speed: 13B distilled (v0.9.7) "generates HD videos in 10 seconds, with low-res preview after just 3 seconds (on H100)". The FP8 distilled model enables real-time generation on H100. The 2B distilled model runs in real time on H100 at the default 1216×704, 30 fps. The 2B 0.9.6 distilled model is "15× faster" than the non-distilled one — [LTX-Video README](https://github.com/Lightricks/LTX-Video)
- [S] Low-VRAM option: the community LTX-VideoQ8 renders 720×480×121 frames in under a minute on an RTX 4060 with 8 GB — [LTX-Video README](https://github.com/Lightricks/LTX-Video)
- [S] Distilled models: 8 diffusion steps recommended, no CFG or STG needed. Resolutions must be divisible by 32 and frame counts of the form 8n+1 (121 qualifies). Best results below 720×1280 and under 257 frames — [LTX-Video README](https://github.com/Lightricks/LTX-Video)
- [S] Control: depth, pose and canny IC-LoRAs for 13B 0.9.7 (released Jul 8, 2025), with ComfyUI workflows in ComfyUI-LTXVideo (ic-lora.json), plus a detailer IC-LoRA (13B 0.9.8) — [LTX-Video README](https://github.com/Lightricks/LTX-Video)

**LTX-2 / LTX-2.3 / LTX-2.5**
- [S] The LTX-2 repo ships LTX-2.5 (recommended) and LTX-2.3 (legacy). Transformer filenames say "22b". There are dev and distilled transformers. DistilledPipeline uses 8 stage-1 steps plus 4 stage-2 steps. FP8 is available as runtime options (`fp8-cast`, `fp8-scaled-mm` on Hopper+). The Quick Start download is about 66 GiB. Example clips are 121 frames, the model generates synchronized audio, and an ICLoraPipeline supports video-to-video and image-to-video. The README publishes no VRAM figures, no per-GPU timings, and no depth IC-LoRA for 2.5 — [LTX-2 README](https://github.com/Lightricks/LTX-2)
- [S] License: code is Apache-2.0. LTX-2.5 weights use the "LTX-2.x Community License" (terms not summarized here; the licensing researcher covers them) — [LTX-2 README](https://github.com/Lightricks/LTX-2)

**Wan 2.2**
- [S] T2V-A14B and I2V-A14B need "at least 80GB VRAM" on a single GPU. Lower VRAM is possible with `--offload_model True --convert_model_dtype --t5_cpu`. TI2V-5B runs on ≥24 GB (RTX 4090) and "can generate a 5-second 720P video in under 9 minutes on a single consumer-grade GPU". TI2V-5B 720p is 1280×704 at 24 fps. Multi-GPU uses FSDP plus DeepSpeed Ulysses (`--dit_fsdp --t5_fsdp --ulysses_size 4/8`), and FlashAttention3 on Hopper. The official efficiency table is an image and its numbers could not be extracted — [Wan2.2 README](https://github.com/Wan-Video/Wan2.2)
- [S] ComfyUI on 1× H200, Wan 2.2 T2V A14B fp8, 81 frames (5 s): default 20 steps / CFG 3.5 took **642.8 s at 1280×720** and 151.8 s at 640×640. Lightning 4 steps / CFG 1 took **79.0 s at 1280×720** and 22.4 s at 640×640, roughly 7× more clips per GPU-hour — [Jarvislabs](https://jarvislabs.ai/blog/wan-2-2-lightning-different-video)
- [S] LightX2V framework, single RTX 5090, NVFP4 quantization-aware 4-step distillation plus sparse attention, end-to-end latency. T2V 720p: **22.5 s** (vs 2,668 s for the 40-step baseline). I2V 720p: 26.7 s (vs 2,685 s). T2V 480p: 9.1 s (vs 734 s). I2V 480p: 10.7 s. No peak memory or frame count is reported — [LightWan2.2-A14B model card](https://huggingface.co/lightx2v/LightWan2.2-A14B)
- [S] fal.ai hosts Wan 2.2 VACE Fun A14B endpoints for depth, pose, reframe and others. Price: $0.10 per video-second at 720p, $0.075 at 580p, $0.05 at 480p, with video-seconds counted at 16 fps — [fal VACE Fun A14B depth](https://fal.ai/models/fal-ai/wan-22-vace-fun-a14b/depth/llms.txt), [fal reframe](https://fal.ai/models/fal-ai/wan-22-vace-fun-a14b/reframe/llms.txt) (rate seen in search snippet of the reframe page)

### Inferences
- [E] **LTX 13B distilled + depth IC-LoRA, 720p (1216×704), 121 frames, H100: about 30 s wall clock per shot.** Arithmetic: the published 10 s for distilled HD. IC-LoRA conditioning adds the control latents to the token sequence (about 1.5–2×, so 15–20 s). Add VAE decode, the optional detailer/upscaler and I/O, and round up to 30 s to be conservative.
- [E] Same job on L40S: about 90 s (assumes about 3× slower than H100 SXM for bf16/fp8 DiT inference, from the dense-tensor-throughput gap). On RTX 4090 with FP8 13B: about 75–100 s. Neither figure is benchmarked.
- [E] **LTX 2B distilled at 720p for drafts: about 5–8 s per shot on H100** ("real time" at 1216×704 means 5 s of video in about 5 s, plus decode).
- [E] **Wan 2.2 A14B + VACE depth, Lightning 4-step, 720p on H100: about 105 s per shot.** Arithmetic: 79 s on H200 × 1.1 (H100 has the same GH100 compute but less HBM bandwidth) × 1.2 (VACE control-context overhead) ≈ 104 s. The undistilled 20-step equivalent is 642.8 × 1.1 × 1.2 ≈ **850 s**.
- [E] With the LightX2V NVFP4 stack on RTX 5090 / Blackwell, Wan A14B could reach about 25–35 s per 720p shot. That has only been shown for T2V/I2V, not for VACE depth control, so validate it before relying on it.
- [E] VRAM planning (weights only; activations add more at 720p×121f):

| Model | Weights bf16 | FP8 | Practical GPU |
|---|---|---|---|
| LTX 2B distilled | ~4 GB | ~2 GB | 8–16 GB GPUs; [S] 8 GB with Q8 |
| LTX 13B (dev/distilled) | ~26 GB | ~13 GB | 4090 (FP8), L40S 48 GB, H100 |
| LTX-2.5 22B | ~44 GB | ~22 GB | L40S (FP8) / H100 80 GB; [S] 66 GiB download |
| Wan 2.2 TI2V-5B | ~10 GB | ~5 GB | [S] ≥24 GB (4090) |
| Wan 2.2 A14B (2 experts × 14B, one active per step) | ~2×28 GB | ~2×14 GB | [S] 80 GB single GPU, or offload; H100/H200 |

- [E] Multi-GPU (xDiT / FSDP + Ulysses 4–8 GPUs) cuts **latency** almost linearly but not **cost**: GPU-seconds per clip stay flat or rise 10–30% from communication overhead. Use it only for an "express" tier.
- [E] TeaCache / first-block caching typically gives about 1.5–2× on undistilled models and much less on 4–8-step distilled ones, where few steps remain to skip. Distillation (≈7–100× per the sources above) dominates.

### Gaps
- I found no first-party, per-GPU benchmark for LTX 13B + depth IC-LoRA or for LTX-2.5 self-hosted (the README gives no timings). Every L40S, 4090 and A100 timing above is extrapolated.
- The Wan 2.2 official efficiency table (an image) and an H100-specific Lightning or VACE timing were not extracted. B200 timings were not found.
- I could not verify TeaCache / MagCache speedups for Wan 2.2 or LTX.

---

## Q2. 3D asset generation (TripoSR, TRELLIS.2, Hunyuan3D 2.1)

### Takeaway
3D is cheap per asset: about $0.02–0.07 for a high-quality asset on H100, and fractions of a cent for TripoSR drafts. Generate assets once per video and cache them across shots and re-rolls.

### Cited Findings
- [S] TripoSR: "less than 0.5 seconds on an NVIDIA A100", about 6 GB VRAM for one image, MIT license — [TripoSR README](https://github.com/VAST-AI-Research/TripoSR)
- [S] TRELLIS.2 (4B), tested on H100: about 3 s at 512³, about 17 s at 1024³, about 60 s at 1536³ (about 35 s shape plus 25 s material). Needs ≥24 GB GPU; verified on A100 and H100 — [TRELLIS.2 project page](https://microsoft.github.io/TRELLIS.2), [HF model card](https://huggingface.co/microsoft/TRELLIS.2-4B/blob/main/README.md) (figures from search summary of these pages)
- [S] Hunyuan3D 2.1: 10 GB VRAM for shape, 21 GB for texture, 29 GB for both. No timings published in the README — [Hunyuan3D-2.1 README](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1)

### Inferences
- [E] TRELLIS.2 at 1024³ on Modal H100: 17 s × $0.001192/s = **$0.020 per asset**. At 1536³: 60 × 0.001192 = **$0.072 per asset**.
- [E] TripoSR on Modal A100-80: 0.5 s × $0.000747 = $0.0004 per asset. With model load and preprocessing (about 5 s) it is about $0.004. Effectively free.
- [E] 3 hero objects at 1024³ cost $0.06 per video; 5 objects at 1536³ cost $0.36 per video. Asset caching and a reusable asset library lower this further.

### Gaps
- No sourced timing for Hunyuan3D 2.1 shape plus paint on any GPU.

---

## Q3. Blender headless depth / normal / clay passes (121 frames)

### Takeaway
I found no benchmark. The estimate is that blockout passes cost about $0.01–0.04 per shot on either a GPU or CPU worker, which is small next to diffusion. Render all passes in one go (Workbench or EEVEE with AOV/view-layer passes) at the diffusion model's frame rate (121 f for LTX at 24 fps, 81 f for Wan at 16 fps).

### Cited Findings
- [S] Modal CPU is $0.0000131 per physical core-second (1 core = 2 vCPU) and memory is $0.00000222 per GiB-second. Modal L4 is $0.000206/s — [Modal pricing](https://modal.com/pricing)

### Inferences
- [E] GPU path (EEVEE/Workbench on L4, depth, normal and clay in one multi-pass render, 720p, simple blockout): about 0.3–0.5 s per frame, so 121 × 0.5 ≈ 60 s. Cost: 60 × $0.000206 ≈ **$0.012 per shot**.
- [E] CPU path (Cycles at 1–4 samples, or Workbench via software GL, 4 physical cores + 8 GiB): about 2–5 s per frame, so about 600 s worst case. Rate: 4 × 0.0000131 + 8 × 0.00000222 = $0.0000702/s, so 600 s ≈ **$0.042 per shot**, and about $0.017 at 2 s per frame. CPU workers have no GPU cold-start and scale out cheaply, which makes them a reasonable MVP default.

### Gaps
- No published Blender 4.x/5.x benchmark for depth/normal-only passes on these GPUs or CPUs. Measure in-house: one shot timing on L4 vs 4-core CPU.

---

## Q4. LLM scene-graph cost (self-hosted Qwen vs APIs)

### Takeaway
The LLM is a rounding error per video at about $0.004–0.03 with Flash-class APIs. Self-hosting a fine-tuned Qwen 3B–7B only pays off at a steady load high enough to keep a batched vLLM worker busy. Its real value is controlling output format, not saving cost.

### Cited Findings
- [S] Gemini API paid tier, per 1M tokens (input / output): 2.5 Flash-Lite $0.10 / $0.40; 3.1 Flash-Lite $0.25 / $1.50; 3.5 Flash-Lite $0.30 / $2.50; 3 Flash Preview $0.50 / $3.00; 3.6 / 3.8 Flash $0.75 / $3.75 through Dec 31, 2026, rising to $1.50 / $7.50 from Jan 1, 2027 — [Google AI Studio pricing](https://aistudio.google.com/docs/pricing)
- [S] Modal L4 is $0.000206/s (about $0.74/h) and A10 is $0.000275/s — [Modal pricing](https://modal.com/pricing). RunPod L4 pod is $0.69/h — [RunPod pricing](https://www.runpod.io/pricing)

### Inferences
- [E] Token budget per 5 s video: scene graph about 2k in + 3k out, plus 3 edit calls at about 3k in + 1k out each, for a total of about 11k input and 6k output tokens. A 30 s video is about 2× that.
  - Gemini 2.5 Flash-Lite: 11k × $0.10/M + 6k × $0.40/M = $0.0011 + $0.0024 = **$0.0035**
  - Gemini 3 Flash: 11k × $0.50/M + 6k × $3.00/M = $0.0055 + $0.018 = **$0.024**
  - Gemini 3.6 Flash from Jan 2027: 11k × 1.5/M + 6k × 7.5/M = **$0.062**
- [E] Self-hosted Qwen 7B (FP8) with vLLM on L4. A single stream runs at about 30–40 tok/s (memory-bandwidth bound: about 300 GB/s ÷ about 7.5 GB of weights). 6k output tokens ÷ 30 tok/s = 200 s × $0.000206 = $0.041 per video if unbatched. Batched at about 400 tok/s aggregate it is 15 s × 0.000206 = **$0.003**. Self-hosting matches API cost only when the worker is busy. An always-on L4 costs about $530/month (0.74 × 720 h).
- [E] Use the API (or a serverless LLM endpoint) for the MVP, and move to a fine-tuned Qwen on vLLM once volume reaches thousands of videos per day.

### Gaps
- OpenAI, Anthropic and Qwen (DashScope) API prices were not fetched in this pass. Check the vendor pages; Gemini Flash-Lite is the cheapest sourced option. No measured vLLM throughput for a fine-tuned Qwen 3B/7B on L4 or A10G.

---

## Q5. Cloud GPU prices, serverless, and hosted per-video APIs

### Takeaway
For an MVP, H100 serverless runs about $4.3–5.9/h ($0.0012–0.0016/s) and L40S about $1.9/h. Reserved or pod H100 PCIe is about $2.9/h. Hosted APIs charge $0.09–0.10 per output second for the same open models (LTX-2.5 fast, Wan VACE). Self-hosting distilled models is 3–10× cheaper per shot than buying the same model via fal.

### Cited Findings
- [S] **Modal (serverless, per second):** B300 $0.002497 (≈$8.99/h); B200 $0.002081 (≈$7.49/h); H200 $0.001386 (≈$4.99/h); H100 $0.001192 (≈$4.29/h); RTX PRO 6000 $0.000942; A100-80 $0.000747 (≈$2.69/h); A100-40 $0.000608; L40S $0.000553 (≈$1.99/h); A10 $0.000275; L4 $0.000206; T4 $0.000150. Starter plan includes $30/month credit; Team is $250/month with $100 credit; startup credits are available (amount unstated) — [Modal pricing](https://modal.com/pricing)
- [S] **RunPod pods (Secure Cloud, per hour):** B200 $8.99; H200 $5.29; H100 SXM $4.39; H100 PCIe $2.89; A100-80 SXM $2.19 / PCIe $2.09; RTX 5090 $1.39; L40S $1.09; RTX 4090 $0.89; L4 $0.69; A40 $0.59 — [RunPod pricing](https://www.runpod.io/pricing)
- [S] **RunPod serverless (per hour):** B200 $12.19; H200 $6.99; H100 $5.89; A100 $2.99; L40S/6000 Ada $1.89; 5090 $1.89; 4090 $1.34; A6000/A40 $1.22; L4/3090 $0.75. The page shows no flex/active split and no cold-start claim — [RunPod pricing](https://www.runpod.io/pricing)
- [S] **fal.ai hosted LTX:** LTX-2 Fast $0.04/s at 1080p ($0.08 1440p, $0.16 4K); LTX-2 Pro / LTX-2.3 $0.06/s at 1080p ($0.12, $0.24); **LTX-2.5 Fast $0.09/s at 720p**, $0.13 at 1080p, $0.19 at 1440p, $0.30 at 4K, audio included — [fal LTX-2](https://fal.ai/models/fal-ai/ltx-2/text-to-video), [fal LTX-2.5 fast](https://fal.ai/models/lightricks/ltx-2.5/text-to-video/fast) (from search summary of fal model pages)
- [S] **Lightricks first-party API (LTX-2.3):** Fast $0.06–0.24/s, Pro $0.08–0.32/s (1080p to 4K) — [invideo price index, Aug 2026](https://invideo.io/blog/ai-video-model-pricing), citing [ltx.io API pricing](https://ltx.io/model/api/pricing)
- [S] **fal.ai Wan 2.2 VACE Fun A14B (depth/pose/reframe):** $0.10/s at 720p, $0.05/s at 480p — see Q1. A third-party tracker lists base Wan 2.2 A14B on fal "from $0.08/s at 720p" (unverified) — [llm-stats](https://llm-stats.com/models/wan-2.2-a14b). DeepInfra lists Wan2.2-T2V-A14B at $0.033/s (search snippet) — [DeepInfra](https://deepinfra.com/Wan-AI/Wan2.2-T2V-A14B/voice)

### Inferences
- [E] Per-second conversions: RunPod H100 SXM pod $4.39/3600 = $0.00122/s; H100 PCIe $0.000803/s; L40S pod $0.000303/s; 4090 pod $0.000247/s; 5090 pod $0.000386/s. RunPod serverless H100 = $0.001636/s; L40S $0.000525/s.
- [E] fal Wan VACE depth for one 5 s shot: 81 f ÷ 16 = 5.06 s × $0.10 = **$0.51**. The self-hosted Lightning estimate is $0.125 (below), about 4× cheaper. fal LTX-2.5 Fast 720p for 5 s is **$0.45**, against about $0.036 for self-hosted LTX 13B distilled. **A sensible MVP path:** prototype on fal, then move to self-hosted Modal or RunPod serverless once workflows stabilize.
- [E] Cold starts. Weights are about 26 GB (LTX 13B bf16) and about 28–56 GB (Wan A14B fp8/bf16), so a cold container probably spends 20–90 s loading weights unless snapshotting or a warm pool is used. This is why the cost model below adds a 1.4× serverless overhead.

### Gaps
- Lambda, Vast.ai, CoreWeave, Together, Replicate, GCP and AWS hourly prices were not fetched in this pass. No measured cold-start times for Modal, RunPod FlashBoot or fal.

---

## Q6. Cost model per finished 5 s and 30 s video, competitor comparison, pricing and margin

### Takeaway
[E] The **MVP config** (LTX 13B distilled + depth IC-LoRA, 720p, H100 serverless) costs about **$0.13 per finished 5 s video and about $0.70–0.80 per 30 s video**, or about $0.023–0.03 per output second including 1.75× re-rolls and 1.4× serverless overhead. The **HQ config** (Wan 2.2 A14B + VACE depth, Lightning 4-step, H100) costs about **$0.35–0.65 per 5 s and $2.0–2.3 per 30 s**, about $0.07 per output second. Retail and wholesale API prices for comparable 720p output run $0.05–0.40/s, which leaves about 70–80% gross-margin headroom at $0.10/s (MVP) and $0.25/s (HQ). Undistilled Wan (about $0.50/s COGS) cannot compete and should not be a default.

### Cited Findings (competitor API prices, per output second)
- [S] Runway API ($0.01 per credit): Gen-4 Turbo $0.05/s; Gen-4.5 $0.12/s; Aleph 2.0 $0.28/s ($0.56 minimum); Veo 3.1 via Runway $0.40/s with audio, $0.20 without; Veo 3.1 Fast $0.15 with audio, $0.10 without — [Runway API pricing](https://docs.dev.runwayml.com/guides/pricing/)
- [S] Google Gemini API (Aug 2026 snapshot): Veo 3.1 $0.40/s at 720p–1080p ($0.60 at 4K, max 8 s); Veo 3.1 Fast $0.10/s at 720p, $0.12 at 1080p; Veo 3.1 Lite $0.05/s at 720p, $0.08 at 1080p, audio included. Kling 3.0 Turbo ¥0.8/s (≈$0.11) at 720p. Sora 2 API $0.10–0.70/s (API sunsets Sep 24, 2026). MiniMax Hailuo H3 $0.13/s — [invideo price index](https://invideo.io/blog/ai-video-model-pricing)
- [S] Luma Ray 3.2: $0.30 per 720p 5 s clip (≈$0.06/s), $1.20 at 1080p (aggregator sources, which conflict somewhat). Kling 3.0 Turbo is about $0.112/s Std and $0.14/s Pro at 720p per fal pages — [GMI Cloud blog](https://www.gmicloud.ai/en/blog/test-luma-ray-3-2-kling-3-0-turbo-video-api), [Luma/Kling comparison](https://lumalabs.ai/news/kling-pricing) (search summaries; treat as approximate)

### Inferences: cost model (all [E])

**Assumptions:**
- Re-roll factor R = 1.75× on video diffusion (midpoint of 1.5–2×). Blender re-renders 1.2× (only when the scene graph changes). 3D assets 1.0× (cached).
- Serverless utilization and idle overhead U = 1.4× on GPU steps (cold starts, warm-pool idle, failed jobs). Use about 1.15× at scale on reserved capacity.
- Prices: Modal H100 $0.001192/s and L4 $0.000206/s, as on-demand serverless baselines. RunPod pods are cheaper (see the sensitivity table).
- LLM: Gemini 3 Flash, $0.024 per 5 s video and $0.047 per 30 s video. Not multiplied by U.

**Per-shot GPU cost before multipliers:**

| Step | Config | Seconds | $/s | $ per shot |
|---|---|---|---|---|
| Draft preview | LTX 2B distilled 720p, H100 | 7 | 0.001192 | 0.008 |
| Video (MVP) | LTX 13B distilled + depth IC-LoRA 720p, H100 | 30 | 0.001192 | **0.036** |
| Video (MVP alt) | same, L40S Modal | 90 | 0.000553 | 0.050 |
| Video (MVP alt) | same, RunPod L40S pod | 90 | 0.000303 | 0.027 |
| Video (HQ) | Wan 2.2 A14B VACE depth, Lightning 4-step, 720p, H100 | 105 | 0.001192 | **0.125** |
| Video (HQ, Blackwell) | LightX2V NVFP4 4-step, RunPod 5090 pod (T2V/I2V shown; VACE unproven) | 27 | 0.000386 | 0.010 |
| Video (HQ max) | Wan 2.2 A14B VACE, 20-step undistilled, H100 | 850 | 0.001192 | 1.013 |
| Wan TI2V-5B (undistilled) | 4090 pod, "<9 min" | 540 | 0.000247 | 0.133 |
| Blender passes | EEVEE/Workbench on L4 | 60 | 0.000206 | 0.012 |
| 3D (per asset) | TRELLIS.2 1024³ / 1536³, H100 | 17 / 60 | 0.001192 | 0.020 / 0.072 |

**MVP, finished 5 s video (1 shot):**
- Video: 0.036 × 1.75 × 1.4 = $0.088
- Blender: 0.012 × 1.2 × 1.4 = $0.021
- LLM: $0.024
- **Total without 3D: $0.133** (≈ $0.027 per output second)
- Optional 3 hero assets at 1024³: 3 × 0.020 × 1.4 = $0.085, for **$0.218** total (≈ $0.044/s)

**MVP, finished 30 s video (6 shots):**
- Video: 6 × 0.088 = $0.529
- Blender: 6 × 0.021 = $0.125
- LLM: $0.047
- 3D (3 assets reused across shots): $0.085
- **Total: $0.70 without 3D, $0.79 with 3D** (≈ $0.023–0.026/s)

**HQ, finished 5 s video:**
- Video: 0.125 × 1.75 × 1.4 = $0.306
- Blender: $0.021
- LLM: $0.024
- **Total without 3D: $0.35**
- 3 assets at 1536³: 3 × 0.072 × 1.4 = $0.30, for **$0.65** total

**HQ, finished 30 s video:**
- Video: 6 × 0.306 = $1.84
- Blender: $0.125
- LLM: $0.047
- 3D: $0.30
- **Total: $2.01 without 3D, $2.31 with 3D** (≈ $0.067–0.077/s)

**HQ-max (undistilled) 30 s:** 6 × 1.013 × 1.75 × 1.4 = $14.9 for video alone, about **$0.50 per output second**. That is above Veo 3.1's $0.40/s retail, so it is not viable as a default.

**Sensitivity:**
- On RunPod L40S pods at 1.15× utilization, MVP video per shot is 0.027 × 1.75 × 1.15 = $0.054, versus $0.088 (about 40% lower).
- If LightX2V-style NVFP4 4-step works with VACE depth on 5090/B-series, HQ video drops to about 0.010 × 1.75 × 1.4 = $0.025 per shot. HQ would then cost about the same as the MVP, a strong reason to put R&D into it.
- Buying fal instead of self-hosting: Wan VACE 720p is $0.51 × 1.75 = $0.89 per shot, and a 30 s video is about $5.3 for video alone (about 2.6× the self-hosted HQ cost).

**Margin and pricing (price needed per output second = COGS ÷ (1 − target gross margin)):**
- MVP COGS ≈ $0.027/s → 70% GM at $0.09/s, 80% GM at $0.135/s.
- HQ COGS ≈ $0.077/s (with 3D) → 70% GM at $0.26/s, 60% GM at $0.19/s.
- Against wholesale comparables: Veo 3.1 Lite $0.05/s and Gen-4 Turbo $0.05/s are below the MVP 70%-margin price. Veo 3.1 Fast and Kling 3.0 Turbo (about $0.10–0.11/s) roughly equal it. Gen-4.5 $0.12/s, Aleph $0.28/s and Veo 3.1 $0.40/s are above it. **Director Engine's differentiator (depth- and layout-controlled, re-editable shots) has to justify pricing at or above $0.10/s, because it cannot undercut Veo Lite on raw cost with a 70% margin.**

**Suggested tiers (illustrative; credits = output seconds of finished 720p video, re-rolls included in COGS):**
- *Free:* 480p LTX drafts only, about 60 s/month, watermarked. COGS ≈ 60 × ~$0.015 ≈ $0.90 per user-month.
- *Creator, about $24/mo:* 300 s MVP 720p. COGS 300 × 0.027 = $8.1, GM ≈ 66%.
- *Pro, about $79/mo:* 600 s MVP plus 200 s HQ. COGS 600 × 0.027 + 200 × 0.077 = $16.2 + $15.4 = $31.6, GM ≈ 60%. Breakage (unused credits) would likely push realized GM higher; this is unquantified.
- *API / Studio:* $0.10/s MVP and $0.25/s HQ, about 70–73% GM, priced in line with Veo 3.1 Fast and Kling Turbo and below Aleph and Veo 3.1.
- Free unlimited drafts are affordable: an LTX 2B preview is about $0.008 per shot raw, about $0.02 with the 1.75× re-roll and 1.4× overhead multipliers. Final renders should consume credits.

### Gaps
- Consumer subscription prices (Runway, Kling, Luma, Pika plans) and their effective $/s belong to the competitor researcher. Only API prices are used here.
- The re-roll rate (1.75×) and the utilization overhead (1.4×) are assumptions. Instrument both in beta.
- 1080p output (and LTX-2.5 22B self-hosted) costs were not modeled because there were no timings. A rough rule is about 2–2.5× the 720p GPU-seconds (pixel count is 2.25×).
