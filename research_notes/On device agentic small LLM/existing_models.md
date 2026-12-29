# Existing Small (<~4B) On-Device & Agentic / Function-Calling LLMs (state as of Dec 2026)

> Research date: 2026-12-28. Verification legend: items marked **[V]** were checked against a primary source during this research session. Items marked **[TK]** come from the researcher's prior knowledge of the named primary source (model card / paper, mostly 2024–2025), were NOT re-fetched this session, and should be spot-checked before being quoted in a final report. BFCL scores from different leaderboard versions (v1/v2/v3/v4) are **not comparable** to each other.

## 1. General small models: what exists, sizes, architecture, context, tokens, scores, license

### Takeaway
By late 2026 the strongest open small models are **Qwen3.5 (0.8B/2B/4B, Mar 2026, Apache 2.0, hybrid Gated-DeltaNet, 262K ctx, multimodal)**, **Gemma 4 E2B/E4B (Apr 2026, Apache 2.0, text+image+audio, 128K ctx)**, **LFM2.5-1.2B (Jan 2026, conv+attention hybrid, 28T tokens)** and **IBM Granite 4.0 Nano (350M/1B, Oct 2025, Apache 2.0)**. Older-but-still-relevant baselines are Gemma 3 (270M/1B), SmolLM2/SmolLM3, Qwen3, Llama 3.2 1B/3B, Phi-4-mini, and Meta's MobileLLM line (non-commercial).

### Cited Findings

**Qwen3.5 small series (Alibaba) — newest strong baseline [V]**
- Released March 2, 2026: 0.8B, 2B, 4B and 9B dense models, open weights under Apache 2.0, base models also released — [Gigazine](https://gigazine.net/gsc_news/en/20260303-qwen-3-5-small); [Artificial Analysis](https://artificialanalysis.ai/es/articles/qwen3-5-small-models); [VentureBeat](https://venturebeat.com/technology/alibabas-small-open-source-qwen3-5-9b-beats-openais-gpt-oss-120b-and-can-run)
- Qwen team positioning: 0.8B and 2B "small, fast, and ideal for edge devices"; 4B "a surprisingly powerful multimodal base for lightweight agents"; at 4-bit, 0.8B/2B run under 2 GB and 4B ~3 GB — [Gigazine](https://gigazine.net/gsc_news/en/20260303-qwen-3-5-small)
- Artificial Analysis Intelligence Index: 9B=32, 4B=27, 2B=16, 0.8B=9 — [Artificial Analysis](https://artificialanalysis.ai/es/articles/qwen3-5-small-models)
- Qwen3.5-0.8B architecture: 24 layers, hidden 1024, layout 6 × (3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN)) i.e. 3:1 linear-attention:softmax-attention hybrid; Gated Attention 8 Q heads / 2 KV heads, head dim 256; FFN 3584; vocab 248,320 (tied embeddings); multi-token prediction (MTP); native context 262,144; early-fusion vision-language ("Unified Vision-Language Foundation"); Apache-2.0; training-token count not stated — [HF model card Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- Qwen3.5 card benchmarks (0.8B / 2B / *Qwen3-4B-2507 for reference*): BFCL-V4 (thinking) 25.3 / 43.6 / 39.9; TAU2-Bench (thinking) 11.6 / 48.8 / 43.2; IFEval non-thinking 52.1 / 61.2 / 83.4; IFEval thinking 44.0 / 78.6 / 87.4; MMLU-Pro non-thinking 29.7 / 55.3 / 69.6; MMLU-Redux non-thinking 48.5 / 69.2 / 84.2 — [HF model card Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- Card warns the 0.8B is "more prone to entering thinking loops" in thinking mode — [HF model card Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)

**Gemma 4 E2B / E4B (Google) [V]**
- Launched April 2, 2026 in four sizes: E2B, E4B, 26B MoE, 31B dense; Apache 2.0 license (a change from the custom "Gemma terms" used for Gemma 1–3) — [Google blog](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/?hl=pt)
- E2B = 2.3B effective params (5.1B incl. embeddings); E4B = 4.5B effective (8B incl. embeddings); Per-Layer Embeddings (PLE) make the effective count smaller than total; E2B 35 layers, E4B 42 layers; hybrid local sliding-window (512) + global attention, final layer global; 128K context; 262K vocab; ~150M vision encoder + ~300M audio encoder; text/image/audio input; >140 languages in training data; training-token count not stated — [HF model card gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it)
- Benchmarks (E4B / E2B): MMLU-Pro 69.4 / 60.0; Tau2 (avg of 3) 42.2 / 24.5; GPQA Diamond 58.6 / 43.4; LiveCodeBench v6 52.0 / 44.0; MMMLU (multilingual) 76.6 / 67.4. No BFCL or IFEval reported on the card — [HF model card gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it)
- On Android, Gemma 4 is in the AICore Developer Preview; E2B is ~3x faster than E4B; code written for Gemma 4 will "automatically work on Gemini Nano 4-enabled devices" — [Android Developers Blog, Apr 2026](https://android-developers.googleblog.com/2026/04/AI-Core-Developer-Preview.html?hl=es_419)

**Liquid AI LFM2 / LFM2.5 [V]**
- LFM2.5 family launched January 2026, positioned as "the building block of on-device agentic AI" — [MarkTechPost](https://www.marktechpost.com/2026/01/06/liquid-ai-releases-lfm2-5-a-compact-ai-model-family-for-real-on-device-agents/); [Liquid AI blog](https://www.liquid.ai/blog/introducing-lfm2-5-the-next-generation-of-on-device-ai?lid=2OgdD6tNrFR7ihmK)
- LFM2.5-1.2B-Instruct: 1.17B params; 16 layers = 10 double-gated short-convolution blocks + 6 GQA attention blocks; 28T training tokens (extended from 10T); 32,768 context; vocab 65,536; 8 languages (EN, AR, ZH, FR, DE, JA, KO, ES — **no Indic languages**); license "lfm1.0" — [HF card LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct)
- LFM2.5-1.2B-Instruct card table (GPQA / MMLU-Pro / IFEval / IFBench / Multi-IF / BFCLv3): LFM2.5-1.2B 38.89 / 44.35 / 86.23 / 47.33 / 60.98 / **49.12**; Qwen3-1.7B 34.85 / 42.91 / 73.68 / 21.33 / 56.48 / 46.30; Granite-4.0-1B 24.24 / 33.53 / 79.61 / 21.00 / 43.65 / **52.43**; Llama-3.2-1B-Instruct 16.57 / 20.80 / 52.37 / 15.93 / 30.16 / 21.44; Gemma-3-1B-IT 24.24 / 14.04 / 63.25 / 20.47 / 44.31 / 16.64 — [HF card LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct) (vendor-run)
- LFM2.5-1.2B-Thinking vs Instruct: BFCLv3 49→57, MATH-500 63→88, Multi-IF 61→69; runs under 1 GB — [Liquid AI blog](https://www.liquid.ai/en/blog/lfm2-5-1-2b-thinking-on-device-reasoning-under-1gb)
- Other LFM2.5 variants: 1.2B-Base, 1.2B-Thinking, 1.2B-JP, LFM2.5-VL-1.6B, LFM2.5-Audio-1.5B, GGUF/ONNX/MLX builds — [HF card](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct); LFM2.5-2.6B announced Aug 2026 for "local agents" with tool calling and multi-step workflows — [HF blog](https://huggingface.co/blog/LiquidAI/lfm2-5-2-6b)
- Earlier LFM2 (July 2025) had 350M/700M/1.2B sizes plus task-specific "Liquid Nanos", including **LFM2-1.2B-Tool** ("concise and precise tool calling") — [HF card LFM2-1.2B-Tool](https://huggingface.co/LiquidAI/LFM2-1.2B-Tool) [TK for the July 2025 date and 350M/700M sizes]
- Third-party listing: ~239 tok/s on desktop CPU, ~82 tok/s on mobile NPU for LFM2.5-1.2B (unverified) — [theresanaiforthat](https://theresanaiforthat.com/model/lfm2-5-1-2b/)

**IBM Granite 4.0 Nano [V]**
- Oct 2025: ~1.5B and ~350M hybrid-SSM (Mamba-2 + attention) models, plus pure-transformer 1B and 350M variants for llama.cpp-style runtimes; all Apache 2.0 — [HF blog](https://huggingface.co/blog/ibm-granite/granite-4-nano); [VentureBeat](https://venturebeat.com/technology/ibms-open-source-granite-4-0-nano-ai-models-are-small-enough-to-run-locally)
- MMLU: 1B 59.39, H-1B 59.74; 350M 35.01, H-350M 36.21 (base and instruct cards report different numbers) — [HF granite-4.0-1b](https://huggingface.co/unsloth/granite-4.0-1b); [HF granite-4.0-h-350m](https://huggingface.co/ibm-granite/granite-4.0-h-350m)
- IBM says Nano beats similar-size models on IFEval and BFCLv3; Granite-4.0-H-1B IFEval 78.5 vs Qwen3-1.7B 73.1 — [VentureBeat](https://venturebeat.com/technology/ibms-open-source-granite-4-0-nano-ai-models-are-small-enough-to-run-locally)

**Meta MobileLLM line [V for Pro, TK for others]**
- MobileLLM-Pro (~1B): base released Oct 2025, tech report Nov 2025 (arXiv 2511.06719); base beats Gemma 3 1B / Llama 3.2 1B by avg 5.7% / 7.9%; instruct: MMLU 44.8 (vs Gemma-3-1B 29.9, Llama-3.2-1B 49.3), IFEval 62.0 (vs 80.2, 59.5), HumanEval 59.8; **FAIR non-commercial research license** — [HF card MobileLLM-Pro](https://huggingface.co/facebook/MobileLLM-Pro/blob/main/README.md); [arXiv 2511.06719](https://arxiv.org/abs/2511.06719v1)
- MobileLLM (2024) introduced "deep-and-thin" designs, embedding sharing, GQA and block-wise weight sharing at 125M/350M; MobileLLM-R1 (Sep 2025; 140M/360M/950M) is a math/code reasoning series under FAIR NC license — [arXiv 2402.14905](https://arxiv.org/abs/2402.14905); [HF facebook/MobileLLM-R1-950M](https://huggingface.co/facebook/MobileLLM-R1-950M) [TK]

**Google Gemma 3 / 3n [TK]**
- Gemma 3 270M (Aug 2025): ~170M embedding + ~100M transformer params, 256K vocab, 32K context, built for task-specific fine-tuning; Gemma 3 1B: 32K context, text-only; Gemma Terms of Use license (commercial OK, use-policy restrictions) — [Google Developers blog](https://developers.googleblog.com/en/introducing-gemma-3-270m/); [Gemma 3 tech report arXiv 2503.19786](https://arxiv.org/abs/2503.19786)
- Gemma 3n E2B/E4B (June 2025): MatFormer nested architecture + Per-Layer Embeddings, raw ~5B/~8B params running in ~2B/~4B memory footprint, 32K context, audio+vision input — [Google Developers blog](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/)
- Gemma 3n is the recommended local prototyping stand-in for Gemini Nano on unsupported devices [V] — [ML Kit GenAI docs](https://developers.google.com/ml-kit/genai)

**Hugging Face SmolLM2 / SmolLM3 [TK unless marked]**
- SmolLM2 (Nov 2024): 135M / 360M / 1.7B, trained on ~2T / ~4T / ~11T tokens, 8K context (1.7B), Apache 2.0, fully open data recipe — [arXiv 2502.02737](https://arxiv.org/abs/2502.02737); [HF SmolLM2-1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct)
- SmolLM3-3B (Jul 2025): ~11T tokens, 64K context (128K with YaRN), GQA + NoPE in every 4th layer, dual think/no-think mode, 6 European languages, Apache 2.0 — [HF blog SmolLM3](https://huggingface.co/blog/smollm3)
- Self-reported BFCL for SmolLM3 92.3 (non-thinking; per third-party review, unverified, likely a single sub-category) — [secondtalent review](https://www.secondtalent.com/resources/smollm3-review/). Community BFCL run: SmolLM3-3B non-live 79.96 / live 64.77 vs Phi-4-mini 73.65 / 55.51 (single run, custom handler) [V] — [Sentovara Sentinel-3B card](https://huggingface.co/Sentovara/Sentinel-3B)

**Qwen3 (Apr 2025) [TK]**
- 0.6B / 1.7B / 4B dense (plus larger), ~36T pretraining tokens, 119 languages, hybrid thinking/non-thinking, native tool-calling chat template, 32K context (4B up to 128K with YaRN); Qwen3-4B-2507 (Aug 2025) separate instruct/thinking variants with 256K context; Apache 2.0 — [Qwen3 tech report arXiv 2505.09388](https://arxiv.org/abs/2505.09388); [HF Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)

**Llama 3.2 1B / 3B (Sep 2024) [TK]**
- 128K context, pruned/distilled from Llama 3.1 8B/70B, up to ~9T tokens; Meta's card reports BFCL v2: 1B 25.7, 3B 67.0; Llama 3.2 Community License (commercial OK under 700M MAU, "Built with Llama" attribution, derivative names must start with "Llama") — [HF meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)

**Microsoft Phi-4-mini (Feb 2025) [TK]**
- 3.8B dense, 200K vocab, GQA, 128K context, ~5T tokens, function-calling supported in template, MIT license — [arXiv 2503.01743](https://arxiv.org/abs/2503.01743); [HF Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct)

**Apple OpenELM (Apr 2024) [TK]**
- 270M / 450M / 1.1B / 3B, layer-wise parameter scaling, ~1.8T tokens, Apple sample-code license; now outclassed — mainly of research/historical interest — [arXiv 2404.14619](https://arxiv.org/abs/2404.14619)

### Inferences
- The 2026 generation (Qwen3.5, Gemma 4, LFM2.5, Granite 4 Nano) moved to **hybrid architectures** (linear attention / SSM / convolutions + a few full-attention layers) and **native multimodality**; a new model built on plain Llama-style transformers will look dated unless it has another differentiator.
- Gemma 4's move to Apache 2.0 plus Qwen3.5's Apache 2.0 means the two strongest small bases are now fully permissive for derivatives — fine-tuning one of them is far cheaper than pretraining from scratch.
- Huge vocabularies (248K–262K) make the embedding table a large fraction of a sub-1B model (e.g. Gemma 3 270M is mostly embeddings), which matters for RAM budgets on low-end phones.

### Gaps
- Training-token counts for Qwen3.5 and Gemma 4 were not stated on the model cards fetched.
- No BFCL or IFEval numbers for Gemma 4 E2B/E4B were found on the model card.
- Qwen3.5-4B specific benchmark numbers were not on the 0.8B card (it compared against Qwen3-4B-2507).
- Could not verify whether Meta, Microsoft or HF released newer sub-4B successors in 2026 (e.g. a Phi-5-mini, SmolLM4, Llama 4 small) — none surfaced in searches.

## 2. Function-calling / agentic specialist small models and their BFCL scores

### Takeaway
Purpose-built small tool callers exist at almost every size (FunctionGemma 270M, xLAM-2-1B/3B, Hammer2.1 0.5B–3B, TinyAgent-1.1B, Octopus v2 2B, Arch-Function 1.5B/3B, LFM2-1.2B-Tool), but most are **fine-tunes of Qwen2.5 / Gemma / Llama** and many carry **non-commercial licenses**. On BFCL, sub-1B models score roughly 25–60% depending on version/category, 1–2B models ~45–57% (BFCLv3), and 3–4B models ~55–70%; **multi-turn degrades steeply** at small scale.

### Cited Findings

**FunctionGemma 270M (Google, Dec 2025) [V]**
- 270M, built on Gemma 3 270M, intended "to be fine-tuned for your specific function-calling task, including multi-turn" — [HF card](https://huggingface.co/google/functiongemma-270m-it); [model card](https://ai.google.dev/gemma/docs/functiongemma/model_card?hl=en)
- BFCL (0-shot, vendor): Simple 61.6, Multiple 63.5, Parallel 39.0, Parallel-Multiple 29.5, Live Simple 36.2, Irrelevance 73.7 — [model card](https://ai.google.dev/gemma/docs/functiongemma/model_card?hl=en); [JA model card](https://ai.google.dev/gemma/docs/functiongemma/model_card?hl=ja)
- Fine-tuning on Google's "Mobile Actions" dataset raised accuracy from 58% baseline to 85% — [Google blog](https://blog.google/technology/developers/functiongemma/)
- License: Gemma terms (inherits Gemma 3) [TK; confirm on card]

**Salesforce xLAM / xLAM-2 [V for xLAM-2 numbers]**
- xLAM-2-3b-fc-r: BFCL overall 65.11 (rank 14 at time of APIGen-MT paper, Apr 2025), multi-turn 56.00%, relevance 94.44% — [APIGen-MT arXiv 2504.03601](https://arxiv.org/pdf/2504.03601)
- An ACL 2026 paper reports xLAM-2 at 1B is "far below its 3B sibling" on BFCL multi-turn — steep multi-turn degradation at small scale — [ACL Anthology 2026.aap-1.6](https://aclanthology.org/2026.aap-1.6.pdf)
- xLAM-1b-fc-r ("Tiny Giant", Jul 2024, 1.35B, DeepSeek-Coder-1.3B base) scored 78.94% on BFCL v1; xLAM-2 1b/3b are Qwen2.5-based; all xLAM weights CC-BY-NC-4.0 (non-commercial) [TK] — [HF Salesforce/xLAM-1b-fc-r](https://huggingface.co/Salesforce/xLAM-1b-fc-r); [xLAM paper arXiv 2409.03215](https://arxiv.org/pdf/2409.03215)

**MadeAgents Hammer / Hammer2.1 [V]**
- Hammer 2.1 sizes 0.5B / 1.5B / 3B / 7B, fine-tuned from Qwen2.5-Coder-Instruct on xlam-function-calling-60k + xlam-irrelevance-7.5k; uses function masking for robustness to naming (Hammer paper, ICLR 2025) — [HF Hammer2.1-1.5b](https://huggingface.co/MadeAgents/Hammer2.1-1.5b/blame/main/README.md); [arXiv 2410.04587](https://arxiv.org/html/2410.04587v2)
- Claims "best performance at comparable scales" on BFCL-v3; exact numbers only in an image on the card — [HF Hammer2.1-3b](https://huggingface.co/MadeAgents/Hammer2.1-3b)
- License: Hammer2.1-3b is "qwen-research" (non-commercial-ish, inherited from Qwen2.5-3B); a 0.5B GGUF mirror lists CC-BY-NC-4.0 — [HF Hammer2.1-3b](https://huggingface.co/MadeAgents/Hammer2.1-3b); [GGUF mirror](https://huggingface.co/Melvin56/Hammer2.1-0.5b-GGUF/blame/main/README.md)

**Liquid AI tool models [V]**
- LFM2-1.2B-Tool (concise tool calling, non-thinking) — [HF](https://huggingface.co/LiquidAI/LFM2-1.2B-Tool); LFM2.5-1.2B-Instruct BFCLv3 49.12; LFM2.5-1.2B-Thinking BFCLv3 ~57 — [HF card](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct); [Liquid blog](https://www.liquid.ai/en/blog/lfm2-5-1-2b-thinking-on-device-reasoning-under-1gb)

**Granite 4.0-1B: BFCLv3 52.43** (highest of the 1B-class rows in Liquid's table) [V] — [HF LFM2.5 card](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct)

**Qwen3.5 in tool mode: BFCL-V4 0.8B 25.3, 2B 43.6; TAU2 0.8B 11.6, 2B 48.8** [V] — [HF Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)

**Older on-device agent research models [TK]**
- Octopus v2 (Nexa AI, Apr 2024): 2B, Gemma-2B base, "functional tokens" that map each API to a special token, claimed 99.5% accuracy on a set of Android APIs, ~35x faster than RAG-based calling; CC-BY-NC-4.0 — [arXiv 2404.01744](https://arxiv.org/abs/2404.01744); [HF NexaAIDev/Octopus-v2](https://huggingface.co/NexaAIDev/Octopus-v2)
- TinyAgent (UC Berkeley, Sep 2024): TinyAgent-1.1B (TinyLlama) and 7B fine-tuned for LLMCompiler-style function-call planning over 16 macOS functions, plus "ToolRAG" tool retrieval; reported success rate 1.1B ~80% / 7B ~85%, above GPT-4-Turbo on that task — [arXiv 2409.00608](https://arxiv.org/abs/2409.00608); [Berkeley BAIR blog](https://bair.berkeley.edu/blog/2024/05/29/tiny-agent/)
- Arch-Function (Katanemo): 1.5B / 3B / 7B Qwen2.5 fine-tunes for function calling; later Arch-Agent 1.5B/3B; Katanemo non-commercial-style license — [HF katanemo/Arch-Function-3B](https://huggingface.co/katanemo/Arch-Function-3B)
- ToolACE (Huawei/USTC, 2024): data-synthesis pipeline; released ToolACE-8B / ToolACE-2-8B (Llama-3.1-8B) — no notable sub-4B release found — [arXiv 2409.00920](https://arxiv.org/abs/2409.00920)

**BFCL leaderboard state [V]**
- Leaderboard last updated 2026-04-12, version BFCL V4 (bfcl-eval 2025.12.17); V4 adds agentic categories (web search, memory, format sensitivity) beyond v3 single/multi-turn — table could not be scraped (JS-rendered) — [BFCL leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html)
- Edge-focused evaluation of small models for agentic tasks (TinyLLM, Nov 2025) — [arXiv 2511.22138](https://arxiv.org/html/2511.22138v1)

### Inferences
- **Best-in-class by bracket (open weights, tool calling), as best the evidence allows:**
  - ~100–300M: **FunctionGemma 270M** is essentially the only purpose-built option; Granite-4.0-350M and LFM2-350M are general alternatives. Needs task-specific fine-tuning to be reliable (58%→85% on Mobile Actions).
  - ~500M–1B: **Qwen3.5-0.8B** (BFCL-V4 25.3 — weak), **Hammer2.1-0.5B** (non-commercial), MobileLLM-Pro (non-commercial). This bracket is thin.
  - 1–2B: **LFM2.5-1.2B-Thinking (BFCLv3 ~57)**, **Granite-4.0-1B (52.4)**, LFM2.5-1.2B-Instruct (49.1), Qwen3-1.7B (46.3), Qwen3.5-2B (BFCL-V4 43.6, TAU2 48.8 — strongest agentic 2B on multi-turn TAU2), Hammer2.1-1.5B, xLAM-2-1B.
  - 3–4B: **Qwen3.5-4B / Qwen3-4B-2507**, **Gemma 4 E4B** (Tau2 42.2), xLAM-2-3B (BFCL 65.1, NC license), SmolLM3-3B, Phi-4-mini, Llama 3.2 3B (BFCL v2 67.0), Hammer2.1-3B.
- Cross-model comparisons above mix BFCL v2/v3/v4 and vendor-run harnesses; a developer must re-run everything on one BFCL version to rank them fairly.
- Specialist fine-tunes from 2024 (Octopus v2, TinyAgent, xLAM-1B) proved the concept that ~1B models can do narrow on-device function calling well, but they are built on bases that are now two generations old.

### Gaps
- Could not retrieve the live BFCL V4 table, so no authoritative current ranking/overall scores for sub-4B models.
- Hammer2.1 0.5B/1.5B numeric BFCL scores (image-only on card) and xLAM-2-1B overall BFCL score not obtained.
- No evidence found of a 2026 successor to Octopus, TinyAgent, Hammer or xLAM-2 at small sizes.

## 3. Closed on-device models (Apple Foundation Models, Gemini Nano)

### Takeaway
Apple ships a ~3B on-device model accessible free via the Swift **Foundation Models framework** (guided generation + tool calling + LoRA adapters); Google ships **Gemini Nano** via AICore / **ML Kit GenAI Prompt API** on a limited set of flagship Android phones, and is aligning it with Gemma 4 ("Gemini Nano 4"). Both are closed weights, device-restricted and not usable on low/mid-range phones.

### Cited Findings
- Apple Foundation Models 2025: ~3B on-device model with KV-cache sharing and 2-bit quantization-aware training, plus a server model; supports images and tool calls in multiple languages — [Apple tech report arXiv 2507.13575](https://arxiv.org/abs/2507.13575); [Apple ML Research](https://machinelearning.apple.com/research/apple-foundation-models-tech-report-2025)
- Framework exposes guided generation, constrained tool calling and LoRA adapter fine-tuning — [Apple ML Research 2025 updates](https://pr-mlr-shield-prod.apple.com/research/apple-foundation-models-2025-updates)
- Feb 2026 update: on-device model "improves instruction-following and tool-calling abilities" — [Apple developer docs updates](https://developer.apple.com/documentation/updates/foundationmodels.md)
- Tool calling is not guaranteed deterministic; guided generation keeps arguments to schema — [Apple Developer Forums](https://developer.apple.com/forums/thread/833642)
- WWDC 2026 claims of an "AFM 3" lineup (3B dense on-device + larger sparse on-device model) and 8,192-token context are from blog posts only — **unverified** — [dev.to](https://dev.to/owen_fox/apples-third-generation-foundation-models-a-developers-read-on-wwdc-2026-2ej1); [dev.to](https://dev.to/hariharanjagan/whats-new-in-apples-foundation-models-framework-at-wwdc-2026-5227)
- Gemini Nano: original Nano-1 1.8B and Nano-2 3.25B (Gemini 1.0, Dec 2023) [TK] — [Gemini report arXiv 2312.11805](https://arxiv.org/abs/2312.11805)
- ML Kit GenAI Prompt API (alpha Oct 2025) runs custom prompts on Gemini Nano via AICore; best on Pixel 10 (nano-v3); supported devices include Pixel 10 series, Honor Magic 8 Pro, several vivo X200/X300 (nano-v3) and Xiaomi 14T Pro/15/17 (nano-v2); prototype with Gemma 3n otherwise — [Android Developers Blog](https://android-developers.googleblog.com/2025/10/ml-kit-genai-prompt-api-alpha-release.html?hl=en); [ML Kit GenAI docs](https://developers.google.com/ml-kit/genai)
- Gemma 4 code "will automatically work on Gemini Nano 4-enabled devices" later in 2026 — [Android Developers Blog Apr 2026](https://android-developers.googleblog.com/2026/04/AI-Core-Developer-Preview.html?hl=es_419)

### Inferences
- Closed on-device models cover premium iOS and flagship Android only; mid/low-end Android (the majority in markets like India) is left to open models a developer ships inside their own app.
- Apple's 2-bit QAT + KV-sharing and Google's PLE/MatFormer are the reference techniques for fitting ~3B-class capability into phone RAM.

### Gaps
- No official Apple 2026 tech report found; 2026 model sizes/context unconfirmed.
- No public BFCL scores for Apple on-device model or Gemini Nano.
- The ML Kit device list varies between doc versions; check the live page.

## 4. Licenses: commercial use and derivatives

### Takeaway
Fully permissive (Apache 2.0 / MIT): **Qwen3/Qwen3.5, Gemma 4, Granite 4.0, SmolLM2/3, Phi-4-mini**. Permissive-with-conditions: **Gemma 3/3n/FunctionGemma (Gemma terms), Llama 3.2 (community license), LFM (lfm1.0)**. Non-commercial: **MobileLLM (all), xLAM/xLAM-2, Hammer2.1, Octopus v2, Arch-Function (likely)**.

### Cited Findings
- Qwen3.5: Apache 2.0 [V] — [HF](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- Gemma 4: Apache 2.0 [V] — [Google blog](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/?hl=pt)
- Granite 4.0 Nano: Apache 2.0 [V] — [VentureBeat](https://venturebeat.com/technology/ibms-open-source-granite-4-0-nano-ai-models-are-small-enough-to-run-locally)
- MobileLLM-Pro: FAIR non-commercial research license [V] — [HF](https://huggingface.co/facebook/MobileLLM-Pro/blob/main/README.md)
- Hammer2.1-3b: qwen-research license [V] — [HF](https://huggingface.co/MadeAgents/Hammer2.1-3b)
- LFM2.5: "lfm1.0" license [V]; the LFM Open License v1.0 permits free commercial use for organisations under ~$10M annual revenue [TK — verify] — [HF](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct); [Liquid license page](https://www.liquid.ai/lfm-license)
- SmolLM2/3 Apache 2.0; Phi-4-mini MIT; Llama 3.2 Community License (700M MAU cap, naming/attribution); Gemma 3 Gemma Terms of Use; xLAM CC-BY-NC-4.0; Octopus v2 CC-BY-NC-4.0 [TK] — see model card URLs in sections 1–2.

### Inferences
- For a solo developer who wants to publish a derivative commercially, the safest bases are Qwen3.5, Gemma 4, Granite 4.0 and SmolLM. Training data from xLAM's datasets (e.g. xlam-function-calling-60k) may carry its own license — check before using to train a commercial model.

### Gaps
- Exact current terms of the LFM license and Arch-Function license not verified this session.

## 5. Gaps in the market

### Takeaway
Under-served areas: (a) **reliable sub-500M tool callers** (only FunctionGemma, and it needs fine-tuning); (b) **Indian-language agentic models** — no small open tool caller targets Hindi/Telugu/Tamil etc.; (c) **multi-turn agentic reliability below 2B**; (d) **very-low-RAM (<2–3 GB) Android devices**, which closed models skip; (e) **permissively-licensed specialist tool-calling fine-tunes** (most specialists are non-commercial).

### Cited Findings
- FunctionGemma 270M baseline only 58% on Mobile Actions before fine-tuning; Parallel BFCL 39.0, Live Simple 36.2 — [Google blog](https://blog.google/technology/developers/functiongemma/); [model card](https://ai.google.dev/gemma/docs/functiongemma/model_card?hl=en)
- Qwen3.5-0.8B BFCL-V4 25.3, TAU2 11.6, and prone to thinking loops — [HF](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- xLAM-2 1B "far below" 3B on multi-turn — [ACL 2026](https://aclanthology.org/2026.aap-1.6.pdf)
- LFM2.5-1.2B supports 8 languages, none Indic — [HF](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct)
- Gemma 4 trained on >140 languages; MMMLU E2B 67.4 — [HF](https://huggingface.co/google/gemma-4-E2B-it) (general multilingual, not Indic-agentic specific)
- Sarvam Edge (2026): on-device Indic speech/translation stack (10 Indian languages in one model per Sarvam; 22+ per product page; overflow to India-hosted cloud); ~74M-param ASR; Sarvam's earlier Sarvam-1 was a 2B Indic LLM (2024, 4T tokens); its 30B/105B models are server-side — [Sarvam blog](https://www.sarvam.ai/blogs/sarvam-edge/); [Sarvam Edge product](https://www.sarvam.ai/products/edge); [Analytics Vidhya](https://www.analyticsvidhya.com/blog/2026/03/sarvam-edge/); [Sarvam-1 blog](https://www.sarvam.ai/blogs/sarvam-1); [Wikipedia](https://en.wikipedia.org/wiki/Sarvam_AI)
- Gemini Nano Prompt API limited to a short list of flagship devices — [ML Kit GenAI docs](https://developers.google.com/ml-kit/genai)

### Inferences
- The most defensible niche for a solo developer is **not a new general base model** (Qwen3.5/Gemma 4/LFM2.5 are hard to beat) but a **small (~0.3–1.5B), permissively licensed, Indic-multilingual, phone-action tool caller** fine-tuned from a permissive base (Qwen3.5-0.8B/2B, Gemma 4 E2B, Granite 4.0-350M/1B, or FunctionGemma), evaluated on BFCL V4 + a mobile-actions benchmark + Indic prompts.
- Multi-turn robustness and irrelevance detection (knowing when *not* to call) are where small models fail most; that is a measurable target.

### Gaps
- No benchmark found that measures tool calling in Indian languages specifically.
- No verified on-device latency/RAM comparisons across these models on the same low-end phone.
