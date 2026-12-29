# Training Pipeline and Costs for a Small (10M–1B) Agentic / Function-Calling LLM (as of Dec 2026)

Scope: training and data only (architecture, quantization and deployment are covered by other researchers). Hardware context: a solo developer with an Apple M2 MacBook (8 GB unified memory) plus Colab free T4, Colab Pro, Kaggle 2×T4, or A100/H100 rented by the hour.

Method note: compute estimates marked **[est.]** are my own back-of-envelope figures. They use the standard training-FLOPs rule FLOPs ≈ 6 × params × tokens and assume realistic utilization: about 400 effective TFLOPS per H100 (≈40% MFU on bf16) and about 15 effective TFLOPS per T4. I checked this rule against the SmolLM2-1.7B report: 6 × 1.7e9 × 11e12 ≈ 1.1e23 FLOPs, which matches the paper's stated "~1e23 FLOPs / ~$250k".

---

## 1. Pretraining from scratch: datasets, token counts, and cost

### Takeaway
Small open models are now heavily over-trained, far past Chinchilla-optimal: SmolLM2-135M saw 2T tokens, 360M saw 4T, MobileLLM-125M/350M saw 1T, FunctionGemma/Gemma-3-270M saw 6T. That costs thousands to tens of thousands of dollars of H100 time. At the other extreme, a GPT-2-124M-quality model on ~10B tokens costs about $15–$50 on a rented 8×H100 node (llm.c / nanochat). A 10–30M model on TinyStories or ~1B tokens of FineWeb-Edu is the only pretraining run that fits free Colab or Kaggle GPUs.

### Cited Findings
**Datasets and mixtures used by real small models**
- SmolLM2 token budgets: **135M → 2T tokens, 360M → 4T tokens, 1.7B → ~11T tokens** (about 2 epochs over the collected data). — [SmolLM2 paper (arXiv 2502.02737, HTML)](https://arxiv.org/html/2502.02737)
- The SmolLM2-1.7B mix ran in 4 stages:
  - Stage 1 (0–6T): English web as 60% FineWeb-Edu / 40% DCLM, plus 10% StarCoderData, no math.
  - Stage 2 (6–8T): 75% web, 20% code, 5% math (OWM).
  - Stage 3 (8–10T): about 10% math (InfiMM-WebMath + OWM); Stack-Edu replaces StarCoderData; web shifts to 40/60 FineWeb-Edu/DCLM.
  - Stage 4 decay (10–11T): 14% math (incl. FineMath 4+), 24% Stack-Edu, 58% web, 4% Cosmopedia v2.
  - Context extension from 2k to 8k used DCLM, FineWeb-Edu and Dolma books, with RoPE θ = 130k.
  — [SmolLM2 paper](https://arxiv.org/html/2502.02737)
- The SmolLM2 135M/360M models used a **single stage**. Their DCLM was filtered with the FineWeb-Edu classifier: score-0 samples dropped, scores 1–2 downsampled. Stack-Edu, InfiMM-WebMath, FineMath and Cosmopedia were included from the start. — [SmolLM2 paper](https://arxiv.org/html/2502.02737)
- The SmolLM2 paper introduced and released the **FineMath, Stack-Edu and SmolTalk** datasets. — [arXiv abstract 2502.02737](https://arxiv.org/abs/2502.02737)
- SmolLM2-1.7B was trained on **256 H100s** with nanotron, about **1e23 FLOPs ≈ $250,000** of GPU compute. — [SmolLM2 paper](https://arxiv.org/html/2502.02737)
- MobileLLM-125M and 350M were trained on **1T tokens**. The repo estimates **~3 days (125M), ~6 days (350M), ~8 days (600M), ~12 days (1B), ~18 days (1.5B) on 32× A100-80G** for 1T tokens. The paper's exploratory runs used 0.25T tokens (120k iterations); the final models used 1T tokens (480k iterations, batch 32 per GPU). — [MobileLLM GitHub](https://github.com/facebookresearch/MobileLLM); [MobileLLM paper](https://arxiv.org/pdf/2402.14905); [HF model card](https://huggingface.co/facebook/MobileLLM-1B)
- FunctionGemma (270M, based on Gemma 3 270M) was trained on **6T tokens** (knowledge cutoff Aug 2024) on TPUv4p/v5p/v5e. The mix included public tool definitions and tool-use interactions: prompts, calls, function responses, and summaries or clarifications. — [FunctionGemma model card](https://gemma.ai/models/functiongemma/model-card/)
- Llama 3.2 1B/3B were pretrained on **up to 9T tokens**. — [PyTorch blog (citing the model card)](https://pytorch.org/blog/llama-into-torchtune/)

**Low-cost reference runs (the solo-developer scale)**
- **llm.c (May 2024):** GPT-2 124M (12 layers, 12 heads, d=768) on **10B FineWeb tokens** took **~90 min on 8×A100-80GB SXM ≈ $20** (Lambda, ~$14/hr node). The same run takes **45 min on 8×H100**. HellaSwag was 29.9 vs 29.4 for the original GPT-2 124M. — [Simon Willison summary of Karpathy's llm.c discussion #481](https://simonwillison.net/2024/May/28/reproducing-gpt-2); [GIGAZINE](https://gigazine.net/gsc_news/en/20240529-gpt-2-90-minutes); [llm.c repo](https://github.com/karpathy/llm.c)
- **modded-nanogpt:** reached the llm.c 124M target loss (3.28 val loss) in **4.4 min on 8×H100 using ~0.75B tokens** in its early versions, and **~3 min by Jan 2025** (record #21: 2.933 min). — [modded-nanogpt repo](https://github.com/KellerJordan/modded-nanogpt); [LessWrong history](https://www.lesswrong.com/posts/j3gp8tebQiFJqzBgg/how-the-nanogpt-speedrun-wr-dropped-by-20-in-3-months)
  - Secondary sources claim **sub-90-second** records in 2026, and one news item claims 6.7 s using CPU retrieval. I did not verify these against the repo's record table. — [DeepWiki](https://deepwiki.com/KellerJordan/modded-nanogpt); [Hermes AI news](https://hermes-ai.net/news/herman-brunborg-smashes-modded-nanogpt-record-by-83-with-cpu-retrieval/)
- **nanochat (Karpathy):** a full ChatGPT-style pipeline (tokenizer, pretrain, SFT, RL, chat UI).
  - It trains a GPT-2-capability model (CORE ≥ 0.2565, depth ≈ 26, ~4e19 FLOPs) for **~$48 (~2 h on an 8×H100 node at ~$3/GPU-hr)**, or **~$15 on spot**. GPT-2 originally cost ~$43,000 in 2019.
  - Leaderboard: 3.04 h (Jan 29 2026) → **1.65 h (Mar 14 2026)**.
  - Pretraining data switched to **NVIDIA ClimbMix** in Mar 2026 (previously FineWeb). SFT uses **SmolTalk**. The repo includes ARC/GSM8K/MMLU/HumanEval tasks, a `chat_rl.py` RL stage, and a Python-execution tool (`execution.py`).
  - A single GPU works via gradient accumulation (~8× slower). A `runcpu.sh` script trains a tiny model on CPU/MPS in "a few ten minutes", with a warning that results are weak.
  - The README names the speedrun script "~$100 nanochat d20", which conflicts with "depth ≈ 26" for GPT-2 parity.
  — [nanochat repo](https://github.com/karpathy/nanochat)

**GPU prices (late 2026)**
- RunPod H100 SXM: **$4.39/hr Secure Cloud** (Dec 2 2026 check), **~$2.69/hr Community**, H100 PCIe from ~$1.99. RunPod A100 SXM: **$2.19 Secure / from $1.39 Community**. — [RunPod pricing](https://www.runpod.io/gpu-cloud/pricing); [tech-insider comparison](https://tech-insider.org/runpod-vs-lambda-vs-vast-ai-2026/)
- Lambda 8×H100: ~$4.59/GPU-hr (Dec 2026 check); earlier in 2026, $2.99–3.99. CoreWeave 8×H100 HGX: $64.56/hr ($8.07/GPU). — [tech-insider](https://tech-insider.org/runpod-vs-lambda-vs-vast-ai-2026/); [dev.to comparison](https://dev.to/jovan_chan_9500711396d4e6/cloud-gpu-pricing-compared-runpod-vs-vastai-vs-lambda-labs-2026-35bn)
- Vast.ai (marketplace, volatile): median H100 SXM ~$2.00/hr (low ~$1.53); A100-80GB from ~$0.80, spot floor ~$0.39. — [hackceleration GPU pricing index](https://hackceleration.com/labs/pricing-index/gpu-cloud-pricing); [d-central price index](https://d-central.tech/cloud-gpu-pricing/)

### Inferences
- **Cost table [est.]**, using 6ND, ~400 eff. TFLOPS/H100 at ~$2–4/hr, and ~15 eff. TFLOPS/T4:

| Model | Tokens | FLOPs | H100-hrs | $ (rented) | Free T4 time |
|---|---|---|---|---|---|
| 10M (TinyStories-scale) | 0.5B | 3e16 | <0.1 | <$1 | ~0.5 h |
| 30M, Chinchilla (20 tok/param) | 0.6B | 1.1e17 | ~0.1 | ~$0.5 | ~2 h |
| 30M, over-trained | 3B | 5.4e17 | ~0.4 | ~$1–2 | ~10 h (several Kaggle sessions) |
| 125M, GPT-2 parity (llm.c/nanochat recipe) | 10B | 7.4e18 | ~5–6 | **$15–50** | ~140 h (impractical) |
| 125M, MobileLLM recipe | 1T | 7.5e20 | ~520 | ~$1–2k (A100 estimate from MobileLLM: 2,304 A100-hrs ≈ $3–5k) | — |
| 135M, SmolLM2 recipe | 2T | 1.6e21 | ~1,100 | **~$2.5–5k** | — |
| 350M, MobileLLM recipe | 1T | 2.1e21 | ~1,500 (MobileLLM: 4,608 A100-hrs ≈ $6–10k) | ~$3–10k | — |
| 360M, SmolLM2 recipe | 4T | 8.6e21 | ~6,000 | **~$12–25k** | — |
| 1B | 2T | 1.2e22 | ~8,300 | ~$17–35k | — |

- Real-world MFU on T4/Colab for small models is often below my assumption: short sequences, no FlashAttention-2 on Turing, fp16 only (no bf16). T4 times could easily be 2× longer.
- The **solo-dev sweet spot for from-scratch pretraining** is a **10–50M model on 0.5–3B tokens** (TinyStories, or a FineWeb-Edu / SmolLM-Corpus sample) on Kaggle/Colab, or a **~125M GPT-2-class model on 10B tokens for ~$15–50** on a rented 8×H100 node using nanochat or modded-nanogpt code. Matching SmolLM2-135M quality (2T tokens) would cost thousands of dollars, which is why fine-tuning an existing base is the practical route to quality.
- The M2 8 GB can pretrain only toy models, around 1–20M params (e.g. nanochat `runcpu.sh` / MPS, or MLX). It is a learning and debugging device, not a training platform.

### Gaps
- No primary source fetched for SmolLM2-135M/360M GPU-hours. The paper gives only 1.7B compute, so the 135M/360M figures above are extrapolations.
- I did not fetch the TinyStories, Cosmopedia, DCLM or The Stack v2 dataset cards this session (sizes not verified here). Commonly cited figures (FineWeb-Edu ≈ 1.3T tokens; SmolLM-Corpus = Cosmopedia v2 ~28B + FineWeb-Edu-dedup ~220B + Python-Edu ~4B) are from memory and should be checked on the HF dataset cards.
- Colab free and Kaggle quotas were not verified this session: T4 16 GB, sessions up to ~12 h, and Kaggle's ~30 GPU-hours/week with 2×T4 are commonly cited but unconfirmed here.
- The current modded-nanogpt record (late 2026) is unverified.

---

## 2. Knowledge distillation and pruning + distillation

### Takeaway
Industry small models are rarely trained "from scratch alone". Llama 3.2 1B/3B and the Minitron models were **pruned from larger models and then recovered with logit distillation**, and Gemma-family small models also use teacher logits. For a solo developer, the affordable form is **synthetic-data distillation**: have a big model generate or verify tool-call examples, then fine-tune the small model on them. Logit distillation at pretraining scale needs the teacher running over billions of tokens, which is out of budget. Small-scale logit-KD during SFT is feasible (torchtune has a recipe).

### Cited Findings
- **Llama 3.2 1B/3B** used logits from Llama 3.1 8B and 70B as token-level targets during pretraining, to recover performance after pruning. Pretraining used up to 9T tokens. — [PyTorch blog](https://pytorch.org/blog/llama-into-torchtune/)
- **Minitron (NVIDIA)** pruned Llama 3.1 8B to 4B (width/depth pruning), then distilled using **forward KL divergence on teacher/student logits only**. — [NVIDIA blog](https://developer.nvidia.com/blog/how-to-prune-and-distill-llama-3-1-8b-to-an-nvidia-llama-3-1-minitron-4b-model); [Minitron paper arXiv 2408.11796](https://arxiv.org/html/2408.11796v3)
- **torchtune knowledge-distillation recipe** distills Llama 3.1 8B into Llama 3.2 1B during fine-tuning. Gains are small and mixed across benchmarks. — [PyTorch blog](https://pytorch.org/blog/llama-into-torchtune/)
- **Synthetic-data distillation, real costs:**
  - TinyAgent generated its 80K/1K/1K train/val/test function-calling set with **GPT-4-Turbo for ~$500**. — [BAIR TinyAgent blog](https://bair.berkeley.edu/blog/2024/05/29/tiny-agent/)
  - Octopus v2 generated data with **Google Gemini** at **~$0.0224 per 1,000 data points per API**. — [Octopus v2 paper](https://arxiv.org/html/2404.01744)

### Inferences
- For a phone-action agent, synthetic-data distillation is the highest-leverage, lowest-cost step: tens to low hundreds of dollars of API spend for 10k–100k verified examples. Logit distillation could be added cheaply at SFT time if teacher and student share a tokenizer, e.g. a Qwen-family teacher with a Qwen-family student, or Gemma 3 4B/12B → Gemma 3 270M.
- Pruning + distillation (Minitron-style) is a research-grade, multi-GPU effort. It is not a realistic first project on Colab or M2.

### Gaps
- I did not fetch Gemma 3 technical-report details on its distillation method (teacher, number of logits kept), so I can't cite them.

---

## 3. Supervised fine-tuning for function calling: datasets, formats, and proven recipes

### Takeaway
Many open, verified function-calling datasets exist: xLAM/APIGen-60k, APIGen-MT-5k, ToolACE, Glaive v2, Hermes FC, When2Call, and Google's Mobile Actions. Proven small-model recipes show that a **narrow, domain-specific SFT set of tens of thousands of examples, with negative/irrelevant-tool examples, lifts a 270M–2B model from poor to ≥80–99% accuracy on its own tool set**:
- Octopus v2 (2B): 99.5% on 20 Android APIs.
- TinyAgent-1.1B: 12.7% → 78.9–80% on 16 macOS tools.
- FunctionGemma-270M: 58% → 85% on Mobile Actions.

### Cited Findings
**Datasets**
- **xlam-function-calling-60k (APIGen)** and **APIGen-MT-5k** (multi-turn, simulated agent–human interplay) are the training data for Salesforce's **xLAM-2** family, including **xLAM-2-1b-fc-r** (Qwen2.5 base, 32k context). The 8B card is **CC-BY-NC-4.0**, so check licenses for commercial use. — [xLAM-2-8b card](https://huggingface.co/Salesforce/Llama-xLAM-2-8b-fc-r); [APIGen paper](https://arxiv.org/pdf/2406.18518); [APIGen-MT paper](https://arxiv.org/pdf/2504.03601)
- On τ-bench, **xLAM-2-1b-fc-r scored 43.12%**, which the authors compare favourably with o1 (36%) and GPT-4o FC mode (41%). — [APIGen-MT paper](https://arxiv.org/pdf/2504.03601)
- The older **xLAM-1b-fc-r** (1.35B) scored **75.43% on BFCL v2** (32nd place, Sept 2024 snapshot). — [xLAM paper](https://arxiv.org/pdf/2409.03215); [xLAM-1b-fc-r card](https://huggingface.co/Salesforce/xLAM-1b-fc-r)
- **SmolLM2's SFT** used SmolTalk, which included **APIGen-Function-Calling (80k samples)** for the 1.7B model. The **135M/360M SFT removed function-calling data** (filtered SmolTalk). Other details:
  - SFT: 2 epochs, batch 128, seq 8192, LR 3e-4.
  - DPO: UltraFeedback, 2 epochs, LR 1e-6, β = 0.5.
  — [SmolLM2 paper](https://arxiv.org/html/2502.02737)
- **ToolACE** built an API pool of **26,507 APIs** with a self-evolution synthesis process. Dialogs come from multi-agent interaction and pass dual-layer (rule + model) verification. It trained an 8B model that the authors say rivals GPT-4 on BFCL; only a subset of the data is public. — [ToolACE arXiv 2409.00920](https://arxiv.org/abs/2409.00920)
- **Hammer** is a model family "for on-device function calling". It uses **function masking** to reduce reliance on function and parameter naming, plus an **irrelevance-augmented dataset**, and the authors open-sourced the dataset and tuning framework. — [Hammer arXiv 2410.04587](https://arxiv.org/abs/2410.04587)
- **When2Call (NVIDIA, Apr 2025)** is a benchmark plus training set for *when not* to call a tool: asking follow-ups, refusing, or answering directly. It includes a preference-optimization recipe that beats plain SFT. — [When2Call arXiv 2504.18851](https://arxiv.org/abs/2504.18851); [GitHub](https://github.com/NVIDIA/When2Call)
- **Google Mobile Actions dataset** is on Hugging Face. Each sample has tool definitions, a system prompt with context (date/time), a user request (e.g. "turn on the flashlight"), and the expected function call(s). The official Colab fine-tunes FunctionGemma with **HF TRL** and exports to `.litertlm` for the AI Edge Gallery app. — [Google guide](https://ai.google.dev/gemma/docs/mobile-actions)

**Proven small-model recipes**
- **Octopus v2 ("functional tokens")**:
  - Base Gemma-2B, **20 Android APIs**. Each function gets a new special token `<nexa_0>`…`<nexa_N-1>` plus `<nexa_end>`; these are added to the tokenizer and the LM head is expanded by N.
  - Data: Gemini generates single-API queries plus arguments, plus **negative samples** (unrelated queries/functions), with Gemini verification and regeneration.
  - Samples per API: 1,000 (Octopus-0/1), 500 (Octopus-2), 100 (Octopus-3).
  - Training: full fine-tuning with AdamW, LR 5e-5, 3 epochs; or LoRA r=16, α=32 on q/k/v/o/up/down.
  - Results: **99.524% (full) / 99.048% (LoRA) accuracy at 0.37–0.38 s**, vs GPT-4 at 98.571% / 1.02 s. On-phone with quantization, 1.1–1.7 s per call. The authors claim a 95% context-length reduction (function descriptions no longer need to sit in the prompt).
  — [Octopus v2 paper](https://arxiv.org/html/2404.01744)
- **TinyAgent (Berkeley BAIR)**:
  - Models: TinyLlama-1.1B-32k and Wizard-2-7B, with **16 macOS tools** (email, contacts, SMS, calendar, notes, reminders, files, Zoom) via AppleScript. The output is an LLMCompiler-style function-calling *plan*, i.e. a graph.
  - Data: 80K train examples generated by GPT-4-Turbo (~$500), sanity-checked for graph feasibility, names and arg types. Prompts include irrelevant tools as negatives, and in-context examples are retrieved by RAG.
  - Training: LoRA, 3 epochs, LR 7e-5.
  - Results: 1.1B went **12.71% → 78.89%**; 7B went 41.25% → 83.09%.
  - **ToolRAG:** a fine-tuned DeBERTa-v3-small does 16-way multi-label tool selection (recall 0.998, ~3.97 tools/query). It halves prompt length (2,762 → 1,397 tokens) and raises success to 80.06% / 84.95%.
  - **4-bit (group 32) with QAT** via llama.cpp: 1.1B is 0.68 GB, 2.9 s latency, 80.35% success, vs GPT-4-Turbo at 79.08%.
  — [BAIR blog](https://bair.berkeley.edu/blog/2024/05/29/tiny-agent/)
- **FunctionGemma 270M**:
  - Uses a distinct chat format from Gemma 3 (see Google's formatting guide), with 32K context.
  - 0-shot BFCL: Simple 61.6, Multiple 63.5, Parallel 39, Parallel-Multiple 29.5, Live Simple 36.2, Live Multiple 25.7, Relevance 61.1, Irrelevance 73.7.
  - Mobile Actions: **58% base → 85% after fine-tuning**. Google says task-specific fine-tuning is needed for best accuracy.
  — [FunctionGemma model card](https://gemma.ai/models/functiongemma/model-card/)

### Inferences
- **Output-format choice:**
  - **JSON-in-special-tags** (Hermes/Qwen `<tool_call>{json}</tool_call>` style, or FunctionGemma's own format) keeps the model general and compatible with existing tooling.
  - **Octopus-style functional tokens** are best for a *fixed, small* tool set: shortest outputs and prompts, highest accuracy. But every new tool needs retraining.
  - A hybrid is a reasonable fit for a phone agent: a fixed core set of phone actions (functional tokens or a fixed schema) plus ToolRAG for extensibility.
- Every successful recipe included **negative / irrelevant-tool examples** (Octopus, TinyAgent, Hammer, When2Call). This is essential for small models, which otherwise over-call tools.
- **Realistic data budget for a phone-action model:** about 100–1,000 examples per action, times 20–50 actions, gives roughly 10k–50k examples, plus 10–20% negatives and multi-turn clarifications. Generating that with a frontier API should cost tens to a few hundred dollars, by analogy with TinyAgent's $500 for 80k with GPT-4-Turbo in 2024; prices have since fallen.
- **SFT compute [est.]:** 50k examples × ~500 tokens ≈ 25M tokens per epoch, 3 epochs ≈ 75M tokens. For a 270M model that is 6 × 2.7e8 × 7.5e7 ≈ 1.2e17 FLOPs, about **2–4 h on a single T4** for full fine-tuning, or **<15 min on one H100 (<$1)**. LoRA on 1B-class models is the same order of magnitude. This all fits free Colab or Kaggle.

### Gaps
- I did not fetch the Glaive function-calling v2, NousResearch Hermes function-calling, or Mobile Actions dataset cards, so no verified sizes or licenses. From memory: Glaive v2 ≈ 113k samples, Hermes FC v1 ≈ 11.6k. Unverified.
- I did not fetch ToolACE's exact released-dataset size, or Hammer's dataset size and BFCL numbers.
- I found no BFCL v3/v4 score for xLAM-2-1b. Check the live [BFCL leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html).

---

## 4. Preference tuning and RL with verifiable rewards for tool calling

### Takeaway
Tool calling suits **RL with verifiable rewards**: the reward is just "is the call valid JSON/format, and do function name plus arguments match the ground truth". GRPO with a binary reward (Nemotron-Tool-N1) beat GPT-4o on BFCL/API-Bank at 7B/14B, and pure RL was not clearly worse than SFT→RL. DPO on correct-vs-incorrect calls, or When2Call-style call-vs-don't-call preferences, is the cheaper alternative. At ≤1B scale, RL is feasible on a single rented GPU or a Colab T4 with Unsloth, but evidence of gains at sub-1B scale is thin.

### Cited Findings
- **Nemotron-Research-Tool-N1** (NVIDIA, ICLR 2026) uses GRPO on standard SFT tool-calling data (queries plus candidate tools). The model produces structured reasoning plus tool calls, scored by a **binary reward checking only format validity and functional correctness**. No annotated reasoning traces are needed. Built on Qwen2.5-7B/14B-Instruct, it is SOTA on BFCL and API-Bank, beating GPT-4o. The paper reports that SFT-then-RL does not necessarily beat pure RL. — [arXiv 2505.00024](https://arxiv.org/html/2505.00024v1); [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/93b3d975f9a2448964a906199db98a9d-Abstract-Conference.html)
- **When2Call** reports that preference optimization (on call / ask / refuse decisions) improves over SFT alone. — [When2Call](https://arxiv.org/abs/2504.18851)
- **SmolLM2 DPO** used UltraFeedback (general preferences, not tool-specific): LR 1e-6, β = 0.5. — [SmolLM2 paper](https://arxiv.org/html/2502.02737)
- **nanochat** includes an RL stage (`chat_rl.py`), so the full pretrain → SFT → RL loop is demonstrated end to end at hobby scale. — [nanochat](https://github.com/karpathy/nanochat)

### Inferences
- **Recommended order for a small phone agent:**
  1. SFT on verified synthetic data, including negatives.
  2. DPO on pairs: correct call vs common error (wrong tool, missing argument, hallucinated argument, calling when it should ask).
  3. Optionally GRPO with a programmatic reward: parse JSON → exact or AST match on name and arguments, plus a bonus for correctly abstaining.
  - The reward function can reuse the BFCL-style AST checker.
- GRPO needs multiple sampled completions per prompt (e.g. 4–8). Memory and time are several times SFT, but a 270M–1B model with LoRA should fit a T4 or a single A100. [est.; Unsloth publishes GRPO Colab notebooks, but I did not verify memory numbers]

### Gaps
- I found no primary source on GRPO for tool calling at ≤1B params (ToolRL / Qwen-0.5B results were not retrieved).
- Unsloth GRPO memory needs for 1B models were not verified.

---

## 5. Fine-tuning existing bases with LoRA/QLoRA: tools, memory, speed (M2 8 GB vs T4)

### Takeaway
LoRA/QLoRA on a 135M–1B base fits easily on a free T4 (16 GB) and, carefully, on an M2 with 8 GB via MLX-LM. Unsloth lists a 3B QLoRA minimum of ~3.5 GB VRAM, and measured QLoRA peaks for 1–3B at 2k context are ~4–6 GB. On the M2 8 GB, expect low hundreds of tokens/s at best (an M1 Max 32 GB did ~250 tok/s), so the M2 suits small experiments and adapter iteration. Real training runs belong on Colab, Kaggle, or a rented GPU.

### Cited Findings
- **Unsloth official minimums:** a 3B model needs **3.5 GB (QLoRA 4-bit) / 8 GB (LoRA 16-bit)**, described as absolute minimums; batch size and context raise them. — [Unsloth requirements](https://docs.unsloth.ai/get-started/beginner-start-here/unsloth-requirements)
- **Measured peak reserved VRAM** for QLoRA at seq 2048, small batch: **1B–3B ≈ 4–6 GB**. — [computingforgeeks Unsloth QLoRA guide](https://computingforgeeks.com/fine-tune-llm-unsloth-qlora/)
- **MLX LoRA throughput:** **~250 tokens/s on an M1 Max 32 GB** (batch 1, 4 LoRA layers) and ~475 tok/s on an M2 Ultra. — [mlx-examples LoRA README](https://github.com/ml-explore/mlx-examples/blob/main/lora)
- MLX-LM memory levers: `--grad-checkpoint`; fewer LoRA layers (e.g. 4–8 instead of the default 16, with some possible quality loss); 4-bit base (QLoRA). Recommended practice: run `--iters 50 --batch-size 1` and read the printed peak memory. — [MLX-LM / KDnuggets guide](https://kdnuggets.com/fine-tuning-language-models-on-apple-silicon-with-mlx)
- The **Google FunctionGemma Mobile Actions Colab** uses **HF TRL** SFT end to end and exports for on-device use, showing the 270M full pipeline runs in a standard Colab. — [Google guide](https://ai.google.dev/gemma/docs/mobile-actions)
- Octopus v2 showed **LoRA (r=16) nearly matched full fine-tuning**: 99.05% vs 99.52%. — [Octopus v2](https://arxiv.org/html/2404.01744)

### Inferences
- **M2 8 GB:** a practical ceiling is LoRA on ≤1B models in bf16, or QLoRA on ~1–3B with batch 1 and short sequences (≤1–2k), in MLX-LM.
  - About 3–5 GB is typically lost to macOS and other apps, so swapping will slow things down.
  - **Throughput [est.]:** for a 270M–500M model, a few hundred tok/s. A 25M-token SFT epoch would take about a day, which is too slow for the main run but fine for prototyping on 1–5k examples.
- **Colab free T4 / Kaggle 2×T4:** full fine-tuning of ≤360M, or LoRA/QLoRA of ≤3B, is comfortable. The T4 lacks bf16 and FlashAttention-2 (Turing), so use fp16 with Unsloth's or SDPA kernels.
- **Rented A100/H100:** full SFT of a 270M–1B model on ~75M tokens takes minutes to an hour, under $5.
- **Tool choice:**
  - **Unsloth:** fastest and lowest-memory on a single NVIDIA GPU, with GRPO notebooks.
  - **TRL:** reference SFT/DPO/GRPO trainers, used by Google's notebook.
  - **Axolotl:** YAML configs and multi-GPU.
  - **MLX-LM:** the only good option on the Mac.

### Gaps
- No measured MLX-LM LoRA benchmark for an M2 with 8 GB was found.
- No first-party T4 tokens/s figures for Unsloth on 270M–1B models were found.

---

## 6. Evaluation

### Takeaway
Use **BFCL** (single, parallel, multiple, live, relevance/irrelevance; AST-based checking) as the public benchmark, **τ-bench** for multi-turn agentic tasks, **When2Call** for abstention, and **IFEval** for general instruction following. The most important eval is a **custom held-out phone-action set**, as in Octopus, TinyAgent and Mobile Actions. Small models score well on their own domain but poorly on broad benchmarks: FunctionGemma gets 61.6 on BFCL Simple but only 20–36 on Live categories.

### Cited Findings
- FunctionGemma 270M BFCL numbers (see section 3) show a large gap between synthetic "Simple" (61.6) and "Live" (20.8–36.2) categories. — [FunctionGemma card](https://gemma.ai/models/functiongemma/model-card/)
- xLAM-2-1b scored 43.12% on τ-bench. — [APIGen-MT](https://arxiv.org/pdf/2504.03601)
- TinyAgent evaluated on a 1K held-out set of its own tools, with "success rate" measured as a correct function-calling plan graph. — [BAIR](https://bair.berkeley.edu/blog/2024/05/29/tiny-agent/)
- Octopus v2 evaluated accuracy plus latency on its 20 Android APIs. — [Octopus v2](https://arxiv.org/html/2404.01744)
- When2Call ships test files and builds on BFCL data. — [When2Call README](https://gitee.com/mirrors_NVIDIA/When2Call)
- HammerBench is a fine-grained function-calling evaluation for **mobile-assistant scenarios**. — [HammerBench arXiv 2412.16516](https://arxiv.org/html/2412.16516v2)

### Inferences
- The custom eval should report:
  - exact-match tool selection
  - argument-level F1 / AST match
  - irrelevance and abstention accuracy
  - multi-turn clarification success
  - on-device latency
- Each metric should be split by in-distribution phrasing vs paraphrased or noisy (ASR-like) user inputs.

### Gaps
- I did not fetch the current BFCL v4 leaderboard numbers for sub-1B models (Qwen3-0.6B, Hammer2.1-0.5B, xLAM-2-1b).

---

## 7. Recommended approach: train from scratch vs fine-tune an existing base

### Takeaway
**Fine-tune an existing 135M–1B base** (FunctionGemma-270M, Gemma 3 270M, SmolLM2-360M, Qwen-family 0.5–0.6B, xLAM-2-1b). It is the only route to production-quality tool calling on this budget: such bases already embed 2–9T tokens of pretraining, worth roughly $2k–$35k+. Domain SFT for a fixed phone-action set reaches about 80–99% task accuracy for <$50 of compute.
**Training a tiny model from scratch** (10–125M) costs $0–$50 and gives full ownership and learning value. But on 0.5–10B tokens it will have GPT-2-level language skill. At best it can map a narrow set of phone commands to fixed function calls, essentially a learned semantic parser or classifier. It will not handle open-ended agentic dialogue.

### Cited Findings
- A GPT-2-capability model costs $15–$48 (nanochat) or ~$20 (llm.c) to pretrain. — [nanochat](https://github.com/karpathy/nanochat); [Simon Willison / llm.c](https://simonwillison.net/2024/May/28/reproducing-gpt-2)
- SmolLM2-1.7B cost ~$250k of compute. The smaller bases use 2–6T tokens. — [SmolLM2](https://arxiv.org/html/2502.02737); [FunctionGemma](https://gemma.ai/models/functiongemma/model-card/)
- **Fine-tuned small-model results on narrow tool sets:**
  - Octopus-2B: 99.5%. — [Octopus v2](https://arxiv.org/html/2404.01744)
  - TinyAgent-1.1B: 80%, beating GPT-4-Turbo's 79%. — [BAIR](https://bair.berkeley.edu/blog/2024/05/29/tiny-agent/)
  - FunctionGemma-270M: 85% on Mobile Actions. — [FunctionGemma](https://gemma.ai/models/functiongemma/model-card/)
- Even 270M bases trained on 6T tokens score only ~21–36 on BFCL Live categories, so broad generalization is hard at this size. — [FunctionGemma card](https://gemma.ai/models/functiongemma/model-card/)
- The SmolLM2 team **removed function-calling data from the 135M/360M SFT**, which suggests they judged those sizes weak for general function calling. — [SmolLM2](https://arxiv.org/html/2502.02737)

### Inferences
**Suggested pipeline and budget for the solo developer [est.]**
1. **Learning track (optional, $0–50):**
   - Pretrain a 10–30M model on TinyStories or a 1–3B-token FineWeb-Edu sample on Kaggle/Colab, or a GPT-2-124M via nanochat/modded-nanogpt on a rented 8×H100 for about 1–2 h.
   - Then SFT it on a narrow phone-action set using functional tokens to see the full loop.
   - Expected result: works on in-distribution commands, brittle on paraphrases.
2. **Product track (recommended):**
   - Base: FunctionGemma-270M (purpose-built for on-device function calling, Mobile Actions recipe available) or a 0.5–1B Qwen/xLAM-2/Hammer-style base.
   - Data:
     - (a) a curated mix of xLAM-60k, APIGen-MT-5k, When2Call, Hermes/Glaive and Mobile Actions (check licenses: xLAM is CC-BY-NC);
     - (b) 10k–50k synthetic phone-action examples from a frontier model, with programmatic validation and 10–20% negatives/clarifications (~$20–300 API cost).
   - Compute: SFT (full for ≤360M, LoRA for ≤1B) on Colab/Kaggle T4 (free, a few hours) or an H100 (<$5). Then DPO on error pairs, and optionally GRPO with an AST-match reward on an A100/H100 for ~$5–30.
   - Eval: custom phone-action test set, plus BFCL subset, When2Call and IFEval.
   - Iterate on the M2 with MLX-LM using tiny subsets.
   - **Total cash ≈ $50–400**, dominated by synthetic-data API costs, not GPU.
3. **Hybrid quality booster:** a small tool retriever (TinyAgent's DeBERTa ToolRAG) to cut prompt length roughly in half, since on-device context and latency are tight.

### Gaps
- No source directly compares a from-scratch ~30–125M model fine-tuned on phone actions against a fine-tuned 270M pretrained base on the same eval. The quality gap above is inferred from general scaling evidence, not measured.
- Synthetic-data API cost in late 2026 prices was not verified (TinyAgent's $500 figure is from 2024 GPT-4-Turbo pricing).
