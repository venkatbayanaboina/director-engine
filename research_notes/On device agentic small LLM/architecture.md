# Architecture of Small (sub-1B) On-Device LLMs — design choices and example configs (as of Dec 2026)

Method note: Configs for SmolLM2, Qwen3, LFM2 and SmolLM3 were read directly from Hugging Face `config.json` files. Gemma 3 270M / 1B and Gemma 3n configs come from Unsloth's ungated mirrors, because the Google repos are gated. The Meta MobileLLM repos are gated too, so their configs come from the papers. Parameter, memory and KV-cache numbers marked "(computed)" come from my own arithmetic using the standard Llama-style formulas below. Where the published counts exist, they match: SmolLM2-135M 134.5M, MobileLLM-125M 124.6M, MobileLLM-R1-140M 140.2M, R1-360M 359.4M, Gemma 3 270M ≈268M (≈168M of it embedding), Qwen3-0.6B ≈596M. That match supports the formulas.

Formulas used (Llama-style decoder, no biases, SwiGLU, tied embeddings):
- Attention params per layer = d·(n_h·h) [Q] + 2·d·(n_kv·h) [K,V] + (n_h·h)·d [O], where h = head_dim
- FFN params per layer (SwiGLU/GeGLU, 3 matrices) = 3·d·d_ff
- Embedding = V·d (×2 if not tied)
- KV cache bytes = 2 (K and V) × layers_with_KV × n_kv × h × context × bytes_per_element
- Weight memory ≈ params × {2 bytes fp16/bf16, 1 byte int8, ~0.5 byte int4}, plus quantization scale overhead

---

## 1. Building blocks of a modern decoder-only transformer, and their variants

### Takeaway
Almost every 2025–2026 small open model uses the same "Llama recipe": pre-norm RMSNorm, RoPE, SwiGLU (or GeGLU) FFN, GQA and tied embeddings. The common additions on top are QK-norm, sliding-window/global layer mixes (Gemma 3) and occasional NoPE layers (SmolLM3). MLA exists but is not used at sub-1B scale. For a phone-first model, pick the Llama recipe plus QK-norm and optionally a sliding-window mix. Each of these pieces is a well-supported op.

### Cited Findings
- **Layer anatomy:** Each block is x → RMSNorm → attention → +residual → RMSNorm → FFN → +residual (pre-norm). Qwen3 explicitly keeps "GQA, SwiGLU, RoPE, and pre-normalized RMSNorm", drops the QKV bias of Qwen2, and adds QK-Norm "to ensure stable training" — [Qwen3 Technical Report](https://arxiv.org/html/2505.09388)
- **QK-Norm** is an extra RMSNorm applied to queries and keys inside attention, before RoPE. OLMo 2 and Qwen3 use it, and it traces back to the 2023 Scaling Vision Transformers work — [Raschka, The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)
- MobileLLM-R1 adds **QK-norm** on top of the MobileLLM design "to mitigate self-attention training instabilities"; it also keeps tied embeddings — [MobileLLM-R1 paper](https://arxiv.org/html/2509.24945)
- **Norm placement variants:** Gemma 3 uses RMSNorm both before and after attention/FFN, a mix of pre-norm and post-norm. OLMo 2 uses post-norm inside the residual — [Raschka](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)
- **SwiGLU vs a vanilla FFN:** In MobileLLM, SwiGLU raised the 125M zero-shot average from 42.6 to 43.9 (+1.3), with a similar +1.3 at 350M (47.4→48.7) — [MobileLLM paper (HTML v2)](https://arxiv.org/html/2402.14905v2)
- **GQA:** MobileLLM found 16 query heads best. Cutting KV heads from 16 to 4 kept 125M accuracy "comparable", and at 350M it cost only 0.2 points while shrinking the model by ~10%. Adopting GQA and reinvesting the saved params into width raised 125M accuracy 44.6→45.0 — [MobileLLM](https://arxiv.org/html/2402.14905v2). Original GQA paper: [Ainslie et al. 2023](https://arxiv.org/abs/2305.13245)
- **Gemma uses GeGLU** (`hidden_activation: gelu_pytorch_tanh`), while Llama-family models (SmolLM2, Qwen3) use SiLU/SwiGLU (`hidden_act: silu`) — [Gemma 3 270M config (Unsloth mirror)](https://huggingface.co/unsloth/gemma-3-270m/blob/main/config.json); [SmolLM2-135M config](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json)
- **Multi-query attention at small scale:** Gemma 3 270M and Gemma 3 1B both use `num_key_value_heads: 1` (MQA), with head_dim 256 and 4 query heads — [Gemma 3 270M config](https://huggingface.co/unsloth/gemma-3-270m/blob/main/config.json); [Gemma 3 1B config](https://huggingface.co/unsloth/gemma-3-1b-it/blob/main/config.json)
- **Sliding-window + global attention (Gemma 3 pattern):** Gemma 2 used a 1:1 local:global ratio with a 4k window. Gemma 3 uses 5:1 with a 1024 window, and its ablation showed minimal perplexity impact — [Raschka](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison). The small Gemma 3 models go further: 270M and 1B set `sliding_window: 512` with `sliding_window_pattern: 6`. In the 270M model, layers 5, 11 and 17 of 18 are full-attention and the rest are local. Local RoPE base is 10,000 and global RoPE base is 1,000,000 — [Gemma 3 270M config](https://huggingface.co/unsloth/gemma-3-270m/blob/main/config.json)
- **MobileLLM-Pro** (1.08B) uses local-global attention with one global layer per three local layers, a 512-token window, global first and final layers, and a 128k context — [MobileLLM-Pro Technical Report](https://arxiv.org/html/2511.06719)
- **NoPE layers:** SmolLM3-3B's config has `no_rope_layers` = [1,1,1,0,…], meaning RoPE is skipped in every 4th layer (36 layers, GQA 16/4, vocab 128,256, 65,536 max positions) — [SmolLM3-3B config](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/main/config.json). NoPE gives better length generalization, but the original NoPE experiments used a ~100M GPT-style model — [Raschka](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)
- **RoPE theta in practice:** SmolLM2 uses 100,000 (8k context), Qwen3 1,000,000 (40,960 max positions), LFM2 1,000,000 (128k max positions in config) — [SmolLM2-135M config](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json); [Qwen3-0.6B config](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json); [LFM2-350M config](https://huggingface.co/LiquidAI/LFM2-350M/blob/main/config.json). RoPE paper: [Su et al.](https://arxiv.org/abs/2104.09864)
- **MLA vs GQA:** MLA compresses K/V into a low-dimensional latent before caching and projects back up at inference. In DeepSeek-V2's ablation, GQA did worse than MHA while MLA slightly beat MHA — [Raschka](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison); [DeepSeek-V2](https://arxiv.org/abs/2405.04434)
- **Tied embeddings** are universal at this scale: `tie_word_embeddings: true` in SmolLM2, Qwen3-0.6B and SmolLM3 — configs above. Untied embedding cost is covered in Section 3.

### Inferences
- The baseline for a learner's first mobile model is a Llama-style block: RMSNorm (pre-norm) → GQA attention with RoPE (+QK-norm) → RMSNorm → SwiGLU FFN, tied embeddings, no biases. Every major mobile runtime already runs this exact graph (Llama/Qwen/SmolLM all load in llama.cpp/ExecuTorch), so it is the lowest-risk choice.
- MLA appears only in large models (DeepSeek, Kimi). At sub-1B scale, GQA plus sliding-window layers already make the KV cache small, and MLA's extra up-projections add implementation complexity in mobile runtimes. Skip it.
- Partial RoPE and NoPE layers are cheap tweaks that mainly matter for long-context generalization. For a 4k–32k agent model they are optional "v2" ablations, not requirements.

### Gaps
- I found no sub-1B ablation that compares MLA vs GQA directly.
- I did not verify per-op support of QK-norm / NoPE / partial RoPE in Core ML and LiteRT converters. The runtime researcher should confirm.

---

## 2. MobileLLM findings (Meta) and the follow-ups R1, Pro, R2 and MobileMoE

### Takeaway
MobileLLM (ICML 2024) established the sub-billion recipe: deep-and-thin, SwiGLU, GQA, tied embeddings, plus optional immediate block-wise layer sharing. Its 125M/350M configs are 30L×576d and 32L×960d, and SmolLM2-135M/360M reuse them exactly. Later Meta models (R1, Pro) moved to 128k–202k vocabularies, which forced fewer layers (R1 uses only 15) or larger total size.

### Cited Findings
- **MobileLLM configs (Table 9):** — [MobileLLM HTML v2](https://arxiv.org/html/2402.14905v2)

  | Model | Layers | Heads | KV heads | d_model | FFN | Params |
  |---|---|---|---|---|---|---|
  | MobileLLM-125M | 30 | 9 | 3 | 576 | 1536 | 124.6M |
  | MobileLLM-350M | 32 | 15 | 5 | 960 | 2560 | 345.3M |
  | MobileLLM-600M | 40 | 18 | 6 | 1152 | 3072 | 603.1M |
  | MobileLLM-1B | 54 | 20 | 5 | 1280 | 3584 | 1.0B |
  | MobileLLM-1.5B | 54 | 25 | 5 | 1600 | 4352 | 1.5B |

  The paper's text doesn't state the vocab size in that table, though its examples use 32k. My computation with V=32,000 tied reproduces 124.6M and 345.4M exactly, which implies the Llama-2 32,000-token vocab (computed).
- **Depth vs width:** At ~125M, 30 layers averaged 44.8 vs 43.9 for 12 layers. The authors say 30/42 layers are "significantly better" than 12. The gap at 125M is only 0.9 points, so the claim is somewhat stronger than that table shows — [MobileLLM](https://arxiv.org/html/2402.14905v2)
- **Embedding sharing at 125M:** Sharing cut params 135M→119M (−16M, ~11.8%) at a cost of 0.2 points (44.8→44.6). Reinvesting the savings into depth (32 layers) gave 45.0 — [MobileLLM](https://arxiv.org/html/2402.14905v2)
- **Embedding share at small scale:** With d=512 and a 32k vocab, input and output embeddings are 16M params each, which is "more than 20%" of a 125M model — [MobileLLM](https://arxiv.org/html/2402.14905v2)
- **Layer sharing (zero-shot avg):** — [MobileLLM](https://arxiv.org/html/2402.14905v2)

  | Strategy | 125M | 350M |
  |---|---|---|
  | Baseline | 44.6 | 49.6 |
  | Immediate block-wise (chosen) | 45.0 | 50.2 |
  | Repeat-all-over | 45.2 | 50.7 |
  | Reverse | 44.8 | 50.1 |

  Immediate sharing was chosen despite being slightly less accurate. On-chip SRAM is "typically limited to around 20MB", about one block, so computing a cached block twice avoids DRAM weight traffic. The resulting MobileLLM-LS adds +0.7 (125M) / +0.8 (350M) accuracy at no size cost and marginal latency — [MobileLLM abstract](https://arxiv.org/abs/2402.14905)
- **API calling:** MobileLLM-350M scored EM_intent 65.3 / EM_structure 48.8, against 62.8 / 50.9 for LLaMA-v2-7B. Its Rouge scores were lower (R1 46.8 vs 56.5) — [MobileLLM](https://arxiv.org/html/2402.14905v2)
- **MobileLLM-R1 configs (Table 3):** — [MobileLLM-R1](https://arxiv.org/html/2509.24945)

  | Model | Layers | Heads | KV | d | FFN | Params |
  |---|---|---|---|---|---|---|
  | R1-140M | 15 | 9 | 3 | 576 | 2048 | 140.2M |
  | R1-360M | 15 | 16 | 4 | 1024 | 4096 | 359.4M |
  | R1-950M | 22 | 24 | 6 | 1536 | 6144 | 949.2M |

  R1 uses the Llama 3.2 tokenizer ("128k subword vocabulary"), tied embeddings and QK-norm. Training sequence lengths were 2k (pre-train), 4k (mid-train/SFT) and 32k (reasoning SFT).
- **MobileLLM-Pro (1.08B):** 30 layers, d=1280, 20 heads (head_dim 64), 4 KV heads, FFN 6144, vocab 202,048, 128k context, 3:1 local:global with a 512 window. Embedding sharing saves 260M params (~25%). KV cache is 14 MB @2k, 23 MB @4k, 40 MB @8k (INT8 on CPU) — [MobileLLM-Pro report](https://arxiv.org/html/2511.06719)
  - INT4 results: 590 MB on CPU (vs 2.2 GB bf16) with group-size-32 weights and INT8 activations/KV, and 720 MB on the Hexagon accelerator path, where embeddings are not shared. The benchmark average drops from 61.81 to 61.08 on CPU and 60.42 on the accelerator — same source
  - Galaxy S25 CPU: prefill takes 8.9 s at 2k and 63.5 s at 8k prompt. Decode runs at 33.6 tok/s at 2k and 19.7 at 8k. The S24 HTP accelerator does prefill in 2.0 s at 2k — same source
- **MobileLLM-R2 (Nov 29 2026)** is a 2.5B model trained from scratch on 1.2T tokens and post-trained for multi-turn agent interaction. Its abstract claims a 15.3-point SWE-Bench Verified lead among models up to 7.3B. The abstract gives no architecture details — [arXiv 2611.39870](https://arxiv.org/abs/2611.39870)
- **MobileMoE (NeurIPS 2026):** 0.3–0.9B active / 1.3–5.3B total params. It claims an on-device "sweet spot" of moderate sparsity with fine-grained and shared experts. Against dense MobileLLM-Pro at comparable INT4 weight memory, it reports 1.8–3.8× faster prefill and 2.2–3.4× faster decode — [arXiv 2605.27358](https://arxiv.org/abs/2605.27358)

### Inferences
- SmolLM2-135M and 360M use the identical layer/width/head/FFN numbers as MobileLLM-125M/350M. The only difference is the 49,152 vocab, which accounts for the 10–16M extra params (computed). The MobileLLM shapes are effectively the community-standard sub-billion configs.
- MobileLLM-R1 cuts depth from 30 to 15 layers at ~140M, apparently to pay for a 128k vocab: embeddings are ~74M of 140M (computed), so only ~66M is left for transformer blocks. This shows the vocab-vs-depth tension directly. A large vocab buys multilingual/code coverage and shorter sequences at the cost of reasoning layers.
- Meta's trajectory (R1 → Pro → R2 → MobileMoE) suggests the agentic frontier for phones in late 2026 is moving toward ~1–2.5B dense or MoE models. Sub-500M models remain best suited to narrow, fine-tuned tool routers and extractors.

### Gaps
- The MobileLLM HF configs (gated) could not be read directly, so the vocab = 32,000 figure is inferred from param matching.
- The MobileLLM-R2 and MobileMoE layer configs were not on the abstract pages, and I did not read the full HTML.

---

## 3. Configs of current small models: embedding share and vocabulary trade-offs (incl. Indian languages)

### Takeaway
At sub-500M scale the vocabulary is the single biggest architectural lever. A 262k vocab makes Gemma 3 270M ~63% embeddings, and a 128k vocab makes MobileLLM-R1-140M ~53% embeddings. A 32k–49k vocab keeps embeddings at 13–21%. For Indian languages, Llama-3.2/Qwen3 tokenizers are 3–7× less efficient on Telugu/Tamil than Gemma-3/Sarvam-class tokenizers. A 64k–100k vocab with Indic-weighted merges is the practical middle ground.

### Cited Findings
- **Exact configs (from config.json):**

  | Model | L | d | heads/KV | head_dim | FFN | Vocab | Max ctx | Source |
  |---|---|---|---|---|---|---|---|---|
  | SmolLM2-135M | 30 | 576 | 9/3 | 64 | 1536 | 49,152 | 8,192 | [config](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json) |
  | SmolLM2-360M | 32 | 960 | 15/5 | 64 | 2560 | 49,152 | 8,192 | [config](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/blob/main/config.json) |
  | Gemma 3 270M | 18 | 640 | 4/1 | 256 | 2048 (GeGLU) | 262,144 | 32,768 | [config mirror](https://huggingface.co/unsloth/gemma-3-270m/blob/main/config.json) |
  | Gemma 3 1B | 26 | 1152 | 4/1 | 256 | 6912 | 262,144 | 32,768 | [config mirror](https://huggingface.co/unsloth/gemma-3-1b-it/blob/main/config.json) |
  | Qwen3-0.6B | 28 | 1024 | 16/8 | 128 | 3072 | 151,936 | 40,960 (32K official) | [config](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json), [report](https://arxiv.org/html/2505.09388) |
  | LFM2-350M | 16 (10 conv + 6 GQA) | 1024 | 16/8 | 64 | 4608 effective | 65,536 | 32K trained (128k in config) | [config](https://huggingface.co/LiquidAI/LFM2-350M/blob/main/config.json), [LFM2 report](https://arxiv.org/html/2511.23404) |

  Note: the LFM2 config lists `block_ff_dim: 6656` with auto-adjust, and the tech report table gives FF dim 4608 for LFM2-350M.
- **Embedding share (computed, tied):**

  | Model | Total | Embedding | Emb % |
  |---|---|---|---|
  | SmolLM2-135M | 134.5M | 28.3M | 21% |
  | MobileLLM-125M (V=32k) | 124.6M | 18.4M | 15% |
  | MobileLLM-R1-140M (V=128k) | 140.2M | 73.9M | 53% |
  | Gemma 3 270M | 268M | 167.8M | 63% |
  | SmolLM2-360M | 361.8M | 47.2M | 13% |
  | MobileLLM-R1-360M | 359.4M | 131.3M | 37% |
  | LFM2-350M (approx) | ~354M | 67.1M | ~19% |
  | Qwen3-0.6B | 596M | 155.6M | 26% |
  | Gemma 3 1B | 1.0B | 302M | 30% |

- Google confirms Gemma 3 270M has "~170M embedding parameters" and ~100M transformer parameters. Google says the 256k vocab handles "specific and rare tokens" for domain/language fine-tuning. INT4 QAT checkpoints exist, and on a Pixel 9 Pro SoC the INT4 model used 0.75% battery for 25 conversations — [Google Developers Blog: Introducing Gemma 3 270M](https://developers.googleblog.com/en/introducing-gemma-3-270m/)
- Qwen3's vocab is 151,669 byte-level BPE tokens, covering 119 languages and dialects — [Qwen3 report](https://arxiv.org/html/2505.09388)
- LFM2's tokenizer is byte-level BPE, 65,536 tokens, with special tokens for FIM, tool calling and ChatML — [LFM2 report](https://arxiv.org/html/2511.23404)
- **Indic tokenizer fertility (tokens/word, lower is better):** — [IndicSuperTokenizer paper (Tables 3/22)](https://arxiv.org/html/2511.03237v1)

  | Lang | Gemma-3 | LLaMA-4 | LLaMA-3.2-1B | Qwen3-32B | Sarvam-2B | IST (~200k) |
  |---|---|---|---|---|---|---|
  | Hindi | 1.47 | 1.83 | 2.74 | 4.86 | 1.53 | 1.23 |
  | Telugu | 2.94 | 4.53 | 13.68 | 11.10 | 2.63 | 1.88 |
  | Tamil | 2.50 | 5.87 | 12.25 | 9.69 | 2.49 | 2.12 |
  | Bengali | 1.69 | 2.93 | 8.08 | 7.11 | 1.91 | 1.74 |

  In that paper's 1B-model test, the IST tokenizer gave ~44% higher output throughput than the LLaMA-4 tokenizer (169.4 vs 118.0 tok/s), with similar TTFT — same source
- Telugu questions cost ~6× more tokens than English on average (8.7× with Llama's tokenizer) — [IndicDBBench](https://arxiv.org/pdf/2604.13686) (via search summary; not fetched in full)
- Sarvam's tokenizer is roughly at parity with the best Indic-specific ones (2.15 tokens/word vs 2.21 for Dhīr, across 12 languages) — [Dhīr paper](https://arxiv.org/pdf/2612.09052) (via search summary; not fetched in full)

### Inferences
- **Vocab trade-off guide** (computed embedding cost at d=576 / d=960):
  - **8k** = 4.7M / 7.9M params. Very cheap, but sequences get long and non-English text is poor. Only good for English-only or narrow-domain toy models.
  - **32k** = 18.9M / 31.5M. The MobileLLM choice; good for English and code.
  - **49k** = 28.3M / 47.2M. SmolLM2; English-centric.
  - **64k** = 37.7M / 62.9M. LFM2; reasonable multilingual coverage.
  - **151k** = 87M / 146M. Qwen3; 119 languages but weak Indic fertility.
  - **262k** = 151M / 252M. Gemma 3; best broad multilingual coverage but dominates any sub-300M model.
- On phones, an embedding table costs storage/RAM, but each decode step only reads one row (gather). Its compute cost per token is tiny, so total params overstate latency cost when embeddings are tied. The exception is the output projection (LM head), which does a full V×d matmul every decoded token, so a 262k head does real compute and bandwidth work each step. This is why Gemma 3 270M's 63% embedding share is less costly in latency than its param count suggests, yet still not free.
- For an India-focused agent: Llama-3.x/Qwen3 tokenizers turn Telugu into 11–14 tokens/word, which multiplies prompt length, KV cache and latency by roughly 4–5× vs a good Indic tokenizer. Prefer one of two options: (a) reuse Gemma 3's 262k tokenizer, accepting the embedding tax, or (b) train a custom ~64k–100k BPE with balanced English/code/Indic data. At 350M, a 64k vocab costs ~63M params (~18%), which is acceptable.

### Gaps
- No single benchmark compares all candidate tokenizers (Gemma 3, Qwen3, LFM2 65k, SmolLM2 49k) on all 22 scheduled Indian languages.
- I found no ablation of vocab size vs downstream accuracy at a fixed ~125M budget with Indic data.

---

## 4. Hybrid and non-transformer designs for edge (LFM2, Gemma 3n, Mamba, RWKV)

### Takeaway
The most convincing edge-specific architecture evidence is LFM2. Its hardware-in-the-loop search on real phones picked "mostly gated short convolutions + a few GQA layers" over SSMs and linear attention, and it decodes ~1.4–1.9× faster than Qwen3-0.6B on a Galaxy S25. Gemma 3n adds memory tricks for the 2–4B class: PLE offload, MatFormer nesting and KV sharing. Pure SSM and RWKV designs are viable, but I found less phone-measured evidence for them.

### Cited Findings
- **LFM2 structure (Table 1):** 350M/700M/1.2B have 16 layers each, with 6 GQA and 10 gated short-conv blocks (kernel k=3), heads/KV/head 16-32/8/64. The 2.6B has 30 layers (8 GQA). The 8B-A1B MoE has 32 experts, top-4, and 1.5B active. All have 32K context and were pre-trained on 10T tokens — [LFM2 Technical Report](https://arxiv.org/html/2511.23404). The config for LFM2-350M lists full-attention layer indices [2, 5, 8, 10, 12, 14] and `conv_L_cache: 3` — [config](https://huggingface.co/LiquidAI/LFM2-350M/blob/main/config.json)
- **Search findings:** Adding linear attention, SSM or extra conv operators "did not improve aggregate quality … and typically worsened device metrics". The report argues most of the benefit credited to SSM/linear-attention hybrids comes from their short-conv submodules plus a few global attention layers. Global GQA layers are kept because linear attention and SSMs are weak at retrieval. Convs give "fast local mixing with excellent cache behavior on CPUs" — [LFM2 report](https://arxiv.org/html/2511.23404)
- **Phone speed (Galaxy S25, llama.cpp Q4_0, batch 1), prefill / decode tok/s at 1K and 4K context:** — [LFM2 report](https://arxiv.org/html/2511.23404)

  | Model | Prefill 1K | Prefill 4K | Decode 1K | Decode 4K |
  |---|---|---|---|---|
  | LFM2-350M | 1,067 | 657 | 194.1 | 143.8 |
  | LFM2-700M | 522 | 341 | 104.2 | 80.2 |
  | Qwen3-0.6B | 318 | 136 | 76.7 | 41.8 |
  | Gemma-3-1B | 377 | 295 | 67.5 | 67.1 |
  | LFM2-1.2B | 335 | 222 | 69.8 | 55.5 |

- **Gemma 3n** (2B/4B effective):
  - **Per-Layer Embeddings:** raw params are 5B (E2B) and 8B (E4B), but only ~2B / ~4B of core transformer weights must sit in accelerator memory. The PLEs are loaded and computed on CPU. Footprint is as low as 2 GB (E2B) / 3 GB (E4B)
  - **MatFormer:** E2B is trained nested inside E4B, and "Mix-n-Match" picks FFN widths of 8192–16384 per layer and can skip layers
  - **KV cache sharing:** middle-layer K/V are shared with top layers, for 2× faster prefill vs Gemma 3 4B
  - **Other:** text covers 140 languages
  - Source: [Gemma 3n developer guide](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/)
- **Gemma 3n E2B config:**
  - 30 layers, d=2048, 8 heads / 2 KV heads, head_dim 256, FFN 8192
  - 4 local : 1 global attention with window 512
  - `num_kv_shared_layers: 10`
  - `hidden_size_per_layer_input: 256` with `vocab_size_per_layer_input: 262144`
  - `altup_num_inputs: 4`, `laurel_rank: 64`
  - activation sparsity 0.95 in the first 10 layers
  - `final_logit_softcapping: 30`
  - Source: [Gemma 3n E2B config mirror](https://huggingface.co/unsloth/gemma-3n-E2B-it/blob/main/config.json)
- **PLE in plain terms:** PLE keeps only part of the parameters in GPU memory and streams per-token, per-layer embeddings from CPU/SSD on demand — [Raschka](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)
- **SSM / RWKV references:** Mamba is a selective state-space model with constant-size recurrent state ([Gu & Dao 2023](https://arxiv.org/abs/2312.00752)). RWKV-7 is an RNN-style model with constant memory per token ([RWKV-7 "Goose"](https://arxiv.org/abs/2503.14456)). I did not fetch phone benchmarks for either.

### Inferences
- Computed from the config: Gemma 3n E2B's PLE tables are 262,144 × 256 × 30 ≈ 2.0B params and the main embedding is 262,400 × 2048 ≈ 0.54B. That explains most of the gap between "5B raw" and "2B effective". PLE is essentially an embedding-offload trick, and it matters most when vocab is huge.
- The LFM2 table shows long-context decode degradation clearly. Qwen3-0.6B (28 layers of full attention, 8 KV heads × 128 dim) loses 45% decode speed going from 1K to 4K. Gemma-3-1B (sliding window 512, MQA) loses <1%. LFM2 loses ~20–26% (only 6 attention layers). For an agent that keeps long tool histories, the KV-light designs win on phones.
- Why short convs suit phones: a depthwise conv with k=3 needs only a 2–3-token rolling state per layer (`conv_L_cache: 3`), roughly 40 KiB total for LFM2-350M in fp16 (computed). There's no growing cache, and the op is a standard conv1d that runtimes already support. SSM scans and RWKV time-mixing are custom recurrent kernels with more variable runtime support.
- For a team building its first model, a plain transformer is easiest to train and deploy. An LFM2-style "mostly conv + a few GQA" hybrid is a credible v2 for speed. MatFormer/PLE/AltUp/LAuReL add substantial complexity and only pay off at ≥2B.

### Gaps
- I found no independent (non-Liquid) phone benchmark comparing LFM2 vs Mamba vs RWKV-7 at ~350M.
- I did not get Gemma 3n's per-component param breakdown from Google's own sources; mine is computed from the config.

---

## 5. Memory math for on-device inference

### Takeaway
Decode on phones is memory-bandwidth bound: every generated token must stream all active weights (plus the KV cache) from DRAM. So smaller int4 weights and a smaller KV cache translate almost directly into tokens/sec. GQA, sliding windows and conv/hybrid layers shrink the KV cache by 3–10× at long context.

### Cited Findings
- MobileLLM's design rationale: on-chip SRAM is ~20 MB, and avoiding SRAM↔DRAM weight transfer is why immediate block-wise sharing is chosen — [MobileLLM](https://arxiv.org/html/2402.14905v2)
- MobileLLM-Pro (1.08B): INT4 brings 2.2 GB bf16 down to 590 MB (CPU). KV cache with INT8 is 14 / 23 / 40 MB at 2k / 4k / 8k. Decode falls from 33.6 to 19.7 tok/s as prompts grow from 2k to 8k, and CPU prefill of 8k takes 63.5 s vs 9.8 s on the HTP NPU — [MobileLLM-Pro](https://arxiv.org/html/2511.06719)
- LFM2's selected hybrids had lower peak RSS at 4K and 32K context, "consistent with reduced KV-cache" — [LFM2 report](https://arxiv.org/html/2511.23404)

### Inferences (computed numbers)
- **Weight memory (computed, weights only):**

  | Model | fp16 | int8 | int4 |
  |---|---|---|---|
  | 30M | ~60 MiB | ~30 MiB | ~15 MiB |
  | 125M | ~240 MiB | ~120 MiB | ~60 MiB |
  | 360M | ~690 MiB | ~345 MiB | ~173 MiB |
  | Qwen3-0.6B | ~1.14 GiB | ~570 MiB | ~285 MiB |
  | Gemma 3 1B | ~1.9 GiB | ~950 MiB | ~477 MiB |

  Quantization scales add roughly 5–15%.
- **KV-cache formula:** bytes = 2 × L_kv × n_kv × head_dim × T × bytes. Computed fp16 sizes:

  | Model | KV per token | @4k | @8k | @32k |
  |---|---|---|---|---|
  | SmolLM2-135M (30L, 3 KV × 64) | 22 KiB | 90 MiB | — | 720 MiB |
  | SmolLM2-360M (32L, 5 × 64) | 40 KiB | 160 MiB | — | 1.25 GiB |
  | Qwen3-0.6B (28L, 8 × 128) | 112 KiB | 448 MiB | — | 3.5 GiB |
  | Gemma 3 270M (MQA, 15 of 18 layers capped at 512) | — | ~20 MiB | ~32 MiB | ~104 MiB |
  | 360M with 3:1 local:global, window 512 | — | ~55 MiB | — | ~335 MiB (vs 1.25 GiB full) |
  | LFM2-350M (only 6 attention layers × 8 × 64) | — | — | — | ~384 MiB |

  An int8 KV cache halves all of these.
- At 32k, the KV cache of a full-attention small model can exceed its own int4 weights by 5–10×. Qwen3-0.6B, for example, has 3.5 GiB of KV vs ~285 MiB of weights. For phones with 6–12 GB of RAM, where the OS allows apps maybe 1–3 GB, this makes KV reduction (GQA with few KV heads, sliding window, hybrid conv layers, int8 KV) more important than shaving weights once context exceeds ~4k.
- **Prefill vs decode:** prefill processes the prompt in parallel and is compute-bound (matmuls), so it benefits from NPUs/GPUs (MobileLLM-Pro is 4–6× faster prefill on HTP). Decode is one token at a time, re-reading all weights and the KV per step, so it is bandwidth-bound. A rough ceiling is tokens/s ≈ effective DRAM bandwidth ÷ (weight bytes + KV bytes read per token). For a 360M int4 model (~180 MB) on a phone with tens of GB/s of usable bandwidth, decode ceilings run in the low hundreds of tok/s, consistent with LFM2-350M's measured 194 tok/s.
- Deep-and-thin models have more sequential layers, which means more kernel launches and less parallelism per layer. Raschka notes Qwen3-0.6B's extra depth makes it slower in tokens/sec than wider Llama 3.2 1B ([Raschka](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)). The MobileLLM depth advantage is about accuracy per parameter, not speed per parameter.

### Gaps
- I did not source phone DRAM bandwidth figures (e.g., LPDDR5X GB/s) for specific SoCs. The deployment researcher should supply them.

---

## 6. Architecture choices that matter for function calling / agentic use

### Takeaway
Function calling needs (a) enough context for the system prompt, tool JSON schemas and multi-turn history, which means ≥8k and ideally 32k, and (b) dedicated special tokens for tool-call/response boundaries and reasoning. Small models can do the structural part well: MobileLLM-350M matches LLaMA-2-7B on API-call intent/structure exact match.

### Cited Findings
- MobileLLM-350M's API-calling EM_intent was 65.3 vs 62.8 for LLaMA-v2-7B, and EM_structure 48.8 vs 50.9 — [MobileLLM](https://arxiv.org/html/2402.14905v2)
- LFM2's tokenizer reserves special tokens for tool calling, FIM and ChatML, and all models were mid-trained on 1T tokens at 32,768 context — [LFM2 report](https://arxiv.org/html/2511.23404)
- Qwen3 uses `<think>`/`</think>` and `<|im_start|>`/`<|im_end|>` chat markers with `/think` and `/no_think` switches. The report names no dedicated tool-call special token beyond its chat template — [Qwen3 report](https://arxiv.org/html/2505.09388)
- Gemma 3 270M is pitched for "well-defined tasks" such as entity extraction, query routing and unstructured→structured conversion, rather than open conversation. Google's launch post does not mention function calling — [Gemma 3 270M blog](https://developers.googleblog.com/en/introducing-gemma-3-270m/)
- MobileLLM-R2 (2.5B) is explicitly post-trained for multi-turn agent interaction — [arXiv 2611.39870](https://arxiv.org/abs/2611.39870)

### Inferences
- **Reserve special tokens in the tokenizer before pre-training.** Single-token markers like `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<think>`, `</think>`, plus ChatML-style role tokens, are cheap (a few embedding rows) and make constrained decoding and parsing reliable. Retrofitting them after pre-training gives untrained embeddings.
- **Budget context:** a system prompt with ~5–15 tool schemas plus a few turns of tool calls/results plausibly reaches 2k–6k tokens. This is my estimate; I have no measured source. Plan for 8k minimum native context and 32k via long-context mid-training. Pair it with a KV-light design (GQA with 2–4 KV heads, sliding-window layers, or LFM2-style hybrid) so long tool histories don't collapse decode speed (see Section 4).
- An Indic tokenizer also matters for agents: a 4× fertility penalty in Telugu means a 4× larger KV and prompt for the same tool-use conversation.
- At ≤125M, models are best used as single-step routers/extractors (intent → tool name + args) with grammar-constrained JSON decoding. Multi-step planning realistically needs ≥350M, and Meta's own agent model went to 2.5B.

### Gaps
- I found no published measurement of typical token counts for tool schemas in mobile agents.
- I found no ablation of context length vs function-calling accuracy at sub-1B scale.

---

## 7. Runtime-friendly ops for mobile (llama.cpp, ExecuTorch, Core ML, LiteRT)

### Takeaway
Stick to ops every runtime already ships for Llama/Qwen/Gemma: RMSNorm, RoPE, GQA/MQA attention (with sliding-window masks), SwiGLU/GeGLU, tied embeddings, and optionally short depthwise conv1d (LFM2). Avoid custom scans, exotic routing or custom kernels unless you're prepared to write runtime support.

### Cited Findings
- LFM2 was released for Transformers, llama.cpp, ExecuTorch and vLLM. Its device profiling used ExecuTorch (8da4w quantization) and llama.cpp (Q4_0) — [LFM2 report](https://arxiv.org/html/2511.23404)
- MobileLLM-Pro ships INT4 paths for CPU (group-32 weights, INT8 dynamic activations/KV) and for the Qualcomm HTP accelerator (channel-wise INT4, BF16 activations). On the HTP path, embeddings are not shared, which raises size from 590 to 720 MB — [MobileLLM-Pro](https://arxiv.org/html/2511.06719)
- Gemma 3 270M ships INT4 QAT checkpoints for on-device use — [Gemma 3 270M blog](https://developers.googleblog.com/en/introducing-gemma-3-270m/)

### Inferences
- The MobileLLM-Pro detail is a concrete deployability warning: some NPU toolchains can't tie the embedding gather with the LM-head matmul, so a tied-embedding model may need duplicate tables on the accelerator. That is another reason to keep vocab moderate.
- A Llama/Qwen3-compatible architecture lets you reuse existing GGUF conversion, ExecuTorch export and Core ML/LiteRT LLM pipelines with zero new kernels. Every architectural novelty (NoPE, MLA, AltUp, PLE, SSM scans) should be weighed against conversion/kernel work.

### Gaps
- I could not confirm llama.cpp's per-architecture support list (the README fetch didn't include docs/models.md), nor Core ML / LiteRT support for conv-hybrids, Mamba or RWKV. This is deferred to the deployment-runtimes researcher.

---

## 8. Concrete example configurations: ~30M, ~125M, ~350M (with parameter breakdowns)

### Takeaway
Use MobileLLM/SmolLM2 proven shapes (head_dim 64, GQA 3:1, SwiGLU FFN ≈ 2.67×d, tied embeddings, deep-and-thin), pick the vocab deliberately, and add QK-norm plus a sliding-window mix for KV savings. All parameter numbers below were computed with the formulas at the top and cross-checked against published models that use identical shapes.

### Cited Findings (anchors the proposals are built on)
- 125M anchor: MobileLLM-125M / SmolLM2-135M at 30 layers, d=576, 9 heads / 3 KV, FFN 1536 — [MobileLLM](https://arxiv.org/html/2402.14905v2); [SmolLM2-135M config](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json)
- 350M anchor: MobileLLM-350M / SmolLM2-360M at 32 layers, d=960, 15 heads / 5 KV, FFN 2560 — [MobileLLM](https://arxiv.org/html/2402.14905v2); [SmolLM2-360M config](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/blob/main/config.json)
- Hybrid anchor: LFM2-350M at 16 layers (10 conv k=3 + 6 GQA), d=1024, 16 heads / 8 KV, 65,536 vocab — [LFM2 report](https://arxiv.org/html/2511.23404)
- Sliding-window anchor: Gemma 3 small models at window 512, 5 local : 1 global — [Gemma 3 270M config](https://huggingface.co/unsloth/gemma-3-270m/blob/main/config.json)

### Inferences — proposed configs (computed)
All proposals use pre-norm RMSNorm, RoPE (θ = 1e5–1e6), SwiGLU, no biases, tied embeddings, and QK-norm (adds 2×head_dim params per layer, negligible).

**A. ~30M: "learning / narrow router" model (fits in ~15 MB at int4)**

| Item | Option A1 (English-centric) | Option A2 (multilingual tokenizer) |
|---|---|---|
| Layers | 16 | 12 |
| d_model | 384 | 384 |
| Heads / KV heads / head_dim | 6 / 2 / 64 | 6 / 2 / 64 |
| FFN (SwiGLU) | 1024 | 1024 |
| Vocab | 16,384 | 32,768 |
| Context | 2k–4k | 2k–4k |
| Embedding params | 6.3M (20%) | 12.6M (40%) |
| Per-layer params | attn 0.39M + FFN 1.18M = 1.57M | same |
| Total | ~31.5M | ~31.5M |
| KV cache @4k fp16 | 32 MiB | 24 MiB |

Rationale: this is the scale for a first training run on a single GPU, and for an intent/slot classifier or single-tool router. Deep-thin (16 layers at d=384) follows MobileLLM. A larger vocab at this scale steals depth (A2 has only 12 layers), so use a 32k+ vocab only if multilingual text is essential.

**B. ~125M: "on-device tool-router / extractor" (~60 MB at int4)**

| Item | B1 (MobileLLM-shape, 32k vocab) | B2 (Indic-friendlier 64k vocab) |
|---|---|---|
| Layers | 30 | 28 |
| d_model | 576 | 512 |
| Heads / KV / head_dim | 9 / 3 / 64 | 8 / 2 / 64 |
| FFN | 1536 | 1408 |
| Vocab | 32,768 | 65,536 |
| Context | 8k (RoPE θ=1e5–1e6) | 8k |
| Embedding | 18.9M (15%) | 33.6M (30%) |
| Per-layer | 0.88M attn + 2.65M FFN | 0.66M + 2.16M |
| Total | ~125.1M | ~112.5M |
| KV/token fp16 | 22 KiB | 14 KiB |
| KV @8k fp16 | 180 MiB | 112 MiB |

Rationale: B1 copies the MobileLLM-125M / SmolLM2-135M shapes that are proven in published results. B2 trades a little depth and width for a 64k tokenizer with Indic coverage, using 2 KV heads to keep the cache small. Optional add-on: immediate block-wise layer sharing (MobileLLM-LS, about +0.7 points at 125M at no size cost).

**C. ~350M: "on-device agent" (~170 MB at int4)**

| Item | C1 (proven transformer) | C2 (multilingual + KV-light) | C3 (LFM2-style hybrid) |
|---|---|---|---|
| Layers | 32 | 24 | 16 (10 conv k=3 + 6 GQA) |
| d_model | 960 | 1024 | 1024 |
| Heads / KV / head_dim | 15 / 5 / 64 | 16 / 4 / 64 | 16 / 8 / 64 (attn layers) |
| FFN | 2560 | 2816 | 4608 |
| Vocab | 49,152 | 65,536 | 65,536 |
| Attention pattern | all global, or 3:1 local:global (window 512) | 3:1 local:global (window 512–1024) | 6 global GQA layers only |
| Context | 8k → 32k via mid-training | 32k | 32k |
| Embedding | 47.2M (13%) | 67.1M (20%) | 67.1M (19%) |
| Total | ~361.8M | ~337.7M | ~354M |
| KV @32k fp16 | 1.25 GiB all-global / ~335 MiB with 3:1 SWA | 768 MiB all-global; ~200 MiB with 3:1 SWA (estimate) | ~384 MiB |
| Measured reference | SmolLM2-360M (same shapes) | — | LFM2-350M: 194 tok/s decode @1K on Galaxy S25 Q4_0 |

Rationale:
- C1 is the safest choice: identical to MobileLLM-350M / SmolLM2-360M and deployable everywhere.
- C2 matches the "agentic + Indian languages" goal: 64k tokenizer, fewer KV heads, sliding-window layers to keep 32k tool histories affordable, and QK-norm for stable training (as in Qwen3 / MobileLLM-R1). It is slightly shallower to pay for the vocab, a smaller version of the trade MobileLLM-R1 made.
- C3 has the best measured phone speed, but needs a conv-block implementation in training code, though conv1d is a standard op.

Recommended path for this project: start with B1/C1, which are fastest to get right. Then ablate C2-style changes (64k Indic tokenizer, 3:1 sliding window, 4 KV heads) and optionally C3, measuring tok/s on a real phone as LFM2 did.

### Gaps
- The proposed configs are design extrapolations, not trained or benchmarked models. Accuracy at each size depends on training data and token budget, which other researchers cover.
- I did not compute the exact C2 KV cache with SWA (marked as an estimate).
- No source gives the optimal FFN ratio or head_dim specifically for Indic-heavy data.
