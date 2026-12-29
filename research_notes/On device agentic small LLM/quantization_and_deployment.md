# Quantization and On-Device Deployment of Small LLMs (30M–3B) on Android and iPhone — state as of Dec 2026

Scope note: compression and deployment only. Research done 2026-12-28 with about 19 search/fetch calls. Items marked **[background, not verified this session]** come from the researcher's prior knowledge. The report writer should treat them as lower confidence or check them before citing.

## Quantization: which methods work, and how much quality do small models lose?

### Takeaway
Use 8-bit weights (Q8_0 / int8) for models under ~500M parameters. Use 4-bit with group size 32–128 for 1B–3B models, and prefer QAT checkpoints when they exist. Small models are measurably more sensitive to 4-bit quantization than large ones. Production 1B-class mobile models (Llama 3.2 QLoRA/SpinQuant, Gemma 3 QAT) all use 4-bit groupwise weights plus 8-bit embeddings/activations. BitNet 1.58-bit gives very small files, but phone runtime support and phone benchmarks are thin.

### Cited Findings
- **Meta's Llama 3.2 1B/3B quantized recipe (built for ExecuTorch):** 4-bit groupwise weights (group size 32) with 8-bit per-token dynamic activations in all transformer linear layers. The classifier layer uses 8-bit per-channel weights and 8-bit dynamic activations; the embedding uses 8-bit per-channel. Results: 56% average size reduction vs BF16, 41% memory reduction, 2–4x overall speedup (2.5x decode, 4.2x prefill). Measured on OnePlus 12, and checked on Galaxy S24+ (1B and 3B) and S22 (1B). Context was prioritised up to 8K. — [Meta AI blog](https://ai.meta.com/blog/meta-llama-quantized-lightweight-models/)
- QAT+LoRA ("QLoRA") gave the best quality, which Meta describes as competitive with BF16. SpinQuant (PTQ with rotations, calibrated on WikiText, no training data needed) is less accurate than QAT+LoRA but is the best PTQ option. — [Meta AI blog](https://ai.meta.com/blog/meta-llama-quantized-lightweight-models/)
- **Gemma 3 1B on a Galaxy S24 Ultra CPU (MediaPipe/LiteRT), by quantization:**

  | Quantization | Prefill (tk/s) | Decode (tk/s) | CPU RSS (MB) |
  |---|---|---|---|
  | fp32 | 49 | 10 | 4,123 |
  | dynamic_int8 | 177 | 33 | 1,341 |
  | dynamic_int4, block 128 | 138 | 50 | 982 |
  | dynamic_int4, block 32 | 107 | 48 | 1,045 |
  | dynamic_int4 QAT | 322 | 47 | 1,138 |

  The int4 QAT file is 529 MB; the int8 file is 1,005 MB. — [HF litert-community/Gemma3-1B-IT](https://huggingface.co/litert-community/Gemma3-1B-IT)
- Google states Gemma 3 1B reaches up to 2,585 tok/s prefill on mobile GPU, with the int4 QAT model at 529 MB. — [Google Developers Blog](https://developers.googleblog.com/en/gemma-3-on-mobile-and-web-with-google-ai-edge/)
- **Small models are more sensitive to quantization:**
  - SLMQuant reports that small LMs "differ fundamentally from LLMs in quantization sensitivity", so LLM-tuned PTQ methods transfer suboptimally. 8-bit costs under 0.5% accuracy. Under W4A8, Qwen drops more than SmolLM. — [SLMQuant, arXiv 2511.13023](https://arxiv.org/pdf/2511.13023)
  - Smaller models (Llama-3.2-1B, Qwen1.5-0.5B) show a more pronounced perplexity rise under quantization. — [CALM, arXiv 2512.16282](https://arxiv.org/pdf/2512.16282)
  - Across 1B–405B, smaller models can suffer severe accuracy drops at 4-bit while larger models hold up better. — [Lee et al., arXiv 2409.11055](https://arxiv.org/pdf/2409.11055v3)
  - A 1.7B model "struggles significantly" in INT4 free-form generation. — [Jagged Robustness, arXiv 2611.27424](https://arxiv.org/pdf/2611.27424)
- **llama.cpp formats:**
  - Q4_0 gives the best speed/accuracy balance on top-tier phones.
  - The smmla/sdot instruction acceleration gives over 6x prefill speedup for Q4_0, but only about 2x for Q4_K_M (Llama 2 7B). For Gemma 3 1B it is about 5x (Q4_0) vs about 1.5x (Q4_K_M).
  - The paper recommends pairing smaller models with 8-bit on constrained hardware.

  — [arXiv 2410.03613v5](https://arxiv.org/html/2410.03613v5)
- The KleidiAI speedup in llama.cpp applies to Q4_0 and Q8_0 but not Q4_1. A Pixel 10 running a 2B model at Q4_0 went to about 160–173 tok/s PP512 and about 19 tok/s TG128 after rebuilding with KleidiAI. — [Zenn blog (community, single author)](https://zenn.dev/kabayan/articles/7c864bcfee38ae)
- **BitNet b1.58:**
  - bitnet.cpp is 1.37x–5.07x faster than llama.cpp on ARM CPUs, but this was measured on an Apple M2 Ultra, not a phone. — [bitnet.cpp paper, arXiv 2410.16144](https://arxiv.org/html/2410.16144v2)
  - BitNet b1.58 2B4T claims parity with full-precision models of similar size at far lower memory. — [BitNet b1.58 2B4T tech report, arXiv 2504.12285](https://arxiv.org/html/2504.12285v1)
  - A packed BitNet-2B file is about 497 MB vs about 4,600 MB in BF16. — [Arm Learning Path, Litespark-Inference](https://learn.arm.com/learning-paths/cross-platform/litespark-inference/01-introduction/)

### Inferences
- **Weight bits by model size:**
  - Under ~300M: weights are a small part of RAM (a 135M model is about 140 MB at Q8_0). 4-bit saves little and hurts quality the most, so Q8_0/int8 is the right default.
  - 0.5–1B: int8 or a 4-bit QAT build.
  - 1–3B: 4-bit (Q4_0 for ARM-kernel speed, Q4_K_M for slightly better quality). QAT is strongly preferred.
- **Keep embeddings and the output head at 8-bit.** For tiny models, the embedding/LM-head can be 20–40% of parameters at large vocabularies, so this matters. A smaller vocabulary (e.g., 32k–50k) is itself a compression lever. [Background reasoning, not verified this session.]
- **For a solo developer training in PyTorch,** QAT through torchao's int8-dynamic-activation/int4-weight fake-quant during the last part of training (or fine-tuning) matches the Meta/ExecuTorch recipe. It is the most reliable way to keep a 4-bit quality. [Background: torchao QAT API, not verified this session.]
- **GPTQ/AWQ** are mainly GPU-server formats (vLLM, HF). For phones, the k-quants/Q4_0 in GGUF, ExecuTorch's 8da4w, or LiteRT's dynamic_int4 are the formats that matter. llama.cpp's imatrix (importance-matrix) calibration is its rough analogue to activation-aware PTQ. [Background, not verified this session.]
- **BitNet/ternary** needs training from scratch or long continued pretraining in ternary, plus a special runtime (bitnet.cpp) that mobile apps don't ship by default. It is a research option, not a solo-developer first path.

### Gaps
- No sourced head-to-head perplexity for 135M–360M models at Q4_K_M vs Q8_0 in GGUF.
- No absolute BitNet tokens/s on a phone.
- No published Gemma 3 QAT vs PTQ quality delta at 270M/1B in these sources.
- GPTQ/AWQ results on sub-1B models were not specifically sourced.

## Runtimes: status, platforms and features

### Takeaway
There are four serious options in late 2026:
- **llama.cpp/GGUF:** broadest model and community support, CPU-first, easiest for Llama-compatible architectures, has grammar-constrained decoding.
- **ExecuTorch 1.0:** PyTorch-native, production-grade CPU/Core ML/QNN backends, best for custom architectures and QAT-from-PyTorch.
- **Google LiteRT-LM:** strong GPU/NPU numbers on Android, Kotlin stable, Swift only early preview, built-in tool use with constrained decoding.
- **Apple Foundation Models:** only Apple's own ~3B model plus adapters; you cannot ship your own base model.

MLC LLM, ONNX Runtime GenAI, Cactus and Nexa are secondary options.

### Cited Findings
- **ExecuTorch 1.0 GA (Oct 2025)**
  - Production-ready backends: XNNPACK with Arm KleidiAI (CPU), Apple Core ML, Qualcomm AI Engine/QNN (Hexagon NPU), Arm Ethos-U, Vulkan GPU.
  - Alpha/beta backends: MediaTek NPU, Apple MPS, Cadence DSP, plus newly added Samsung Exynos NPU/GPU, NXP, OpenVINO and Arm VGF.
  - Deploys "any PyTorch-based model" with no format conversion or rewrite, via torch.export.
  - Hugging Face's optimum-executorch exports HF transformers models. HF says over 80% of the most-downloaded edge-friendly LLMs on HF run on ExecuTorch out of the box.
  - Used in production in Meta apps (Instagram, WhatsApp, Messenger, Facebook) and by Liquid AI for LFM2 "custom model architectures".

  — [PyTorch blog: Introducing ExecuTorch 1.0](https://pytorch.org/blog/introducing-executorch-1-0/)
- **ExecuTorch Llama 3.2 1B speed:**
  - Quantized 1B runs at 50.2 tok/s decode and 260 tok/s prefill on OnePlus 12 (XNNPACK + KleidiAI). — [PyTorch blog: ExecuTorch beta](https://pytorch.org/blog/executorch-beta/) (figure seen in search snippet)
  - The ExecuTorch Llama example README lists 1B at 19.4 tok/s in bf16 vs 53.41 tok/s with 4-bit SpinQuant on OnePlus 12. — [ExecuTorch llama README (AOSP mirror)](https://android.googlesource.com/platform/external/executorch/+/afb26644c/examples/models/llama2/README.md) (search snippet)
- **LiteRT-LM (Google AI Edge)**
  - Platforms: Android, iOS, Web, desktop, IoT. CPU on all platforms; GPU on Android, iOS, macOS, Windows, Linux; NPU on Android only.
  - API status: CLI, Python, Kotlin and C++ are stable. Swift and JS are early preview. Flutter is community-supported (flutter_gemma).
  - Features "Tool Use: function calling support for agentic workflows with constrained decoding".

  — [LiteRT-LM overview](https://developers.google.com/edge/litert-lm/overview.md)
- **Apple Foundation Models framework**
  - `@Generable` guided generation gives "strong guarantees" that the model emits instances of your Swift type. Apple's tech report calls it Swift-centric constrained decoding. — [Apple FoundationModels docs](https://developer.apple.com/documentation/foundationmodels.md); [Apple Intelligence Foundation Language Models Tech Report 2025](https://arxiv.org/pdf/2507.13575)
  - The adapter toolkit is a Python training workflow. Each adapter is tied to one base-model version and must be retrained per version.
  - Deploying adapters needs a separate entitlement and Apple Developer Program membership. Adapters are delivered via Background Assets.
  - Version 26.0.0 is the toolkit's last release and is **not compatible with iOS/macOS 27 and later**.

  — [Apple: Foundation Models adapter training](https://developer.apple.com/apple-intelligence/foundation-models-adapter)
- **Cactus**
  - Apache-2.0 licence, including prebuilt runtime binaries.
  - The current README centres on Python, Cactus-trained models (Needle 3 for tool calling and structured extraction, Whistle, Mirage) and an `@cactus.tool` function-calling API.
  - The README does not document custom-model conversion. — [Cactus GitHub](https://github.com/cactus-compute/cactus)
  - InfoQ covered Cactus as an on-device inference engine for phones. — [InfoQ](https://www.infoq.com/news/2025/12/cactus-on-device-inference)

### Inferences — runtime notes [background, not verified this session]
- **llama.cpp:**
  - Ships an Android example (`examples/llama.android`, Kotlin + JNI) and an iOS SwiftUI example (`examples/llama.swiftui`), plus an xcframework build for Apple. Metal is used on iOS; Android is CPU-first (NEON/i8mm/KleidiAI), with Vulkan and OpenCL (Adreno) backends of variable quality.
  - Supports GBNF grammars and JSON-schema→grammar conversion for constrained output.
  - Reference apps: PocketPal AI (React Native, llama.rn) and ChatterUI. Google AI Edge Gallery is the reference app for LiteRT/MediaPipe.
- **MLC LLM:** compiles models with TVM to GPU (OpenCL/Vulkan/Metal). It has good GPU decode but more complex build tooling, and a paper found cold-start weight copies on Adreno/Mali about 5–9x slower than llama.cpp (see benchmarks section).
- **ONNX Runtime GenAI:** supports Android/iOS with a model builder for known HF architectures (Phi, Llama, Qwen, Gemma). It is the natural choice if already in the ONNX ecosystem; QNN EP gives a Snapdragon NPU path.
- **MediaPipe LLM Inference API** is the predecessor to LiteRT-LM. AI Edge Torch (now "LiteRT Torch") converts PyTorch to .tflite/.litertlm, but needs re-authoring the model with its layer library for custom architectures.

### Gaps
- No ExecuTorch 1.x release-note numbers for iOS (Core ML / MPS) LLM tokens/s.
- MLC LLM, ONNX Runtime GenAI and Nexa SDK late-2026 status and numbers were not fetched.
- Whether LiteRT-LM accepts arbitrary PyTorch architectures without re-authoring was not confirmed; the overview page doesn't cover conversion.
- Apple's replacement for the adapter toolkit on iOS 27+ is unknown from these sources.

## How hard is it to convert a custom PyTorch model to each runtime?

### Takeaway
The easiest path is to **make the custom model Llama-compatible**: same tensor names and config fields as HF `LlamaForCausalLM`, exported as HF safetensors with a standard HF tokenizer. Then llama.cpp's `convert_hf_to_gguf.py`, optimum-executorch, LiteRT-LM community converters and ONNX GenAI's builder all treat it like a known model. A genuinely new architecture needs C++ graph code in llama.cpp. ExecuTorch handles a new architecture natively via torch.export.

### Cited Findings
- **Adding a new architecture to llama.cpp takes four steps:**
  1. Python: register a converter subclass in `convert_hf_to_gguf.py` under the HF architecture name, mapping config to GGUF metadata.
  2. Map tensor names in `gguf-py` `constants.py` / `tensor_mapping.py`.
  3. Register the architecture in `src/llama-arch.cpp`.
  4. Implement the compute graph in `src/llama-model.cpp`.

  — [llama.cpp HOWTO-add-model.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/development/HOWTO-add-model.md)
- New tokenizers also need `convert_hf_to_gguf_update.py` (pre-tokenizer hash registration). — [llama.cpp discussion #16770](https://github.com/ggml-org/llama.cpp/discussions/16770)
- ExecuTorch claims models are deployed "without the need to convert to other formats or rewrite the model". Liquid AI uses it specifically because it supports "custom model architectures". — [ExecuTorch 1.0 blog](https://pytorch.org/blog/introducing-executorch-1-0/)
- MobileLLM-Flash (350M/650M/1.4B) was designed for ExecuTorch compatibility, using latency-guided architecture search. It reports up to 1.8x faster prefill and 1.6x faster decode on mobile CPUs vs LFM2. — [MobileLLM-Flash, arXiv 2603.15954](https://arxiv.org/abs/2603.15954)

### Inferences
- **Difficulty ranking for a custom small GPT** (easiest first; reasoning, partly background):
  1. **llama.cpp, if Llama-compatible.** No code: set `architectures: ["LlamaForCausalLM"]` and the standard config fields, use RMSNorm + RoPE + SwiGLU + GQA and standard tensor names. Tied embeddings are supported. Then run `convert_hf_to_gguf.py` → `llama-quantize`.
  2. **ExecuTorch, any architecture.** Make the model torch.export-able (static shapes or declared dynamic dims, explicit KV-cache as buffers), quantize with torchao, lower to XNNPACK/Core ML/QNN, then use the ExecuTorch LLM runner. Moderate effort; best fidelity to the PyTorch training code.
  3. **ONNX Runtime GenAI.** Easy for Llama-compatible models via the model builder; hard otherwise.
  4. **LiteRT-LM / AI Edge Torch.** Typically needs re-authoring in the AI Edge Torch generative API for non-standard models.
  5. **MLC LLM.** Needs a model definition in MLC's Python/TVM DSL for new architectures.
  6. **Apple Foundation Models.** Can't host a custom base model at all; only adapters on Apple's model.
  7. **Core ML direct (coremltools).** Possible, but stateful KV-cache handling is manual.
- **Llama-compat checklist** for the architecture team: RMSNorm (pre-norm), RoPE (record `rope_theta`), SwiGLU MLP (`gate_proj`/`up_proj`/`down_proj`), GQA (`num_key_value_heads`), no biases, optionally tied embeddings (`tie_word_embeddings`), and a tokenizer exported as HF `tokenizer.json` with a known pre-tokenizer (e.g., Llama-3/GPT-2 BPE style).
  - Any deviation needs custom conversion work: QK-norm, sliding window, custom attention, MoE, or a novel tokenizer.
  - Qwen2/Qwen3 and Gemma layouts are also fully supported by llama.cpp and are alternatives if QK-norm or biases are wanted. [Background, not verified this session.]

### Gaps
- No sourced, measured effort estimate (days) for porting a new architecture to each runtime.
- optimum-executorch's exact supported-architecture list was not fetched.

## Measured phone benchmarks (prefill/decode tok/s, RAM, size, battery/thermal)

### Takeaway
On flagship 2024–2026 phones, sub-1B models decode at roughly 30–150 tok/s on CPU at 4–8 bit. 1B models decode at about 30–55 tok/s, with prefill of 150–400 tok/s on CPU and 1,000–2,600 tok/s on GPU. A ~350M model still gets about 24–42 tok/s on mid-range or older phones (Galaxy A56, Pixel 6a). GPU and NPU mostly speed up **prefill**, because decode is memory-bandwidth-bound. NPUs are not always more energy-efficient. Thermal throttling roughly halves CPU prime-core frequency under sustained load.

### Cited Findings

**Small and agentic models**

| Model | Device | Backend / quant | Prefill (tk/s) | Decode (tk/s) | Size / RAM | Source |
|---|---|---|---|---|---|---|
| FunctionGemma 270M (mobile-actions fine-tune) | Galaxy S25 Ultra | LiteRT-LM CPU | 2,238 | 154 | 289 MB file | [LiteRT-LM overview](https://developers.google.com/edge/litert-lm/overview.md) |
| Qwen2.5-0.5B | Galaxy S24 Ultra | LiteRT-LM CPU | 251 | 30 | 521 MB file | [LiteRT-LM overview](https://developers.google.com/edge/litert-lm/overview.md) |
| Qwen3-0.6B | Vivo X300 Pro | LiteRT-LM CPU | 165 | 9 | 586 MB file | [LiteRT-LM overview](https://developers.google.com/edge/litert-lm/overview.md) |
| Qwen3-0.6B | Vivo X300 Pro | LiteRT-LM GPU | 580 | 21 | 586 MB file | [LiteRT-LM overview](https://developers.google.com/edge/litert-lm/overview.md) |
| LFM2.5-350M, INT8 | Galaxy S25 Ultra | Cactus CPU-only, 100-token decode | — | ~100 | ~300–330 MB runtime RAM on Android | [Cactus blog](https://cactuscompute.com/blog/lfm2-5-350m) |
| LFM2.5-350M, INT8 | Pixel 6a | Cactus CPU-only | — | ~42 | same | [Cactus blog](https://cactuscompute.com/blog/lfm2-5-350m) |
| LFM2.5-350M, INT8 | Galaxy A56 | Cactus CPU-only | — | ~24 | same | [Cactus blog](https://cactuscompute.com/blog/lfm2-5-350m) |
| LFM2-350M, INT4 | unnamed "budget device" | Cactus | — | 119 (1.9 s TTFT) | 112 MB RAM | [Cactus docs v1.8](https://docs.cactuscompute.com/v1.8/) |
| Qwen3-0.6B, INT8 | Galaxy S25 Ultra | Cactus | — | ~58 | — | [Cactus HF blog](https://huggingface.co/blog/rshemet/cactus-on-device-inference) |
| Qwen3-0.6B, INT8 | Pixel 6a | Cactus | — | ~16 | — | [Cactus HF blog](https://huggingface.co/blog/rshemet/cactus-on-device-inference) |
| MobileLLM-125M | iPhone | not stated | — | ~50 | — | [MobileLLM, arXiv 2402.14905](https://arxiv.org/pdf/2402.14905) |

Source notes:
- The Cactus LFM2.5-350M figures come from a search snippet; the page returned 404 when fetched.
- The Cactus HF blog also claims up to 75 tok/s on modern phones and 20 tok/s on older ones for Qwen3-0.6B. All Cactus numbers are vendor claims.
- The MobileLLM paper estimates a 350M 8-bit model at about 0.035 J/token; its 125M iPhone figure doesn't name the runtime.

**1B-class models**

| Model | Device | Runtime / backend / quant | Prefill (tk/s) | Decode (tk/s) | Size / RAM | Source |
|---|---|---|---|---|---|---|
| Gemma 3 1B | Galaxy S24 Ultra | LiteRT-LM CPU, int4 QAT | 379 | 55 | 529 MB file; 1,009 MB CPU RSS | [HF Gemma3-1B-IT](https://huggingface.co/litert-community/Gemma3-1B-IT) |
| Gemma 3 1B | Galaxy S24 Ultra | LiteRT-LM GPU, int4 QAT | 2,531 | 49 | 529 MB file | [HF Gemma3-1B-IT](https://huggingface.co/litert-community/Gemma3-1B-IT) |
| Gemma 3 1B | Galaxy S25 Ultra | LiteRT-LM NPU, a16w4 | 5,836 | 85 | 689 MB file; 626 MB | [HF Gemma3-1B-IT](https://huggingface.co/litert-community/Gemma3-1B-IT) |
| Gemma 3 1B | Galaxy S24 Ultra | int8 (overview table) | 177 CPU / 1,191 GPU | 33 CPU / 24 GPU | 1,005 MB file | [LiteRT-LM overview](https://developers.google.com/edge/litert-lm/overview.md) |
| Llama 3.2 1B, 4-bit | OnePlus 12 (SD 8 Gen 3) | ExecuTorch XNNPACK | 260 | 50.2 | — | [PyTorch ExecuTorch beta blog](https://pytorch.org/blog/executorch-beta/) |
| Llama 3.2 1B, SpinQuant | OnePlus 12 | ExecuTorch | — | 53.41 | — | [ExecuTorch README](https://android.googlesource.com/platform/external/executorch/+/afb26644c/examples/models/llama2/README.md) |
| Llama 3.2 1B, bf16 | OnePlus 12 | ExecuTorch | — | 19.4 | — | [ExecuTorch README](https://android.googlesource.com/platform/external/executorch/+/afb26644c/examples/models/llama2/README.md) |
| 1B model, Q4_K_M | SD 8 Gen 3 | llama.cpp CPU / Vulkan | — | ~30–40 CPU / ~40–50 Vulkan | — | [Ertas blog](https://www.ertas.ai/blog/llm-android-benchmarks-snapdragon-tensor) (unverified methodology, low confidence) |

**Larger models**

| Model | Device | Backend | Prefill (tk/s) | Decode (tk/s) | Memory | Source |
|---|---|---|---|---|---|---|
| Gemma 4 E2B | Galaxy S26 Ultra | CPU | 557 | 47 | 1,733 MB peak; 2,583 MB file | [LiteRT-LM overview](https://developers.google.com/edge/litert-lm/overview.md) |
| Gemma 4 E2B | Galaxy S26 Ultra | GPU | 3,808 | 52 | 676 MB peak | same |
| Gemma 4 E2B | iPhone 17 Pro | CPU | 532 | 25 | 607 MB | same |
| Gemma 4 E2B | iPhone 17 Pro | GPU | 2,878 | 56 | 1,450 MB | same |
| Qwen2.5-1.5B | Galaxy S25 Ultra | CPU / GPU | 298 / 1,668 | 34 / 31 | — | same |

The GPU TTFT for Gemma 4 E2B is 0.3 s on both phones, vs about 1.8–1.9 s on CPU.

**Device-class findings (Llama 2 7B Q4, llama.cpp/MLC)** — [arXiv 2410.03613v5](https://arxiv.org/html/2410.03613v5)
- Apple M1 CPU decodes at about 10 tok/s; Cortex-A76/A77 (mid-range Armv8) at 2–4 tok/s.
- Snapdragon 8 Gen 3 reaches about 80% of Dimensity 9300 throughput.
- GPU prefill is 3–4x faster than CPU; decode is roughly similar.
- Adreno 750 reaches only about 20% ALU utilisation and Mali-G720 under 33%, vs Apple M1 GPU up to 92%.
- Use the big-core count for threads; efficiency cores often hurt decode.
- Hybrid GPU-prefill plus CPU-decode is a practical strategy.

**Energy and thermal** — [arXiv 2410.03613v5](https://arxiv.org/html/2410.03613v5)
- GPU inference is the most energy-efficient. On Xiaomi Pad 6 Pro, GPU cut prefill energy by 87.8% (7.8x faster) and decode energy by 59.8% vs CPU.
- One chat round costs about 20 mAh for a 7B model, so a 4,000–6,000 mAh battery supports hundreds of rounds.
- 20 sustained runs raised the device from about 34 °C to about 42 °C. The SD 8 Gen 3 prime-core frequency had nearly halved by round 99.
- A warm start above 35 °C is slower than a cool start.
- A concurrent YOLO workload cut decode over 90%.
- Cold-start mmap took up to 20 s vs 1.2 s warm on a Huawei tablet.

**NPU caveats**
- With llama.cpp Q4_0 on a heterogeneous SoC, increasing NPU offload can raise energy by up to 51%. NPUs are "not always faster". — [arXiv 2605.27435](https://arxiv.org/html/2605.27435)
- Across llama.cpp, MLC-LLM, MLLM, MNN and GENIE (400+ configurations), up to 40% energy waste came from thread configuration, NPU sleep latency and CPU polling. — [arXiv 2607.05475](https://arxiv.org/pdf/2607.05475)
- In a sustained-load comparison of Qwen2.5 1.5B 4-bit on a Galaxy S24 Ultra and an iPhone 16 Pro (vs a Hailo-10H NPU), the phones are the thermally variable baseline. — [arXiv 2603.23640](https://arxiv.org/html/2603.23640)

### Inferences
- **A ~100–350M model at Q8_0/int8 is the sweet spot for "works on any phone":**
  - Expect about 40–150 tok/s decode on flagships and about 20–40 tok/s on mid-range or older phones (Galaxy A56, Pixel 6a class).
  - RAM is about 150–400 MB including runtime and KV cache.
  - A 1B model at int4 needs about 1 GB RSS and is fine on 6 GB+ phones.
- **Agentic tool calls are prefill-heavy** (long system prompt plus tool schemas, short JSON output), so prefill speed and KV-cache reuse of the fixed system prompt matter more than decode.
  - On CPU-only mid-range phones, a 1,000-token tool prompt at about 150–300 tok/s prefill means 3–7 s TTFT for a 1B model. A 270–350M model cuts this several-fold (FunctionGemma: 2,238 tok/s prefill on S25U CPU).
  - The prompt-cache / KV-cache save-restore features in llama.cpp and LiteRT-LM help here. [Background on save/restore features.]
- **FunctionGemma 270M is the closest existing analogue** to the user's goal (a tiny on-device agentic/function-calling model). It is a useful baseline for both quality and speed.

### Gaps
- No sourced llama.cpp tok/s for 135M–360M GGUF models on specific phones. PocketPal/llama.cpp community benchmark tables were not fetched.
- No sourced iPhone 15/16 numbers for sub-1B models via llama.cpp or ExecuTorch Core ML.
- No sourced battery %/hour figures for small models specifically.
- The Ertas and Zenn numbers are single-author blogs.
- Several arXiv IDs (2605.x, 2607.x, 2611.x) are very recent preprints seen only via snippets or abstracts; verify them before final citation.

## Mid- and low-end Android constraints (RAM per app, mmap, background killing)

### Takeaway
Android 17 introduced **per-app memory limits**: first on Pixel, rolling out to other OEMs across 4 GB–16 GB+ devices. Apps that exceed them are first zRAM-swapped (jank), then killed. Memory-mapped (clean, file-backed) weights are reclaimable, but anonymous memory (KV cache, scratch buffers) counts against limits. Keep a small model's total anonymous footprint low. On iOS, the increased-memory-limit entitlement is best-effort and device-dependent.

### Cited Findings
- **Android 17 per-app memory limits** start on Pixel; more OEMs adopt them over the next year across 4 GB to 16 GB+ RAM devices.
  - Exceeding a limit triggers zRAM compression (extra CPU, UI jank), then process termination.
  - Limiter kills show as `REASON_OTHER` with description "MemoryLimiter:AnonSwap" in `ApplicationExitInfo`.
  - Android vitals tracks "Anonymous RSS + swap".
  - Google ties the change to rising memory prices keeping device RAM flat or lower. Exact limit values are not published.

  — [Android Developers Blog, Aug 2026](https://android-developers.googleblog.com/2026/08/app-broader-memory-limits.html)
- Android's heap size limit varies by device and its total RAM. — [Android memory overview](https://developer.android.com/topic/performance/memory-overview)
- **mmap for weights** (single-author practitioner blogs):
  - mmap'd weights load pages only when touched and are clean, reclaimable pages. Measure PSS, not VSS.
  - The KV cache is a common cause of LowMemoryKiller kills during generation; don't put it on the Java heap. — [xckevin blog](https://xckevin.github.io/en/blog/android-on-device-ai-memory-kv-cache/)
- **iOS** `com.apple.developer.kernel.increased-memory-limit` is available only on some device models. Apps must behave correctly if extra memory isn't granted. — [Apple docs](https://developer.apple.com/tutorials/data/documentation/bundleresources/entitlements/com.apple.developer.kernel.increased-memory-limit.md)
  - One developer reports about a 6 GB cap on a 12 GB iPhone even with the entitlement. — [Apple Developer Forums](https://developer.apple.com/forums/thread/834805)
- Huawei cold-start mmap took up to 20 s vs 1.2 s warm, and background AI workloads sharply cut decode. — [arXiv 2410.03613v5](https://arxiv.org/html/2410.03613v5)

### Inferences
- **Design target for 4 GB-RAM Android phones:** keep total app RSS for the LLM under roughly 500–600 MB. That means a model of ≤ ~400M parameters at int8, or ≤ ~1B at int4 with a short context of 1–2K. Quantize the KV cache (llama.cpp supports q8_0 K/V cache) and cap the context.
  - This keeps the app well within what the Android 17 memory limiter is likely to allow, though actual limits are unpublished.
- **Avoid hosting the model in a background service** expecting persistence. Load on demand in the foreground and checkpoint or release on `onTrimMemory`. [Background.]

### Gaps
- Actual numeric per-app limits for Android 17 by RAM class are not published.
- No sourced data on OEM-specific background killing (e.g., Xiaomi/Samsung aggressiveness) for LLM apps.

## Constrained decoding / grammar-guided JSON for reliable function calling

### Takeaway
Every main path offers constrained decoding: llama.cpp GBNF / JSON-schema grammars, LiteRT-LM's tool-use constrained decoding, and Apple's `@Generable` guided generation. For a tiny agentic model, constrained decoding is the cheapest reliability win. It guarantees syntactically valid tool-call JSON, so model capacity goes to choosing the right tool and arguments.

### Cited Findings
- LiteRT-LM lists "function calling support for agentic workflows with constrained decoding for improved accuracy". — [LiteRT-LM overview](https://developers.google.com/edge/litert-lm/overview.md)
- Apple's `@Generable` macro lets developers define Swift types, and the framework "provides strong guarantees" that output conforms. Apple's tech report describes it as constrained decoding. — [Apple FoundationModels guided generation](https://developer.apple.com/tutorials/data/documentation/foundationmodels/generating-swift-data-structures-with-guided-generation.md); [arXiv 2507.13575](https://arxiv.org/pdf/2507.13575)
- Apple publishes a Python FM SDK with guided generation docs. — [python-apple-fm-sdk guided generation](https://apple.github.io/python-apple-fm-sdk/guided_generation.html)
- Cactus exposes `@cactus.tool` functions, with `complete()` returning proposed calls and `run()` executing them. — [Cactus GitHub](https://github.com/cactus-compute/cactus)
- FunctionGemma 270M has a "mobile-actions" fine-tune published for LiteRT-LM, at 154 tok/s decode on S25 Ultra. — [LiteRT-LM overview](https://developers.google.com/edge/litert-lm/overview.md)

### Inferences [background, not verified this session]
- **llama.cpp:**
  - Supports GBNF grammars (`--grammar`, `grammars/json.gbnf`) and `--json-schema`, converted to GBNF internally. This is available from the C API (`llama_sampler_init_grammar`), so it works in JNI/Swift wrappers.
  - Grammar sampling adds per-token CPU overhead. That overhead is noticeable at 100+ tok/s with tiny models, but usually acceptable.
  - Lazy grammars (triggered on a tool-call start token) avoid constraining free-text replies.
- **ExecuTorch** has no built-in grammar engine in the LLM runner as far as known. You would have to add logit masking yourself, e.g. with a library like XGrammar or llguidance compiled for mobile. This is a point in llama.cpp's favour for an agentic model.
- **Train the model on the exact tool-call format** the grammar enforces (e.g., special tokens `<tool_call>{json}</tool_call>`). Then constraints rarely fight the model's distribution.

### Gaps
- No measured overhead numbers for GBNF on phones.
- No confirmation of ExecuTorch, MLC or ONNX GenAI constrained-decoding support in late 2026 from fetched sources.

## Recommended deployment path for a solo developer with a custom small GPT in PyTorch

### Takeaway
**Primary path: make the architecture Llama-compatible, then go through GGUF and llama.cpp on both platforms.**
1. Export HF-format safetensors, `config.json` with `LlamaForCausalLM`, and an HF `tokenizer.json`.
2. Run `convert_hf_to_gguf.py`.
3. Run `llama-quantize` to Q8_0 (≤500M) or Q4_0 / Q4_K_M (≥1B). Optionally use an imatrix, and QAT before export for 4-bit.
4. Embed llama.cpp in Android via the JNI/Kotlin example or llama.rn (React Native), and in iOS via the xcframework/Swift example.
5. Use GBNF/JSON-schema grammars for tool calls.

**Secondary path: ExecuTorch**, if the architecture can't be Llama-shaped or you want Core ML/QNN NPU acceleration and torchao QAT end-to-end.

**Tertiary path: LiteRT-LM**, for the best Android GPU/NPU prefill numbers, accepting extra conversion work and an early-preview Swift API.

### Cited Findings
- llama.cpp needs no new code if the architecture is already supported; new architectures need Python converter and C++ graph work. — [llama.cpp HOWTO-add-model](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/development/HOWTO-add-model.md)
- ExecuTorch deploys PyTorch models without rewriting, has production-grade XNNPACK, Core ML and QNN backends, and integrates with HF via optimum-executorch. — [ExecuTorch 1.0 blog](https://pytorch.org/blog/introducing-executorch-1-0/)
- Meta's mobile 4-bit recipe (8da4w, group 32, 8-bit embeddings) with QAT+LoRA matched BF16 quality competitively. — [Meta AI blog](https://ai.meta.com/blog/meta-llama-quantized-lightweight-models/)
- Q4_0/Q8_0 get the biggest ARM instruction (i8mm/KleidiAI) speedups in llama.cpp. — [arXiv 2410.03613v5](https://arxiv.org/html/2410.03613v5); [Zenn](https://zenn.dev/kabayan/articles/7c864bcfee38ae)
- LiteRT-LM: Kotlin is stable, Swift is early preview, NPU is Android-only. — [LiteRT-LM overview](https://developers.google.com/edge/litert-lm/overview.md)
- Apple Foundation Models can't run a custom base model, and its adapter toolkit is discontinued for OS 27+. — [Apple adapter page](https://developer.apple.com/apple-intelligence/foundation-models-adapter)

### Inferences — concrete plan
1. **Architecture constraint, to decide before training:**
   - Use Llama-style blocks: RMSNorm, RoPE, SwiGLU, GQA, no biases, tied embeddings.
   - Use a vocabulary of about 32k–50k with an HF BPE tokenizer.
   - Use dims divisible by 32 (needed for Q4_0/Q8_0 block size 32; k-quants prefer 256-multiples).
   - Under this constraint, every runtime above accepts the model with no runtime code.
2. **Quantization plan:**
   - Under ~400M: ship Q8_0 (about 1.06 bytes/param, e.g. a 135M model is about 145 MB and a 360M model about 380 MB).
   - 0.5–1.5B: QAT (torchao int8-dyn-act/int4-weight, group 32) in the final fine-tune, then Q4_0 GGUF, or ExecuTorch 8da4w.
   - Always evaluate the *quantized* model on the tool-calling eval set, not only the fp16 model.
3. **Android:**
   - Use llama.cpp's Android example (Kotlin + JNI, CPU with KleidiAI/i8mm). Ship the model as a downloadable asset (Play Asset Delivery or first-run download), not inside the APK.
   - mmap the GGUF, use a q8_0 KV cache and a context of 1–2K, and use threads equal to the number of big cores.
   - Test on a 4 GB device and under Android 17 memory-limiter adb commands.
4. **iOS:**
   - Use the llama.cpp xcframework with the Metal backend, or ExecuTorch with the Core ML/XNNPACK backend.
   - Keep the footprint well under default jetsam limits; don't rely on the increased-memory-limit entitlement.
5. **Reliability:**
   - Use GBNF/JSON-schema-constrained tool calls with lazy grammar triggering.
   - Cache the fixed system prompt plus tool-schema KV state to cut TTFT.
6. **Benchmark harness:** run `llama-bench` (pp512/tg128) on-device for each quant. Compare against FunctionGemma-270M (LiteRT-LM) and Qwen3-0.6B / LFM2-350M GGUF as baselines.
7. **Later optimisation:**
   - If prefill latency on Android becomes the bottleneck, port to ExecuTorch+QNN or LiteRT-LM GPU/NPU, which give 5–15x prefill gains per the Gemma 3 numbers.
   - Watch the NPU energy caveats (arXiv 2605.27435).

### Gaps
- No end-to-end case study was found of a solo developer shipping a custom-trained small GPT to both app stores via llama.cpp; the recommendation is synthesised.
- No sourced app-size or binary-size numbers for llama.cpp vs ExecuTorch vs LiteRT-LM runtimes.
- App Store / Play policy constraints on large model downloads were not researched.
