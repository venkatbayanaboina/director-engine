# Use Cases, Problems Solved, and Agentic Actions of Small On-Device (Mobile) LLMs — state as of late Dec 2026

Scope: why build a small agentic LLM for phones, what it does, shipped examples, and numbers. Model architecture and training are out of scope here (other researchers cover them). Research date: 2026-12-28. Info older than 2026 is flagged **[2024]** or **[2025]**.

---

## 1. What problems do on-device LLMs solve compared with cloud LLMs, and where do they fall short?

### Takeaway
On-device models win on privacy (data never leaves the phone), offline use, cost (no server bill per query), and low latency for short structured outputs. A 270M function-calling model gets its first token in about 0.3 s on a flagship phone. They lose on quality for open-ended or complex reasoning, are about 3x less energy-efficient per token than batched server inference, and are limited by RAM and battery. The industry has settled on hybrid designs: a small local model plus cloud escalation. Apple's Private Cloud Compute and Sarvam's cloud overflow both work this way.

### Cited Findings
**Benefits**
- Privacy and offline use: Google positions FunctionGemma for "offline, private agents for device tasks" such as Mobile Actions. — [FunctionGemma model card](https://gemma.ai/models/functiongemma/model-card/)
- Latency and footprint, FunctionGemma 270M on a Samsung S25 Ultra (CPU, LiteRT XNNPACK, 4 threads, dynamic int8, 512 prefill / 32 decode tokens):
  - prefill about 1,718 tok/s, decode about 126 tok/s
  - time to first token 0.3 s
  - model size 288 MB, peak RSS about 551 MB
  - Source: [FunctionGemma model card](https://gemma.ai/models/functiongemma/model-card/)
- Octopus v2 (2B, Android API calling) **[2024]**: the authors report about 35x lower latency than Llama-7B with RAG-based function calling. On iPhone this means "37 times more function calls with the same battery." — [Octopus v2 paper, arXiv 2404.01744](https://arxiv.org/html/2404.01744v2)
- Energy per token **[2024]**: MobileLLM authors estimate a 350M 8-bit model uses about 0.035 J/token, which they say is enough for a full day of conversational use on an iPhone. — [MobileLLM, arXiv 2402.14905](https://arxiv.org/abs/2402.14905)
- A typical CPU-based on-device LLM round uses about 20 mAh, so a phone battery could support hundreds of rounds. GPU inference is significantly more energy-efficient than CPU. — [Understanding LLMs in Your Pockets, arXiv 2410.03613](https://arxiv.org/html/2410.03613v5)
- Cost, Apple's model: the on-device model is free to call. Apple's Private Cloud Compute model is free for developers with fewer than 2 million first-time downloads, and needs no API keys or account setup. Apple says no prompts are stored. — [WWDC26 session 241, "What's new in Foundation Models"](https://developer.apple.com/videos/play/wwdc2026/241/)
- Cost, research: hybrid routing (small model by default, large model when needed) cuts cost while keeping quality. The foundational study is Microsoft's Hybrid LLM (ICLR 2024). — [Hybrid LLM, arXiv 2404.14618](https://arxiv.org/abs/2404.14618v1)
- Cost, vendor claims: an Eden AI blog claims 80–90% cost reduction from hybrid routing, with no independent backing. Qualcomm claims up to 96% water savings from shifting inference to phones, which is a vendor figure. — [Eden AI](https://www.edenai.co/post/hybrid-ai-provider-strategy); [Qualcomm OnQ, Sept 2025](https://www.qualcomm.com/news/onq/2025/09/shifting-ai-inference-from-the-cloud-to-your-phone-can-reduce-ai-costs)
- Data residency (India example): Sarvam Edge advertises speech and translation running fully on-device with "no audio sent to the cloud." When device capacity is exceeded it overflows to India-hosted cloud. — [Sarvam Edge product page](https://www.sarvam.ai/products/edge)

**Limits**
- Quality on hard tasks: FunctionGemma's model card says performance drops on open-ended or highly complex tasks. It also says the model struggles with ambiguity and common-sense reasoning, is "not a knowledge base", and had English-only safety evaluations. — [FunctionGemma model card](https://gemma.ai/models/functiongemma/model-card/)
- Apple's guidance: the on-device model is optimized for summarization, extraction and classification, and "device scale models require tasks to be broken down into smaller pieces." — [Apple Foundation Models docs](https://developer.apple.com/documentation/foundationmodels/adding-intelligent-app-features-with-generative-models.md)
- Context limits: Apple's on-device model has `contextSize` 8,192 tokens. Apple's PCC server model has 32,000. — [WWDC26 session 241](https://developer.apple.com/videos/play/wwdc2026/241/)
- Energy efficiency: on-device inference is about 3x less energy-efficient than batched server inference. 88–90% of the environmental impact of local inference comes from the device's embodied carbon. The relationship between quantization and energy is non-monotonic. — [The Battery Price of Edge AI, arXiv 2609.11940](https://arxiv.org/pdf/2609.11940) (preprint, not peer-review verified)
- Larger models drain batteries: a fully charged iPhone can run a 7B LLM for less than two hours. — [DiSCo, arXiv 2502.11417](https://arxiv.org/html/2502.11417v2)
- On a Galaxy S25 Ultra, importance-aware quantization gave negligible energy savings compared with standard mixed precision. — [Sustainability Is Not Linear, arXiv 2603.26603](https://arxiv.org/pdf/2603.26603)
- Reliability in practice: Apple developer forum users report that tool calling seemed degraded after iOS 26.4, "only works half the time for really obvious things." This is anecdotal. — [Apple Developer Forums, Foundation Models](https://developer.apple.com/forums/topics/machine-learning-and-ai/machine-learning-and-ai-foundation-models)
- OS-level quotas: Android AICore enforces a per-app inference quota on Gemini Nano. — [ML Kit GenAI overview](https://developers.google.com/ml-kit/genai)

### Inferences
- The strongest case for a small on-device model is **short, structured, high-frequency outputs**: intent and function-call JSON, classification, extraction, short rewrites. These need few output tokens, so latency and battery are good. Long-form chat is where small models are weakest and battery costs build up.
- Running about 300M parameters at int8 (about 0.3 GB on disk, about 0.55 GB RAM) fits low-end 3–4 GB phones easily. 7B-class models do not fit practically on battery.
- Cost savings matter most to the **app developer** (no per-query server bill), not the end user. The user's benefits are privacy and offline use.

### Gaps
- No independent, rigorous measurement of real-world dollar savings from smartphone hybrid routing was found. The headline percentages come from vendors or blogs.
- No sourced thermal-throttling data for sustained on-device agent loops.
- No sourced regulatory analysis (GDPR, India's DPDP Act) specific to on-device LLMs.

---

## 2. What concrete use cases exist on phones?

### Takeaway
Shipped or platform-supported use cases fall into a few groups:
1. Text utilities: summarization, proofreading, rewriting, smart reply, image description.
2. Function calling to OS and device APIs: calendar, flashlight, contacts, maps, and similar.
3. Local RAG over personal data, such as Spotlight-backed search.
4. Multi-step app tasks: food delivery, grocery and rideshare through AppFunctions, plus UI automation.
5. Speech and translation for under-served languages.

### Cited Findings
- **Text utilities (Android):** the ML Kit GenAI APIs on Gemini Nano via AICore offer Summarization (articles or chats to bullets), Proofreading, Rewriting (tone and style changes), and Image Description, plus a Prompt API for custom prompts. Google recommends inputs under about 256 tokens for proofreading and rewriting. The first four APIs launched in May 2025 **[2025]**. — [ML Kit GenAI](https://developers.google.com/ml-kit/genai); [Android Developers Blog May 2025](https://android-developers.googleblog.com/2025/05/on-device-gen-ai-apis-ml-kit-gemini-nano.html?hl=ja_JP)
- **Device-action function calling:** FunctionGemma "parses natural language and identifies the correct OS tool to execute commands." Examples include creating a calendar event and turning on the flashlight. — [Google blog: FunctionGemma](https://blog.google/technology/developers/functiongemma/)
- **Voice game control:** in the "Tiny Garden" demo, voice commands map to app functions. Both the Mobile Actions and Tiny Garden demos run in the Google AI Edge Gallery app on Android and iOS. — [Google Developers Blog: On-device function calling in AI Edge Gallery](https://developers.googleblog.com/en/on-device-function-calling-in-google-ai-edge-gallery/)
- **Android API calling:** Octopus v2 **[2024]** targets Android system APIs as tools. — [Octopus v2](https://arxiv.org/html/2404.01744v2)
- **Local RAG:** WWDC26 added a Spotlight-powered search tool to Foundation Models that "enables fully local RAG". It also added OCRTool (structured text extraction from images) and BarcodeReaderTool. — [WWDC26 session 241](https://developer.apple.com/videos/play/wwdc2026/241/)
- **Vision and multimodal:** Apple's 2026 on-device model accepts image attachments. — [WWDC26 session 241](https://developer.apple.com/videos/play/wwdc2026/241/)
- Gemma 3n takes image, audio, video and text input and runs in about 2 GB (E2B) or 3 GB (E4B) of effective memory. Its audio encoder handles clips up to 30 s at launch **[2025]**. — [Gemma 3n developer guide](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/)
- **Multi-step task delegation:** Gemini on the Galaxy S26 and select Pixel 10 phones handles multi-step tasks from a long press of the power button. It started as a beta covering food delivery, grocery and rideshare apps in the US and Korea. Example: "Show me pictures of my cat from Samsung Gallery." — [Android Developers Blog, Feb 2026: The Intelligent OS](https://android-developers.googleblog.com/2026/02/the-intelligent-os-making-ai-agents.html?m=1)
- **Assistant tasks (Meta):** MobileLLM-Pro (about 1B, late 2025) targets summarization, rewriting, simple function calling and Q&A. It has a non-commercial license. — [MobileLLM-Pro HF card](https://huggingface.co/facebook/MobileLLM-Pro/blob/main/README.md)
- **Speech and translation for Indian languages:** Sarvam Edge includes:
  - a 74M-parameter unified ASR model (about 294 MB)
  - a 24M-parameter TTS model
  - translation across 11 languages and 110 pairs
  - Sources: [Analytics Vidhya, Mar 2026](https://www.analyticsvidhya.com/blog/2026/03/sarvam-edge/); [Sarvam Edge blog](https://www.sarvam.ai/blogs/sarvam-edge/)
- **Desktop personal-assistant analogue:** TinyAgent **[2024]** is a Mac assistant built on 1.1B and 7B models. It drives apps such as Mail, Calendar, Contacts and Maps. — [TinyAgent, arXiv 2409.00608](https://arxiv.org/html/2409.00608v2)

### Inferences
- The OS vendors (Apple and Google) now ship free, preinstalled base models for **generic text utilities**. A new third-party model has little reason to compete on summarize, rewrite or proofread on flagship phones. The gaps are unsupported devices, unsupported languages, and domain-specific actions.
- Function calling to a **fixed, known toolset** is where tiny models (270M–1B) shine after fine-tuning. Open-ended screen control still needs about 3B-class VLMs or the cloud.

### Gaps
- Notification summarization, smart reply, form filling and accessibility use cases were not individually sourced in this pass. Apple Intelligence notification summaries and Gboard smart reply exist, but I didn't fetch primary sources for them.
- Samsung Galaxy AI on-device features (Live Translate and others) were not researched in this pass.

---

## 3. What does "agentic" mean for a small model?

### Takeaway
For phone-scale models, "agentic" in practice means:
- picking the right tool from a known set and emitting a valid, schema-constrained call (JSON or a typed struct)
- deciding *whether* a tool is needed at all (relevance detection)
- short multi-step chains with mode switching
- escalating to a bigger cloud model when the task is too hard

Long-horizon autonomous planning is not yet reliable at small sizes. Parallel and multi-call scores stay low.

### Cited Findings
- **Tool selection plus deciding whether to call:** in Apple's sample, the model "decides whether it can provide an answer or if it needs the help of a tool." Tools are built by adopting the `Tool` protocol. — [WWDC25 session 286](https://developer.apple.com/videos/play/wwdc2025/286/?time=351); [Foundation Models docs](https://developer.apple.com/documentation/foundationmodels.md)
- **Structured output:** Apple's `@Generable` macro uses constrained decoding to guarantee structurally correct Swift types. Later sessions added regex guides and dynamic runtime schemas. — [WWDC25 session 286](https://developer.apple.com/videos/play/wwdc2025/286/?time=1119); [WWDC25 session 301](https://developer.apple.com/videos/play/wwdc2025/301/)
- **Mode switching and escalation:** WWDC26 "Dynamic Profiles" let one session switch instructions, tools, model and reasoning level while keeping the transcript. Apple's example routes a "brainstorm" mode to the PCC model with `.reasoningLevel(.deep)`, while image analysis stays local. — [WWDC26 session 241](https://developer.apple.com/videos/play/wwdc2026/241/)
- **Model abstraction layer:** the `LanguageModel` protocol lets local models (CoreAI, MLX) and cloud models (Apple PCC, plus Swift packages from Anthropic and Google for frontier models) back the same session. — [WWDC26 session 241](https://developer.apple.com/videos/play/wwdc2026/241/)
- **How small models do on function-calling benchmarks:** FunctionGemma 270M, 0-shot, BFCL categories:

  | Category | Score |
  |---|---|
  | Simple | 61.6 |
  | Multiple | 63.5 |
  | Parallel | 39.0 |
  | Parallel Multiple | 29.5 |
  | Live Simple | 36.2 |
  | Live Multiple | 25.7 |
  | Relevance | 61.1 |
  | Irrelevance | 73.7 |

  Fine-tuning on Mobile Actions raised accuracy from 58% to 85%. — [FunctionGemma model card](https://gemma.ai/models/functiongemma/model-card/)
- **Small models can match large ones on narrow API calling** **[2024]**: MobileLLM-350M reaches exact-match API-calling scores comparable to LLaMA-v2 7B. — [MobileLLM paper](https://arxiv.org/abs/2402.14905)
- **TinyAgent planning** **[2024]**: TinyAgent uses an LLMCompiler-style planner that generates function-call plans, plus tool retrieval. A third-party summary reports 80.06% success for the 1.1B model and 84.95% for the 7B, with 2.9 s and 13.1 s end-to-end latency. I couldn't verify these numbers against the original paper. — [alphaXiv overview](https://www.alphaxiv.org/overview/2409.00608); [TinyAgent paper](https://arxiv.org/html/2409.00608v2)
- **Router pattern:** a lightweight on-phone router decides between the local SLM and an edge or cloud server. Uncertainty-based routing keeps confident answers on-device and offloads the rest. — [arXiv 2508.11291](https://arxiv.org/html/2508.11291); [arXiv 2502.11021](https://arxiv.org/html/2502.11021v1)
- **Device-cloud GUI agents:** LightAgent/OpenPhone pairs a 3B on-device GUI agent with cloud escalation routed by task difficulty. — [OpenPhone, arXiv 2510.22009](https://arxiv.org/html/2510.22009v2)

### Inferences
- A realistic "agentic" spec for a solo-built small model:
  1. Reliable single-call and sequential tool calls over 10–50 known tools.
  2. Strong relevance and irrelevance detection, so it doesn't call tools unnecessarily.
  3. Grammar- or schema-constrained JSON.
  4. An explicit "escalate" tool or output that hands off to a cloud model.
- Parallel and multi-call scores of about 20–40% at 270M suggest that complex multi-step plans should be split into sequential single calls driven by an app-side loop.

### Gaps
- No apples-to-apples benchmark comparing 0.3B / 1B / 3B models on mobile-specific multi-step tool tasks as of late 2026 was found.

---

## 4. How do phone platforms expose actions to models?

### Takeaway
- **Apple:** apps expose actions as `Tool` implementations inside the Foundation Models framework. The 2026 framework adds system tools (OCR, barcode, Spotlight), PCC escalation, and third-party model plug-ins.
- **Android:** apps expose actions as **AppFunctions**, described as "the mobile equivalent of MCP tools", on Android 16+. Gemini integration was a private preview as of May 2026. There is also a zero-code UI-automation framework, and Gemini Nano through AICore / ML Kit GenAI for text tasks.
- A third-party model can call AppFunctions if it holds the right permission, but that permission is privileged.

### Cited Findings
- **AppFunctions:** an Android platform API plus a Jetpack library, described as "the mobile equivalent of tools within the Model Context Protocol (MCP)." Callers need `EXECUTE_APP_FUNCTIONS`. It requires Android 16+. As of May 2026, Gemini integration is in private preview with trusted testers. — [Android AppFunctions overview](https://developer.android.com/ai/appfunctions?authuser=0)
- **Android UI automation framework:** lets agents "execute generic tasks on users' installed apps" with zero developer code. Users keep transparency and control, and can monitor progress or take over manually. Android 17 is set to broaden this. — [Android Developers Blog, Feb 2026](https://android-developers.googleblog.com/2026/02/the-intelligent-os-making-ai-agents.html?m=1)
- **Gemini Nano via AICore:** a shared on-device model all apps can use. There are separate device lists for the task APIs and the Prompt API. The Prompt API runs on nano-v2, with Pixel 10 listed first. Output can be streamed or returned whole, and each app gets a quota. — [ML Kit GenAI](https://developers.google.com/ml-kit/genai); [Gemini Nano docs](https://developer.android.com/ai/gemini-nano)
- **Apple Foundation Models:**
  - Tool protocol, `@Generable` guided generation, and token-counting and context-inspection APIs (iOS 26.4).
  - New in iOS 27: the on-device model was "rebuilt from the ground up" with better tool calling and vision.
  - Also new: a Python SDK, an `fm` CLI, an Evaluations framework, and an open-sourced core framework.
  - Requires the user to enable Apple Intelligence on a supported device.
  - Sources: [WWDC26 session 241](https://developer.apple.com/videos/play/wwdc2026/241/); [Apple docs](https://developer.apple.com/documentation/foundationmodels/adding-intelligent-app-features-with-generative-models.md)
- **Apple on-device model specs** **[2025]**: about 3B parameters, with KV-cache sharing and 2-bit quantization-aware training. It supports 16 languages and is competitive with Qwen-2.5-3B. — [Apple Intelligence Foundation Language Models Tech Report 2025, arXiv 2507.13575](https://arxiv.org/abs/2507.13575); [InfoQ](https://www.infoq.com/news/2025/07/apple-foundation-models-ios26)
- **Running third-party local models on iOS:** possible through the open-source `MLXLanguageModel` and `CoreAILanguageModel` implementations of the `LanguageModel` protocol. — [WWDC26 session 241](https://developer.apple.com/videos/play/wwdc2026/241/)
- **Running a custom model on Android:** FunctionGemma deploys with LiteRT-LM, from Hugging Face or Kaggle. — [Google Developers Blog](https://developers.googleblog.com/en/on-device-function-calling-in-google-ai-edge-gallery/)

### Inferences
- On iOS 27, a custom small model can plug directly into Apple's agent stack (tools, profiles, PCC escalation) through `LanguageModel` with MLX or Core AI. That makes "bring your own small model" a realistic route for a solo developer.
- On Android, a third-party model inside its own app can call its own functions and OS intents directly. Cross-app AppFunctions calls need the `EXECUTE_APP_FUNCTIONS` permission, which appears aimed at system and assistant apps. That limits a third-party "super agent" unless it uses Accessibility-based UI control. (Inference; the permission's grant policy was not verified.)

### Gaps
- App Intents / Siri integration specifics for 2026 (how App Intents connect to Foundation Models tools) were not fetched.
- Samsung Galaxy AI developer surfaces were not researched.
- Whether third-party apps can get `EXECUTE_APP_FUNCTIONS` was not verified.

---

## 5. Which products and research projects show on-device agents, and what worked or didn't?

### Takeaway
Function-calling agents over fixed APIs work well at 270M–2B after task-specific fine-tuning (FunctionGemma, Octopus v2, TinyAgent, MobileLLM). Screen-control (GUI) agents are harder:
- Apple's 3B Ferret-UI Lite scored only 28% on AndroidWorld.
- 2026 preprints claim about 83% for 3B-scale models, but these are unverified.
- The strongest results still come from cloud multi-agent systems.

### Cited Findings
- **FunctionGemma** (Google, 270M): Mobile Actions accuracy rose from 58% to 85% with fine-tuning. Runs in the AI Edge Gallery on Android and iOS. Google says it is designed to be fine-tuned and is "not intended for use as a direct dialogue model." Training-data cutoff is Aug 2024. — [Model card](https://gemma.ai/models/functiongemma/model-card/); [DeepMind page](https://deepmind.google/models/gemma/functiongemma/)
- **Octopus v2** (Nexa AI / Stanford, 2B) **[2024]**: encodes functions as special "functional tokens" to cut context length. Reports 35x lower latency and 37x more calls per battery than a RAG setup with Llama-7B. — [arXiv 2404.01744](https://arxiv.org/html/2404.01744v2)
- **TinyAgent** (UC Berkeley, 1.1B / 7B) **[2024]**: Mac assistant with tool retrieval and planning. Unverified third-party numbers: 80–85% success, 2.9–13.1 s latency. — [arXiv 2409.00608](https://arxiv.org/html/2409.00608v2); [alphaXiv](https://www.alphaxiv.org/overview/2409.00608)
- **MobileLLM** (Meta, 125M–350M) **[2024]**: matched LLaMA-v2 7B on an API-calling exact-match task. Not shipped in a Meta consumer product, and has a non-commercial license. — [arXiv 2402.14905](https://arxiv.org/abs/2402.14905); [GitHub](https://github.com/facebookresearch/MobileLLM)
- **Ferret-UI Lite** (Apple, 3B): 28.0% on AndroidWorld and 19.8% on OSWorld. — [arXiv 2509.26539](https://arxiv.org/abs/2509.26539)
- **HyMobileAgent** (2026 preprint, 3B-scale VLM): claims 82.6% on AndroidWorld. Whether it runs fully on-device is unclear. — [HF papers 2607.14548](https://huggingface.co/papers/2607.14548.md)
- **MobileExplorer** (2026): runs fully on commercial phones and reports keeping AndroidWorld success while using fewer reasoning steps. — [arXiv 2605.27761](https://arxiv.org/html/2605.27761)
- **Cloud reference point:** Minitap's multi-agent system reports 100% on AndroidWorld using large cloud models. AndroidWorld is near saturation, with agents above 90%, and newer benchmarks (MobileWorld, AndroidDaily) are emerging. — [arXiv 2602.07787](https://arxiv.org/html/2602.07787v1)
- **Shipped commercial agent:** Gemini's multi-step task delegation on the Galaxy S26 and Pixel 10 is beta and limited to curated food, grocery and rideshare apps in the US and Korea. It is cloud Gemini rather than a small on-device model, as far as the source indicates. — [Android Developers Blog, Feb 2026](https://android-developers.googleblog.com/2026/02/the-intelligent-os-making-ai-agents.html?m=1)
- **What didn't work (anecdotal):** developers report flaky tool calling in Apple's on-device model after iOS 26.4. — [Apple Developer Forums](https://developer.apple.com/forums/topics/machine-learning-and-ai/machine-learning-and-ai-foundation-models)

### Inferences
- What worked: narrow tool sets, fine-tuning on synthetic task data, compact function representations (functional tokens, tool retrieval), and constrained decoding.
- What remains hard: generic GUI agents at small scale, parallel or multiple calls, and ambiguous requests.
- Even Google ships its flagship cross-app agent as a curated beta, which suggests reliability and safety are the real barriers, not capability alone.

### Gaps
- Mobile-Agent (Alibaba), AppAgent (Tencent) and UI-TARS details and their on-device feasibility were not fetched in this pass.
- I found no published user-retention or adoption data for any on-device agent product.

---

## 6. What niche or under-served use cases could a new small model target?

### Takeaway
The clearest openings are:
1. **Indian and other low-resource languages.** Apple supports 16 languages. Sarvam is active but focused on speech and translation, plus feature phones.
2. **Low-end Android phones (3–4 GB RAM)** that don't get Gemini Nano or AICore. A model of about 300M parameters at int8 fits easily.
3. **Offline or poorly connected regions.**
4. **Domain-specific action sets**, such as UPI or payments helpers, agriculture, government forms and health triage, where a fine-tuned tiny function-caller beats a generic one.

### Cited Findings
- **Gemini Nano device coverage is limited:** the Prompt API's newest Nano version is listed first on Pixel 10, and the task APIs have separate device lists. — [ML Kit GenAI](https://developers.google.com/ml-kit/genai)
- **Apple's on-device model is limited:** it needs Apple Intelligence-capable devices and supports 16 languages **[2025]**. — [Apple docs](https://developer.apple.com/documentation/foundationmodels/adding-intelligent-app-features-with-generative-models.md); [Apple Tech Report 2025](https://arxiv.org/abs/2507.13575)
- **Tiny models fit low-end RAM:** 288 MB model, 551 MB peak RSS (FunctionGemma int8). — [FunctionGemma model card](https://gemma.ai/models/functiongemma/model-card/)
- Gemma 3n multimodal runs in about 2 GB (E2B). — [Gemma 3n dev guide](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/)
- **India-language competition (Sarvam):**
  - Sarvam showed an assistant on a basic feature phone with no internet at the Feb 2026 AI Impact Summit. — [AOL](https://www.aol.com/articles/india-enters-ai-race-chatgpt-061335736.html); [Cryptorank](https://cryptorank.io/news/feed/e62d5-sarvam-ai-edge-models-feature-phones)
  - Sarvam Edge's claimed language coverage varies by source: 10 Indian languages in the launch blog, 22+ on the product page. — [Sarvam blog](https://www.sarvam.ai/blogs/sarvam-edge/); [Sarvam product page](https://www.sarvam.ai/products/edge)
  - Sarvam lists Meta Ray-Ban, Bosch automotive and Qualcomm silicon as targets. These are marketing claims and their status is unverified. — [Sarvam product page](https://www.sarvam.ai/products/edge)
- **Fine-tuning is the lever:** Google says FunctionGemma is "designed to be highly performant after fine-tuning" on task-specific data. — [FunctionGemma model card](https://gemma.ai/models/functiongemma/model-card/)
- **Safety evaluations for tiny models are English-only** (FunctionGemma), which leaves a gap for non-English deployments. — [FunctionGemma model card](https://gemma.ai/models/functiongemma/model-card/)

### Inferences
- A solo developer's differentiation probably isn't "a better general small LLM". Google, Apple, Meta and Alibaba (Qwen) all ship those free. It is more likely to be **a tiny agentic function-caller for a specific language set and action domain**, packaged as an SDK or app that runs on phones without Gemini Nano or Apple Intelligence. One example: Telugu/Hindi/English code-mixed voice commands that map to phone actions, offline.
- A pragmatic route is to fine-tune an existing small base model (FunctionGemma 270M, Gemma 3n, Qwen-class) rather than pretraining from scratch. That is an inference from the model card's fine-tuning guidance; training details are covered by other researchers.
- Pair the model with an Indic ASR front-end for voice-first users, and add an "escalate to cloud" path for hard queries.

### Gaps
- No quantitative data was found on the share of Indian smartphones with 3–4 GB RAM, or on how many devices are eligible for Gemini Nano or AICore.
- No benchmark of small LLM function-calling accuracy in Indian languages or code-mixed languages was found.
- No verified evidence that Sarvam's on-phone assistant is commercially available, or which languages each device supports.
