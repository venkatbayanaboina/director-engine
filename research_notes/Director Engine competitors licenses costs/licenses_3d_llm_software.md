# Commercial licensing of 3D generation models, LLMs, software tools and asset libraries for "Director Engine" (cloud SaaS, possible later on-prem/desktop) — state as of late Dec 2026

> Not legal advice. Everything below is based on primary license files / model cards where reachable, checked on 2026-12-28. Items marked **[LAWYER]** are ambiguities for counsel. Items marked **[not re-fetched]** come from well-known license texts I couldn't open in this session (blocked or rate-limited); re-check them before relying on them.

---

## 1. 3D generation models (image/text → .glb): license, commercial SaaS, thresholds, territory, derivatives, outputs

### Takeaway
The cleanest commercially usable 3D generators are **TRELLIS / TRELLIS.2 (MIT weights + code), TripoSR / TripoSG / TripoSF (MIT), InstantMesh and Step1X-3D (Apache-2.0)**. **The MIT label on TRELLIS.2 does not cover its default pipeline, though.** It loads **briaai/RMBG-2.0** for background removal (CC BY-NC 4.0 / Bria license, so non-commercial without a Bria deal) and **DINOv3** for image conditioning (custom Meta DINOv3 License). It also uses **nvdiffrast / nvdiffrec** (NVIDIA Source Code License, which allows non-commercial use only) for rendering/PBR baking. TRELLIS v1 has a similar trap: `diffoctreerast` is derived from Inria's non-commercial Gaussian-Splatting rasterizer. **Hunyuan3D 2.0/2.1/Omni** cannot be licensed in the **EU, UK and South Korea**, have a **1M MAU** cap, and ban using outputs to improve other models. Newer Hunyuan 3D (2.5, 3.0, 3.6) appear to be **API-only/closed**. **Stable Fast 3D / SPAR3D** use the Stability Community License: free under **US$1M annual revenue** (aggregate, from any source), registration required for commercial use, enterprise license above that.

### Quick matrix (verified items cite sources below)
| Model | Weights/code license | Commercial SaaS | Threshold | Territory | Outputs | Main dependency traps |
|---|---|---|---|---|---|---|
| TRELLIS (v1) | MIT | Yes (core) | None | None | No claim (MIT) | diffoctreerast (Inria NC-derived), FlexiCubes (NVIDIA license), nvdiffrast (NC) |
| TRELLIS.2-4B | MIT | Yes (core) | None | None | No claim | **RMBG-2.0 (NC)**, **DINOv3 License**, nvdiffrast/nvdiffrec (NC), TRELLIS v1 decoder reused |
| TripoSR | MIT | Yes | None | None | — | torchmcubes (check) |
| TripoSG / TripoSF | MIT | Yes | None | None | — | not audited |
| InstantMesh | Apache-2.0 | Yes | None | None | — | Zero123++ / FlexiCubes / nvdiffrast deps (not audited) |
| Step1X-3D | Apache-2.0 | Yes | None | None | — | texture stage deps not audited |
| Hunyuan3D 2.0 / 2.1 / 2mv / Omni | Tencent Hunyuan 3D Community License | Yes outside excluded territory | **>1M MAU → must request license** | **Excludes EU, UK, South Korea** | Tencent claims none; **can't use outputs to improve other models** | — |
| Hunyuan3D 2.5 / 3.0 / 3.6 | Closed / API | via Tencent Cloud API terms | — | — | — | — |
| Stable Fast 3D / SPAR3D | Stability AI Community License | Yes if < US$1M revenue + registered | **US$1M annual revenue (all sources, incl. affiliates)** | None stated | You own outputs | Can't use to build/improve foundation gen-AI models |
| Hi3D v1.0 (ex-Sparc3D) | "Hi3D Open License Agreement 1.0" | Yes, with branding | **200k MAU or US$1M monthly revenue → notify + separate license** | None reported | Standalone outputs exempt | bundles DINOv2, CLIP, **Hunyuan** components with their own terms |

### Cited Findings
**TRELLIS (v1, Microsoft)**
- README: "TRELLIS models and the majority of the code are licensed under the MIT License", but "The following submodules may have different licenses". These are `diffoctreerast` ("derived from the diff-gaussian-rasterization project") and a modified FlexiCubes with its own LICENSE — [microsoft/TRELLIS README](https://github.com/microsoft/TRELLIS)
- HF weights `microsoft/TRELLIS-image-large` are tagged `license:mit` — [HF model](https://huggingface.co/microsoft/TRELLIS-image-large)
- The diff-gaussian-rasterization upstream is the Inria/MPII "Gaussian-Splatting License": "The Software may be used "non-commercially", i.e., for research and/or evaluation purposes only"; commercial users must contact Inria (stip-sophia.transfert@inria.fr) — [graphdeco-inria/diff-gaussian-rasterization LICENSE.md](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/main/LICENSE.md)

**TRELLIS.2 (Microsoft, released Dec 2025)**
- README: "This model and code are released under the MIT License." Also: "certain dependencies operate under separate license terms". These are nvdiffrast ("Utilized for rendering generated 3D assets… governed by its own License") and nvdiffrec ("Implements the split-sum renderer for PBR materials"). FlexGEMM, CuMesh and O-Voxel are related packages with no license stated on the README — [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2)
- HF `microsoft/TRELLIS.2-4B` is tagged `license:mit`, ~16.4M downloads. The model card says "This model is released under the MIT License" and has no commercial-use note — [HF model card](https://huggingface.co/microsoft/TRELLIS.2-4B)
- **Key finding:** the official `pipeline.json` for TRELLIS.2-4B loads `"image_cond_model": {"name": "DinoV3FeatureExtractor", "args": {"model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m"}}` and `"rembg_model": {"name": "BiRefNet", "args": {"model_name": "briaai/RMBG-2.0"}}`. It also reuses the sparse-structure decoder from `microsoft/TRELLIS-image-large` — [TRELLIS.2-4B pipeline.json](https://huggingface.co/microsoft/TRELLIS.2-4B/blob/main/pipeline.json)
- nvdiffrast is under the "NVIDIA Source Code License (1-Way Commercial)": "The Work and any derivative works thereof only may be used or intended for use non-commercially", where non-commercially "means for research or evaluation purposes only and not for any direct or indirect monetary gain". Only NVIDIA and its affiliates may use it commercially — [nvdiffrast LICENSE.txt](https://github.com/NVlabs/nvdiffrast/blob/main/LICENSE.txt)
- RMBG-2.0 (BRIA): the GitHub README lists the license as CC BY-NC 4.0, with commercial use "subject to a commercial agreement with BRIA". The HF page (gated, tagged `license:other`) asks users to fill a form "to immediately access the model for non commercial use" — [Bria-AI/RMBG-2.0 GitHub](https://github.com/Bria-AI/RMBG-2.0); [HF briaai/RMBG-2.0](https://huggingface.co/briaai/rmbg-2.0)
- DINOv3 License (last updated Aug 19, 2025): a "non-exclusive, worldwide, non-transferable and royalty-free limited license… to use, reproduce, distribute, copy, create derivative works of". It doesn't explicitly mention commercial vs non-commercial use. It has Trade Controls / military / ITAR restrictions and a no-reverse-engineering clause, requires a copy of the agreement with any redistribution, and terminates if you sue Meta. Outputs are not restricted and there's no MAU cap — [facebookresearch/dinov3 LICENSE.md](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). The HF repo is gated, `license:other` — [HF dinov3-vitl16](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
- For comparison, DINOv2 (used by many other 3D models) is Apache-2.0 on HF — [facebook/dinov2-large](https://huggingface.co/facebook/dinov2-large)

**Tripo / VAST**
- TripoSR (`stabilityai/TripoSR`): `license:mit`, trained on Objaverse — [HF](https://huggingface.co/stabilityai/TripoSR)
- TripoSG (`VAST-AI/TripoSG`, 1.44B params, diffusers pipeline): `license:mit` — [HF](https://huggingface.co/VAST-AI/TripoSG)
- TripoSF (`VAST-AI/TripoSF`, VAE/reconstruction): `license:mit` — [HF](https://huggingface.co/VAST-AI/TripoSF)

**Hunyuan3D (Tencent)**
- 2.0 license header: "TENCENT HUNYUAN 3D 2.0 COMMUNITY LICENSE AGREEMENT… Release Date: January 21, 2025… THIS LICENSE AGREEMENT DOES NOT APPLY IN THE EUROPEAN UNION, UNITED KINGDOM AND SOUTH KOREA". "Hosted Service" (API/web) use counts as acceptance. "Model Derivatives" include any model trained "by transfer of patterns of the weights… or Output… including distillation… or methods based on the generation of synthetic data Outputs"; "Outputs by themselves are not deemed Model Derivatives" — [Hunyuan3D-2 LICENSE](https://huggingface.co/tencent/Hunyuan3D-2/blob/main/LICENSE)
- 2.1 license (Release Date June 13, 2025): Territory = "the worldwide territory, excluding the territory of the European Union, United Kingdom and South Korea". §4: if MAU "is greater than 1 million monthly active users in the preceding calendar month" you must request a license, and you have no rights until Tencent grants them. §5(b): you may not use "any Output or results of the Tencent Hunyuan 3D 2.1 Works to improve any other AI model" (other than Hunyuan3D 2.1 or its derivatives). §6(d): "Tencent claims no rights in Outputs You generate". You own your derivatives/modifications — [Hunyuan3D-2.1 LICENSE](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/LICENSE)
- Hunyuan3D-2mv and Hunyuan3D-Omni HF repos are both tagged `license:other` (same community-license family) — [HF 2mv](https://huggingface.co/tencent/Hunyuan3D-2mv); [HF Omni](https://huggingface.co/tencent/Hunyuan3D-Omni)
- I found no evidence that Hunyuan3D 3.0 weights were released. Sept 2025 coverage said Tencent planned to open-source "Hunyuan 3D Omni" rather than 3.0 — [Gizmochina](https://www.gizmochina.com/2025/09/17/tencent-hunyuan-3d-3-0-launched/); [Tencent global launch](https://www.tencent.com/en-us/articles/2202235.html). A later article says Hy3D 3.6 (27 Nov 2026) "is not open source" — [i-scoop](https://www.i-scoop.eu/tencent-hy3d-3-6/) (secondary source)

**Stability AI 3D (Stable Fast 3D, SPAR3D)**
- HF `stabilityai/stable-fast-3d` and `stabilityai/stable-point-aware-3d`: gated, `license:other`, trained on `allenai/objaverse` — [SF3D](https://huggingface.co/stabilityai/stable-fast-3d); [SPAR3D](https://huggingface.co/stabilityai/stable-point-aware-3d)
- Stability AI Community License (Last Updated July 5, 2024): the license ends if You or Your Affiliates "generate more than USD $1,000,000 in annual revenue", counted "regardless of whether that revenue is generated directly or indirectly from the Stability AI Materials", "individually or in aggregate". Commercial use requires registration ("You must register with Stability AI"); above the threshold you "must request a license", granted at Stability's discretion. "You own any outputs generated from the Models or Derivative Works." Derivative Works include fine-tunes/LoRAs and models "based on or derived from the Model or the Model's output". You may not use them "to create or improve any foundational generative AI model (excluding the Models or Derivative Works)" — [Stability AI Community License](https://stability.ai/community-license-agreement)
- The SPAR3D HF page says that above US$1M annual revenue, commercial use "requires obtaining an Enterprise License directly from Stability AI" — [HF SPAR3D](https://huggingface.co/stabilityai/stable-point-aware-3d)

**InstantMesh, Step1X-3D, Sparc3D/Hi3D**
- InstantMesh (`TencentARC/InstantMesh`): `license:apache-2.0` — [HF](https://huggingface.co/TencentARC/InstantMesh)
- Step1X-3D (`stepfun-ai/Step1X-3D`): `license:apache-2.0` — [HF](https://huggingface.co/stepfun-ai/Step1X-3D)
- Sparc3D code was released (Oct 2026) as **Hi3D v1.0** (inference only) — [PR Newswire/Morningstar](https://www.morningstar.com/news/pr-newswire/20261023cn78880/hi3d-v10-goes-open-source-the-first-production-validated-open-source-ai-3d-model)
- According to a secondary blog, the license is the "Hi3D Open License Agreement Version 1.0" (not OSI). Commercial use is permitted, but products above **200,000 MAU or US$1M monthly revenue** must notify Hi3D and apply for a separate license within 60 days. Commercial integrations must show "Powered by Hi3D 1.0". Standalone outputs don't trigger these obligations, and DINOv2, CLIP and Hunyuan components keep their own terms — [OrcaRouter blog](https://www.orcarouter.ai/blog/hi3d-v1-0-open-source-what-shipped) (secondary; repo license not verified)

### Inferences
- **TRELLIS.2 is commercially usable only after swapping dependencies:** replace RMBG-2.0 (e.g., use BiRefNet's own MIT weights, rembg/u2net, or have users upload pre-masked images), and replace nvdiffrast/nvdiffrec-based texture baking/rendering with a commercially licensed path (e.g., Blender bake, an NVIDIA commercial license, or another rasterizer). Shipping the default `pipeline.json` as-is in a paid product likely breaches the RMBG-2.0 and nvdiffrast terms, even though the TRELLIS.2 weights themselves are MIT. **[LAWYER]** Does inference-time use of nvdiffrast on a server for a paid service count as "indirect monetary gain"? The wording suggests yes.
- **DINOv3 License:** it grants use, reproduction, distribution and derivatives with no non-commercial clause, so commercial SaaS use looks allowed, subject to trade-control/ITAR limits and passing the agreement along if you redistribute it (relevant for on-prem/desktop). **[LAWYER]** Confirm, because the license doesn't expressly say "commercial".
- **TRELLIS v1:** if you export meshes (not Gaussians), check whether the code path you use touches `diffoctreerast`. The mesh path uses FlexiCubes (NVIDIA license, not verified here; the URL fetch 404'd) and nvdiffrast for texture baking in the GLB post-processing utilities. Treat both as potentially non-commercial until verified.
- **Hunyuan3D for a worldwide SaaS:** the license "does not apply" in the EU/UK/South Korea. Because Director Engine sells worldwide, you would have to geo-block those customers, or at least not serve Hunyuan-generated assets to them. **[LAWYER]** Does the exclusion follow where the licensee is based, where the servers are, or where end users are? The text defines Territory but serving EU users from US servers is ambiguous. The 1M MAU cap is low for a successful consumer SaaS. The "no outputs to improve other AI models" clause blocks using Hunyuan meshes as training data for your own 3D or scene models.
- **Stability 3D:** the $1M threshold counts total company revenue, not revenue from the model, so a funded startup could pass it quickly. Watch for VC-funded companies with affiliate revenue. Not usable to train your own foundation 3D model.
- **Hi3D** pulls in Hunyuan components, so its territory exclusion may carry over **[LAWYER]**.
- **Output ownership generally:** permissive licenses (MIT/Apache) say nothing about outputs. Whether AI-generated meshes are copyrightable at all varies by jurisdiction. Users exporting .glb files get whatever rights exist, so the ToS should say so.
- **Safest default stack for commercial worldwide SaaS:** TripoSG/TripoSR (MIT), TRELLIS.2 core weights (MIT) with replaced background-removal and renderer deps, Step1X-3D / InstantMesh (Apache-2.0) after auditing their deps.

### Gaps
- Licenses of FlexGEMM, CuMesh and O-Voxel (TRELLIS.2 helper libraries) aren't stated on the README. Check each repo.
- nvdiffrec's exact LICENSE file was not opened (it's also NVIDIA; historically the NVIDIA Source Code License, non-commercial).
- FlexiCubes license file (TRELLIS v1 submodule) returned 404. Not verified.
- Step1X-3D and InstantMesh transitive deps (e.g., texture pipeline, Zero123++, nvdiffrast) were not audited.
- Hi3D license text was not read from the repo, only from a secondary blog.
- Whether Bria's current HF license page is CC BY-NC 4.0 or a custom "bria-rmbg-2.0" agreement — sources differ.
- Hunyuan3D 2.0 MAU clause and output-restriction text were not fully read (only the header/definitions). Assume they match 2.1.

---

## 2. Open LLMs for the Scene-Director (Qwen, Llama, Gemma, Mistral, DeepSeek): license, thresholds, fine-tune/derivative rules

### Takeaway
**Qwen2.5-Coder-7B, Qwen3 (e.g., Qwen3-8B, Qwen3-Coder-30B-A3B) and Qwen3.5 (e.g., 9B) are Apache-2.0**, which makes them the best fit for a QLoRA fine-tune that is commercial, worldwide, and could later go on-prem. **Watch the size exceptions:** Qwen2.5 / Qwen2.5-Coder **3B uses the non-commercial "Qwen Research License"**, and **Qwen2.5-72B uses the "Qwen License" (100M MAU cap + "Built with Qwen" attribution)**. **Gemma 4 moved to Apache-2.0 (April 2026)**, while Gemma 3 stays under the restrictive Gemma Terms. Llama 4 has a 700M MAU cap, "Built with Llama" / "Llama-" naming rules, and an **EU-domicile ban on its multimodal models** (EU end users of a product are exempt). DeepSeek V3.2 / R1-distills are MIT. Mistral Small 3.2 is Apache-2.0, but Ministral-8B is under a non-Apache "other" (research) license.

### Cited Findings
**Qwen**
- `Qwen/Qwen2.5-Coder-7B-Instruct`: `license:apache-2.0` — [HF](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)
- `Qwen/Qwen2.5-Coder-3B-Instruct` and `Qwen/Qwen2.5-3B-Instruct`: `license:other` — [HF Coder-3B](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct); [HF 3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
- The 3B license is the "Qwen RESEARCH LICENSE AGREEMENT" (Sept 19, 2024): §2(a) "FOR NON-COMMERCIAL PURPOSES ONLY"; §2(b) "If you are commercially using the Materials, you shall request a license from us"; "Non-Commercial" means "for research or evaluation purposes only"; §4(b) derivatives must show "Built with Qwen" or "Improved using Qwen" — [Qwen2.5-3B LICENSE](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE)
- `Qwen2.5-72B-Instruct` uses the "Qwen LICENSE AGREEMENT" (Sept 19, 2024). §4: if "your product or service has more than 100 million monthly active users, you shall request a license from us". §5(b): if you use the Materials or their outputs to create/train/fine-tune a distributed or publicly available AI model, you must display "Built with Qwen" or "Improved using Qwen". Redistribution needs a NOTICE file. Using outputs to train other models is allowed with attribution — [Qwen2.5-72B LICENSE](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/blob/main/LICENSE)
- `Qwen/Qwen3-8B`: `license:apache-2.0` — [HF](https://huggingface.co/Qwen/Qwen3-8B); `Qwen/Qwen3-Coder-30B-A3B-Instruct`: `license:apache-2.0` — [HF](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct)
- `Qwen/Qwen3.5-9B` (multimodal, Mar 2026): `license:apache-2.0` — [HF](https://huggingface.co/Qwen/Qwen3.5-9B)

**Llama 4 (Meta)**
- Llama 4 Community License (Effective Apr 5, 2025): over "700 million monthly active users in the preceding calendar month, you must request a license from Meta". Products must "prominently display "Built with Llama"". Derivative model names must begin with "Llama". Distributed copies need the notice "Llama 4 is licensed under the Llama 4 Community License…". The Acceptable Use Policy is incorporated by reference — [llama-models/models/llama4/LICENSE](https://github.com/meta-llama/llama-models/blob/main/models/llama4/LICENSE)
- Llama 4 AUP: "With respect to any multimodal models included in Llama 4, the rights granted under Section 1(a)… are not being granted to you if you are an individual domiciled in, or a company with a principal place of business in, the European Union. This restriction does not apply to end users of a product or service that incorporates any such multimodal models." — [Llama 4 AUP](https://dev.meta.ai/llama/llama4/use-policy/)
- `meta-llama/Llama-4-Scout-17B-16E-Instruct` is gated, `license:other`, 108.6B total params — [HF](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct)

**Gemma**
- Gemma Terms of Use (Last modified Apr 1, 2026) cover Gemma models in the Appendix (incl. Gemma 3). "Model Derivatives" include "distillation methods…" and "methods based on the generation of synthetic data Outputs by Gemma for training that model". The Prohibited Use Policy is incorporated. "Google reserves the right to restrict (remotely or otherwise) usage of any of the Gemma Services." "Google claims no rights in Outputs you generate using Gemma." The page says "For Gemma 4 terms, see the Gemma 4 license" — [Gemma Terms](https://gemma.ai/resources/terms/)
- Gemma 4 is "the first in the Gemmaverse to be released under the OSI-approved Apache 2.0 license" (E2B, E4B, 26B MoE, 31B dense) — [Google Open Source Blog](https://opensource.googleblog.com/2026/03/gemma-4-expanding-the-gemmaverse-with-apache-20.html); `google/gemma-4-E4B-it` tagged `license:apache-2.0` — [HF](https://huggingface.co/google/gemma-4-E4B-it). An HF discussion noted that the repo lacked a physical LICENSE file at one point — [HF discussion](https://huggingface.co/google/gemma-4-E4B-it/discussions/44)
- `google/gemma-3-4b-it`: `license:gemma`, gated — [HF](https://huggingface.co/google/gemma-3-4b-it)

**Mistral / DeepSeek**
- `mistralai/Mistral-Small-3.2-24B-Instruct-2506`: `license:apache-2.0` — [HF](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506)
- `mistralai/Ministral-8B-Instruct-2410`: `license:other` (not Apache) — [HF](https://huggingface.co/mistralai/Ministral-8B-Instruct-2410)
- `deepseek-ai/DeepSeek-V3.2`: `license:mit` — [HF](https://huggingface.co/deepseek-ai/DeepSeek-V3.2); `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`: `license:mit` — [HF](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B)

### Inferences
- **Recommended base:** Qwen2.5-Coder-7B (Apache-2.0) or Qwen3/Qwen3.5 (Apache-2.0). Apache-2.0 permits commercial SaaS, fine-tuning, and distributing fine-tuned weights on-prem. Obligations apply only when distributing: include the license and NOTICE, and state changes in modified files. A QLoRA adapter and the merged model are derivative works you own. There's no MAU or revenue threshold and no territory exclusion. Apache-2.0 has a patent grant with a patent-retaliation termination clause.
- **Avoid Qwen2.5(-Coder)-3B** for anything commercial (e.g., a "small/fast" tier or an on-device desktop build) unless you get a license from Alibaba. Use Qwen3/Qwen3.5 small sizes (Apache) instead. Re-check each specific Qwen3/3.5 size's tag before use.
- **DeepSeek-R1-Distill-Qwen-7B** is MIT-tagged but is a fine-tune of Qwen2.5-Math-7B. **[LAWYER]** Check whether the upstream Qwen base license (Apache for 7B) still applies; here it is Apache too, so low risk.
- **Llama 4:** a startup won't hit 700M MAU, but the naming/attribution rules and the **EU multimodal restriction** matter if Director Engine (or a future EU subsidiary) is EU-based. EU *end users* of the SaaS are exempt; an EU-headquartered licensee is not.
- **Gemma 3:** the "Model Derivatives" definition covers models trained on Gemma synthetic data, and Google can restrict use remotely. Gemma 4 (Apache) avoids both.
- Fine-tuning on outputs from Qwen-License models (e.g., Qwen2.5-72B as a teacher) requires "Built with Qwen" attribution if the resulting model is distributed or publicly available. A SaaS-hosted model may count as "publicly available" **[LAWYER]**.

### Gaps
- I didn't read Qwen2.5-Coder-32B/14B/0.5B/1.5B licenses individually (Qwen2.5 family: 3B = Research License, 72B = Qwen License, others Apache per the HF pattern). Verify each size.
- Mistral Research License text (Ministral-8B) not opened.
- DeepSeek's own model-license addenda for older models (DeepSeek-V3 original used a "DeepSeek License" with use restrictions) not re-checked; V3.2 is MIT-tagged.
- No Llama 4.x (post-April 2025) license updates checked.

---

## 3. Closed API terms (OpenAI, Anthropic, Google): output ownership and using outputs as synthetic training data for your own model

### Takeaway
All three providers give the customer ownership of outputs, and all three prohibit using their services/outputs to develop **competing** models. **Using GPT/Claude/Gemini outputs to make synthetic JSON scene-graph data to fine-tune a Qwen "Scene-Director" is a gray zone.** It's generally read as allowed when the resulting model is a narrow, in-product component that doesn't compete with the provider's general model/API. It's riskier if Director Engine later sells API access to the fine-tuned model as a general LLM. **[LAWYER]**

### Cited Findings
- OpenAI Terms of Use (consumer/ROW, effective Jan 1, 2026): you may not "Use Output to develop models that compete with OpenAI." On ownership: "you (a) retain your ownership rights in Input and (b) own the Output". APIs/business use are governed by separate Business/Services terms (not reproduced on that page) — [OpenAI ROW Terms](https://openai.com/policies/row-terms-of-use/)
- Anthropic Commercial Terms (effective June 17, 2025), §D.4: customers may not "access the Services to build a competing product or service, including to train competing AI models". §B: "Customer (a) retains all rights to its Inputs, and (b) owns its Outputs" — [Anthropic Commercial Terms](https://www.anthropic.com/legal/commercial-terms)
- Gemini API / Google AI Studio Additional Terms (effective Mar 23, 2026): "You may not use the Services to develop models that compete with the Services (e.g., Gemini API or Google AI Studio)." "Google won't claim ownership over that content" — [Gemini API Terms](https://aistudio.google.com/docs/terms)

### Inferences
- Anthropic's wording ("build a competing product or service, including to train competing AI models") is the broadest. A text-to-3D-scene SaaS doesn't obviously compete with Claude, but the fine-tuned LLM is still an "AI model" trained from outputs.
- Lower-risk route: generate synthetic training data with an **Apache/MIT open model** (e.g., Qwen3-Coder-30B-A3B, DeepSeek-V3.2 MIT, Gemma 4 Apache) as teacher, or with your own code-based procedural generators. That avoids closed-API anti-competition clauses. Avoid Hunyuan, Stability and Gemma-3 terms that restrict output-based training.
- Read the OpenAI **Services Agreement** (business/API) itself; only the consumer terms were verified here.

### Gaps
- OpenAI Services Agreement (API) text not fetched; it historically contains a similar "develop models that compete" restriction.
- No regulator or court guidance found on what "competing model" means.

---

## 4. Software stack: Blender (GPL), ComfyUI (GPL-3.0), diffusers, Three.js/R3F, trimesh, FFmpeg/x264 and AGPL watch-outs

### Takeaway
**Running unmodified Blender server-side as a subprocess driven by your own bpy scripts in a SaaS is not "distribution", so the GPL's copyleft isn't triggered for the SaaS.** Blender's renders and .blend files are your/your users' output. bpy scripts that import Blender's API are considered GPL-bound by the Blender Foundation **when shared/distributed**. Kept private on your server, they don't need to be released. **That changes with an on-prem/desktop product:** shipping Blender plus your bpy scripts means distributing GPL software, so you must provide Blender's source, and your bpy scripts (per Blender's position) must be GPL-compatible. Keep proprietary logic in a separate process that talks to Blender over CLI/pipes/sockets. **ComfyUI is GPL-3.0, not AGPL**, so SaaS use without distribution carries no source-release duty, but a desktop/on-prem bundle would. Diffusers (Apache-2.0), Three.js, R3F and trimesh (MIT) are permissive. **FFmpeg:** use an LGPL build (no `--enable-gpl`, no libx264/libx265, no `--enable-nonfree`) if distributing. Server-side use of GPL builds is fine copyright-wise, but **H.264/H.265 patent licensing** is a separate commercial question.

### Cited Findings
**Blender**
- Blender's FAQ (via search summary of blender.org/support/faq): ".blend files" and output are "program output, and the sole copyright of the user". Python scripts must be GPL-licensed when shared/published "if they use Blender Python API calls". The FAQ's commercial add-on section was removed in an Aug 2024 edit — [Blender FAQ](https://www.blender.org/support/faq/); [Blender manual – About Free Software and the GPL](https://www.blender.org/manual/en/getting_started/about/license.html) (blender.org returned HTTP 403 to direct fetch; content via search snippets)
- A Blender developer blog post states closed software "can not be bundled" with Blender, and add-ons sold must pass on GPL terms to buyers — [code.blender.org "Blender is Free Software" (2019)](https://code.blender.org/2019/06/blender-is-free-software)
- Community view (not official): a GPL Python front end calling a closed binary is accepted "as long as they are not shipped together" — [devtalk.blender.org thread](https://devtalk.blender.org/t/blender-gpl-licences-permissive-licenses/25273)
- Add-on guidelines recommend "GNU General Public License v2.0 or later" — [Blender add-on guidelines – licensing](https://jlampel.github.io/blender_add-on_guidelines/09_licensing.html)

**GNU GPL FAQ [not re-fetched: HTTP 429 this session]**
- MereAggregation: communication via "exec, pipes, rpc, function calls within a shared address space" is weighed. Pipes, sockets and command-line arguments between separate programs are "normally" separate programs, while shared address space/function calls point to a single combined program — [GPL FAQ #MereAggregation](https://www.gnu.org/licenses/gpl-faq.html#MereAggregation)
- IfInterpreterIsGPL: a script run by a GPL interpreter isn't covered by itself, but if the interpreter provides "bindings" to facilities/libraries and the script calls them, the script may be a combined work — [GPL FAQ #IfInterpreterIsGPL](https://www.gnu.org/licenses/gpl-faq.html#IfInterpreterIsGPL)
- UnreleasedMods: the GPL doesn't require release of modified versions used privately or on a public server without distribution. The AGPL was created to close that network loophole — [GPL FAQ #UnreleasedMods](https://www.gnu.org/licenses/gpl-faq.html#UnreleasedMods)

**ComfyUI**
- The LICENSE is "GNU GENERAL PUBLIC LICENSE Version 3, 29 June 2007" (GPL-3.0, not AGPL; AGPL is mentioned only in §13 compatibility) — [ComfyUI LICENSE](https://github.com/comfyanonymous/ComfyUI/blob/master/LICENSE)

**FFmpeg**
- LGPL compliance checklist: compile without `--enable-gpl` and `--enable-nonfree`, link dynamically, distribute matching source plus a changes.diff and configure line, host source alongside binaries, credit "FFmpeg", remove reverse-engineering bans from the EULA, and "make sure you use no GPL libraries, such as libx264". Optional GPL parts: "If those parts get used the GPL applies to all of FFmpeg." On patents, H.264/MPEG-4 implementations "may involve the use of a claimed Intellectual Property Right". For commercial products, "MPEG LA is vigilant and diligent about collecting for MPEG-related technologies" — [FFmpeg Legal](https://www.ffmpeg.org/legal.html)

**Permissive libraries [not re-fetched]**
- Hugging Face diffusers: Apache-2.0 — [diffusers LICENSE](https://github.com/huggingface/diffusers/blob/main/LICENSE)
- Three.js: MIT — [three.js LICENSE](https://github.com/mrdoob/three.js/blob/dev/LICENSE)
- React Three Fiber: MIT — [R3F LICENSE](https://github.com/pmndrs/react-three-fiber/blob/master/LICENSE)
- trimesh: MIT — [trimesh LICENSE](https://github.com/mikedh/trimesh/blob/main/LICENSE.md)

### Inferences
- **SaaS (current plan):** Blender (GPL-2.0-or-later / GPL-3.0 for binaries) and ComfyUI (GPL-3.0) can run on your servers, modified or not, without releasing your code, because nothing is "conveyed" to users. bpy scripts staying on the server need no release. Rendered depth/normal/clay passes and exported .glb files are program output, not GPL-covered.
- **Architecture hygiene for future on-prem:** keep the bpy layer as a thin, GPL-licensable "render worker" script set. Keep proprietary scene-graph logic, LLM and orchestration in a separate process (your Python service). Pass JSON over files/CLI/sockets, never import proprietary modules into Blender's interpreter. Then you can GPL-license (or open-source) the bpy glue if you ship on-prem, while the core stays proprietary under the "mere aggregation" / separate-program reading. **[LAWYER]** The line between "separate programs" and "combined work" isn't settled; the FSF says it depends on how intimate the communication is.
- **On-prem/desktop distribution of Blender:** you must provide/offer Blender's corresponding source (incl. any patches) under the GPL. You can't add terms that restrict users' GPL rights for Blender (e.g., a EULA clause banning reverse engineering of Blender). Option: have customers install Blender themselves and point your app at it. That's the common pattern, but there's no official endorsement of it.
- **ComfyUI custom nodes:** they're Python modules imported into ComfyUI's process. If distributed, they're likely derivative works and must be GPL-3.0. In SaaS-only use they can stay private. Many third-party custom nodes carry their own (sometimes non-commercial or AGPL) licenses, and some wrap non-commercial models. Audit each node. Diffusers (Apache-2.0) avoids copyleft entirely and is the safer orchestrator for a product that might later ship on-prem.
- **FFmpeg:** server-side transcoding with a GPL build (libx264) doesn't trigger GPL source obligations (no distribution). x264 is also offered under a commercial license by x264 LLC (not verified this session). **Patents:** H.264/H.265 encoding in a commercial product may need pool licenses (AVC pool, now administered by Via LA after the MPEG LA merger; HEVC has several pools). Royalty terms for encoders in hosted services and for free-to-end-user internet video aren't verified here **[LAWYER]**. Patent-free alternatives: AV1 (libaom/SVT-AV1, BSD-style with AOMedia patent license), VP9, or offloading to browser/OS encoders.
- **AGPL watch list (not individually verified this session):** AGPL code used over a network does trigger source release. Common AGPL components in ML/3D stacks include Ultralytics YOLOv5/v8/11 (AGPL-3.0), MinIO server, Grafana, iText, Ghostscript, and some ComfyUI custom nodes and Gradio apps' upstream models. Add a license scanner (e.g., `pip-licenses`, ScanCode, FOSSA/Snyk) to CI and block AGPL/SSPL/NC.

### Gaps
- The blender.org license page and FAQ blocked direct fetch (403). Findings come from search snippets of those pages. Get the exact current FAQ wording from a browser.
- GPL FAQ couldn't be fetched (429). The paraphrases above are from the well-known FAQ entries; verify the wording.
- Current H.264/HEVC pool royalty terms (Via LA, Access Advance) for SaaS encoders weren't researched.
- x264 LLC commercial license terms not verified.
- Blender's exact license per component: the binary is distributed as GPL-3.0-or-later because some dependencies are GPL-3 / Apache-2 (not re-verified).

---

## 5. Asset libraries for the blockout library (Kenney, Quaternius, Poly Pizza, Sketchfab, Objaverse)

### Takeaway
**Kenney and Quaternius (CC0)** are safest for a bundled blockout library: no attribution, commercial use OK, but you generally can't resell the raw packs as assets. **Poly Pizza is mixed (mostly CC-BY, some CC0)**, so store per-model license and author metadata and show credits. **Sketchfab downloads carry per-model CC licenses (incl. NC/SA/ND variants)**, so filter to CC0/CC-BY. **Objaverse 1.0** is ODC-By as a collection, but each object keeps its own CC license: ~721K CC-BY, 25K CC-BY-NC, 52K CC-BY-NC-SA, 16K CC-BY-SA, 3.5K CC0. Filter by license for redistribution, and get legal input before training on the NC subset.

### Cited Findings
- Objaverse: "The use of the dataset as a whole is licensed under the ODC-By v1.0 license." Per-object counts: CC-BY 4.0 721K; CC-BY-NC 4.0 25K; CC-BY-NC-SA 4.0 52K; CC-BY-SA 4.0 16K; CC0 1.0 3.5K. "The metadata will provide the license for each object." — [allenai/objaverse](https://huggingface.co/datasets/allenai/objaverse)
- Stability's SF3D/SPAR3D and TripoSR were trained on `allenai/objaverse` (HF dataset tag) — [HF SF3D](https://huggingface.co/stabilityai/stable-fast-3d); [HF TripoSR](https://huggingface.co/stabilityai/TripoSR)
- Kenney: assets are CC0, no attribution needed; paying gets source files — [Cinevva guide](https://app.cinevva.com/guides/game-asset-licenses.html) (secondary; kenney.nl/support returned 403)
- Quaternius: 3D models CC0, commercial use OK, no credit required, but you can't resell the raw assets as assets — [Cinevva game assets guide](https://app.cinevva.com/guides/game-assets-guide.html) (secondary)
- Poly Pizza: "mostly CC-BY (attribution), with a CC0 subset", so check each model's license — [Cinevva guide](https://app.cinevva.com/guides/game-asset-licenses.html); [Playgama](https://playgama.com/blog/business-faqs/where-to-find-free-cc0-and-commercial-use-assets-for-browser/) (secondary; poly.pizza/faq 404)

### Inferences
- **Blockout library design:** use CC0 (Kenney, Quaternius, CC0 Poly Pizza) for anything embedded in the product or in exported .glb files, since no attribution follows the asset. For CC-BY assets, store `author`, `source_url` and `license` in glTF `asset.extras` / your DB, and show credits in the UI and in exported files. When users export a scene containing CC-BY assets, attribution should travel with the export.
- **"No reselling raw packs"** (Quaternius/Kenney-style norms): offering the library as a downloadable asset pack could conflict. Embedding assets in generated scenes is the intended use. **[LAWYER]** CC0 legally waives rights, so check whether any site ToS adds restrictions beyond CC0.
- **Training on Objaverse:** the CC-BY majority requires attribution, and how attribution works for ML training is unsettled. NC/NC-SA objects (~77K) should be excluded from commercial training and from any redistributed library. The SA objects (16K) could impose share-alike on derived *assets* (not clearly on models).
- **Sketchfab:** downloadable models carry CC BY, CC BY-SA, CC BY-ND, CC BY-NC(-SA/-ND), CC0, or store licenses. Only CC0/CC-BY fit a commercial blockout library. Fab/store "Standard" licenses usually forbid redistribution as standalone assets (not verified this session).

### Gaps
- Primary license pages for Kenney (403), Poly Pizza (FAQ 404) and Quaternius weren't fetched directly; only secondary guides were used.
- Sketchfab license options and the AI-training clause in Sketchfab/Fab ToS weren't researched.
- Objaverse-XL (10M+ objects, mixed sources incl. GitHub/Thingiverse) terms weren't checked.
- I found no case law on whether CC-BY attribution applies to model weights trained on CC-BY meshes.
