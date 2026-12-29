# Licensing of open-weight video and image models for Director Engine (paid SaaS, own cloud GPUs, worldwide users, LoRA/ControlNet fine-tunes), as of 28 Dec 2026

> NOT LEGAL ADVICE. Primary license texts were read directly where possible (HF repo files, GitHub LICENSE files, vendor legal pages) on 2026-12-28. Several repos are gated, so I could not open their cards; these gaps are flagged. A lawyer should review the final model stack.

## Q1. Lightricks LTX-Video (0.9.x / 13B) and LTX-2 / LTX-2.3 / LTX-2.5 (+ IC-LoRA control adapters)

### Takeaway
Every LTX release since April 2025 is "free under $10M annual revenue (counted across the corporate group), paid commercial license above." SaaS hosting is expressly allowed. Director Engine can use LTX for free until the group's revenue reaches $10M. The traps are the newer LTX-2.x terms: (a) a ban on products that "directly compete" with Lightricks' own products unless you hold a separate license, which matters a lot because Lightricks runs LTX Studio, an AI video/film creation product; (b) handing fine-tunes or LoRAs to a Commercial Entity requires a paid license; (c) outputs may not be used to train other models commercially; and (d) a duty to disclose that content is machine-generated.

### Cited Findings
**Which license covers which version**
- **LTXV Open Weights License 0.X**, "License date: April 15, 2025". It applies "to all LTXV model versions released since April 15, 2025 (v0.9.6)", which covers the 13B 0.9.7 and 0.9.8 checkpoints. — [LTX-Video-Open-Weights-License-0.X.txt](https://huggingface.co/Lightricks/LTX-Video/blob/main/LTX-Video-Open-Weights-License-0.X.txt)
- Releases older than 0.9.6 ship their own license files (`ltx-video-2b-v0.9.license.txt`, `…v0.9.1…`, `…v0.9.5…`) in the same repo. I did not read them (see Gaps). — [HF repo file listing](https://huggingface.co/Lightricks/LTX-Video/tree/main)
- **LTX-2 Community License Agreement**, license date January 5, 2026. It covers LTX-2 (19B) and "all LTX-2 versions released since January 5, 2026". — [LICENSE-2 (GitHub)](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2); the HF card's license_link points there — [Lightricks/LTX-2 card](https://huggingface.co/Lightricks/LTX-2)
- The LTX-2 HF card lists `new_version: Lightricks/LTX-2.3`. — [LTX-2 card](https://huggingface.co/Lightricks/LTX-2)
- **LTX-2.x Community License Agreement**, license date August 11, 2026, "amended November 11, 2026". It applies "to all LTX-2.5 versions released since August 11, 2026" and to "all future releases of LTX-2.x under this license." — [LICENSE-2_x (GitHub)](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x); the HF card is tagged `ltx-2.x-community-license-agreement` — [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5)
- Secondary coverage dates the LTX-2.5 release to August 11, 2026 and describes it as open weights under a revenue-threshold license that is not OSI-approved. — [VentureBeat](https://venturebeat.com/technology/ltx-2-5-can-generate-a-10-second-ai-video-from-an-image-in-just-6-8-seconds-on-nvidia-superchips-and-its-open-weights), [Magica](https://magica.com/news/ltx-2-5-open-weight-video-world-model)

**Revenue threshold (all three licenses)**
- 0.X: entities "with annual revenues of at least $10,000,000 (the 'Commercial Entities')" must obtain a paid "Commercial Use Agreement" by contacting ltxv-licensing@lightricks.com. Unlicensed commercial use by such an entity is a "material breach", with license fees owed plus "liquidated damages… equal to double the amount". — [0.X license](https://huggingface.co/Lightricks/LTX-Video/blob/main/LTX-Video-Open-Weights-License-0.X.txt)
- LTX-2 (Jan 2026): the same $10M threshold, counted across "all subsidiaries, affiliates, and other companies under common Control". The double-fee liquidated damages clause is still there. — [LICENSE-2](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2)
- LTX-2.x (Aug/Nov 2026), §2.1: "Entities with annual revenues of at least $10,000,000" need a paid Commercial Use Agreement. §1.6 counts affiliates. — [LICENSE-2_x](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x)
- The LTX-2.5 HF card summarises it as follows: under $10M, "Commercial and production use at no cost". Over $10M, a "Paid Commercial Use Agreement… with full weights, engineering support, LoRAs, and flexible deployment options". "Revenue is measured across the whole entity, including subsidiaries and affiliates under common control." — [LTX-2.5 card](https://huggingface.co/Lightricks/LTX-2.5)
- One outlet describes the metric as "annual recurring revenue". The license text says "annual revenues". — [search summary of secondary sources incl. VentureBeat](https://venturebeat.com/ai/ltx-2-5-can-generate-a-10-second-ai-video-from-an-image-in-just-6-8-seconds-on-nvidia-superchips-and-its-open-weights/)

**SaaS / hosting**
- 0.X §3: "You may host for third parties remote access purposes (e.g. software-as-a-service)". The use restrictions in Attachment A "MUST be included as an enforceable provision" in your user agreements (§3.1), and "You shall require all of your users… to comply" (§4). — [0.X](https://huggingface.co/Lightricks/LTX-Video/blob/main/LTX-Video-Open-Weights-License-0.X.txt)
- LTX-2 and LTX-2.x §3 carry the same SaaS permission. — [LICENSE-2](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2), [LICENSE-2_x](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x)

**Non-compete clause (new in LTX-2 / 2.x)**
- Attachment A item 20 prohibits use in a product that "directly competes with Licensor's commercial products or services" unless you obtain "a separate commercial license from Licensor". This appears in both the LTX-2 and LTX-2.x texts. LTX Studio is not named. — [LICENSE-2_x](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x), [LICENSE-2](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2)

**Territory**
- The grant is "worldwide" (0.X §2). LTX-2 §7 adds sanctions and export bars. I saw no EU, UK or other regional exclusion. — [0.X](https://huggingface.co/Lightricks/LTX-Video/blob/main/LTX-Video-Open-Weights-License-0.X.txt), [LICENSE-2](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2)

**Acceptable use**
- The 0.X Attachment A bans, among other things: deepfake impersonation "without their consent"; harming minors; disinformation; and publishing content "without expressly and intelligibly disclaiming that the information and/or content is machine generated" (item e). — [0.X](https://huggingface.co/Lightricks/LTX-Video/blob/main/LTX-Video-Open-Weights-License-0.X.txt)
- LTX-2 has 20 listed restrictions plus a separate Acceptable Use Policy incorporated by reference. That policy's text is not in the license file. — [LICENSE-2](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2)
- LTX-2.x §6 makes you "solely responsible for any transparency, disclosure, marking, or labeling obligations" and bars removing or disabling "any safety or security measures" or watermarking features. Attachment A item 5 repeats the machine-generated disclaimer duty. — [LICENSE-2_x](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x)
- 0.X §6 lets Lightricks "restrict (remotely or otherwise) usage" and requires "reasonable efforts to use the latest version of the Model". — [0.X](https://huggingface.co/Lightricks/LTX-Video/blob/main/LTX-Video-Open-Weights-License-0.X.txt)

**Fine-tunes, derivatives, redistribution**
- 0.X §1.4 defines "Derivatives of the Model" broadly, including distillation and training on "synthetic data by the Model". Under §3 you may add your own terms to modifications, but the use restrictions must flow down. — [0.X](https://huggingface.co/Lightricks/LTX-Video/blob/main/LTX-Video-Open-Weights-License-0.X.txt)
- LTX-2: the IP in derivatives "shall be subject to the terms of this Agreement". Derivatives "must be distributed exclusively under the terms of this Agreement". Attachment A item 18 bars using LTX-2 "to train, improve, or fine-tune any other machine learning model" commercially. — [LICENSE-2](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2)
- LTX-2.x §3.5 covers "fine-tuned weights, LoRA adapters, or similar adaptations". If one is transferred to a Commercial Entity, that entity "must obtain a paid license from Licensor prior to any use of any Derivative of LTX-2.x". Under §2.2(c), using LTX-2.x to "train, fine-tune, or distill any model" for commercial use requires a paid license. — [LICENSE-2_x](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x); the card says "Transfer of fine-tunes may require a paid license" — [LTX-2.5 card](https://huggingface.co/Lightricks/LTX-2.5)

**Attribution**
- You must keep copyright, patent, trademark and attribution notices, mark modified files, and pass on a copy of the license. You get no trademark rights. — [0.X §3.2–3.4, §7](https://huggingface.co/Lightricks/LTX-Video/blob/main/LTX-Video-Open-Weights-License-0.X.txt), [LICENSE-2](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2)

**Outputs**
- 0.X §5: "Licensor claims no rights in the Output you generate". LTX-2.x §5: "Licensor claims no rights in the Output you generate using LTX-2.x." — [0.X](https://huggingface.co/Lightricks/LTX-Video/blob/main/LTX-Video-Open-Weights-License-0.X.txt), [LICENSE-2_x](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x)

**Termination and law**
- LTX-2.x §13: the license "terminates immediately and automatically, without notice, upon any material breach", after which you must delete all copies. Suing Lightricks over IP also terminates the license (LTX-2). New York law and ICC arbitration seated in New York apply, with a class-action waiver. — [LICENSE-2_x](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x), [LICENSE-2](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2), [0.X §11–12](https://huggingface.co/Lightricks/LTX-Video/blob/main/LTX-Video-Open-Weights-License-0.X.txt)

**IC-LoRA control adapters (depth / canny / pose, relevant to Blender passes)**
- LTX-Video 0.9.7 13B IC-LoRAs exist for depth, pose and canny, plus a 0.9.8 detailer. — [HF: Lightricks/LTX-Video-ICLoRA-depth-13b-0.9.7](https://huggingface.co/Lightricks/LTX-Video-ICLoRA-depth-13b-0.9.7), [canny](https://huggingface.co/Lightricks/LTX-Video-ICLoRA-canny-13b-0.9.7), [pose](https://huggingface.co/Lightricks/LTX-Video-ICLoRA-pose-13b-0.9.7)
- LTX-2 19B IC-LoRAs: Canny, Depth, Pose, Union and Detailer. LTX-2.3 22B: Union-Control ("Canny + Depth + Pose") and Motion-Track-Control. LTX-2.5 22B IC-LoRAs (gated, Nov 2026) include **Layout-To-Render**, Refine-Details, Relight/Day-To-Night, SDR-To-HDR and Clean-Plate. — [HF Lightricks org search](https://huggingface.co/Lightricks)
- The LTX-2.3 Union Control card states `license_name: ltx-2-community-license` and links LICENSE-2. — [LTX-2.3-22b-IC-LoRA-Union-Control](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control)

### Inferences
- Director Engine is pre-revenue or below $10M, so all LTX versions are free to use commercially as SaaS, worldwide. Once group revenue (including any parent or affiliates) reaches $10M, a negotiated paid license is mandatory. Budget for it and ask Lightricks for pricing early. No public price list was found.
- **Highest-risk clause:** LTX-2/2.x Attachment A item 20, the non-compete. Lightricks sells LTX Studio, an AI video creation product, and Director Engine is an AI video rendering SaaS. Whether Director Engine "directly competes" is ambiguous, and a lawyer must assess it. This clause does **not** appear in the 0.X license, so on that point LTX-Video 0.9.6–0.9.8 is safer than LTX-2.x. Confirm with counsel before building on LTX-2.x.
- Because Attachment A must be flowed down (0.X §3.1), Director Engine's ToS must incorporate Lightricks' use restrictions. Every output also needs a "machine generated" disclaimer, which conveniently overlaps with EU AI Act Art. 50 marking.
- Fine-tuning LoRAs in-house for Director Engine's own service is permitted. Selling or transferring those LoRAs to enterprise customers above $10M would trigger the customer's own paid-license duty under 2.x §3.5.
- Possible typo to flag for counsel: 0.X §1.7 says v0.9.6 was "released on April 15, 2024", while the header says April 15, 2025. Attachment A also has two items labelled "(a)".

### Gaps
- The license texts for LTX-Video 0.9, 0.9.1 and 0.9.5 were not read. They are probably earlier OpenRAIL-style terms; I did not verify whether they carry a revenue threshold.
- The exact license file for LTX-2.3 is unconfirmed: hf_fs found no `LICENSE` file in Lightricks/LTX-2.3, and the 2.3 IC-LoRA card points to LICENSE-2. The LTX-2.5 IC-LoRA cards are gated, so I could not confirm their license. They are presumably LTX-2.x.
- The licenses of the 0.9.7 IC-LoRA repos were not individually verified.
- I found no public price for the Lightricks Commercial Use Agreement.
- I could not see what the Nov 11, 2026 amendment to LTX-2.x changed.

## Q2. Alibaba Wan 2.1 / 2.2 / VACE and later Wan releases

### Takeaway
The open Wan weights (2.1, VACE, 2.2, Wan2.2-Animate, Wan2.2-Animate-2 from Aug 2026, Wan-Dancer from Jul 2026) are Apache-2.0. That means no revenue or user thresholds, no territorial limits and no acceptable-use annex, which makes Wan the cleanest commercial option among the big video models. Wan 2.5 and 2.6 are API-only and closed. Claims of open-weight Wan 2.7 or 3.0 releases are unverified.

### Cited Findings
- Wan2.2-T2V-A14B: `license: apache-2.0`. — [HF card](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B)
- Wan2.1-VACE-14B (video editing/conditioning, takes depth/pose/etc. controls): `license: apache-2.0`. — [HF card](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B)
- Wan2.2-Animate-2-14B (HF repo updated Aug 2026): `license: apache-2.0`. — [HF card](https://huggingface.co/Wan-AI/Wan2.2-Animate-2-14B)
- The newest Wan-AI HF repos by creation date are Wan2.2-Animate-2 (Aug 2026), Wan-Dancer-14B (Jul 2026), Wan2.2-Animate/S2V (2025) and Wan2.2 base models. No Wan 2.5/2.6/2.7 repos appear. — [HF Wan-AI org](https://huggingface.co/Wan-AI)
- Secondary sources say Wan 2.5 and 2.6 had no open weights and are available only through the API (Alibaba Cloud Bailian / Model Studio, resellers). — [wan27.org guide](https://www.wan27.org/blog/wan-2-6-open-source-guide), [aiwiki Wan 2.5](https://www.aiwiki.ai/wiki/wan_2_5), [Alibaba Cloud Wan2.6 press release](https://www.alibabacloud.com/en/press-room/alibaba-unveils-wan2-6-series-enabling-everyone)
- Contradiction: one MindStudio page calls Wan 2.6 Image "open-source". Other sources and the HF org listing do not support that. — [MindStudio](https://www.mindstudio.ai/blog/what-is-wan-2-6-image)
- Some secondary sources claim select Wan 2.7 models were released open-weight under Apache-2.0 in March 2026 and that Wan 3.0 will return to open weights. Neither claim is corroborated by the HF Wan-AI org listing above. — [search summary of secondary sources](https://www.wan27.org/blog/wan-2-6-open-source-guide)

### Inferences
- Apache-2.0 obligations for SaaS are minimal: keep the LICENSE and NOTICE files if you redistribute weights. Fine-tuned LoRAs can be licensed however Director Engine likes. Apache-2.0 includes a patent grant but no trademark rights. Outputs are unrestricted by the license.
- Apache-2.0 gives no warranty and no indemnity on training-data provenance, so copyright risk on training data stays with the user (see Q6).
- I found no evidence that Alibaba relicensed any already-released Wan weights. Apache-2.0 grants are irrevocable for weights already received.

### Gaps
- I did not verify whether any Wan 2.7 or 3.0 weights exist on ModelScope or GitHub as opposed to HF.
- Third-party Wan ControlNets and "Fun" variants (e.g. from the community or Alibaba-PAI) were not individually checked.

## Q3. Tencent HunyuanVideo / HunyuanVideo 1.5 / HunyuanCustom

### Takeaway
HunyuanVideo (Dec 3, 2024) and HunyuanVideo 1.5 (Nov 21, 2025) use the **Tencent Hunyuan Community License Agreement**, which "DOES NOT APPLY IN THE EUROPEAN UNION, UNITED KINGDOM AND SOUTH KOREA". Above 100M MAU you need a separate license from Tencent. For a SaaS serving customers worldwide, the territorial exclusion is the blocker: Director Engine would have to geofence the EU, UK and South Korea or avoid Hunyuan.

### Cited Findings
- HunyuanVideo LICENSE header: "TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT / Tencent HunyuanVideo Release Date: December 3, 2024 / THIS LICENSE AGREEMENT DOES NOT APPLY IN THE EUROPEAN UNION, UNITED KINGDOM AND SOUTH KOREA AND IS EXPRESSLY LIMITED TO THE TERRITORY". It defines "Hosted Service" as API or web access. — [tencent/HunyuanVideo LICENSE](https://huggingface.co/tencent/HunyuanVideo/blob/main/LICENSE)
- HunyuanVideo 1.5 (Release Date November 21, 2025) has the same license name and territory definition, with §1(l) "excluding the territory of the European Union, United Kingdom and South Korea". Distribution is allowed "exclusively in the Territory". — [tencent/HunyuanVideo-1.5 LICENSE](https://huggingface.co/tencent/HunyuanVideo-1.5/blob/main/LICENSE)
- §4 MAU threshold: if products have "greater than 100 million monthly active users in the preceding calendar month", you must request a license, which Tencent may grant "at its sole discretion". — [HunyuanVideo-1.5 LICENSE](https://huggingface.co/tencent/HunyuanVideo-1.5/blob/main/LICENSE)
- Below that threshold the grant is a "royalty-free limited license" for "any purpose and in any field of use". The license does not separately restrict commercial use. — same
- The Acceptable Use Policy (Exhibit A, last modified Nov 5, 2024) is "incorporated by reference". §5(b) bars using the works or their Outputs to improve any other AI model except Hunyuan and its derivatives. — same
- Derivatives: §6(a) says you own your modifications, "conditioned upon Your compliance". Distributions must carry change notices and a Notice file. — same
- Attribution: "Powered by Tencent Hunyuan" is "encouraged", not required. §3(e) requires telling end users who the actual provider is and that Tencent does not endorse the service. — same
- Outputs: §6(d) "Tencent claims no rights in Outputs You generate." — same

### Inferences
- Serving EU, UK or Korean users with Hunyuan would be outside the license grant. For a worldwide SaaS this is the strongest reason to rank Hunyuan below Wan and LTX. A lawyer should also assess whether a US-hosted service that EU users access counts as use "in" the excluded territory; the license wording ties use to "the Territory".
- The ban on using outputs to train other models would stop Director Engine from using Hunyuan outputs as synthetic training data for, say, a Wan LoRA.

### Gaps
- I did not open the HunyuanCustom license. It is likely the same Tencent Hunyuan Community License, but that is unverified.
- The full AUP text was not extracted.

## Q4. NVIDIA Cosmos (Predict, Transfer)

### Takeaway
Cosmos models (e.g. Cosmos-Transfer2.5-2B) are under the **NVIDIA Open Model License Agreement** (version dated Oct 24, 2025). It is commercially usable, worldwide, with no revenue or user thresholds, and you own your derivative models. Key catches: the rights **automatically terminate if you bypass or reduce the efficacy of safety guardrails**, litigation against NVIDIA terminates the license, and use must follow NVIDIA's Trustworthy AI terms. Cosmos-Transfer2.5 accepts exactly the control inputs Director Engine produces: depth, canny edges, segmentation and blur.

### Cited Findings
- License: "NVIDIA Open Model License Agreement", last modified and version release date October 24, 2025. "Models are commercially usable." The grant is "perpetual, worldwide, non-exclusive, no-charge, royalty-free, revocable". — [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)
- Derivatives: "You are and will be the owner of Your Derivative Models." — same
- Distribution requires a Notice file stating "Licensed by NVIDIA Corporation under the NVIDIA Open Model License" plus a copy of the agreement. — same
- Outputs: "NVIDIA claims no ownership rights in outputs." — same
- Guardrail clause: if you bypass a guardrail, "your rights under this Agreement will automatically terminate", unless you implement a substantially similar guardrail. — same; repeated on the [Cosmos-Transfer2.5-2B card](https://huggingface.co/nvidia/Cosmos-Transfer2.5-2B)
- Litigation: suing over copyright or patent infringement terminates licenses "as of the filing date". Use must be consistent with the [Trustworthy AI terms](https://www.nvidia.com/en-us/agreements/trustworthy-ai/terms/). There is no revenue or user threshold and no territory exclusion, only export-control and sanctions compliance (§11). — [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)
- Cosmos-Transfer2.5-2B is gated on HF under the NVIDIA Open Model License and accepts "one to four control videos": depth, Canny edge, segmentation and blur. — [HF card](https://huggingface.co/nvidia/Cosmos-Transfer2.5-2B)

### Inferences
- License-wise this is the best fit for Director Engine's Blender pass pipeline: commercial use, no thresholds, global. In operation, Director Engine must keep NVIDIA's guardrail (or an equivalent) active in production, because removing it terminates the license automatically.
- Cosmos is tuned for physical-AI and robotics simulation. Its photorealism for cinematic or advertising content is a product question, not a license question.

### Gaps
- I did not separately verify the Cosmos-Predict 2.5 card or the exact contents of the Trustworthy AI terms.

## Q5. Image models for the first-frame anchor, and their ControlNets

### Takeaway
- Clean for commercial SaaS: **Qwen-Image (Apache-2.0)**, **FLUX.2 [klein] 4B (Apache-2.0)**, FLUX.1 [schnell] (Apache-2.0, not re-verified), and **SDXL (CreativeML OpenRAIL++-M)** with **xinsir SDXL ControlNet Union (Apache-2.0)**.
- Not usable without a paid BFL license: **FLUX.1 [dev], FLUX.1 Kontext [dev], FLUX.1 Krea [dev], FLUX.2 [dev]**, all under the FLUX [dev] Non-Commercial License v2.0. Every popular Flux ControlNet (InstantX, XLabs, Shakker) inherits that license.
- SD 3.5: free only below $1M annual revenue, with "Powered by Stability AI" attribution.

### Cited Findings
**FLUX [dev] family (Black Forest Labs)**
- License: "FLUX [dev] Non-Commercial License v2.0", last revised Nov 25, 2025. It covers "FLUX.1 [dev], FLUX.1 Fill [dev]… FLUX.1 Kontext [dev], FLUX.1 Krea [dev], and FLUX.2 [dev]" plus the Depth, Canny and Redux [dev] models and their LoRAs. — [BFL Non-Commercial License](https://bfl.ai/legal/non-commercial-license-terms)
- Non-commercial use excludes "revenue-generating activity" and use "in direct interactions with or that has impact on end users". §4(a) bars "any commercial or production purposes". — same
- Outputs: "You may use Output for any purpose (including for commercial purposes), except as expressly prohibited herein", but "You may not use the Output to train, fine-tune, or distill a model that is competitive with a FLUX [dev] Model." — same
- Derivatives: "Any restrictions set forth herein regarding the FLUX [dev] Model also apply to any Derivative you create." Distributed derivatives must say "that you have modified" the model. — same
- Content filters: you must "implement and maintain content filtering measures" or review output before distribution, and disclose AI generation where the law requires. — same
- A commercial license must be requested from BFL ("sole discretion"; "may be subject to a fee, royalty or other revenue share"). — same
- BFL's licensing page lists self-serve commercial tiers under a "FLUX Commercial Weights License": Builder (10K images/mo, 1 domain), Platform (100K images/mo), Professional (100K, up to 3 domains) and Enterprise (custom). Builder is "Not meant for client use or downstream applications". Standard tiers allow self-hosting, fine-tuning, LoRAs and commercial outputs, but "the model itself should not be directly exposed via API". Prices were not shown on the page. The page also names newer products (FLUX 3.x, FLUX.2 [klein] 9B / Base 9B). — [bfl.ai/licensing](https://bfl.ai/licensing)
- FLUX.2 [klein] 4B HF card: `license: apache-2.0`. — [HF](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
- FLUX.1 [schnell] is understood to be Apache-2.0. I could not re-open the gated card this session. — [HF](https://huggingface.co/black-forest-labs/FLUX.1-schnell)

**Flux ControlNets**
- InstantX FLUX.1-dev-Controlnet-Union: `license_name: flux-1-dev-non-commercial-license`. — [HF](https://huggingface.co/InstantX/FLUX.1-dev-Controlnet-Union)
- XLabs-AI flux-controlnet-collections: `flux-1-dev-non-commercial-license`. — [HF](https://huggingface.co/XLabs-AI/flux-controlnet-collections)
- Shakker-Labs FLUX.1-dev-ControlNet-Union-Pro-2.0: `flux-1-dev-non-commercial-license`. — [HF](https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0)

**SDXL**
- SDXL base 1.0: `license: openrail++`, i.e. CreativeML OpenRAIL++-M. — [HF](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
- xinsir controlnet-union-sdxl-1.0 (ControlNet++/ProMax): `license: apache-2.0`. — [HF](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0)

**Stable Diffusion 3.5**
- License: "Stability AI Community License Agreement", last updated July 5, 2024. It is free for research, non-commercial and commercial use for those with no "more than USD $1,000,000 in annual revenue", counting "You or Your Affiliate(s)… in aggregate", "regardless of whether that revenue is generated directly or indirectly from the Stability AI Materials". Above that, the license terminates and you must request one (Enterprise). — [Stability Community License](https://stability.ai/community-license-agreement)
- Hosted services and APIs count as commercial use. You own your derivative works. You must "prominently display 'Powered by Stability AI'". "You own any outputs… to the extent permitted by applicable law." You may not use the materials or outputs "to create or improve any foundational generative AI model". The AUP is incorporated. Covered models are those on Stability's "Core Models Webpage". — same
- The SD3.5 Large HF repo is gated (I could not read its LICENSE.md copy). — [HF](https://huggingface.co/stabilityai/stable-diffusion-3.5-large)

**Qwen-Image**
- Qwen-Image: `license: apache-2.0`. — [HF](https://huggingface.co/Qwen/Qwen-Image)
- InstantX Qwen-Image-ControlNet-Union: `license: apache-2.0`. — [HF](https://huggingface.co/InstantX/Qwen-Image-ControlNet-Union)

### Inferences
- Recommended first-frame stacks that need no paid license: Qwen-Image + InstantX Qwen ControlNet Union (all Apache-2.0); FLUX.2 [klein] 4B (Apache-2.0; check its ControlNet ecosystem); or SDXL + xinsir Union (OpenRAIL++-M use restrictions must be flowed down to users; outputs are free).
- Using FLUX.1 [dev] or any Flux-dev ControlNet inside a paid SaaS breaches the non-commercial license, **even though outputs may be used commercially**. The output permission does not cover running the model in production for paying end users. Also, BFL's standard commercial tiers seem to forbid exposing the model "directly via API", and their image caps (10K/100K per month) may not suit a rendering SaaS, so expect an Enterprise negotiation.
- The SD 3.5 $1M threshold counts the whole group's revenue, not just revenue from the model, so a funded startup could cross it quickly.
- ControlNet licenses stack: an Apache-2.0 ControlNet on top of a non-commercial base is still governed by the base model's license.

### Gaps
- BFL self-serve prices were not displayed (they are on /pricing, not fetched). The license of FLUX.2 [klein] 9B and whether FLUX 3.x has open weights were not verified.
- The FLUX.1 [schnell] license was not re-verified this session because the card is gated.
- I did not check whether Stability revised the Community License after July 2024 beyond the date shown.

## Q6. Legal risk: training-data litigation, EU AI Act transparency, US output ownership

### Takeaway
- **EU AI Act Art. 50:** the final Code of Practice on marking and labelling AI-generated content was published June 10, 2026. Deployer duties applied from Aug 2, 2026. Provider marking under Art. 50(2) is due Dec 2, 2026 for systems already on the market. Director Engine, as the provider of a generative video system offered in the EU, needs multilayer machine-readable marking (signed metadata such as C2PA plus watermarking) now.
- **UK litigation:** the Getty v. Stability appeal was dismissed in Dec 2026, which holds that a model is not an "infringing copy". Whether training itself infringes remains undecided in the UK, and US suits continue.
- **US output ownership:** purely AI-generated output is not copyrightable. This is a source-only finding because I did not re-fetch the USCO report this session; see Gaps.

### Cited Findings
- The Commission published the final Code of Practice on Transparency of AI-Generated Content after drafts in Dec 2025 and March 2026. Adherence is voluntary, but the Commission assessed it as adequate for showing Art. 50 compliance. — [EC Digital Strategy news](https://digital-strategy.ec.europa.eu/en/news/commission-publishes-code-practice-marking-and-labelling-ai-generated-content), [EC FAQ](https://digital-strategy.ec.europa.eu/en/faqs/code-practice-transparency-ai-generated-content), [Faegre Drinker, Jul 2026](https://www.faegredrinker.com/en/insights/publications/2026/7/eu-ai-act-commission-confirms-transparency-code-of-practice-as-adequate-and-publishes-final-version-of-its-guidelines-on-transparency-obligations)
- The Code requires multilayered machine-readable marking by providers. One reading is at least two layers, with metadata digitally signed and time-stamped. It defines EU icons for fully AI-generated and AI-modified content. Deployers must label deepfakes. — [Freshfields](https://www.freshfields.com/en/our-thinking/blogs/technology-quotient/eu-ai-act-unpacked-33-the-final-code-of-practice-on-transparency-of-ai-generate-102n4yx), [Addleshaw Goddard, 18 Jun 2026](https://www.addleshawgoddard.com/en/insights/insights-briefings/2026/technology/eu-ai-act-code-practice-marking-labelling-ai-generated-content/), [Paul Weiss](https://www.paulweiss.com/insights/client-memos/eu-finalises-transparency-rules-for-ai-generated-content)
- Timing: Art. 50 obligations have been "now in force" since Aug 2, 2026. The Digital Omnibus pushed the Art. 50(2) marking duty to Dec 2, 2026, but only for systems already on the market before Aug 2, 2026. — [Goodwin, Aug 2026](https://www.goodwinlaw.com/en/insights/publications/2026/08/alerts-technology-dpc-eu-ai-act-transparency-obligations-now-in-force), [CMS](https://cms.law/en/hun/legal-updates/eu-ai-act-developments-key-political-agreement-on-the-digital-omnibus-on-ai-implementation-timeline-and-transparency-consultation), [Ropes & Gray](https://www.ropesgray.com/en/insights/viewpoints/2026/08/102nfqm/you-talkin-to-me-operationalising-the-eu-ai-acts-transparency-obligations)
- The model licenses reinforce this. LTX-2.x makes the licensee "solely responsible for any transparency, disclosure, marking, or labeling obligations" and bars disabling watermarking. FLUX [dev] requires AI-generation disclosure where the law requires it. — [LICENSE-2_x](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x), [BFL NC License](https://bfl.ai/legal/non-commercial-license-terms)
- Getty v. Stability (UK): on Dec 10, 2026 the Court of Appeal dismissed Getty's appeal on the secondary-infringement and import theory, holding that a model storing no copies is not an "infringing copy". Getty had dropped its training and output claims at trial because training happened outside the UK. Earlier, the High Court found partial trademark infringement. The US Getty case continues. — [PetaPixel, 14 Dec 2026](https://petapixel.com/2026/12/14/uk-court-rejects-gettys-appeal-over-stability-ai-lawsuit/), [Canadian Lawyer](https://www.canadianlawyermag.com/practice-areas/intellectual-property/getty-images-loses-to-stability-ai-in-uk-court-of-appeal/395027), [The Next Web](https://thenextweb.com/news/getty-images-stability-ai-uk-appeal-stable-diffusion), [CMS case tracker](https://cms.law/en/int/publication/artificial-intelligence-and-copyright-case-tracker/united-kingdom-getty-images-us-inc-ors-v-stability-ai-ltd). One outlet dates the ruling Dec 13 — [Cyprus Mail](https://cyprus-mail.com/2026/12/10/getty-images-loses-appeal-in-copyright-lawsuit-over-ai-image-generator)
- The UK government dropped its planned copyright opt-out for AI training (reported as March 2026). — [The Next Web](https://thenextweb.com/news/getty-images-stability-ai-uk-appeal-stable-diffusion)
- All of the licenses reviewed disclaim warranties, including non-infringement (e.g. LTX 0.X §8 "AS IS… NON-INFRINGEMENT"). None indemnifies against training-data claims. — [0.X](https://huggingface.co/Lightricks/LTX-Video/blob/main/LTX-Video-Open-Weights-License-0.X.txt), [NVIDIA OML](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)
- US Copyright Office, *Copyright and Artificial Intelligence, Part 2: Copyrightability* (Jan 2025): outputs are copyrightable only where a human author determines sufficient expressive elements. Prompts alone are insufficient. Human selection, arrangement or modification can be protected. — [USCO Part 2 report](https://www.copyright.gov/ai/Copyright-and-Artificial-Intelligence-Part-2-Copyrightability-Report.pdf) (cited from prior knowledge; not re-fetched this session)
- Every license reviewed disclaims the vendor's ownership of outputs: LTX ("claims no rights in the Output"), Tencent ("claims no rights in Outputs"), NVIDIA ("claims no ownership rights in outputs"), BFL ("claims no ownership"). Stability goes further: "You own any outputs… to the extent permitted by applicable law." — sources above

### Inferences
- "Vendor claims no rights" does not mean "the user owns copyright". In the US, Director Engine customers' outputs may be uncopyrightable, except for human-authored elements. Director Engine's pipeline has a strong angle here: the user-authored Blender scene, layout, camera and animation drive the result through depth, normal and canny passes. A lawyer should evaluate whether this strengthens human-authorship claims compared with pure prompting. Director Engine's ToS should assign whatever rights exist to customers and avoid promising copyrightability.
- EU: Director Engine is likely a "provider" of a generative AI system under Art. 50(2), so it must mark outputs (C2PA-signed manifest plus an invisible watermark) and give enterprise customers (the "deployers") tools to label deepfakes. Its customers carry the deployer labelling duties.
- Training-data risk sits with the model developers, but downstream SaaS operators get no indemnity. Apache-2.0 models (Wan, Qwen-Image, klein 4B) are no safer on provenance; they are only simpler contractually.

### Gaps
- I found no reliable 2026 status for *Andersen v. Stability AI* (N.D. Cal.) or for any suits naming Alibaba, Tencent, Lightricks, BFL or NVIDIA video models.
- Not verified: whether the US Supreme Court took *Thaler v. Perlmutter* after the D.C. Circuit ruling of March 2025; and any USCO Part 3 (training) final report status.
- Not verified: whether fine-tuning an open video model makes Director Engine a "provider" of a general-purpose AI model under the AI Act's GPAI rules. Video diffusion models may not meet the GPAI definition.
- Not found: post-Dec 2, 2026 enforcement actions.

---

## Summary matrix (for the report writer)

| Model | License (version/date) | Commercial SaaS? | Threshold | Territory | Fine-tune / redistribution | Outputs |
|---|---|---|---|---|---|---|
| LTX-Video 0.9.6–0.9.8 (incl. 13B) | LTXV Open Weights License 0.X (Apr 15, 2025) | Yes, SaaS expressly allowed | Paid license at ≥$10M annual revenue | Worldwide | Use restrictions flow down; copy of license; change notices | Licensor claims no rights |
| LTX-2 (19B) | LTX-2 Community License (Jan 5, 2026) | Yes, SaaS allowed; **non-compete clause (item 20)** | ≥$10M, affiliates aggregated | Worldwide, minus sanctioned countries | Derivatives only under same license; no commercial training of other models | No rights claimed |
| LTX-2.5 (+ 2.x IC-LoRAs) | LTX-2.x Community License (Aug 11, 2026, amended Nov 11, 2026) | Yes, SaaS; non-compete; marking duty | ≥$10M | Worldwide | LoRA transfer to ≥$10M entity needs paid license | No rights claimed |
| Wan 2.1 / VACE / 2.2 / Animate-2 | Apache-2.0 | Yes | None | None | Free | Unrestricted |
| Wan 2.5 / 2.6 | Closed (API only) | n/a | n/a | n/a | n/a | n/a |
| HunyuanVideo / 1.5 | Tencent Hunyuan Community License (Dec 3, 2024 / Nov 21, 2025) | Yes, outside excluded territories | >100M MAU needs license | **Excludes EU, UK, South Korea** | Allowed in Territory; no training other models on outputs | No rights claimed |
| Cosmos Transfer/Predict 2.5 | NVIDIA Open Model License (Oct 24, 2025) | Yes | None | Worldwide (export controls) | You own derivatives; Notice file | No ownership claimed; **guardrail-bypass = auto-termination** |
| FLUX.1 dev / Kontext dev / Krea dev / FLUX.2 dev (+ InstantX/XLabs/Shakker ControlNets) | FLUX [dev] Non-Commercial License v2.0 (Nov 25, 2025) | **No** without a BFL commercial license | n/a | — | Restrictions apply to derivatives | Commercial use of outputs OK; no training competing models |
| FLUX.2 klein 4B; FLUX.1 schnell | Apache-2.0 (schnell not re-verified) | Yes | None | None | Free | Unrestricted |
| SDXL + xinsir ControlNet Union | CreativeML OpenRAIL++-M; ControlNet Apache-2.0 | Yes (flow down use restrictions) | None | None | Allowed with use restrictions | Free |
| SD 3.5 | Stability AI Community License (Jul 5, 2024) | Yes, below threshold | **>$1M annual revenue → Enterprise license** | — | You own derivatives; no improving foundation models | "You own… to the extent permitted by law"; "Powered by Stability AI" required |
| Qwen-Image + InstantX Qwen ControlNet Union | Apache-2.0 | Yes | None | None | Free | Unrestricted |
