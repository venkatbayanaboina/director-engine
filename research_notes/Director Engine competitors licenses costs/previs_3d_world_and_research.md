# Previs, 3D-Guided Video, World Models and Open Research: Competitors and Prior Art for Director Engine (as of 28 Dec 2026)

Scope: products and research closest to Director Engine's approach. That approach is text → LLM JSON scene graph → editable browser 3D blockout with camera keyframes → headless Blender depth/normal/canny/clay passes → depth-conditioned open video diffusion (LTX / Wan). Mainstream closed video generators (Runway, Luma, Kling, Veo, Sora, Seedance) are covered by another researcher and appear here only as render backends. Licensing is covered by another researcher, so license notes here are brief.

How reliable the sources are: many 2026 product facts come from third-party review sites or competitor blogs, and those are flagged. The web-search tool returned synthesized summaries, so primary pages were fetched where possible (Imaginode, BudgetPixel, Bloomway PR, Intangible, the arXiv abstracts). Items marked "(background, not re-fetched)" are well-known papers cited from prior knowledge with their standard arXiv IDs.

---

## 1. AI previs and virtual-production tools: who already does "text → editable 3D → controlled video"?

### Takeaway
Director Engine's core loop is no longer unique. In H2 2026 at least six shipping products build a simple 3D scene from text, let the user set or keyframe a camera, and pass the render to an AI video model: Krea Seedance Studio, Autodesk Flow Studio's 3D Editor + Canvas, Imaginode 3D Previz, BudgetPixel Previs, Bloomway 3D Director Studio and Intangible. Almost all of them use the 3D render as a loose "video reference" for closed models such as Seedance, Kling or Veo. None that I found publicly advertises frame-accurate multi-pass (depth + normal + edge) conditioning of an open model, a validated scene graph, or measured geometry/camera adherence.

### Cited Findings
**Direct overlaps (3D blockout from text, then AI video):**
- **Krea Seedance Studio:** when preset moves aren't enough, users open a "3D Camera Control"/"Create 3D scene" editor where "the scene agent builds and revises a simple 3D scene" from a description, a reference or a sketch. "Use video" renders the camera flythrough and attaches it as a video reference for the next generation. Scenes can be reopened from the project feed. — [Krea docs](https://www.krea.ai/docs/user-guide/features/seedance-studio)
- Krea camera keyframes cover "position, aim, focal length and easing over 1 to 10 seconds", and the flythrough "becomes Seedance's video reference" (as described by a competitor, 27 Oct 2026). — [BudgetPixel](https://budgetpixel.com/learn/best-ai-previs-tools)
- A secondary report (Sep 2026) says Krea Agent turns one image into an editable 3D environment, takes scripted camera moves and renders through Seedance 2.5. — [blockchain.news](https://blockchain.news/ainews/krea-agent-enables-3d-video-control) (secondary, lower reliability)
- **Autodesk Flow Studio (formerly Wonder Dynamics):** a browser 3D Editor and a node Canvas launched 4 Aug 2026. Users place animated characters, cameras and sets, keyframe on a timeline, and can generate a world from text, an image, a panorama or a video. The rendered 3D shot goes to the Canvas, where a video model "repaints it". Video nodes include Kling V3 Pro / O3 Pro, Seedance 2.0, Gemini Omni, Veo 3.1, and per release notes Wan 3 and MiniMax H3. The review does not say whether depth or other control inputs are used. — [Imaginode review, 18 Oct 2026 (author runs a competing product and discloses it)](https://imaginode.ai/en/blog/autodesk-flow-studio-review)
- Flow Studio pricing (checked 18 Oct 2026): Free $0 / 300 credits, Lite $10 ($7 annual) / 2,100, Standard $45 ($30) / 6,000, Pro $95 ($64) / 12,000, Enterprise by quote. The 3D Editor and Canvas are on every plan. — [Imaginode review](https://imaginode.ai/en/blog/autodesk-flow-studio-review). Since 4 Mar 2026 it also offers text/image-to-3D, remesh and texture at 20 credits per generation. It exports USD/GLB/OBJ plus Maya and Fusion, and it is cloud-only. — [usagepricing.com](https://www.usagepricing.com/blueprint/activity/wonder-dynamics-2026-03-05-wonder-3d-credits), [makeaigames](https://makeaigames.com/tools/autodesk-flow-studio) (third-party)
- **Imaginode 3D Previz:** a one-sentence prompt (plus optional reference images) makes an "AI director" build set, characters, lights and a first camera, and plain-language edits are supported. The blocking kit includes walls, stairs, vehicles and 1.75 m mannequins, with GLB/FBX/OBJ import. It has 11 lenses (14–135 mm), 25 moves, drawn paths, a recorded virtual camera and a multi-shot keyframe timeline. Export is a zip with `previz.mp4`, start/end frames, `prompt.txt`, `metadata.json` (focal length, path), `previz.glb` and `camera.chan` for Nuke. Depth maps are **not** mentioned. Targets are Seedance 2.5, Kling 3.0 Motion Control, Kling V3 and Wan 3.0. Pricing: about 5–12 credits per AI scene at $0.01 per credit, with free renders and exports and no subscription. — [Imaginode](https://imaginode.ai/en/3d-previz)
- **BudgetPixel Previs:** "plans the shot in clay 3D from a sentence". Camera is set by named moves (including dolly zoom) or plain words, with lens and speed sliders. The clay preview is Seedance 2.5's reference "for the camera, the blocking and the timing". Planning costs 10 credits per preview second (30 for "Better planning"), and video is billed at Seedance rates. — [BudgetPixel, 27 Oct 2026 (vendor-authored roundup)](https://budgetpixel.com/learn/best-ai-previs-tools)
- **Bloomway AI 3D Director Studio** (announced 13 Nov 2026, Johns Creek, GA): users build or pick a world from text, adjust streets, buildings and atmosphere by prompt, describe character actions that drive stand-in figures, and describe camera moves. Camera positions and paths can be inspected, and focal length, shot size and angle adjusted. The previs then "guide[s] AI video generation". Video models, conditioning and pricing are not disclosed. — [GlobeNewswire via Manila Times](https://www.manilatimes.net/2026/11/13/tmt-newswire/globenewswire/bloomway-ai-introduces-3d-director-studio-build-worlds-and-direct-ai-films-with-natural-language/2469362)
- **Intangible:** "one AI studio for images, video and 3D", with Canvas, Build ("Build with AI, import 3D and CAD assets"), Compose ("Let AI stage the action and set up your shots, then take hands-on control of cameras, framing, timing, and movement") and Visualize ("Render precise images and video with leading AI models"). Its engine "gives LLMs and generative image and video models a semantic understanding of objects, spaces, and their relationships". Customer logos listed: Netflix, Meta, A24, Epic Games, Amazon MGM, 20th Century Studios. — [intangible.ai](https://www.intangible.ai/)
- Intangible renders through Luma, Kling, Seedance or Veo and exports to Unreal. It has a free plan, paid plans from $35/mo and an enterprise tier. — [BudgetPixel](https://budgetpixel.com/learn/best-ai-previs-tools)
- **QuickMagic 3D Director:** an AI-assisted 3D previs workspace with camera framing and timeline keyframes that renders a visual reference for video. — [QuickMagic](https://www.quickmagic.ai/tools/3d-director) (vendor page, not fetched in depth)
- **PentoPix:** AI-assisted editable 3D previs with USD export. — [PentoPix](https://www.pentopix.com/) (not fetched in depth)
- **Cozy Clay:** a free, open-source 3D previz tool for planning AI video shots. — [MindStudio blog](https://www.mindstudio.ai/blog/cozy-clay-free-3d-previz-tool) (not fetched in depth)
- **Blender + Seedance:** Dreamina's "Clay Renderer" Blender plugin turns a hand-built Blender scene into a clay-render video that Seedance follows. — [BudgetPixel](https://budgetpixel.com/learn/best-ai-previs-tools)

**Adjacent tools (storyboard or camera presets, no real 3D scene):**
- **LTX Studio** (Lightricks): Dynamic Storyboard breaks a script into editable scenes and shots. Camera controls include crane, tracking and "3D orbit" presets and keyframes. No dedicated 3D scene builder was found. Pricing: Free 800 one-time credits (personal use), Lite $15 / 8k, Standard $35 / 28k (first tier with commercial rights), Pro $125 / 110k, plus Enterprise. — [dupple](https://dupple.com/reviews/ltx-studio), [freakyjolly](https://freakyjolly.com/ltx-studio-review/) (third-party, Dec 2026)
- **Higgsfield Cinema Studio:** no 3D step. The camera "comes from a preset rather than from a 3D plan" (30+ presets). — [BudgetPixel](https://budgetpixel.com/learn/best-ai-previs-tools)
- **Cuebric** (AI virtual-production backgrounds): no published list pricing as of an Aug 2026 check, and the company is "inviting creative teams to collaborate on its next platform". — [The Rundown](https://www.therundown.ai/tools/cuebric). Third-party prices ($14–$108/mo) conflict and look stale. — [aiindigo](https://aiindigo.com/tools/alternatives/cuebric)
- **Previs Pro** keeps a 2026 previs-tool comparison wiki (traditional manual previs). — [Previs Pro wiki](https://wiki.previspro.com/compare) (not fetched)

**NVIDIA Cosmos as a "3D/sim → photoreal" engine:**
- **Cosmos-Transfer2.5-2B** takes a text prompt plus up to four control videos (blurred video, Canny edge, depth, segmentation) and outputs photoreal video. It uses the NVIDIA Open Model License. Updated checkpoints were released 12 Dec 2025. — [HF model card](https://huggingface.co/nvidia/Cosmos-Transfer2.5-2B), [GitHub](https://github.com/nvidia-cosmos/cosmos-transfer2.5)
- Its training depth came from Video Depth Anything on 10M videos, and segmentation from SAMv2 on 3M videos. — [arXiv 2511.00062](https://arxiv.org/pdf/2511.00062)
- **Cosmos 3** (launched 31 May / 1 Jun 2026, GTC Taipei) is one open model for physical reasoning, world generation and action generation, built as a mixture of transformers. Sizes: Nano 16B and Super 64B, with Edge 4B to come. Weights, code and datasets use OpenMDW-1.1. Whether it subsumes Transfer-style control was not confirmed in the sources I read. — [NVIDIA newsroom](https://nvidianews.nvidia.com/news/nvidia-launches-cosmos-3-the-open-frontier-foundation-model-for-physical-ai), [eWeek](https://www.eweek.com/news/nvidia-cosmos-3-physical-ai/)

### Inferences
- The pattern "LLM/agent builds clay 3D → camera keyframes → render a flythrough → feed it as a reference to a video model" became a commodity UX in 2026. Krea, Autodesk, Imaginode, BudgetPixel and Bloomway all ship versions of it, several on free tiers. Director Engine cannot pitch the loop itself as novel.
- Competitors mostly pass an RGB clay or previz *video reference* to closed omni-reference models (Seedance 2.x, Kling Motion Control, Veo). That is looser than per-frame depth/normal/edge conditioning, so geometry and camera fidelity depend on the closed model's reference-following. The one place Director Engine's spec is still technically distinct is deterministic, multi-pass, frame-accurate conditioning on *open* weights, with measured adherence (its "Camera Lock Score").
- Autodesk Flow Studio is the most dangerous incumbent. It combines a 3D editor, text/image-to-3D assets, character animation, USD/Maya export, a free tier and Autodesk distribution. Intangible is the strongest pro-previs startup, with studio logos and an Unreal export.
- Cosmos-Transfer is the closest *open* equivalent of Director Engine's Phase 2 (depth + edge + seg → photoreal) and is a viable alternate backend, though it is tuned for robotics and driving domains.

### Gaps
- Not researched or found: Shot Designer, StoryboardHero, Katalist, Boords AI, Blender AI-render add-ons (AI Render, Pallaidium, ComfyUI-Blender bridges), or specific Unreal + AI pipelines. These are older or adjacent and lower priority, but unverified.
- Whether Krea, Flow Studio, Intangible or Bloomway use depth or other structured control internally is not disclosed in any source I read.
- Krea Seedance Studio pricing and Bloomway pricing were not found.
- I found no "SpatialGen"-type startup beyond those listed.

---

## 2. Text-to-3D-scene and world models: what they output, and can you edit then render video?

### Takeaway
World models have split into two camps. One generates real 3D (splats or meshes) that you can edit and fly a camera through: World Labs Marble (including the Chisel layout mode), Tencent HunyuanWorld 2.0 / HY World 3, Meta WorldGen and Roblox Cube. The other streams interactive *video* with no exportable geometry: Google Genie 3, Odyssey and Decart. Marble + Chisel ("block out coarse layout, then prompt the style, then render camera-path video") is the closest world-model analogue to Director Engine.

### Cited Findings
- **World Labs Marble / Chisel:** Chisel is an experimental mode for blocking out coarse layouts ("walls, boxes, or planes") or imported assets and then adding text to guide style. Marble "decouples structure from style". Worlds export as Gaussian splats or triangle meshes, and camera-path video renders are keyframed in the viewer. — [World Labs blog](https://worldlabs.ai/blog/marble-world-model), [DeepLearning.AI The Batch](https://charonhub.deeplearning.ai/world-labs-makes-its-marble-generative-world-model-public-adds-chisel-editing-tool/), [TechCrunch, 12 Nov 2025](https://techcrunch.com/2025/11/12/fei-fei-lis-world-labs-speeds-up-the-world-model-race-with-marble-its-first-commercial-product/) (launch info is from Nov 2025)
- Marble pricing: since 30 Oct 2026, Viewfinder "Create splats" costs 5,000 credits ($5) for a refined API run or 500 credits ($0.50) for a draft (beta). Sources conflict on export tiers: Standard at $20 is required for splat export per one source, PLY is free per another, and Pro at $35/mo carries commercial rights. — [spatialinsiders](https://spatialinsiders.com/stories/world-labs-atlas-gaussian-splats), [maverickframe](https://maverickframe.com/blog/world-labs-marble-splats/) (secondary, conflicting)
- World Labs also has a second model, "Atlas", with no public API or pricing as of Nov 2026. — [beri.net](https://www.beri.net/article/amd-world-labs-acquisition-marble-world-api-continuity-world-model-hardware-lock-in), [atlasworldmodel.com](https://atlasworldmodel.com/atlas-vs-marble) (secondary)
- **Google Genie 3** streams generated video with real-time interactivity. Its geometry is not editable or exportable, and Project Genie caps exploration at 60 seconds. — [sculpty.ai](https://sculpty.ai/ai-tools/genie-3), [Wikipedia: Genie](https://en.wikipedia.org/wiki/Genie_(world_model))
- **Tencent HunyuanWorld 2.0 (HY-World 2.0, Apr 2026)** is open-sourced (code + weights on GitHub/HF). It takes one image or a sentence and outputs an "engine-ready" 3D world as Gaussian splats, meshes and point clouds for Unity, Unreal or Blender. Tencent explicitly contrasts it with Genie 3's video-only output. — [Tengfei Wang (Tencent) on X](https://x.com/DylanTFWang/status/2043952886166761519), [Longbridge](https://longbridge.com/en/news/282930947), [IK3D](https://www.ik3d.fr/hunyuanworld-2-0-one-photo-in-full-3d-world-out-and-tencent-just-open-sourced-it/)
- **HY World 3** (reported about Dec 2026) exports explorable 3D Gaussian scenes as editable Blender scenes and scored 3.07/5 against 2.67 for Marble 1.1-Plus. No GitHub or HF release was listed yet. — [emergent.fm](https://emergent.fm/news/594) (unconfirmed, single source)
- **Meta WorldGen** (Reality Labs research) goes from a single text prompt to a traversable, interactive world made of traditional trimesh assets, compatible with game engines. It builds a 50×50 m scene in about 5 min. It depends on internal 3D libraries and closed sub-models. As of Nov 2025 it was not ready for Horizon Worlds. — [UploadVR](https://www.uploadvr.com/meta-worldgen-ai-generates-3d-worlds/), [CVPR 2026 paper note](https://en.papernotes.org/CVPR2026/3d_vision/worldgen_from_text_to_traversable_and_interactive_3d_worlds/)
- **Roblox Cube** entered public beta in Feb 2026 with "4D" (functional, interactive) objects, e.g. type a prompt to get a drivable car. Full-scene generation is a stated goal, not a shipped feature. — [Roblox newsroom](https://about.roblox.com/newsroom/2026/02/accelerating-creation-powered-roblox-cube-foundation-model)
- **Odyssey** and **Decart** are interactive / real-time video world models (see §5 for funding). No source showed editable geometry export. — [TechCrunch, 17 Jun 2026](https://techcrunch.com/2026/06/17/world-model-maker-odyssey-nabs-1-45b-valuation-backed-by-amazon-and-other-big-names/)
- Overview comparisons of Genie 3, Marble and Cosmos: — [tech-insider.org](https://tech-insider.org/genie-3-vs-marble-vs-nvidia-cosmos-world-models-2026/)

### Inferences
- The splat/mesh world models (Marble, HY-World) are both *competitors* (Marble Chisel is "layout → styled world → camera video") and *potential suppliers*. HY-World 2.0 is open and could generate a rich backdrop that Director Engine renders into depth passes instead of using primitives.
- Splat worlds are static. Editing individual objects, animating characters and keeping per-object semantics are weak points, while Director Engine's scene graph is semantic and per-node editable by construction. Video world models (Genie, Odyssey, Decart) give no deterministic camera path or reusable asset, so they don't serve the "lock and re-render one shot" use case.

### Gaps
- Dynamics Lab: I found no reliable 2026 information.
- Whether Marble's camera-path render is diffusion-enhanced or a pure splat render was not confirmed.
- SpatialGen and SceneCraft-as-product: not found.

---

## 3. Open research on camera/3D control of video diffusion: what's open-weight, production-usable, and how faithful?

### Takeaway
Director Engine's Phase 2 rests on well-supported open tooling: LTX-2.x IC-LoRA (depth/canny/pose, now "Union Control"), Wan2.2 VACE-Fun and Fun-Control/Control-Camera, Cosmos-Transfer2.5 and NVIDIA GEN3C. The research frontier as of Dec 2026 is explicitly "video models as generative renderers" of coarse 3D proxies (PrevisWorld, OmniStage, a 42-author survey). Camera adherence is measured with RotErr/TransErr from estimated poses. Results vary a lot across papers and protocols, and 3D-cache methods (GEN3C, DaS) beat pure camera-embedding methods on trajectory accuracy.

### Cited Findings
**Production-usable open control stacks:**
- **LTX-2 family:** Lightricks ships a Depth Control IC-LoRA and camera-move LoRAs (dolly in/out/left/right, jib up/down, static) for the 19B LTX-2 under the LTX-2 Community License, with official ComfyUI workflows. Newer LTX-2.3/2.5 "Union Control" combines depth, canny and pose in one adapter. LTX-2.5 is the current open model. IC-LoRA/guidance paths are not exposed on the API. The standard configuration needs an 80 GB+ GPU (FP8 and offload reduce this). — [LTX open-source newsroom](https://ltx.io/newsroom/ltx-2-is-now-open-source-full-model-weights-released), [LTX IC-LoRA blog](https://ltx.io/blog/how-to-use-ic-lora-in-ltx-2), [awesome-ltx2](https://github.com/wildminder/awesome-ltx2), [RunningHub depth IC-LoRA mirror](https://huggingface.co/RunningHubAI/rh-ltx-2-19b-ic-lora-depth-control.safetensors-lora)
  - This contradicts the spec's "LTX-Video ~12 GB VRAM" assumption for the current 19B LTX-2 line. That figure applied to the older 2B LTXV.
- **Wan2.2 (Alibaba PAI / VideoX-Fun):** Wan2.2-VACE-Fun-A14B covers depth, Canny, pose, MLSD and trajectory, plus subject reference. Wan2.2-Fun-A14B-Control is the same idea (64 GB checkpoint). Wan2.2-Fun-A14B-Control-Camera does camera-lens control. 5B variants (23 GB) of Control and Control-Camera exist. — [HF Wan2.2-VACE-Fun README](https://huggingface.co/alibaba-pai/Wan2.2-VACE-Fun-A14B/blob/main/README_en.md), [VideoX-Fun GitHub](https://github.com/aigc-apps/VideoX-Fun), [Wan2.2-Fun-5B-Control-Camera](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control-Camera/blob/main/README_en.md) (pages about one year old)
  - "Wan 3 / Wan 3.0" appears as a model option in Flow Studio and Imaginode. — [Imaginode](https://imaginode.ai/en/3d-previz). I could not confirm whether its weights are open.
- **NVIDIA GEN3C** (CVPR 2025) uses a 3D cache of point clouds from predicted depth to get precise camera control and 3D consistency. Code is Apache-2.0 and the model ([GEN3C-Cosmos-7B](https://huggingface.co/nvidia/GEN3C-Cosmos-7B)) is under the NVIDIA Open Model License, "ready for commercial/non-commercial use". — [GitHub nv-tlabs/GEN3C](https://github.com/nv-tlabs/GEN3C), [arXiv 2503.03751](https://arxiv.org/abs/2503.03751)
- **Uni3C** (Alibaba DAMO) does unified 3D-enhanced camera + human-motion control on Wan2.1. Code is at alibaba-damo-academy/Uni3C. — [arXiv 2504.14899](https://arxiv.org/html/2504.14899v2). Weights and license were not verified.
- **Cosmos-Transfer2.5:** see §1.

**Adherence metrics (the evidence for "how faithful"):**
- **Diffusion-as-Shader (DaS)** conditions on 3D tracking videos. On large camera moves its RotErr is 10.40°, against 39.86° for MotionCtrl and 29.70° for CameraCtrl. — [arXiv 2501.03847](https://arxiv.org/pdf/2501.03847), [SIGGRAPH 2025 DOI](https://doi.org/10.1145/3721238.3730607)
- **ReCamMaster** (ICCV 2025) re-renders an input video along new camera trajectories. It computes RotErr/TransErr with GLOMAP-estimated poses. — [ICCV paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Bai_ReCamMaster_Camera-Controlled_Generative_Rendering_from_A_Single_Video_ICCV_2025_paper.pdf)
- Infinite-Homography paper results: GEN3C RotErr 9.588 / TransErr 3.012, ReCamMaster 8.375 / 1.027. ReCamMaster "has the highest temporal smoothness but a substantial pose error". — [arXiv 2512.17040](https://arxiv.org/html/2512.17040)
- "Can Video Models Retake Dynamic Scenes from Extreme Viewpoints?" (Dec 2026): GEN3C had the lowest camera error (RotErr 2.18°) but deformed subjects. ReCamMaster, ReDirector and WorldForge often missed the target trajectory (RotErr 12–26°, TransErr 0.47–0.59). — [arXiv 2612.41441](https://arxiv.org/pdf/2612.41441)
- Papers use different pose estimators (GLOMAP, MegaSaM, ViPE, VGGT), so cross-paper numbers are only roughly comparable. — [search synthesis across above papers]
- Other 2026 camera-control work: CameraNoise (geometry-flow-guided noise warping) — [arXiv 2605.30774](https://arxiv.org/pdf/2605.30774); CamWorldQA (perceptual quality assessment of camera-controlled world video) — [arXiv 2608.18710](https://arxiv.org/pdf/2608.18710); Real2SAM2Real (generative 3D caches as context) — [arXiv 2606.00299](https://arxiv.org/pdf/2606.00299).

**Directly on-thesis 2026 research ("3D proxy → video"):**
- **PrevisWorld** (arXiv 2612.02018, 1 Dec 2026, rev. 4 Dec; 22 authors; reported as Tongyi Lab): a benchmark of 205 tasks where code agents build Blender scenes and render proxy animations that guide "omni-reference" video models. It has three proxy levels: L1 spatial blockouts, L2 articulated actions and L3 detailed part geometry. It scores proxy correctness → conditioning fidelity → realism → task completion. The authors tested 8 code agents and 6 video models. Motivation: video generators "often" fail at precise director-style instructions for layout, trajectories and camera staging. — [arXiv abstract](https://arxiv.org/abs/2612.02018), [explainx.ai](https://explainx.ai/blog/previsworld-agentic-video-blender-benchmark-tongyilab-december-2026) (one summary headline said "615 tasks", which conflicts with the abstract's 205)
- **OmniStage** (arXiv 2612.06925, 4 Dec 2026): a single video diffusion model that routes foreground appearance references to instances in *coarse 3D geometric controls* under 3D scene and camera control. It is trained on controls and instance correspondences extracted automatically from ordinary videos, and the authors claim it is competitive with or better than SOTA on camera, human-motion and object control. Code/weights status was not stated. — [arXiv](https://arxiv.org/abs/2612.06925)
- **"Video Models as Generative Renderers"** survey (arXiv 2612.02428, 1 Dec 2026, 42 authors) covers 340+ works and compares 72 systems. Its "specification ladder" runs Tier 0 text, Tier 1 subject refs, Tier 2 multimodal refs, and Tier 3 externally built structure, either a fixed clip (3a) or streamed from evolving state (3b). It notes 2026 trends of "persistent programmatic state", "native clay references in commercial models" and real-time streaming. — [arXiv](https://arxiv.org/abs/2612.02428)
- Related 2026 benchmarks and systems: VibePrevisBench (agentic coding for 4D scene generation in Blender) — [arXiv 2611.15789](https://arxiv.org/pdf/2611.15789); BlenderWorld (visual agents for 3D creation) — [arXiv 2610.23986](https://arxiv.org/pdf/2610.23986); StateFlow (building and evolving 3D world states for previs) — [arXiv 2608.12314](https://arxiv.org/pdf/2608.12314)

**Foundational prior art (background, not re-fetched):** CameraCtrl ([arXiv 2404.02101](https://arxiv.org/abs/2404.02101)), MotionCtrl ([2312.03641](https://arxiv.org/abs/2312.03641)), VD3D ([2407.12781](https://arxiv.org/abs/2407.12781)), AC3D ([2411.18673](https://arxiv.org/abs/2411.18673)), VACE ([2503.07598](https://arxiv.org/abs/2503.07598)), FloVD ([2502.08244](https://arxiv.org/abs/2502.08244)), ReCamMaster ([2503.11647](https://arxiv.org/abs/2503.11647)).

### Inferences
- Director Engine's "render explicit depth/normal/edge from known 3D, then condition" is the Tier-3a "generative renderer" paradigm the field is converging on. That makes it well-founded but also crowded academically. PrevisWorld tests almost exactly the Director Engine pipeline (agent → Blender → proxy → video model) and gives a ready-made evaluation protocol to adopt or beat.
- Director Engine has a structural advantage over camera-embedding methods (CameraCtrl/MotionCtrl) and monocular 3D-cache methods (GEN3C, which *estimates* depth). It has *ground-truth* depth, normals and camera from Blender, so it can measure adherence exactly against its own passes (depth-edge alignment, pose error via known extrinsics) instead of relying on noisy pose estimators. That is a credible basis for its "Camera Lock Score".
- The spec's VRAM assumptions are stale: the current LTX-2.x is 19B and Wan2.2 A14B Fun checkpoints are 64 GB. A 12 GB MVP would need the older 2B LTXV or the Wan2.2 5B Fun-Control (23 GB checkpoint) plus quantization.

### Gaps
- No single benchmark compares LTX IC-LoRA depth, Wan VACE depth, Cosmos-Transfer depth and GEN3C under one protocol. I found no published numbers for depth-conditioned adherence of the LTX or Wan control LoRAs.
- Uni3C RotErr/TransErr values and weight license were not found.
- PrevisWorld's detailed findings (which proxy level helps most, failure modes) are not in the abstract. The full paper should be read.

---

## 4. LLMs generating 3D scene layouts: quality and failure modes

### Takeaway
LLM/VLM layout generation works for semantic placement but fails on physical validity (collisions, out-of-bounds, floating) unless it is paired with a solver or optimizer. The standard fix in the literature mirrors Director Engine's "validator" step: constraint solving (Holodeck), differentiable optimization (LayoutVLM), or graph-validated optimization (GGVO). It is a trade-off: solvers fix physics but lose prompt semantics and object diversity.

### Cited Findings
- LayoutVLM (CVPR 2025) says constraint-based approaches like Holodeck "struggle with scenes containing many objects or produce layouts that miss semantic nuance". Holodeck "often still results in object collisions". LayoutVLM's own fix is differentiable optimization of VLM-proposed spatial relations. — [arXiv 2412.02193](https://arxiv.org/pdf/2412.02193), [CVPR paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Sun_LayoutVLM_Differentiable_Optimization_of_3D_Layout_via_Vision-Language_Models_CVPR_2025_paper.pdf)
- Another study: Holodeck's search-based strategy "effectively avoids collisions but falls short on prompt semantics, often producing layouts with limited object diversity". — [arXiv 2506.05341](https://arxiv.org/pdf/2506.05341)
- NaLA (2026) reports Holodeck at 0.10% collisions and 0.00% floating, because it explicitly optimizes physical constraints. This conflicts with LayoutVLM's framing, so the numbers depend on the setup. — [arXivSignals: NaLA 2606.29395](https://arxivsignals.io/papers/2606.29395)
- LabBuilder (2026) lists the baseline failure taxonomy: missing assets, geometric violations (collision and out-of-boundary), safety violations and workflow failures. — [arXiv 2605.02288](https://arxiv.org/pdf/2605.02288)
- GGVO (2026) reuses LayoutVLM's Collision-Free and In-Boundary scores and evaluates on SceneEval-100. — [arXiv 2608.03064](https://arxiv.org/html/2608.03064v1)
- SceneCritic (2026) is a symbolic evaluator for 3D indoor scene synthesis. — [arXiv 2604.13035](https://arxiv.org/pdf/2604.13035)
- HoloCode (Dec 2026) is a code-centric multi-agent framework for image-to-3D scene generation. — [arXiv 2612.11499](https://arxiv.org/pdf/2612.11499)
- Background, not re-fetched: LayoutGPT ([arXiv 2305.15393](https://arxiv.org/abs/2305.15393)), Holodeck ([2312.09067](https://arxiv.org/abs/2312.09067)) and SceneCraft (LLM agent writing Blender code, [2403.01248](https://arxiv.org/abs/2403.01248)).

### Inferences
- Director Engine's ground-snap, AABB push-apart and line-of-sight gate matches the literature's consensus fix. Its reward-based fine-tune (schema validity + zero collisions + framing) resembles the metrics these papers use (Collision-Free, In-Boundary). To be credible it should report on SceneEval-100 or the LayoutVLM benchmark rather than only internal metrics.
- Almost all layout research is *indoor and static*. Camera choreography, outdoor and cinematic scenes, and *multi-shot camera framing* are much less covered, which is a niche where a "Scene-Director LLM" fine-tune could be differentiated.

### Gaps
- No source quantified LLM layout quality specifically for cinematic or outdoor scenes or for camera framing.
- No 2026 head-to-head of frontier LLMs (GPT/Claude/Qwen) on JSON scene-graph validity was found.

---

## 5. Funding and traction of the previs and world-model companies (2025–2026)

### Takeaway
Capital is pouring into world models: over $3B in H1 2026, World Labs at $1B+ raised and now being acquired by AMD for about $8.2B, Odyssey at a $1.45B valuation, and Decart at roughly $4B. Pure previs startups are small: Intangible's seed was about $4M, Bloomway is undisclosed, and Imaginode and BudgetPixel look bootstrapped or indie. Incumbents with distribution (Autodesk, Krea, Lightricks, NVIDIA) are bundling previs into existing products.

### Cited Findings
- **World Labs:** AMD agreed on 28 Sep 2026 to acquire it in an all-stock deal worth about $8.2B. Fei-Fei Li becomes AMD EVP and Chief Scientist. The deal is pending and expected to close by end-2026, with no confirmation of closing found. — [Axios](https://www.axios.com/pro/all-deals/2026/09/28/amd-world-labs-ai-8-billion), [eWeek](https://www.eweek.com/news/amd-acquire-world-labs-8-2b-ai-partnership/), [ITPro](https://www.itpro.com/business/acquisition/amd-to-acquire-another-ai-software-firm-world-labs), [DataCenterKnowledge](https://datacenterknowledge.com/data-center-chips/amd-to-acquire-world-labs-for-8-2b-to-advance-ai-models-and-robotics)
- World Labs earlier reportedly raised $1B on 18 Feb 2026 (about $1.23B total), including $200M from Autodesk, with NVIDIA, AMD and Fidelity also investing. — [radiancefields.com](https://radiancefields.com/platforms/world-labs), [ctaio.dev](https://ctaio.dev/en/physical-ai/world-models/world-labs-marble/) (secondary)
- **Odyssey:** $310M Series B (Jun 2026) led by Natural Capital at a $1.45B valuation, with Amazon, AMD Ventures, GV and IQT. About $337M raised to date, and AWS is its preferred cloud (Trainium). — [TechCrunch, 17 Jun 2026](https://techcrunch.com/2026/06/17/world-model-maker-odyssey-nabs-1-45b-valuation-backed-by-amazon-and-other-big-names/), [Air Street press](https://press.airstreet.com/p/odyssey-series-b), [AI Insider](https://theaiinsider.tech/2026/06/18/world-models-startup-odyssey-raises-310m-in-series-b-funding-valued-at-1-45b/)
- **Decart:** about $300M raised (spring 2026) at roughly a $4B valuation. Unconfirmed reports say Anthropic discussed buying it for about $6B and Amazon was in talks for about $7B (Oct 2026). — [ctaio.dev world-model startups](https://ctaio.dev/en/physical-ai/world-models/world-model-startups/), [signalsinbox](https://signalsinbox.com/blogs/news/world-models-top-startups) (secondary, unverified)
- Sector: more than $3B of VC went into world models in H1 2026 (citing Forbes). — [Splats News, 30 Jun 2026](https://www.splats.com/2026/06/30/world-model-funding-3b)
- **Intangible:** $4M seed led by a16z speedrun and Crosslink Capital (TechCrunch, Mar 2025). Founders are Charles Migos and Bharat Vasan. PitchBook conflicts, listing $13.8M total and a $10M deal dated Oct 2025 on a stale profile. No 2026 round was found. — [ScreenWeaver comparison](https://www.screenweaver.ai/blog/intangible-vs-screenweaver), [PitchBook](https://pitchbook.com/profiles/company/601407-46)
- **Autodesk Flow Studio** was acquired with Wonder Dynamics (2024). Autodesk also invested $200M in World Labs. — [radiancefields.com](https://radiancefields.com/platforms/world-labs)
- **Bloomway, Imaginode, BudgetPixel, QuickMagic:** no funding disclosed in the sources reviewed. — [Bloomway PR](https://www.manilatimes.net/2026/11/13/tmt-newswire/globenewswire/bloomway-ai-introduces-3d-director-studio-build-worlds-and-direct-ai-films-with-natural-language/2469362), [Imaginode](https://imaginode.ai/en/3d-previz)

### Inferences
- World models are where frontier capital goes. Previs is becoming a *feature* of creative suites (Autodesk, Krea, Lightricks) rather than a standalone category. A standalone previs-to-video startup competes against free bundled tiers and needs a sharper wedge.
- The AMD–World Labs deal may create API-continuity uncertainty for Marble, which one commentator raised as a lock-in risk. — [beri.net](https://www.beri.net/article/amd-world-labs-acquisition-marble-world-api-continuity-world-model-hardware-lock-in)

### Gaps
- No traction metrics (users, ARR) were found for Intangible, Imaginode, Bloomway or Krea Seedance Studio.
- Lightricks' and Krea's 2026 funding were not researched (they are covered as mainstream players by another researcher).
- Dynamics Lab and Cuebric funding were not found.

---

## 6. Where a gap remains, and defensible differentiation for Director Engine

### Takeaway
The generic "text → clay 3D → camera → AI video" UX is taken, and much of it is free. The open gaps are below. (1) Frame-accurate, *measured* geometric and camera fidelity: everyone else passes a loose RGB reference to closed models and publishes no adherence numbers. (2) A semantic, versioned scene graph as the persistent source of truth for multi-shot continuity and per-node re-render. (3) An open, self-hostable, API-first engine that studios, game companies and agent platforms can embed.

### Cited Findings
- Competitors render a clay/previz *video reference* for Seedance, Kling or Veo, and none of the pages reviewed mention depth or normal control maps. — [BudgetPixel](https://budgetpixel.com/learn/best-ai-previs-tools), [Imaginode](https://imaginode.ai/en/3d-previz), [Krea docs](https://www.krea.ai/docs/user-guide/features/seedance-studio), [Imaginode on Flow Studio](https://imaginode.ai/en/blog/autodesk-flow-studio-review)
- Research frames video models as "generative renderers" and lists adherence evaluation and "persistent programmatic state" as defining 2026 concerns. — [arXiv 2612.02428](https://arxiv.org/abs/2612.02428)
- PrevisWorld exists because evaluating only final videos hides pipeline bottlenecks. It measures proxy correctness → conditioning fidelity → realism. — [arXiv 2612.02018](https://arxiv.org/abs/2612.02018)
- Camera adherence of SOTA methods still ranges from about 2° to 26° RotErr depending on method and scene. — [arXiv 2612.41441](https://arxiv.org/pdf/2612.41441), [arXiv 2512.17040](https://arxiv.org/html/2512.17040)
- IC-LoRA and guidance controls for LTX are open-source only (not on the API), so control-based products must self-host. — [LTX newsroom](https://ltx.io/newsroom/ltx-2-is-now-open-source-full-model-weights-released) (via search synthesis)

### Inferences
- **The differentiation that could be defended:**
  1. **"Camera Lock" as a measured, guaranteed spec.** Director Engine owns the exact Blender depth, normal and extrinsics, so it can score each render (depth-edge alignment, re-estimated pose vs. known camera), auto-reject or re-roll, and publish numbers on PrevisWorld L1/L2 and a RotErr/TransErr protocol. No product reviewed publishes this.
  2. **A trained adherence adapter.** A LoRA on LTX-2.x or Wan2.2 trained on synthetic Blender pairs, where ground truth is free, could beat stock IC-LoRA/VACE adherence. This is a data moat competitors relying on closed APIs cannot build.
  3. **Scene graph as the system of record.** Semantic per-object nodes, JSON-patch chat edits, node-hash caching and multi-shot continuity in one world, plus USD/GLB export. That is something splat world models (Marble, HY-World) and video world models (Genie, Odyssey) are structurally weak at.
  4. **API/SDK-first, open-model, self-hostable** (for agencies, game studios and agent platforms) rather than another consumer canvas competing with free tiers from Autodesk and Krea.
  5. **Backend-agnostic.** Use Cosmos-Transfer, Wan VACE or LTX for controlled rendering, and optionally HY-World 2.0 or Marble for backdrops. Win on orchestration plus verification, not on the base model.
- **Risks:** Autodesk or Krea could add depth/normal control at any time. Closed omni-reference models may get good enough at following clay references that per-frame depth control stops mattering. The VRAM and cost assumptions in the spec are stale for the current 19B LTX-2.x / 14B Wan models.
- A small-model "Scene-Director LLM" is a weaker moat on its own, because frontier LLMs and agents (PrevisWorld tests 8) already write Blender scenes. Its value is latency and cost, plus fine-tuning on camera framing, which the layout literature hardly covers.

### Gaps
- No public adherence data for competitors' 3D-reference pipelines, so the claim that they are "looser" is inferred from architecture, not measured.
- Whether closed models like Seedance 2.5 and Kling 3.0 Motion Control internally extract depth from the reference video is unknown.
