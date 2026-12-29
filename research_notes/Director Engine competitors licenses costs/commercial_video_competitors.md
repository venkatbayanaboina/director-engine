# Commercial AI Video Generators vs. Director Engine: Controllability, Pricing, Funding, Pain Points (as of 28 Dec 2026)

Scope: commercial video-generation products whose controllability overlaps Director Engine (DE): text → JSON scene graph → editable Three.js blockout with camera keyframes → Blender depth/normal/canny/clay passes → depth-conditioned LTX-Video / Wan 2.2 render. Another researcher covers AI previs tools, 3D world models and open research, so those appear here only where they compete directly (e.g., Intangible). Every item carries a date. Items from 2025 are marked **[2025]**, meaning they may be out of date.

---

## Q1. What controllability does each major product offer, and which accept depth maps, 3D scenes, or explicit camera paths?

### Takeaway
By late 2026 every major vendor sells "director-style" control: keyframes (Luma: up to 16; Kling 4.0: up to 10), many reference images and videos (Kling 4.0: up to 15), multi-shot storyboards, camera-move presets, and frame-guided video-to-video editing (Runway Aleph 2.0, Luma Ray3 Modify). I found no major commercial generator that publicly takes a user's depth or normal passes, a 3D scene file, or a numeric camera path (position, look-at and focal length per frame) as input. Camera control is still a set of presets and keyframe images, with the model interpreting the motion. The only commercial product found that drives video from a real 3D scene is a small startup, Intangible ($4M seed), which wraps Kling, Luma and Seedance.

### Cited Findings

**Runway (Gen-4.5, Aleph 2.0, Act-Two, GWM world models)**
- The current line-up on the pricing page (fetched Dec 2026) is Gen-4.5, Gen-4, Gen-4 Turbo, Gen-4 Aleph, Aleph 2.0 and Act-Two (performance transfer). Runway also resells third-party models: Veo 3/3.1, Kling 2.5–4.5 Preview, "Kling 3.0 Motion Control", Seedance 2.0–2.6, WAN 2.6/3.0, Gemini Omni Flash 1.x, MiniMax H3/Hailuo 3, PixVerse V7, Grok Imagine and others — [Runway pricing](https://runway.com/pricing)
- Aleph 2.0 and Edit Studio shipped 21 May 2026. You give the model one frame showing the edit you want, and it applies that edit across the whole video while keeping everything else the same. It handles longer clips and multi-shot sequences — [Runway news](https://runway.com/news/introducing-aleph-2-and-edit-studio); [Aleph 2 product page](https://runwayml.com/product/aleph-2)
- Partner claims about Aleph 2.0 (May 2026): it can change the camera angle, add a character or transform the environment, on clips up to 30 s — [Figma blog](https://www.figma.com/blog/direct-every-frame-with-runway-aleph-2/). It can generate close-up, wide or over-the-shoulder views where "only the camera changes", and add, remove or swap objects while keeping shadows and reflections consistent — [Picsart launch post](https://picsart.com/blog/runway-aleph-2-0-launch/). These are partner marketing, not independently tested.
- Runway released its first world model in Dec 2025 in three versions: GWM-Worlds (environment simulation), GWM-Robotics and GWM-Avatars. Its Feb 2026 raise is aimed at "more capable world models" — [SiliconANGLE, 10 Feb 2026](https://siliconangle.com/2026/02/10/world-model-startup-runway-closes-315m-funding-round/); [TechCrunch, 10 Feb 2026](https://techcrunch.com/2026/02/10/ai-video-startup-runway-raises-315m-at-5-3b-valuation-eyes-more-capable-world-models/)
- Runway's pricing page describes no depth-map, 3D or camera-path input. Its only "motion control" item is the resold Kling 3.0 Motion Control model — [Runway pricing](https://runway.com/pricing)

**Luma AI (Ray2 → Ray3 → Ray3 Modify → Ray3.14 → Ray3.2; Dream Machine)**
- **[2025]** Ray2 added "Camera Motion Concepts" (composable camera-motion control) — [Luma changelog](https://lumalabs.ai/changelog/introducing-ray2). Ray3 (Sep 2025) added HDR, sketch- and annotation-based control of motion and camera framing drawn on images, and fast draft previews — [AlternativeTo, Sep 2025](https://alternativeto.net/news/2025/9/luma-ai-launches-ray3-video-model-with-hdr-sketch-based-control-and-fast-preview-rendering); [Luma Ray3](https://lumalabs.ai/ray3)
- **[Dec 2025]** Ray3 Modify is video-to-video with start and end keyframes to guide transitions and camera movement, plus a character reference for identity and costume consistency — [TechCrunch, 18 Dec 2025](https://techcrunch.com/2025/12/18/luma-releases-a-new-ai-model-that-lets-users-generate-a-video-from-a-start-and-end-frame); [YourStory](https://yourstory.com/ai-story/luma-ai-ray3-modify)
- Ray3.14 (26 Jan 2026): native 1080p and 4× faster generation at 720p than Ray3. Character References are not supported — [BusinessWire, 26 Jan 2026](https://www.businesswire.com/news/home/20260126744711/en); [Luma blog](https://lumalabs.ai/blog/news/ray3_14)
- Ray3.2 (9 Jun 2026):
  - up to 16 keyframes per clip to set pacing, motion and camera paths
  - frame-level control
  - performance tracking (skeleton, gestures, facial state for up to 8 faces)
  - Reframe (change aspect ratio, outpaint, or replace the background while keeping the lighting)
  - HDR with 16-bit EXR export
  - 20 s clips at 1080p
  - the full control surface exposed through an API for the first time

  The announcement does not mention depth or 3D input — [Luma, Ray3.2](https://lumalabs.ai/news/introducing-ray-3-2)

**Kling (Kuaishou) — 3.0 (Feb 2026), O-series editing, 4.0 (Sep–Oct 2026)**
- Kling 3.0 (4 Feb 2026): clips up to 15 s, customizable multi-shot, better consistency of characters and elements, multiple character references with audio — [The Decoder, 4 Feb 2026](https://the-decoder.com/chinese-ai-video-model-kling-3-0-takes-another-step-toward-usable-creative-assets/). Secondary documentation describes multi-shot storyboards of up to 6 cuts, each with its own camera move (pan, tilt, zoom, dolly, handheld). Cuts can be planned automatically or set by hand — [Briefglance](https://briefglance.com/articles/kling-ai-30-arrives-puts-cinematic-control-in-everyones-hands); [DataCamp tutorial](https://www.datacamp.com/tutorial/kling-3-0)
- Kling 4.0 (early access 28 Sep 2026, full launch Oct 2026):
  - up to 10 keyframe images
  - up to 15 references (10 images, 5 videos up to 30 s total, 7 subjects)
  - native 30 s generation
  - targeted edits to expressions, body movement, camera positions and movement, style and background "with the rest of the scene kept stable"
  - 4K 10-bit HDR and 2-minute extension marked "coming soon"

  The page does not mention depth, 3D or camera-path input — [Kling blog](https://kling.ai/blog/kling40-kling-visual-realism-creative-control-introducing-storytelling); [ctol.digital](https://ctol.digital/news/kling-4-0-launch-discount-hdr-coming-soon-kuaishou/)
- Runway already lists "Kling 4.5 Preview (1080p)" and "Kling O3 (Pro)" as resold models, so newer Kling versions exist that I did not research separately — [Runway pricing](https://runway.com/pricing)

**Google (Veo 3 / 3.1, Veo 3.1 Lite, Gemini Omni Flash 1.x, Flow)**
- Flow offers camera options next to the prompt. One guide lists static, pan, tilt, dolly, zoom and handheld; another lists hold, pan, track, orbit, push-in and pull-back for extensions. Gemini Omni 1.1 Flash (reported 27 Aug 2026) adds more control over camera moves and transitions, first and last frames, scene extension and 4K output. These are secondary sources and they disagree on dates — [Android Authority](https://www.androidauthority.com/google-flow-gemini-omni-1-1-flash-video-update-3704288/); [MindStudio tutorial](https://www.mindstudio.ai/blog/how-to-use-google-flow-gemini-omni-video-editing); [The Decoder](https://the-decoder.com/googles-gemini-omni-1-1-flash-makes-ai-video-generation-cheaper-and-more-flexible/)
- One guide says Veo Extend was retired on 5 Nov 2026 and that extending now needs a paid plan and Omni Flash 1.2 (unconfirmed by Google) — [AllYourTech](https://allyourtech.com/artificial-intelligence/extend-ai-videos-google-flow-gemini-omni-1-1-flash). Another source says the Veo 3.1 Lite preview was due to retire on 22 Oct 2026, replaced by gemini-omni-1.1-flash — [developersdigest](https://www.developersdigest.tech/models/video-generation/google-gemini-api)
- None of the sources describe depth or 3D input in Flow or Omni.

**OpenAI Sora 2 — shut down**
- On 24 Mar 2026 OpenAI announced it was shutting down the Sora app and API about six months after the Sora 2 launch, and ending video in ChatGPT. Disney's planned $1B investment and licensing deal was dropped. Coverage cites compute cost and falling installs and spending — [SiliconANGLE, 24 Mar 2026](https://siliconangle.com/2026/03/24/openai-says-pulling-plug-sora-generative-ai-video-creation-tool/); [PetaPixel](https://petapixel.com/2026/03/24/openai-kills-sora-and-loses-disneys-1b-investment/); [OPB/NPR](https://www.opb.org/article/2026/03/24/openai-pulls-the-plug-on-sora-the-viral-ai-video-app-that-sparked-deepfake-concerns); [PC Gamer](https://www.pcgamer.com/au/software/ai/openai-discontinues-sora-video-generation-app-disney-pulls-out-of-usd1-billion-investment-deal/)
- TechCrunch (May 2026) calls Sora's shutdown a warning that "resources alone don't guarantee survival" — [TechCrunch, 15 May 2026](https://techcrunch.com/2026/05/15/runway-started-by-helping-filmmakers-now-it-wants-to-beat-google-at-ai/)

**Higgsfield (aggregator/app layer)**
- Higgsfield's products include Soul 2.0 (image), Keyframes (storyboards) and agentic products launched in May 2026. The company builds on models it does not own — [TNW, 17 Aug 2026](https://thenextweb.com/news/higgsfield-series-b-400m-5-4bn-valuation-700m-revenue)
- I did not re-verify its camera-preset library in 2026 sources (see Gaps).

**Moonvalley Marey**
- **[Jul 2025]** Marey is "3D-aware" and trained on licensed data. Users can change the camera trajectory with the mouse, get near-360° camera moves, and turn 2D images into a 3D environment with promptable camera positions. It launched as a public, credits-based monthly subscription, with access through ComfyUI API nodes and custom enterprise models — [TechCrunch, 8 Jul 2025](https://techcrunch.com/2025/07/08/moonvalleys-ethical-ai-video-model-for-filmmakers-is-now-publicly-available); [BusinessWire, Jul 2025](https://www.businesswire.com/news/home/20250708099256/en)
- Of the products here, Marey is the closest to "explicit camera path" control, but it builds its 3D from a 2D image rather than from a user-authored scene. I found no 2026 product update.

**ByteDance Seedance (2.0 → 2.5 → 2.6)**
- Seedance 2.0 supports reference video inputs, and providers bill the full length of every reference video on top of the output — [Segmind](https://www.segmind.com/models/seedance-2.0/pricing); [Hedra](https://www.hedra.com/models/video/bytedance/seedance-20)
- Runway resells Seedance 2.0 Pro/Fast/Mini, 2.5, 2.5 Flash and 2.6 at 720p and 1080p — [Runway pricing](https://runway.com/pricing)

**Alibaba Wan (commercial Wan 3.0)**
- Wan 3.0 (24 Aug 2026):
  - 480p, 720p or 1080p, 2–30 s
  - can use documents and webpages as source material
  - audio
  - available on wan.video, Alibaba Cloud Model Studio and the Qwen Cloud API

  Weights are **closed**, breaking from Alibaba's earlier open releases. Wan 2.2 (Jul 2025) is the last flagship it released openly — [The Decoder](https://the-decoder.com/alibabas-wan3-0-generates-ai-videos-up-to-30-seconds-long-from-text-images-and-documents/); [TNW](https://thenextweb.com/news/alibaba-wan3-video-model-after-share-sale); [Alibaba Cloud blog](https://alibabacloud.com/blog/alibaba-unveils-wan3-0-with-twice-as-long-video-outputs-from-a-richer-variety-of-inputs_603439)
- Sources conflict: one DEV Community review claims Apache-2.0 weights, and Scenario calls Wan 3.0 "open-weight". That review also contradicts the official coverage elsewhere, so it is unreliable — [DEV](https://dev.to/shisan_hua_b8097e577bfdc5/wan-30-ai-video-generator-review-open-source-features-pricing-and-how-it-compares-to-sora-37n9); [Scenario](https://www.scenario.com/blog/wan-3-0-alibaba-ai-video-generator-scenario)
- ComfyUI has added native Wan 3.0 support — [Comfy blog](https://blog.comfy.org/p/wan-30-in-comfyui-native-30-second)

**Adobe Firefly Video**
- **[2025]** The Firefly Video Model's side-panel controls cover camera angle, camera movement and aspect ratio, for 5 s clips from text or image — [TechCrunch, 12 Feb 2025](https://techcrunch.com/2025/02/12/adobe-launches-firefly-ai-subscriptions/)
- Firefly also resells partner models such as Veo 3.1 Fast — [Adobe Community](https://community.adobe.com/questions-404/adobe-firefly-veo-3-1-fast-appears-to-have-doubled-from-80-to-160-credits-for-the-same-workflow-was-this-an-official-pricing-change-if-so-when-did-it-take-effect-where-was-it-announced-and-are-any-plans-settings-still-at-the-old-rate-1639347)

**MiniMax Hailuo, Pika, Midjourney, Krea**
- MiniMax H3, H3 Max, Hailuo 3 Highspeed and Hailuo 3 Lite (768p) are resold on Runway — [Runway pricing](https://runway.com/pricing)
- Pika reportedly released "Pika H3 Flex" open LoRA adapters on MiniMax H3 (Oct–Nov 2026) and a unified video, image and audio platform with a $10/month API tier. Aggregator sources only — [hermes-ai.net](https://hermes-ai.net/news/topic/video/); [Distill Intelligence](https://www.distillintelligence.com/news/pika)
- **[Jun 2025]** Midjourney V1 video is image-to-video only. I found no evidence of a V2 — [VentureBeat](https://venturebeat.com/business/surpassing-all-my-expectations-midjourney-releases-first-ai-video-model-amid-disney-universal-lawsuit)
- Krea reportedly relaunched its Video workspace (generation, editing, style transfer, sound) as a multi-model front end over Veo 3.1, Sora 2, Kling and Runway. Undated aggregator source — [hermes-ai.net](https://hermes-ai.net/news/topic/video/)

**Direct-approach competitor (3D scene → AI video): Intangible**
- Intangible, per its own article (published 20 Oct 2026, updated 30 Nov 2026):
  - runs in the browser
  - **Build** mode imports FBX, OBJ, DXF or GLB (including CAD) and binds reference photos to objects
  - **Compose** mode places cameras and keyframes or waypoints for cameras, characters and props per shot, and claims the model "cannot override this spatial input"
  - **Visualize** mode sends the per-frame scene state plus a structured prompt to Kling, Luma or Seedance (other sections also name Wan, Omni and Veo), with world models "next"
  - "Direct Render" wireframe capture
  - an MCP server so agents such as Claude Code can build scenes and render
  - $4M seed
  - targets filmmakers, brands and agencies, architecture, retail and game designers

  It does not say whether it exports depth passes. Promotional source — [Intangible blog](https://www.intangible.ai/blog/how-to-use-3d-scene-to-control-ai-video-generation)
- prori.ai "3D Scene" places objects and a camera path in a browser 3D workspace and renders a stylized video. It pitches locked perspective with no camera drift, for product reveals and architecture previews — [prori.ai](https://prori.ai/ai-video/scene3d)

### Inferences
- The incumbents are converging on "keyframes + references + frame-guided editing" (Luma's 16 keyframes, Kling's 10 keyframes and 15 references, Aleph 2.0's one-frame edits). That is a 2D, image-space form of control. None expose a persistent, editable 3D scene graph or accept user depth or normal passes, which is where DE differs.
- The closest commercial overlaps are:
  - **Intangible**: same thesis, already shipping a browser 3D editor, camera keyframes and an MCP agent interface
  - **Moonvalley Marey**: 3D-aware camera trajectories, but built from an image
  - **Runway Aleph 2.0 and Kling 4.0**: post-hoc camera and object edits, which reduce the need to re-roll

  DE is therefore not alone in the "3D-first" niche. Intangible validates the idea and is an early direct competitor.
- **Strategic risk for DE's stack:** Alibaba closed the Wan 3.0 weights, so DE's open-model path (Wan 2.2 / LTX-Video) may stop getting frontier upgrades from Alibaba. The licensing researcher should check this.

### Gaps
- No 2026 source confirms the current feature set and pricing of Higgsfield's camera presets ("Cinema Studio" or the 50+ motion presets I know of from early 2025 but did not re-verify).
- No 2026 primary source was found for Pika's, Midjourney's or Krea's own video models or features. MiniMax Hailuo's 2026 model features were not checked beyond Runway's resale listing.
- I could not confirm whether any vendor's enterprise API quietly accepts depth or ControlNet-style inputs. Public product pages show none.
- Adobe Firefly 2026 camera-control details were not re-verified (the cited source is Feb 2025).
- Moonvalley's 2026 status is unverified, including a CB Insights claim of a June 2026 merger with Reka AI (single aggregator source, unconfirmed).

---

## Q2. Does any product let a user build or edit a 3D layout first and then render video? How do the major products handle multi-shot consistency and editing a single object?

### Takeaway
None of the major generators (Runway, Luma, Kling, Google, ByteDance, Alibaba, Adobe) has a "build the 3D layout, then render" workflow. They handle consistency with references and keyframes, and edits with video-to-video models (Aleph 2.0, Ray3 Modify, Kling 4.0 targeted edits). These keep "everything else" stable through learned behaviour, not geometry. Only small startups (Intangible, prori.ai) and Moonvalley's image-to-3D camera put a 3D layer first.

### Cited Findings
- **Multi-shot:**
  - Kling 3.0: customizable multi-shot, up to 6 cuts each with its own camera move — [The Decoder, Feb 2026](https://the-decoder.com/chinese-ai-video-model-kling-3-0-takes-another-step-toward-usable-creative-assets/); [Briefglance](https://briefglance.com/articles/kling-ai-30-arrives-puts-cinematic-control-in-everyones-hands)
  - Kling 4.0: keyframes for "multi-shot sequencing" and up to 15 references — [Kling blog, Sep 2026](https://kling.ai/blog/kling40-kling-visual-realism-creative-control-introducing-storytelling)
  - Aleph 2.0: handles multi-shot sequences — [Runway Aleph 2](https://runwayml.com/product/aleph-2)
- **Single-object or single-attribute editing:**
  - Aleph 2.0 adds, removes or swaps objects while keeping shadows and reflections — [Picsart](https://picsart.com/blog/runway-aleph-2-0-launch/)
  - Kling 4.0 targets edits to expressions, motion, camera, style and background — [Kling blog](https://kling.ai/blog/kling40-kling-visual-realism-creative-control-introducing-storytelling)
  - Luma Ray3.2 Reframe replaces the background while keeping the lighting — [Luma](https://lumalabs.ai/news/introducing-ray-3-2)
  - All of these are video-to-video regenerations, not deterministic re-renders.
- **3D first:**
  - Intangible: Build → Compose → Visualize — [Intangible](https://www.intangible.ai/blog/how-to-use-3d-scene-to-control-ai-video-generation)
  - prori.ai: browser 3D object and camera-path placement — [prori.ai](https://prori.ai/ai-video/scene3d)
  - **[2025]** Marey: 2D image → 3D environment with a mouse-driven camera trajectory — [TechCrunch, Jul 2025](https://techcrunch.com/2025/07/08/moonvalleys-ethical-ai-video-model-for-filmmakers-is-now-publicly-available)
- **Intangible's critique of the incumbents (promotional):** reference-image and prompt tools "reinterpret each frame", which causes drift and shifting camera geometry, and there is no persistent 3D scene across shots, so multi-shot continuity has to be rebuilt by hand — [Intangible](https://www.intangible.ai/blog/how-to-use-3d-scene-to-control-ai-video-generation)
- Runway is investing in world models (GWM-Worlds) as its route to spatial consistency — [SiliconANGLE, Feb 2026](https://siliconangle.com/2026/02/10/world-model-startup-runway-closes-315m-funding-round/)

### Inferences
- DE's "persistent 3D world across shots" and "cache by node hash, re-render only the changed shot" (spec Q8/Q9) are still unique among large vendors. Incumbents approximate them with references and edit models, which can still drift.
- The threat comes from two directions: (a) world-model products (Runway GWM, World Labs; covered by another researcher) that build the 3D layer inside the model, and (b) Intangible-style wrappers that already pair a 3D editor with commercial APIs, so they get frontier-model quality without training anything.

### Gaps
- No independent benchmark of how well Aleph 2.0, Kling 4.0 or Ray3.2 keep geometry stable when editing one object, or how consistent they are across shots.
- Intangible's pricing, traction and render fidelity (does it pass depth or only an image or wireframe?) are unknown.

---

## Q3. What does a 5-second clip cost at 720p/1080p (the market price ceiling)?

### Takeaway
As of Dec 2026 a 5 s clip costs from about $0.20 to $5. Budget API models (Veo 3.1 Lite, Wan 3.0 at 480p, Hailuo 3 Lite) cost about $0.20–$0.40. Mid-tier models (Omni Flash, Wan 3.0 1080p, Seedance, Kling 3.0) cost about $0.50–$1.30. Premium models (Gen-4.5 on low tiers, Aleph 2.0, Veo 3.1 Standard) cost about $1.40–$5. DE's single "render once" pass has to come in under this, and its real saving is the re-rolls it avoids.

### Cited Findings

**Runway subscription plans (Dec 2026):**

| Plan | Monthly price | Credits/month | Implied $/credit |
| --- | --- | --- | --- |
| Free | $0 | 125 one-time | — |
| Standard | $15 ($12 annual) | 625 | ≈$0.024 |
| Pro | $35 ($28 annual) | 2,250 | ≈$0.0156 |
| Max | $95 ($76 annual) | 9,500 | $0.010 |
| Team | $69/seat | 6,900/seat | — |
| Enterprise | Custom | Custom | — |

Source: [Runway pricing](https://runway.com/pricing). The page is inconsistent on Gen-4 Turbo: the plan blurbs assume 6 credits/s, the model table says 5.

**Runway credits per 5 s clip, and dollar cost (my calculation from the page):**

| Model | Credits per 5 s | Standard | Max |
| --- | --- | --- | --- |
| Gen-4.5 | 60 | ≈$1.44 | ≈$0.60 |
| Gen-4 Turbo | 25 | ≈$0.60 | ≈$0.25 |
| Aleph 2.0 | 140 | ≈$3.36 | ≈$1.40 |
| Veo 3.1 (with audio) | 200 | ≈$4.80 | ≈$2.00 |
| Kling 3.0 Pro | 85 | ≈$2.04 | ≈$0.85 |
| Kling 4.0 1080p | 118 | — | — |
| WAN 3.0 1080p | 100 | — | — |
| Seedance 2.6 1080p | 360 | — | — |
| Hailuo 3 Lite | 20 | — | — |

Source: [Runway pricing](https://runway.com/pricing)

**Direct API rates per second, with my 5 s calculation:**
- **Google Veo 3.1 Lite:** $0.05/s at 720p and $0.08/s at 1080p, so $0.25 and $0.40 per 5 s. Clips of 4, 6 or 8 s only — [Google blog](https://blog.google/innovation-and-ai/technology/ai/veo-3-1-lite/); [Decrypt](https://decrypt.co/363077/google-veo-3-1-lite-cuts-api-costs-half-openai-sora)
- **Google Veo 3.1 Standard and Fast:** Standard about $0.40/s at 720p, so about $2.00 per 5 s. Fast about $0.10–0.12/s. Sources vary — [Decrypt](https://decrypt.co/363077/google-veo-3-1-lite-cuts-api-costs-half-openai-sora); [Wavespeed](https://wavespeed.ai/blog/cost-and-billing/google-veo-3-pricing/)
- **Gemini Omni 1.1 Flash:** about $0.10/s at 720p (5,792 tokens/s), so about $0.50 per 5 s, and about $0.03/s at 360p — [Apidog](https://apidog.com/blog/gemini-omni-1-1-flash-pricing/)
- **Alibaba Wan 3.0:** $0.0425/s at 480p up to $0.17/s at 1080p, so $0.21–$0.85 per 5 s — [The Decoder](https://the-decoder.com/alibabas-wan3-0-generates-ai-videos-up-to-30-seconds-long-from-text-images-and-documents/)
- **ByteDance Seedance 2.0:** about ¥1, or $0.14/s, on Volcengine, so about $0.70 per 5 s — [TechNode, 5 Mar 2026](https://technode.com/2026/03/05/bytedances-seedance-2-0-video-model-costs-about-0-14-per-second/). Resellers charge from about $0.07/s (BytePlus, 480p) to $0.527/s (Hedra, 1080p), or about $2.64 per 5 s at 1080p. Reference video is billed on top — [Hedra](https://www.hedra.com/models/video/bytedance/seedance-20); [BytePlus](https://www.byteplus.com/en/topic/578667)
- **Adobe Firefly Video:** 20 credits/s at 540p, 50 at 720p and 100 at 1080p, so 250 credits (720p) or 500 credits (1080p) per 5 s. Firefly Standard includes 2,000 credits/month. Pro Plus includes 50,000 credits plus unlimited Firefly Video Model generation — [Digital Camera World](https://www.digitalcameraworld.com/uk/tech/artificial-intelligence/adobe-firefly-for-photographers-and-videomakers-plans-pricing-and-what-you-can-use-it-for); [Magic Hour guide](https://magichour.ai/blog/adobe-firefly-pricing)
- **Adobe price complaints:** users report undisclosed price rises, such as Veo 3.1 Fast inside Firefly going from 80 to 160 credits for the same workflow — [Adobe Community](https://community.adobe.com/questions-404/adobe-firefly-veo-3-1-fast-appears-to-have-doubled-from-80-to-160-credits-for-the-same-workflow-was-this-an-official-pricing-change-if-so-when-did-it-take-effect-where-was-it-announced-and-are-any-plans-settings-still-at-the-old-rate-1639347)
- **Kling 4.0:** official prices were not found. Kling launched it with a 10% discount and up to 40% off new tiers — [ctol.digital](https://ctol.digital/news/kling-4-0-launch-discount-hdr-coming-soon-kuaishou/). Runway resells it at about 23.5 credits/s — [Runway pricing](https://runway.com/pricing)

### Inferences
- The floor for a decent commercial 5 s 720p clip is about $0.20–$0.25 (Veo 3.1 Lite, Wan 3.0 at 480p/720p). Premium controllable editing (Aleph 2.0) costs about 5–15× that.
- DE probably cannot beat the cheapest APIs on raw cost per second. Its economic pitch has to be cost per approved shot: if pros re-roll 5–10× (see Q5; no hard data on re-roll counts was found), a deterministic single pass changes the comparison.
- Because the API price floor is so low, DE could also use commercial APIs as its render backend where they accept a first-frame or keyframe reference (Intangible already does this). Depth-conditioned open models would then be the premium "locked geometry" tier.

### Gaps
- Official Kling, Luma (Dream Machine and the Ray3.2 API), Higgsfield, Moonvalley, Pika and Midjourney 2026 subscription and per-second prices were not retrieved.
- Adobe's 2026 dollar price per Firefly plan was not confirmed in this session.

---

## Q4. What are the funding, valuation and revenue figures (2025–2026)?

### Takeaway
The category is heavily funded, and aggregators are winning on revenue. Higgsfield went from about $20M to about $700M run-rate in a year with a $5.4B valuation (Aug 2026). Kling is at about $500M ARR (Mar 2026). Runway is valued at $5.3B with about $860M raised. Luma has about $4B with a $900M Series C. Meanwhile OpenAI left video entirely (Mar 2026), which shows how expensive frontier video is.

### Cited Findings
- **Runway:**
  - $315M Series E (Feb 2026), led by General Atlantic, with Nvidia and AMD Ventures, at a **$5.3B** valuation — [TechCrunch, 10 Feb 2026](https://techcrunch.com/2026/02/10/ai-video-startup-runway-raises-315m-at-5-3b-valuation-eyes-more-capable-world-models/); [Runway](https://runwayml.com/news/runway-series-e-funding)
  - About $860M raised in total, 155 employees, +$40M ARR added in Q2 2026. Deals with Lionsgate and AMC Networks — [TechCrunch, 15 May 2026](https://techcrunch.com/2026/05/15/runway-started-by-helping-filmmakers-now-it-wants-to-beat-google-at-ai/)
  - Sacra estimates about $200M ARR in Aug 2026 (unverified estimate) — [Sacra](https://www.sacra.com/c/runway)
- **Luma AI:** $900M Series C (Nov 2025), led by HUMAIN (Saudi PIF) with AMD and a16z, at about $4B — [SiliconANGLE, 19 Nov 2025](https://siliconangle.com/2025/11/19/multimodal-ai-developer-luma-ai-raises-900m-funding/); [Luma](https://lumalabs.ai/news/series-c); [eMarketer](https://www.emarketer.com/content/marketers--shift-ai-video-powers-luma-s--4-billion-valuation)
- **Kling (Kuaishou unit):** about RMB 650M revenue in Q1 2026 (+300% year on year) and about $500M ARR in Mar 2026, up from about $240M at the end of 2025 — [Sacra](https://sacra.com/c/kling); [Briefglance](https://briefglance.com/articles/kling-ai-30-arrives-puts-cinematic-control-in-everyones-hands)
- **Higgsfield:**
  - $80M at $1.3B (Jan 2026) — [The Star/Reuters](https://www.thestar.com.my/tech/tech-news/2026/01/15/ai-video-startup-higgsfield-hits-13-billion-valuation-with-latest-funding)
  - $400M Series B at **$5.4B** (17 Aug 2026), led by DST Global — [TNW](https://thenextweb.com/news/higgsfield-series-b-400m-5-4bn-valuation-700m-revenue); [SiliconANGLE](https://siliconangle.com/2026/08/17/higgsfield-raises-400m-at-5-4-billion-valuation/)
  - About $700M run-rate (from about $20M a year earlier), 30M+ users, "390 of the Fortune 500", most revenue now from businesses — [TNW](https://thenextweb.com/news/higgsfield-series-b-400m-5-4bn-valuation-700m-revenue)
  - Sacra estimates $1.35B ARR in Oct 2026 (single-source estimate) — [Sacra](https://sacra.com/c/higgsfield/)
- **Moonvalley:** **[2025]** $84M (Jul 2025), led by General Catalyst with CAA, Comcast Ventures and CoreWeave. About $154M in total — [BusinessWire](https://www.businesswire.com/news/home/20250714518340/en/Moonvalley-Raises-Additional-$84-Million-to-Scale-Ambitious-Vision-for-Licensed-AI-Video-Model); [TheWrap](https://www.thewrap.com/moonvalley-ai-funding-caa-comcast-ventures/). Caplight lists $207M in total (unexplained) — [Caplight](https://www.caplight.com/company/moonvalley)
- **OpenAI Sora:** discontinued 24 Mar 2026, and Disney's $1B investment was cancelled — [PetaPixel](https://petapixel.com/2026/03/24/openai-kills-sora-and-loses-disneys-1b-investment/)
- **Intangible:** $4M seed (self-reported) — [Intangible](https://www.intangible.ai/blog/how-to-use-3d-scene-to-control-ai-video-generation)
- **Context:** World Labs reportedly sought up to $500M at $5B, and AMI Labs raised a $1.03B seed (Mar 2026) for world models — [Crunchbase News](https://news.crunchbase.com/?p=93107); [SiliconANGLE](https://siliconangle.com/2026/02/10/world-model-startup-runway-closes-315m-funding-round/)

### Inferences
- Higgsfield shows that a workflow and UX layer over other companies' models can out-earn model makers. That supports DE's model-agnostic "director layer" positioning. It also shows the layer is crowded and depends on model suppliers.
- The Sora shutdown and the compute-reservation costs flagged by Higgsfield and Runway show the cost of serving video at scale. DE's "render once" pitch directly answers that cost pressure.

### Gaps
- No 2026 revenue figures for Luma, Pika, Moonvalley, MiniMax/Hailuo or ByteDance Seedance.
- I could not reconcile Runway's ARR: Sacra's about $200M versus TechCrunch's "+$40M in Q2" with no base given.

---

## Q5. What do professional users complain about?

### Takeaway
The main complaints are consistency across shots and clips, imprecise camera control, morphing and flicker in photorealistic footage, and credit burn from discarded takes and opaque price changes. A 34-filmmaker study names camera control and cross-clip consistency explicitly. I found no hard survey numbers on re-roll counts.

### Cited Findings
- A study of 34 AI filmmakers found recurring trouble with camera control and keeping consistency across clips (Map2Video, academic, UIST '26) — [arXiv 2512.17883](https://arxiv.org/pdf/2512.17883)
- Filmmakers often pick "cartoonish" styles because flicker and morphing are less jarring there than in photorealistic content (survey of MIT AI Film Hack participants) — [arXiv 2504.08296](https://arxiv.org/html/2504.08296v1)
- A Dec 2026 report says feature-length AI films still struggle to keep character faces consistent across scenes and need manual cleanup. One filmmaker said AI gets a project "80 to 85 percent" of the way — [DigestAI](https://digestai.news/story/ai-feature-films-struggle-with-character-consistency-report-says)
- In the Vibedex survey of 11 award-winning AI filmmakers (Jun 2026), the panel named long-form consistency as a key limitation — [Vibedex](https://vibedex.ai/blog/the-ai-filmmaking-report)
- Magnific's platform data (Oct 2026): film, VFX, animation and post-production users consumed 2.8× more AI credits per person than other users — [PR Newswire, Magnific "Hollywood and AI in 2026"](https://www.prnewswire.co.uk/news-releases/magnific-releases-inaugural-hollywood-and-ai-in-2026-report-revealing-how-film-professionals-are-driving-the-next-wave-of-ai-video-creation-302963276.html)
- Credit-burn anecdotes relayed from Reddit (secondhand): a 15 s Runway clip used 70% of a user's credits; an agent spent 9,000 credits without asking; prompts were refused with no explanation — [DEV Community, "The AI Video Squeeze"](https://dev.to/theaidownside/the-ai-video-squeeze-credit-traps-silent-refusals-and-disposable-tools-3oh3)
- A studio case study (2026) tracked the credits each discarded take added to an approved shot. Regenerating start frames redrew faces and wasted 403 credits. Repairing a shot with a short insert, instead of re-rolling it, saved 156 credits — [Everypixel Journal](https://journal.everypixel.com/where-does-your-ai-video-workflow-break)
- Adobe users complain that Firefly video credit costs are too high and that prices change without notice (e.g., Veo 3.1 Fast going from 80 to 160 credits) — [Adobe Community idea thread](https://community.adobe.com/feature-requests-405/idea-reassessing-generative-credit-costs-for-firefly-video-to-drive-adoption-1623057); [Adobe Community](https://community.adobe.com/questions-404/adobe-firefly-veo-3-1-fast-appears-to-have-doubled-from-80-to-160-credits-for-the-same-workflow-was-this-an-official-pricing-change-if-so-when-did-it-take-effect-where-was-it-announced-and-are-any-plans-settings-still-at-the-old-rate-1639347)
- Some vendors' pricing documentation is confusing; for example, a Veo 3.1 Lite listing showed $0.05 but users say it cost 8× more — [Google AI dev forum](https://discuss.ai.google.dev/t/veo-3-1-lite-pricing-shows-0-05-per-video-but-actually-costs-8-times-more/143844)

### Inferences
- These complaints line up with DE's pitch: deterministic camera, a persistent world for multi-shot continuity, and cheap iteration before the expensive pass. "Cost per approved shot" is the metric to market and to measure.
- Face and character identity is a top complaint that DE's depth and geometry conditioning does **not** solve. DE will still need reference or identity conditioning (I2V anchors or LoRAs) to meet that need.

### Gaps
- No primary Reddit, r/filmmakers or agency survey with numbers on re-roll counts or the share of the budget lost to discarded takes. Most Reddit material was secondhand.
- No game-studio-specific feedback was found.

---

## Q6. Conclusion: where does a real gap remain for Director Engine?

### Takeaway
As of Dec 2026 a real but narrowing gap remains. No major vendor offers an **editable, persistent 3D scene graph with numeric camera keyframes that drives video through geometry passes (depth, normal, edges)**, plus a deterministic camera and re-rendering of only the changed nodes. The gap is not empty: Intangible is shipping nearly the same product on commercial APIs; Marey, Aleph 2.0 and Kling 4.0 erode the "no camera control or editing" story; and Runway is working on world models.

### Cited Findings
- None of the major vendor product pages document depth, normal or 3D-scene input: Runway [pricing/Aleph](https://runway.com/pricing), Luma [Ray3.2](https://lumalabs.ai/news/introducing-ray-3-2), Kling [4.0](https://kling.ai/blog/kling40-kling-visual-realism-creative-control-introducing-storytelling), Wan [3.0](https://the-decoder.com/alibabas-wan3-0-generates-ai-videos-up-to-30-seconds-long-from-text-images-and-documents/)
- Intangible already offers a browser 3D scene, per-shot camera keyframes, rendering through Kling, Luma or Seedance, and an MCP agent interface — [Intangible](https://www.intangible.ai/blog/how-to-use-3d-scene-to-control-ai-video-generation)
- **[2025]** Marey offers 3D-aware camera trajectories from images — [TechCrunch](https://techcrunch.com/2025/07/08/moonvalleys-ethical-ai-video-model-for-filmmakers-is-now-publicly-available)
- Wan 3.0 weights are closed, so frontier open video models may stall at Wan 2.2-class — [TNW](https://thenextweb.com/news/alibaba-wan3-video-model-after-share-sale)

### Inferences
- **Where DE can still be different:**
  1. True geometry conditioning (depth and normal passes), not just keyframe images or wireframe captures, for "camera lock" accuracy. Publish a measurable Camera Lock Score against Kling, Luma and Aleph.
  2. A JSON scene graph as source of truth, with chat-to-edit diffs and node-hash caching. No incumbent offers deterministic partial re-renders.
  3. A persistent world across shots, which is exactly what pros complain about.
  4. A `.glb` export and a pipeline into Blender or Unreal for game studios and previs teams.
  5. Model-agnostic rendering: offer commercial APIs (Veo Lite, Kling, Seedance) as cheap backends for looks plus open depth-conditioned models for "locked" renders, as Higgsfield and Intangible show aggregators can work.
- **Main competitive risks:**
  - Intangible (same thesis, already in market)
  - Runway or Luma adding depth or 3D-scene conditioning to their APIs (technically easy for them)
  - world models that make blockouts unnecessary
  - the open-weights supply risk after Wan 3.0
- **Market-price ceiling:** commercial 5 s clips run about $0.25–$5, so DE must keep its single-render cost at or below about $0.50–$1 per 5 s for 720p–1080p to compete on price, and must win on cost per *approved* shot.

### Gaps
- Not verified: whether Intangible passes true depth or normal conditioning, what it charges, and how many users it has. These are decisive for judging how differentiated DE is.
- No hands-on comparison of camera-path accuracy between Marey, Kling 4.0, Ray3.2 and Aleph 2.0. A benchmark would turn the "deterministic camera" claim into evidence.
