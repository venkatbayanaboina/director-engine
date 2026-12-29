# training/: own models (P7)

> **NOT YET RUN.** None of the training or serving code here has run on a GPU. It runs only on rented
> GPUs, and only after the user approves a budget. Every cost below is an **estimate**: the arithmetic is shown, and the real numbers
> get measured on the first run. Nothing here downloads models on the dev Mac.

| file | what it does | local status |
|---|---|---|
| `dataset_gen.py` (+ `procedural.py`, `verbalize.py`, `edits.py`, `dedupe.py`, `vocab.py`) | synthetic SFT data (FR-MDL-02) | **ran**: v2 = 17,836 pairs (26.6% of plan rows are multi-shot, plus shot edits), see `data_card.md` |
| `profiles.py` + `prompts/*_compact.md` | system-prompt profiles for samples: `compact` (SFT default) or `full` | used by v2 |
| `shotchecks.py` | per-shot edit checks (count, fields, focal, order, untouched) | used by edits and the reward |
| `teacher.py` | optional open-teacher paraphrase hook (OpenAI-compatible) with a closed-API guard | disabled by default |
| `models.py` | base-model and teacher license allowlist | used by every trainer |
| `reward.py` | deterministic validator reward: schema, spatial, recall, framing, env / edit checks | ran on held-out: 1.0 / 1.0 |
| `train_qlora.py` + `configs/scene_director_qwen3_8b.yaml` | QLoRA SFT of Qwen3-8B | `--dry-run` only |
| `registry.py` + `registry.json` | model versions: data hash, config hash, eval report, status | empty registry |
| `adherence_lora/make_pairs.py` (+ `render_target_bpy.py`) | (depth/edge/seg pass, textured target) pairs, rendered with real Blender | ran: 3 scenes × 9 frames |
| `adherence_lora/train_wan_lora.py` | Wan VACE depth-conditioned LoRA, ΔCLS measurement | `--dry-run` only |
| `../backend/gpu/train_app.py` | Modal app: train functions + vLLM OpenAI-compatible server | never run |
| `../eval/model_compare.py` | runs EV-1/EV-2 for two providers and writes a comparison report (FR-MDL-03) | ran mock vs mock |

## Runbook (after budget approval)
1. `python training/dataset_gen.py --n-scenes 3000 --edits-per-scene 3 --seed 0 --out training/data/v2`
   The defaults are `--multi-shot-frac 0.25 --system-profile compact`.
2. `python training/train_qlora.py --config training/configs/scene_director_qwen3_8b.yaml --dry-run`
   checks the config and data and prints the plan and cost. Pin `base_revision` first.
3. `modal volume put director-engine-train-data training/data/v2 /v2`, then
   `modal run backend/gpu/train_app.py::train_scene_director`
4. `modal deploy backend/gpu/train_app.py` (the `serve` function), then set
   `DE_LLM_PROVIDER=openai_compatible DE_LLM_BASE_URL=https://…modal.run/v1 DE_LLM_MODEL=scene-director`
5. `python eval/model_compare.py --a <MVP provider> --b openai_compatible --prices prices.json`
   writes the report. Compare against `docs/10` thresholds.
6. `python training/registry.py register …`, then `promote … --to candidate --eval-report <report>`.
   Promote to `production` only when FR-MDL-03 holds.
7. Adherence LoRA: `make_pairs.py --n-scenes 500 --frames 49 --resolution 832x480` (about 1–2 GPU-free
   CPU hours on a workstation), upload, `train_adherence_lora`, then render EV-3 twice and run `train_wan_lora.py --delta-cls`.

## Cost estimates (labelled estimates)
Prices: Modal H100 **$0.001097–$0.00119 / s** (≈ $3.95–4.28 / h), Modal L40S **$0.000542 / s** (≈ $1.95 / h).

**Scene-Director QLoRA SFT (Qwen3-8B, 1×H100, NF4, r=32, seq 4096, packing)**
- Dataset v2 with the **compact** system profile has 22.21 M tokens per epoch (data card). The planner system prompt is 1,724 characters
  instead of 8,780, and the editor prompt is 1,557 instead of 3,709. That saves about 1,960 tokens per plan row and 598 per edit row.
  3 epochs = **66.6 M tokens**.
- assumed throughput 2,500–4,500 tokens/s. This is an assumption for 8B QLoRA with gradient checkpointing; measure on the first 100 steps.
- time: 66.6 M / 4,500 = 14,806 s (**4.1 h**) up to 66.6 M / 2,500 = 26,651 s (**7.4 h**)
- cost: 14,806 s × $0.001097 = **$16.2** up to 26,651 s × $0.00119 = **$31.7**
- with ×1.15 overhead (image build, weight download, eval, checkpoints): **$19–36**. `--dry-run` prints this range.
- For comparison, the same v2 data with the **full** production prompts is 44.1 M tokens/epoch, 132.4 M for 3 epochs: $32–63, or $37–72 with overhead.
  v1 (full prompts, single-shot) was $36–71. The compact profile about halves the SFT bill.
- Ways to cut it further: 1 epoch first (about $6–12), or bf16 LoRA without 4-bit, which is faster on 80 GB and is a config switch.

**Adherence LoRA (Wan 2.1/2.2 VACE 14B, 1×H100, 480p, 49 frames)**
- 1,500 steps × 4 grad-accum = 6,000 micro-steps × 6–12 s (assumed) = 36,000–72,000 s (**10–20 h**)
- cost: 36,000 × $0.001097 = **$39.5** up to 72,000 × $0.00119 = **$85.7**
- 20 EV-3 renders × 2 variants for the ΔCLS measurement: about 40 × 3 min = 2 h H100 ≈ **$8–9**

**Serving the Scene-Director (vLLM on L40S, scales to zero)**
- $1.95 per warm hour. With `scaledown_window=300`, it bills about 5 min after the last call plus a cold start.
  Per-call cost for the report: wall seconds × $0.000542 / concurrency (8). For a 6 s planner call that is ≈ **$0.0004**.
- Eval run (EV-1 + EV-2, about 300 LLM calls): under $1.

**Total first iteration (SFT on v2 compact + eval + one LoRA run + ΔCLS): about $70–135.**

## Notes and decisions
- **System-prompt profile.** v2 samples use the compact system prompts (`training/profiles.py`).
  An adapter must be served with the prompt it was trained on. The dataset manifest, the trainer config
  (`data.system_profile`, checked by `--dry-run`) and the registry entry (`system_profile` and
  `system_prompt_hashes`, copied from the manifest by `registry.py register`) all record it.
  Serve and evaluate a compact-trained adapter with `DE_LLM_PROMPT_PROFILE=compact` (set in `.env`):
  the app then renders the same `backend/app/llm/prompts/*_compact.md` templates the dataset used, and logs
  the prompt version as `planner-v2+compact-1` / `editor-v2+compact-1`.
- Qwen3 thinking: training uses `enable_thinking=False`, and the trainer checks that the template matches.
  Serving passes `--default-chat-template-kwargs '{"enable_thinking": false}'` (TODO-verify on the pinned vLLM),
  because `app/llm/providers/openai.py` does not send `chat_template_kwargs`.
- Structured output stays on when serving, using vLLM `response_format: json_schema`, which the `openai_compatible` provider already sends.
  The SFT model should rarely need it.
- RL after SFT (research report): rejection sampling with `reward.best_of`, then DPO pairs from
  `reward.preference_pair`, then optionally GRPO with `reward.trl_reward`. The binary, program-verified reward is
  `reward.total == 1.0`.
- License gate: `models.check_base_model` runs in the config validator, the trainer and the registry.
  Blocked: Qwen2.5-3B/72B, Llama, NC models, and closed models, including as teachers (CMP-03).
