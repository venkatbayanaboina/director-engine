# Data card: Scene-Director SFT dataset `v2` (FR-MDL-02, task 7.1)

**Status:** v2 was generated locally on 2026-12-29 and is the SFT default (`configs/scene_director_qwen3_8b.yaml`).
Nothing has been trained on it yet (training is NOT YET RUN). Both `training/data/v2/` and v1 (kept, see the end of this card)
are git-ignored. Generation is deterministic for a given seed and `--created-at`:

```
.venv/bin/python training/dataset_gen.py --n-scenes 3000 --edits-per-scene 3 --seed 0 \
    --out training/data/v2 --created-at 2026-12-29T00:00:00Z      # --multi-shot-frac 0.25 --system-profile compact
```

Data hash: `sha256:c3c7c6eba09806eafc2a04b05f32e748bbbcf35f2cb8654976c92c9eca7b4e19`. This is the `training_data_hash` for the registry.

## What it is
The data is chat-format JSONL. Each row has `messages` (system, user, assistant) and `meta`.
- The user messages are byte-identical to the app's wrappers (`app.llm.prompting`).
- The system message is the **compact profile** (`training/profiles.py`, `planner-v2+compact-1` / `editor-v2+compact-1`).
  These are 1,724 and 1,557 characters, against 8,780 and 3,709 for the production prompts. The rules are the same; the category table and examples are left out.
  **An adapter trained on v2 must be served with the same compact prompt.** The registry entry records the profile and the prompt hashes.
- **plan** rows map a prompt to a `SceneGraph`, in LLM-output form using the planner-v2 shot format.
  **26.6% of plan samples are multi-shot sequences**: 2,435 of 9,166. By shot count: 2 shots 738, 3 shots 898, 4 shots 508, 5 shots 172, 6 shots 119.
  Their durations are all the default 5 s (1,098), a stated total split evenly (815), or stated per shot (522).
  The shot kinds are wide/establishing (24 mm), close-up (70 mm, or a stated 85 mm), orbit (with degrees), and camera moves.
  Focus targets vary over the subject and unambiguous key objects.
  Example prompt: *"…, a sequence of three shots: first pull back from the pickup truck, then dolly in on the pickup truck, finally a close-up on the fence, camera still"*.
- **edit** rows map a scene summary plus an instruction to `ChatEditResult` ops. Negatives (`ops: []`) cover locked and missing objects. The editor-v2 shot edits are new in v2:
  shot_add 357, shot_rename 143, shot_remove 109, shot_reorder 107, shot_preset 102, shot_duration 80, shot_focus 58. That is 956 rows, 11.0% of edits.
  2,286 edit rows are on multi-shot scenes. Each shot edit is checked per shot (`training/shotchecks.py`) for:
  - shot count
  - field values of the shot it targets
  - focal length
  - timeline order
  - all other shots unchanged.

| split | samples | plan | edit | edit negatives | ≈ tokens (chars/3.6) | mean tokens / sample | mean assistant tokens |
|---|---|---|---|---|---|---|---|
| train | 16,893 | 8,682 | 8,211 | 427 | **22.21 M** | 1,315 | 349 |
| held-out | 943 | 484 | 459 | 22 | 1.23 M | 1,305 | 343 |
| **total** | **17,836** | | | | | | |

The same data with the full production prompts would be about 44.1 M train tokens: +1,960 tokens per plan row and +598 per edit row.
Disk is 6.3 MB gzip. The build took 27.7 s wall with 4 workers and about 275 MB peak RSS on the 8 GB Mac.

## How it is made (`meta.provenance` on every row)
1. **Procedural scene** (`procgen-2`). Seeds are unchanged from v1, so a scene index has the same world in v1 and v2.
   A fixed 25% of scene indexes, chosen by hash, are sequences; their shot plan comes from a separate RNG stream.
   Each scene goes through the real validator (≤ 4 fixes). The target must pass `check_spatial` **before fixing**, need 0 fixes,
   and frame the focus target in **every shot** (eval framing check). 3,000 scenes were accepted.
   Rejections: 158 target needed fixes, 141 failed the pre-fix spatial check, 100 framing, 45 needed too many fixes, 8 had no place for the subject.
   Sequences are rejected more often: about 75% are accepted, against about 92% of single shots.
2. **Prompts** (`prompts-2`): 2–4 per scene. Styles: terse 1,871, casual 1,824, long 1,796, sentence 1,782, director 1,763.
   There are also 50 prompts that use the camera-preset tag (single-shot only) and 80 prompt-injection prompts.
   Every prompt names each key object with its count, plus the non-default time, weather and look. Sequence prompts name each shot's move, focus,
   and any lens or duration that the shot kind does not imply.
3. **Edits** (`edits-2`): 28 kinds. Each goes through `ChatEditResult` → `apply_patch` → `validate_scene(previous=)` →
   `check_spatial` → EV-2-style and per-shot checks → an untouched-node check.
4. The **teacher hook** is disabled, so all rows are `procedural`.

## Split and leakage controls
- The held-out set is 5%, split by scene, and held-out prompts may not near-duplicate train prompts (similarity ≥ 0.9 is dropped).
- **EV-1, EV-2 and EV-5 never overlap with the data.** I normalised the text and dropped any sample with ≥ 0.8 word/3-gram similarity to an eval item.
  Drops: EV-1 0, EV-5 (multi-shot identity prompts) 0, **EV-2 330** (short instructions such as "make it night").
  Exact duplicates in train: 0.
- Quality check: `python training/reward.py training/data/v2/heldout.jsonl.gz` gives **plan 1.0, edit 1.0**.
  The reward now also scores the requested shot count and the per-shot checks.

## License and compliance
The data is entirely procedurally generated by project code. It contains no third-party content and no closed-API outputs (CMP-03).

## Known limits
- Objects are primitives from a fixed vocabulary, and the language comes from templates. The teacher paraphrase hook is the way to add more varied wording.
- Token counts are chars/3.6. They need to be measured with the Qwen3 tokenizer on the GPU worker.
- Generic single-shot edits such as "make the shot shorter" apply to the first shot on sequences, following the editor-v2 rule.

## v1 (kept, superseded)
v1 is in `training/data/v1`, hash `sha256:cfcb4f29…`. It has 17,814 pairs (train 16,914, held-out 900) and 18.9 MB gzip.
It was built with the previous generator (`procgen-1`), is single-shot only, uses the **full** production prompts, and has 43.09 M train tokens.
