"""System-prompt profiles for training samples.

  full     the production prompts (app.llm.prompting: planner-v2 / editor-v2, ≈ 8.3 KB / 3.7 KB rendered)
  compact  short rule summaries (backend/app/llm/prompts/*_compact.md, ≈ 1.8 KB / 1.6 KB rendered). The rules are
           the same, without the category table and examples: a fine-tuned model learns those from data.
           This cuts about 1.7k tokens from every plan sample and 0.5k from every edit sample.

An adapter must be served with the SAME system prompt it was trained with. The dataset manifest
records the profile and prompt hashes. The registry entry carries them too (`system_profile`,
`system_prompt_hashes`), so the serving side can check before promotion. Serve a compact-trained
adapter with `DE_LLM_PROMPT_PROFILE=compact`: the app and this module render the same template files.
"""

from __future__ import annotations

from typing import Literal

from app.llm.prompting import (
    editor_prompt_version,
    editor_system_prompt,
    planner_prompt_version,
    planner_system_prompt,
)

Profile = Literal["compact", "full"]
PROFILES: tuple[str, ...] = ("compact", "full")
# The compact templates live with the app (backend/app/llm/prompts/*_compact.md) so that serving
# (DE_LLM_PROMPT_PROFILE=compact) and training use byte-identical system prompts.


def system_prompts(profile: str) -> dict[str, str]:
    """{"plan": system prompt, "edit": system prompt} for a profile."""
    if profile not in PROFILES:
        raise ValueError(f"unknown system profile {profile!r}; choose from {PROFILES}")
    return {"plan": planner_system_prompt(profile), "edit": editor_system_prompt(profile)}


def prompt_versions(profile: str) -> dict[str, str]:
    return {"plan": planner_prompt_version(profile), "edit": editor_prompt_version(profile)}
