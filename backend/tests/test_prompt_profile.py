"""DE_LLM_PROMPT_PROFILE selects full or compact system prompts, shared with training/ (P7)."""

from __future__ import annotations

import pytest

from app.llm import prompting


def test_profiles_render_and_version() -> None:
    full = prompting.planner_system_prompt("full")
    compact = prompting.planner_system_prompt("compact")
    assert "{{" not in full and "{{" not in compact
    assert len(compact) < len(full) / 2
    assert "{{" not in prompting.editor_system_prompt("compact")
    assert prompting.planner_prompt_version("full") == prompting.PLANNER_PROMPT_VERSION
    assert prompting.editor_prompt_version("compact").endswith("+compact-1")


def test_profile_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DE_LLM_PROMPT_PROFILE", "compact")
    assert prompting.planner_system_prompt() == prompting.planner_system_prompt("compact")
    monkeypatch.setenv("DE_LLM_PROMPT_PROFILE", "bogus")
    with pytest.raises(ValueError):
        prompting.planner_system_prompt()
