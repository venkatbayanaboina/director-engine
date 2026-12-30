"""API server settings (environment variables and the repo-root `.env`).

No secrets live here: LLM API keys are read by `app.llm.settings` (as `SecretStr`) and Modal tokens by
Modal itself (NFR-SEC-01). This module only passes provider/executor *names* through.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


def repo_path(p: Path) -> Path:
    """Relative paths in settings / .env are relative to the repo root, not the process cwd: `make dev`
    runs uvicorn from backend/, so `DE_WORKSPACE=workspace` would otherwise become backend/workspace."""
    p = Path(p).expanduser()
    return p if p.is_absolute() else REPO_ROOT / p


DEFAULT_CORS = "http://localhost:5173,http://127.0.0.1:5173"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    workspace: Path = Field(default=REPO_ROOT / "workspace", validation_alias=AliasChoices("DE_WORKSPACE"))
    cors_origins_raw: str = Field(default=DEFAULT_CORS, validation_alias=AliasChoices("DE_CORS_ORIGINS"))
    llm_provider: str = Field(default="mock", validation_alias=AliasChoices("DE_LLM_PROVIDER"))
    video_executor: str = Field(default="fake", validation_alias=AliasChoices("DE_VIDEO_EXECUTOR"))
    # Base model for the "wan22_vace" backend: "wan21" (Wan2.1-VACE-14B-diffusers + the 4-step
    # lightx2v LoRA; the weights on the Modal volume, checked 2026-12-30) or "wan22" (VACE-Fun A14B,
    # needs a conversion step and weights that are not downloaded).
    wan_base: Literal["wan22", "wan21"] = Field(default="wan21", validation_alias=AliasChoices("DE_WAN_BASE"))
    # Shot prompts for the video model: "llm" (vp-2, written by the LLM provider once per lock and
    # shot, cached) or "template" (vp-1, deterministic). "llm" falls back to the template on errors
    # and when the provider is "mock".
    shot_prompts: Literal["llm", "template"] = Field(
        default="llm", validation_alias=AliasChoices("DE_SHOT_PROMPTS")
    )
    blender_bin: str | None = Field(default=None, validation_alias=AliasChoices("DE_BLENDER_BIN"))
    web_dist: Path = Field(
        default=REPO_ROOT / "frontend" / "dist", validation_alias=AliasChoices("DE_WEB_DIST")
    )
    log_level: str = Field(default="INFO", validation_alias=AliasChoices("DE_LOG_LEVEL"))
    log_json: bool = Field(default=True, validation_alias=AliasChoices("DE_LOG_JSON"))
    max_blender_jobs: int = Field(default=1, ge=1, le=4, validation_alias=AliasChoices("DE_MAX_BLENDER_JOBS"))
    max_jobs: int = Field(default=2, ge=1, le=16, validation_alias=AliasChoices("DE_MAX_JOBS"))

    @field_validator("workspace", "web_dist", mode="after")
    @classmethod
    def _repo_relative(cls, v: Path) -> Path:
        return repo_path(v)

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.cors_origins_raw.split(",") if o.strip()]

    @property
    def workspace_dir(self) -> Path:
        return Path(self.workspace).expanduser().resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
