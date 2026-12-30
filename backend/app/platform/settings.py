"""Platform settings (env vars / repo `.env`). Separate from `app.settings` so the P1–P7 server
settings stay untouched. Secrets are `SecretStr` and never logged (NFR-SEC-01).

Local-dev defaults: auth OFF (`DE_AUTH_ENABLED=false`), so the single-user app behaves exactly as
before; rate limits and signed media URLs follow the auth flag unless set explicitly.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.settings import REPO_ROOT, repo_path

POLICY_PATH = Path(__file__).with_name("policy_v1.json")


def _env(name: str) -> AliasChoices:
    return AliasChoices(name)


class PlatformSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    # ---- accounts / auth (FR-PLT-02, NFR-SEC-05)
    auth_enabled: bool = Field(default=False, validation_alias=_env("DE_AUTH_ENABLED"))
    signup_enabled: bool = Field(default=True, validation_alias=_env("DE_SIGNUP_ENABLED"))
    session_ttl_s: int = Field(default=14 * 86400, ge=60, validation_alias=_env("DE_SESSION_TTL_S"))
    admin_emails_raw: str = Field(default="", validation_alias=_env("DE_ADMIN_EMAILS"))
    oauth_providers_raw: str = Field(default="", validation_alias=_env("DE_OAUTH_PROVIDERS"))

    # ---- rate limits / quotas / idempotency (FR-PLT-03/05)
    rate_limit_enabled_raw: bool | None = Field(default=None, validation_alias=_env("DE_RATE_LIMIT_ENABLED"))
    rate_limit_backend: str = Field(default="memory", validation_alias=_env("DE_RATE_LIMIT_BACKEND"))
    redis_url: SecretStr | None = Field(default=None, validation_alias=_env("DE_REDIS_URL"))
    anon_rate_per_s: float = Field(default=5.0, gt=0, validation_alias=_env("DE_ANON_RATE_PER_S"))
    anon_burst: int = Field(default=30, ge=1, validation_alias=_env("DE_ANON_BURST"))
    quotas_enabled_raw: bool | None = Field(default=None, validation_alias=_env("DE_QUOTAS_ENABLED"))
    idempotency_ttl_s: int = Field(default=86400, ge=60, validation_alias=_env("DE_IDEMPOTENCY_TTL_S"))

    # ---- billing (FR-PLT-04)
    billing_provider: str = Field(default="dev", validation_alias=_env("DE_BILLING_PROVIDER"))
    billing_webhook_secret: SecretStr | None = Field(
        default=None, validation_alias=_env("DE_BILLING_WEBHOOK_SECRET")
    )
    stripe_secret_key: SecretStr | None = Field(default=None, validation_alias=_env("DE_STRIPE_SECRET_KEY"))

    # ---- moderation (FR-PLT-07)
    moderation_enabled: bool = Field(default=True, validation_alias=_env("DE_MODERATION_ENABLED"))
    moderation_policy_path: Path = Field(default=POLICY_PATH, validation_alias=_env("DE_MODERATION_POLICY"))

    # ---- provenance (FR-PLT-06, CMP-04)
    provenance_enabled: bool = Field(default=True, validation_alias=_env("DE_PROVENANCE_ENABLED"))
    watermark_issuer: str = Field(default="director-engine", validation_alias=_env("DE_WATERMARK_ISSUER"))
    watermark_key: SecretStr = Field(
        default=SecretStr("director-engine-wm-v1"), validation_alias=_env("DE_WATERMARK_KEY")
    )
    c2pa_keys_dir: Path | None = Field(default=None, validation_alias=_env("DE_C2PA_KEYS_DIR"))
    c2pa_cert_path: Path | None = Field(default=None, validation_alias=_env("DE_C2PA_CERT"))
    c2pa_key_path: Path | None = Field(default=None, validation_alias=_env("DE_C2PA_KEY"))

    @field_validator(
        "moderation_policy_path", "c2pa_keys_dir", "c2pa_cert_path", "c2pa_key_path", mode="after"
    )
    @classmethod
    def _repo_relative(cls, v: Path | None) -> Path | None:
        return None if v is None else repo_path(v)

    c2pa_tsa_url: str | None = Field(default=None, validation_alias=_env("DE_C2PA_TSA_URL"))

    # ---- signed media URLs (NFR-SEC-05)
    signed_urls_enabled_raw: bool | None = Field(default=None, validation_alias=_env("DE_SIGNED_URLS"))
    signed_url_secret: SecretStr | None = Field(default=None, validation_alias=_env("DE_SIGNED_URL_SECRET"))
    signed_url_ttl_s: int = Field(default=3600, ge=60, validation_alias=_env("DE_SIGNED_URL_TTL_S"))

    # ---- observability (FR-PLT-08/09)
    metrics_enabled: bool = Field(default=True, validation_alias=_env("DE_METRICS_ENABLED"))
    tracing: str = Field(default="none", validation_alias=_env("DE_TRACING"))  # none | log | otel (PENDING)

    # ---- closed-API look tier (FR-VID-14)
    feature_closed_api_tier: bool = Field(default=False, validation_alias=_env("DE_FEATURE_CLOSED_API_TIER"))

    @property
    def admin_emails(self) -> set[str]:
        return {e.strip().lower() for e in self.admin_emails_raw.split(",") if e.strip()}

    @property
    def oauth_providers(self) -> list[str]:
        return [p.strip().lower() for p in self.oauth_providers_raw.split(",") if p.strip()]

    @property
    def rate_limit_enabled(self) -> bool:
        return self.auth_enabled if self.rate_limit_enabled_raw is None else self.rate_limit_enabled_raw

    @property
    def quotas_enabled(self) -> bool:
        return self.auth_enabled if self.quotas_enabled_raw is None else self.quotas_enabled_raw

    @property
    def signed_urls_enabled(self) -> bool:
        return self.auth_enabled if self.signed_urls_enabled_raw is None else self.signed_urls_enabled_raw

    def keys_dir(self, workspace_dir: Path) -> Path:
        return (self.c2pa_keys_dir or (workspace_dir / "keys")).expanduser().resolve()


@lru_cache(maxsize=1)
def get_platform_settings() -> PlatformSettings:
    return PlatformSettings()
