"""`PlatformContext`: the platform services of one app instance (`app.state.platform`)."""

from __future__ import annotations

import logging
import secrets
from dataclasses import dataclass, field
from typing import Any

from app.platform.auth import AccountService, oauth_providers
from app.platform.authz import OwnershipRegistry
from app.platform.billing import DevBillingProvider, make_billing_provider
from app.platform.db import migrate_platform
from app.platform.idempotency import IdempotencyStore
from app.platform.moderation import PendingOutputModerator, RuleModerator, load_moderator
from app.platform.observability import LogTracer, Metrics, NoopTracer, make_tracer
from app.platform.ratelimit import RateLimiter, make_rate_limiter
from app.platform.settings import PlatformSettings
from app.platform.signed_urls import UrlSigner
from app.store.repo import Store

log = logging.getLogger("app.platform")


@dataclass
class PlatformContext:
    settings: PlatformSettings
    store: Store
    accounts: AccountService
    registry: OwnershipRegistry
    limiter: RateLimiter
    idempotency: IdempotencyStore
    moderator: RuleModerator
    output_moderator: PendingOutputModerator
    billing: DevBillingProvider
    metrics: Metrics
    tracer: NoopTracer | LogTracer
    signer: UrlSigner
    oauth: dict[str, Any] = field(default_factory=dict)

    @property
    def db(self) -> Any:
        return self.store.db


def build_platform(settings: PlatformSettings, store: Store) -> PlatformContext:
    migrate_platform(store.db)
    if settings.signed_url_secret is not None:
        secret = settings.signed_url_secret.get_secret_value().encode()
    else:
        secret = secrets.token_bytes(32)
        if settings.signed_urls_enabled:
            log.warning(
                "DE_SIGNED_URL_SECRET is not set: using a per-process random key (signed media URLs stop "
                "working after a restart). Set it from the secret manager in production."
            )
    wh = settings.billing_webhook_secret.get_secret_value() if settings.billing_webhook_secret else None
    sk = settings.stripe_secret_key.get_secret_value() if settings.stripe_secret_key else None
    redis = settings.redis_url.get_secret_value() if settings.redis_url else None
    return PlatformContext(
        settings=settings,
        store=store,
        accounts=AccountService(
            store.db, session_ttl_s=settings.session_ttl_s, admin_emails=settings.admin_emails
        ),
        registry=OwnershipRegistry(store.db),
        limiter=make_rate_limiter(settings.rate_limit_backend, redis),
        idempotency=IdempotencyStore(store.db, settings.idempotency_ttl_s),
        moderator=load_moderator(settings.moderation_policy_path),
        output_moderator=PendingOutputModerator(),
        billing=make_billing_provider(
            settings.billing_provider, store.db, webhook_secret=wh, stripe_secret_key=sk
        ),
        metrics=Metrics(),
        tracer=make_tracer(settings.tracing),
        signer=UrlSigner(secret, settings.signed_url_ttl_s),
        oauth=dict(oauth_providers(settings.oauth_providers)),
    )
