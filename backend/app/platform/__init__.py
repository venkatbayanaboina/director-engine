"""P8 platform layer: accounts, authorization, metering, billing, provenance, moderation, observability.

Everything here works locally with dev implementations; external services (payment provider,
managed Postgres/S3/Redis/queue, CA-issued C2PA certificate, moderation models, OpenTelemetry
collector) sit behind config and are marked PENDING (docs/ops/production.md).
"""
