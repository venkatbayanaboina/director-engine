"""Closed-API "look" tier (FR-VID-14): send the clay pass of a locked shot as a reference video to a
commercial video-to-video API for a stylized look. Behind `DE_FEATURE_CLOSED_API_TIER=false`.

Status: interface + cost metering hooks + provider stubs. No provider is called and none has an
account yet (PENDING: the user picks a vendor, signs its terms — check output ownership and
no-training clauses (CMP-03) — and puts the API key in the secret manager).

Wiring for the lead (P6 owns `app/video/**`): wrap a `ClosedApiTier` in a `VideoBackend` adapter
whose `render()` calls `ClosedApiTier.render(...)` with the clay pass MP4 and records
`ClosedApiResult.cost_usd` into the render's `GpuUsage.cost_estimate_usd`; the tier already writes a
`platform_cost_events` row through `CostMeter` for every call.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Protocol

from app.platform.db import platform_id, utc_now
from app.store.db import Database

FEATURE_FLAG: Final = "DE_FEATURE_CLOSED_API_TIER"


class ClosedApiError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code  # feature_disabled | not_configured | provider_error
        self.message = message


@dataclass(frozen=True)
class ClosedApiRequest:
    clay_video: Path
    prompt: str
    duration_s: float
    resolution: tuple[int, int]
    seed: int | None = None
    workspace_id: str | None = None
    project_id: str | None = None


@dataclass(frozen=True)
class ClosedApiResult:
    video_path: Path
    provider: str
    model: str
    cost_usd: float
    seconds: float
    meta: dict[str, Any] = field(default_factory=dict)


class ClosedApiProvider(Protocol):
    name: str
    display_name: str
    usd_per_output_second: float  # list price estimate for metering; verify against the contract
    max_duration_s: float

    def configured(self) -> bool: ...

    def submit(self, req: ClosedApiRequest, out_path: Path) -> ClosedApiResult: ...


class CostMeter(Protocol):
    def record(
        self,
        source: str,
        seconds: float,
        cost_usd: float,
        *,
        workspace_id: str | None,
        project_id: str | None,
        meta: dict[str, Any],
    ) -> None: ...


class DbCostMeter:
    """Writes `platform_cost_events` (aggregated by the admin summary / invoices later)."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def record(
        self,
        source: str,
        seconds: float,
        cost_usd: float,
        *,
        workspace_id: str | None,
        project_id: str | None,
        meta: dict[str, Any],
    ) -> None:
        self.db.execute(
            "INSERT INTO platform_cost_events(id, source, workspace_id, project_id, seconds, cost_usd, meta, "
            "created_at) VALUES (?,?,?,?,?,?,?,?)",
            (
                platform_id("cst"),
                source,
                workspace_id,
                project_id,
                seconds,
                cost_usd,
                json.dumps(meta),
                utc_now(),
            ),
        )


class StubProvider:
    """A vendor slot without an account. `submit` refuses with `not_configured` (no network)."""

    def __init__(
        self, name: str, display_name: str, usd_per_output_second: float, max_duration_s: float
    ) -> None:
        self.name = name
        self.display_name = display_name
        self.usd_per_output_second = usd_per_output_second
        self.max_duration_s = max_duration_s

    def configured(self) -> bool:
        return False

    def submit(self, req: ClosedApiRequest, out_path: Path) -> ClosedApiResult:
        raise ClosedApiError(
            "not_configured",
            f"{self.display_name} is not configured (PENDING: vendor account, terms review and API key).",
        )


# Price placeholders are deliberately round numbers — replace with the signed contract's prices.
PROVIDERS: Final[dict[str, StubProvider]] = {
    "vendor_a_v2v": StubProvider("vendor_a_v2v", "Closed API vendor A (video-to-video)", 0.50, 10.0),
    "vendor_b_restyle": StubProvider("vendor_b_restyle", "Closed API vendor B (restyle)", 0.30, 10.0),
}


class ClosedApiTier:
    def __init__(
        self, enabled: bool, meter: CostMeter, providers: dict[str, ClosedApiProvider] | None = None
    ) -> None:
        self.enabled = enabled
        self.meter = meter
        self.providers: dict[str, ClosedApiProvider] = dict(providers or PROVIDERS)

    def list(self) -> list[dict[str, Any]]:
        return [
            {
                "name": p.name,
                "display_name": p.display_name,
                "configured": p.configured(),
                "usd_per_output_second": p.usd_per_output_second,
                "max_duration_s": p.max_duration_s,
                "enabled": self.enabled,
            }
            for p in self.providers.values()
        ]

    def estimate(self, provider: str, seconds: float) -> float:
        return round(self._provider(provider).usd_per_output_second * seconds, 4)

    def _provider(self, name: str) -> ClosedApiProvider:
        p = self.providers.get(name)
        if p is None:
            raise ClosedApiError("not_configured", f"Unknown closed-API provider '{name}'.")
        return p

    def render(self, provider: str, req: ClosedApiRequest, out_path: Path) -> ClosedApiResult:
        if not self.enabled:
            raise ClosedApiError(
                "feature_disabled", f"The closed-API look tier is off. Set {FEATURE_FLAG}=true to enable it."
            )
        p = self._provider(provider)
        if req.duration_s > p.max_duration_s:
            raise ClosedApiError(
                "provider_error", f"{p.display_name} accepts at most {p.max_duration_s:.0f} s."
            )
        if not req.clay_video.is_file():
            raise ClosedApiError("provider_error", "The clay pass video is missing; render the passes first.")
        result = p.submit(req, out_path)
        self.meter.record(
            f"closed_api:{p.name}",
            result.seconds,
            result.cost_usd,
            workspace_id=req.workspace_id,
            project_id=req.project_id,
            meta={"model": result.model, **result.meta},
        )
        return result
