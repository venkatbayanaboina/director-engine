"""Plans and quotas (FR-PLT-03/04/05) from docs/01 §7 (price hypotheses — revisit with measured COGS).

Output seconds are metered per *tier class*: render tiers `draft`/`standard` are the "fast" class,
`high` is the "hq" class. Credits: 1 per fast second, 2.5 per hq second (mirrors the API prices
$0.10/s fast and $0.25/s hq, so 1 credit = $0.10 list price).
"""

from __future__ import annotations

from typing import Final, Literal

from pydantic import BaseModel

TierClass = Literal["fast", "hq"]
TIER_CLASS: Final[dict[str, TierClass]] = {"draft": "fast", "standard": "fast", "high": "hq"}
CREDITS_PER_SECOND: Final[dict[str, float]] = {"fast": 1.0, "hq": 2.5}
PLAN_TABLE_VERSION: Final = "plans-2026-12-hypothesis"


class Plan(BaseModel):
    id: str
    name: str
    monthly_price_usd: float
    included_seconds: dict[str, float]  # tier class -> seconds per month (inf = metered, no cap)
    allowed_tiers: tuple[str, ...]
    metered_usd_per_second: dict[str, float] = {}
    rate_per_s: float
    burst: int
    job_rate_per_s: float
    job_burst: int
    watermark_visible: bool = False
    description: str = ""

    def quota(self, tier_class: str) -> float:
        return self.included_seconds.get(tier_class, 0.0)

    def public(self) -> dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "monthly_price_usd": self.monthly_price_usd,
            "included_seconds": {
                k: (None if v == float("inf") else v) for k, v in self.included_seconds.items()
            },
            "allowed_tiers": list(self.allowed_tiers),
            "metered_usd_per_second": self.metered_usd_per_second,
            "rate_limit": {"requests_per_s": self.rate_per_s, "burst": self.burst},
            "job_rate_limit": {"jobs_per_s": self.job_rate_per_s, "burst": self.job_burst},
            "description": self.description,
        }


INF: Final = float("inf")
PLANS: Final[dict[str, Plan]] = {
    "free": Plan(
        id="free",
        name="Free",
        monthly_price_usd=0.0,
        included_seconds={"fast": 30.0, "hq": 0.0},
        allowed_tiers=("draft",),
        rate_per_s=2.0,
        burst=30,
        job_rate_per_s=0.1,
        job_burst=5,
        watermark_visible=True,
        description="Unlimited 3D blockouts; low-res draft renders.",
    ),
    "creator": Plan(
        id="creator",
        name="Creator",
        monthly_price_usd=24.0,
        included_seconds={"fast": 300.0, "hq": 0.0},
        allowed_tiers=("draft", "standard"),
        rate_per_s=5.0,
        burst=60,
        job_rate_per_s=0.5,
        job_burst=10,
        description="~300 s of fast-tier 720p video per month.",
    ),
    "pro": Plan(
        id="pro",
        name="Pro",
        monthly_price_usd=79.0,
        included_seconds={"fast": 600.0, "hq": 200.0},
        allowed_tiers=("draft", "standard", "high"),
        rate_per_s=10.0,
        burst=120,
        job_rate_per_s=1.0,
        job_burst=20,
        description="~600 s fast + ~200 s high-quality per month.",
    ),
    "api": Plan(
        id="api",
        name="API / Studio",
        monthly_price_usd=0.0,
        included_seconds={"fast": INF, "hq": INF},
        allowed_tiers=("draft", "standard", "high"),
        metered_usd_per_second={"fast": 0.10, "hq": 0.25},
        rate_per_s=20.0,
        burst=200,
        job_rate_per_s=2.0,
        job_burst=40,
        description="Metered: $0.10/s fast, $0.25/s high quality; Camera Lock Score in every response.",
    ),
}
PLAN_ORDER: Final = ("free", "creator", "pro", "api")
DEFAULT_PLAN: Final = "free"


def get_plan(plan_id: str | None) -> Plan:
    return PLANS.get(plan_id or DEFAULT_PLAN, PLANS[DEFAULT_PLAN])


def tier_class(tier: str) -> TierClass:
    return TIER_CLASS.get(tier, "fast")
