"""Versioned GPU price table for cost estimates (docs/08 §4, NFR-OBS-02).

Research estimate 2026-12 (Modal on-demand serverless list prices; see
research_notes/.../gpu_costs_per_video.md). **Verify against the provider's billing data in P4**
and bump ``PRICE_TABLE_VERSION`` whenever a rate changes.
"""

from __future__ import annotations

from pydantic import BaseModel

PRICE_TABLE_VERSION = "modal-research-2026-12"


class GpuPrice(BaseModel):
    usd_per_s: float  # value used for estimates (upper end of the observed range, conservative)
    low_usd_per_s: float
    high_usd_per_s: float
    note: str


PRICES: dict[str, GpuPrice] = {
    "H100": GpuPrice(
        usd_per_s=0.001192,
        low_usd_per_s=0.001097,
        high_usd_per_s=0.001192,
        note="Modal H100 research estimate 2026-12 ($0.001097–0.00119/s); verify",
    ),
    "L40S": GpuPrice(
        usd_per_s=0.000542,
        low_usd_per_s=0.000542,
        high_usd_per_s=0.000553,
        note="Modal L40S research estimate 2026-12 (~$0.000542/s); verify",
    ),
    "A100-80GB": GpuPrice(
        usd_per_s=0.000747, low_usd_per_s=0.000747, high_usd_per_s=0.000747, note="research estimate; verify"
    ),
    "cpu-fake": GpuPrice(usd_per_s=0.0, low_usd_per_s=0.0, high_usd_per_s=0.0, note="local CPU, no GPU cost"),
}


def estimate_cost_usd(gpu_type: str, seconds: float) -> float:
    """GPU seconds × rate. Unknown GPU types raise (no silent $0)."""
    price = PRICES.get(gpu_type)
    if price is None:
        raise KeyError(f"no price for GPU type {gpu_type!r} in table {PRICE_TABLE_VERSION}")
    return round(max(0.0, seconds) * price.usd_per_s, 6)
