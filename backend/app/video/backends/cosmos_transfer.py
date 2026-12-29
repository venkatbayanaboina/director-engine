"""``cosmos_transfer25`` — optional alternative (FR-VID-05, Could). Capabilities only.

NVIDIA Open Model License (conditional): the built-in **guardrails must stay enabled** — bypassing
or weakening them terminates the license (docs/09 §2.1). This adapter hard-codes
``GUARDRAILS_ENABLED = True`` and refuses any request that tries to switch them off.
Frame rule/fps/resolution below are TODO-verify against the model card before implementing.
"""

from __future__ import annotations

import threading
from pathlib import Path

from app.video.backends.remote import ModelSpec, RemoteBackend
from app.video.base import BackendCaps, ProgressCb, RenderParams, RenderResult, ShotInputs, VideoError

GUARDRAILS_ENABLED = True  # never make this configurable

COSMOS_TRANSFER = ModelSpec(
    role="base",
    repo_id="nvidia/Cosmos-Transfer2.5-2B",
    revision="main",  # gated repo; TODO-verify + pin
    license="NVIDIA Open Model License",
    license_status="conditional",
)

COSMOS_CAPS = BackendCaps(
    name="cosmos_transfer25",
    display_name="NVIDIA Cosmos-Transfer2.5 (not implemented)",
    fps=16,
    frame_rule="4n+1",
    max_frames=93,
    min_frames=17,
    resolutions={"high": (1280, 704)},
    resolution_multiple=16,
    controls=("depth", "edge"),
    tiers=("high",),
    default_steps={"high": 35},
    default_guidance={"high": 3.0},
    supports_reference_image=False,
    remote=True,
    license_note="NVIDIA Open Model License (conditional): guardrails always on; check sanctions clauses.",
)


class CosmosTransferBackend(RemoteBackend):
    name = "cosmos_transfer25"
    caps = COSMOS_CAPS
    model_key = "cosmos"

    def models(self, params: RenderParams) -> list[ModelSpec]:
        return [COSMOS_TRANSFER]

    def request_extra(self, params: RenderParams) -> dict[str, object]:
        return {"guardrails": GUARDRAILS_ENABLED}

    def render(
        self,
        inputs: ShotInputs,
        params: RenderParams,
        out_dir: Path,
        progress_cb: ProgressCb | None = None,
        cancel_event: threading.Event | None = None,
    ) -> RenderResult:
        raise VideoError(
            "unsupported_backend_params",
            "The Cosmos-Transfer2.5 backend is not implemented yet (FR-VID-05 is optional). "
            "Use wan22_vace or ltx098_depth.",
            details=[{"path": "backend", "issue": "not_implemented"}],
        )
