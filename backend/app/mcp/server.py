"""Stdio MCP server (FR-PLT-11), implemented with stdlib JSON-RPC 2.0 — no SDK dependency.

Transport: newline-delimited JSON-RPC messages on stdin/stdout (MCP stdio transport); logs go to
stderr only. Methods: `initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`
(batches accepted). Every tool calls the Director Engine REST API (`DE_API_URL`, default
`http://localhost:8000/api/v1`) with an optional API key (`DE_API_KEY` → `Authorization: Bearer`).

Tools cover the whole pipeline: projects and scenes (generate, read, chat edit, structured patch,
revert, camera presets, validation, camera export), locks, passes, renders (with first-frame anchor
and auto upscale), Camera Lock scoring, 1080p/1440p/4K upscaling, sequences, re-render of changed
shots, provenance checks and jobs. Long operations return a `job_id`: call `wait_job` (blocks up to
`timeout_s`) or poll `get_job`. Workspace file paths (`/files/...`) in results are rewritten to
absolute URLs so an agent can download them directly.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import IO, Any, Final

import httpx

PROTOCOL_VERSIONS: Final = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_INFO: Final = {"name": "director-engine", "title": "Director Engine", "version": "0.1.0"}
DEFAULT_API_URL: Final = "http://localhost:8000/api/v1"
INSTRUCTIONS: Final = (
    "Director Engine turns a text prompt into an editable 3D scene graph with a planned camera, then "
    "renders geometry-locked video with a Camera Lock Score (CLS, 0-100, takes below 70 are rejected). "
    "Typical flow: generate_scene -> chat_edit or patch_scene (optional) -> lock_scene -> render_shot "
    "-> wait_job -> get_render -> upscale_render (optional, 1080p/1440p/2160p) -> wait_job. "
    "Use list_backends / list_upscalers first: entries with simulated=true run locally for free; real "
    "GPU backends cost money and need Modal. Scene edits need the current version (get_scene) and "
    "create a new version; locks are immutable snapshots. Generated videos are AI-generated and carry "
    "C2PA content credentials and an invisible watermark (check with get_provenance)."
)
WAIT_POLL_S: Final = 1.0
WAIT_MAX_S: Final = 600

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = (
    -32700,
    -32600,
    -32601,
    -32602,
    -32603,
)

log = logging.getLogger("app.mcp")

JSON = dict[str, Any]


class ToolInputError(ValueError):
    pass


class ApiCallError(Exception):
    def __init__(self, status: int, body: Any) -> None:
        super().__init__(f"API returned {status}")
        self.status = status
        self.body = body


@dataclass(frozen=True)
class Tool:
    name: str
    title: str
    description: str
    input_schema: JSON
    handler: Callable[[DirectorApi, JSON], Any]
    read_only: bool = False
    may_cost: bool = False  # may start billable GPU work when DE_VIDEO_EXECUTOR=modal

    def describe(self) -> JSON:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "inputSchema": self.input_schema,
            "annotations": {
                "title": self.title,
                "readOnlyHint": self.read_only,
                "destructiveHint": False,
                "idempotentHint": self.read_only,
                "openWorldHint": self.may_cost,
            },
        }


# ---------------------------------------------------------------- REST client
class DirectorApi:
    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        headers = {"User-Agent": "director-engine-mcp/0.1"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self.http = httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers, transport=transport, timeout=timeout_s
        )
        u = httpx.URL(base_url)
        self.origin = f"{u.scheme}://{u.netloc.decode()}"

    def call(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        params: JSON | None = None,
        idempotency_key: str | None = None,
    ) -> Any:
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        r = self.http.request(method, path, json=json_body, params=params, headers=headers)
        try:
            body = r.json()
        except ValueError:
            body = {"text": r.text[:2000]}
        if r.status_code >= 400:
            raise ApiCallError(r.status_code, body)
        return body

    def text(self, path: str, params: JSON | None = None) -> str:
        """GET a non-JSON body (camera exports) in full."""
        r = self.http.get(path, params=params)
        if r.status_code >= 400:
            try:
                body: Any = r.json()
            except ValueError:
                body = {"text": r.text[:2000]}
            raise ApiCallError(r.status_code, body)
        return r.text

    def absolutize(self, data: Any) -> Any:
        """Rewrite workspace paths (`/files/...`) to absolute URLs, recursively."""
        if isinstance(data, str):
            return self.origin + data if data.startswith("/files/") else data
        if isinstance(data, list):
            return [self.absolutize(v) for v in data]
        if isinstance(data, dict):
            return {k: self.absolutize(v) for k, v in data.items()}
        return data

    def close(self) -> None:
        self.http.close()


# ---------------------------------------------------------------- schemas + handlers
def _obj(props: JSON, required: list[str]) -> JSON:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


ID = {"type": "string", "minLength": 1, "maxLength": 64}
PROMPT = {"type": "string", "minLength": 1, "maxLength": 2000}


def _generate(api: DirectorApi, a: JSON) -> Any:
    pid = a.get("project_id")
    if not pid:
        pid = api.call("POST", "/projects", json_body={"name": f"MCP: {a['prompt'][:60]}"})["id"]
    body: JSON = {"prompt": a["prompt"]}
    for k in ("style", "camera_preset"):
        if a.get(k):
            body[k] = a[k]
    res = api.call("POST", f"/projects/{pid}/scenes:generate", json_body=body)
    return {"project_id": pid, **res}


def _get_scene(api: DirectorApi, a: JSON) -> Any:
    params = {"version": a["version"]} if a.get("version") else None
    return api.call("GET", f"/scenes/{a['scene_id']}", params=params)


def _chat_edit(api: DirectorApi, a: JSON) -> Any:
    base = a.get("base_version") or api.call("GET", f"/scenes/{a['scene_id']}")["version"]
    return api.call(
        "POST",
        f"/scenes/{a['scene_id']}/chat-edit",
        json_body={"base_version": base, "instruction": a["instruction"]},
    )


def _lock(api: DirectorApi, a: JSON) -> Any:
    body = {"version": a["version"]} if a.get("version") else {}
    return api.call("POST", f"/scenes/{a['scene_id']}/locks", json_body=body)


def _passes(api: DirectorApi, a: JSON) -> Any:
    body = {k: a[k] for k in ("passes", "frame_step", "preview_mp4") if k in a}
    return api.call(
        "POST",
        f"/locks/{a['lock_id']}/shots/{a['shot_id']}/passes",
        json_body=body,
        idempotency_key=a.get("idempotency_key"),
    )


def _render_body(a: JSON) -> JSON:
    body: JSON = {
        k: a[k]
        for k in (
            "backend",
            "tier",
            "seed",
            "shot_prompt_override",
            "controls",
            "control_profile",
            "conditioning_scale",
            "side_by_side",
        )
        if k in a
    }
    if "auto_retry" in a or "max_retries" in a:
        body["auto_retry"] = {"enabled": a.get("auto_retry", True), "max_retries": a.get("max_retries", 2)}
    if a.get("anchor_model"):
        body["first_frame_anchor"] = {"enabled": True, "model": a["anchor_model"]}
    if a.get("upscale_target"):
        body["upscale"] = {
            "target": a["upscale_target"],
            "model": a.get("upscale_model", "seedvr2_3b"),
            "only_if_passed": a.get("upscale_only_if_passed", True),
        }
    return body


def _render(api: DirectorApi, a: JSON) -> Any:
    body = _render_body(a)
    return api.call(
        "POST",
        f"/locks/{a['lock_id']}/shots/{a['shot_id']}/renders",
        json_body=body,
        idempotency_key=a.get("idempotency_key") or f"mcp-{uuid.uuid4()}",
    )


def _job(api: DirectorApi, a: JSON) -> Any:
    return api.call("GET", f"/jobs/{a['job_id']}")


def _get_render(api: DirectorApi, a: JSON) -> Any:
    return api.call("GET", f"/renders/{a['render_id']}")


TERMINAL: Final = ("succeeded", "failed", "cancelled")
_sleep: Callable[[float], None] = time.sleep
_now: Callable[[], float] = time.monotonic


def _wait_job(api: DirectorApi, a: JSON) -> Any:
    deadline = _now() + a.get("timeout_s", 120)
    while True:
        job = api.call("GET", f"/jobs/{a['job_id']}")
        if job.get("status") in TERMINAL:
            return {**job, "timed_out": False}
        if _now() >= deadline:
            return {**job, "timed_out": True}
        _sleep(WAIT_POLL_S)


def _base_version(api: DirectorApi, a: JSON) -> int:
    return int(a.get("base_version") or api.call("GET", f"/scenes/{a['scene_id']}")["version"])


def _patch(api: DirectorApi, a: JSON) -> Any:
    body = {"base_version": _base_version(api, a), "ops": a["ops"]}
    return api.call("POST", f"/scenes/{a['scene_id']}/patch", json_body=body)


def _revert(api: DirectorApi, a: JSON) -> Any:
    body = {"base_version": _base_version(api, a), "to_version": a["to_version"]}
    return api.call("POST", f"/scenes/{a['scene_id']}/revert", json_body=body)


def _preset(api: DirectorApi, a: JSON) -> Any:
    body: JSON = {"base_version": _base_version(api, a), "preset": a["preset"]}
    if a.get("preset_params"):
        body["preset_params"] = a["preset_params"]
    return api.call("POST", f"/scenes/{a['scene_id']}/shots/{a['shot_id']}/preset", json_body=body)


def _validate(api: DirectorApi, a: JSON) -> Any:
    return api.call("POST", f"/scenes/{a['scene_id']}/validate", json_body={"scene": a["scene"]})


def _versions(api: DirectorApi, a: JSON) -> Any:
    return api.call("GET", f"/scenes/{a['scene_id']}/versions", params={"limit": a.get("limit", 50)})


def _camera(api: DirectorApi, a: JSON) -> Any:
    params: JSON = {"format": a.get("format", "json")}
    if a.get("version"):
        params["version"] = a["version"]
    path = f"/scenes/{a['scene_id']}/shots/{a['shot_id']}/camera"
    if params["format"] == "json":
        return api.call("GET", path, params=params)
    return {"format": params["format"], "content": api.text(path, params)}


def _upscale(api: DirectorApi, a: JSON) -> Any:
    body = {"target": a["target"], "model": a.get("model", "seedvr2_3b")}
    return api.call("POST", f"/renders/{a['render_id']}/upscale", json_body=body)


def _provenance(api: DirectorApi, a: JSON) -> Any:
    params = {"upscale": a["upscale"]} if a.get("upscale") else None
    return api.call("GET", f"/renders/{a['render_id']}/provenance", params=params)


def _sequence(api: DirectorApi, a: JSON) -> Any:
    body = {"shot_ids": a["shot_ids"], "render_ids": a.get("render_ids") or None}
    return api.call("POST", f"/locks/{a['lock_id']}/sequence", json_body=body)


def _rerender(api: DirectorApi, a: JSON) -> Any:
    render = _render_body(a)
    body = {"base_lock_id": a["base_lock_id"], "render": render or None}
    return api.call("POST", f"/locks/{a['lock_id']}/rerender", json_body=body)


def _list_jobs(api: DirectorApi, a: JSON) -> Any:
    params: JSON = {"limit": a.get("limit", 20)}
    if a.get("status"):
        params["status"] = a["status"]
    return api.call("GET", f"/projects/{a['project_id']}/jobs", params=params)


def _get(path: str, *keys: str) -> Callable[[DirectorApi, JSON], Any]:
    return lambda api, a: api.call("GET", path.format(**{k: a[k] for k in keys}))


def _post(path: str, *keys: str) -> Callable[[DirectorApi, JSON], Any]:
    return lambda api, a: api.call("POST", path.format(**{k: a[k] for k in keys}), json_body={})


IDEM = {"type": "string", "maxLength": 255, "description": "Optional Idempotency-Key (safe retries)."}
VERSION = {"type": "integer", "minimum": 1}
BASE_VERSION = {**VERSION, "description": "Version the edit applies to; defaults to the latest."}
TARGET = {"enum": ["1080p", "1440p", "2160p"], "description": "2160p = 4K UHD."}
UPSCALER = {"type": "string", "maxLength": 64, "description": "See list_upscalers; default seedvr2_3b."}
RENDER_OPTS: Final[JSON] = {
    "backend": {"type": "string", "maxLength": 64, "description": "See list_backends; e.g. fake_local."},
    "tier": {"enum": ["draft", "standard", "high"]},
    "seed": {"type": "integer", "minimum": 0, "maximum": 2**31 - 2},
    "controls": {"type": "array", "items": {"enum": ["depth", "edge"]}, "minItems": 1, "maxItems": 2},
    "control_profile": {
        "enum": ["strict", "balanced", "loose"],
        "description": (
            "How hard the depth control holds: strict = 1.0 every step; balanced (default) = 0.5 for "
            "the first 40% of steps, then 0.2; loose = 0.35, then 0.1. Looser = richer look, less lock."
        ),
    },
    "conditioning_scale": {
        "type": "number",
        "minimum": 0,
        "maximum": 2,
        "description": "Expert override of the profile's start control strength.",
    },
    "shot_prompt_override": {"type": "string", "maxLength": 1000},
    "auto_retry": {"type": "boolean", "description": "Retry with a new seed below CLS 70 (default on)."},
    "max_retries": {"type": "integer", "minimum": 0, "maximum": 5},
    "side_by_side": {"type": "boolean", "description": "Also write a passes|render comparison video."},
    "anchor_model": {
        "enum": ["qwen_image_controlnet", "flux2_klein", "sdxl_controlnet"],
        "description": "Start the video from a styled first frame (FR-VID-10).",
    },
    "upscale_target": {**TARGET, "description": "Upscale the take after scoring (2160p = 4K)."},
    "upscale_model": UPSCALER,
    "upscale_only_if_passed": {"type": "boolean", "description": "Skip upscaling failed takes (default)."},
}
PATCH_OPS_DOC = (
    "Ops (docs/05 §9), applied atomically: "
    '{"op":"update","target":"object|light|shot","id":"taxi_1","set":{"position":[2,0,0]}}, '
    '{"op":"add","target":"object|light|shot","value":{...full node...}}, '
    '{"op":"remove","target":"object|light|shot","id":"..."}, '
    '{"op":"set_environment","set":{"time_of_day":"night"}}, '
    '{"op":"apply_preset","id":"shot_1","preset":"orbit","preset_params":{...}}. '
    "Units are metres and degrees; y is up."
)
TOOLS: Final[list[Tool]] = [
    Tool(
        "generate_scene",
        "Generate a 3D scene",
        "Create a scene graph (objects, lights, camera shots) from a text prompt. Creates a project when "
        "project_id is omitted. Returns scene_id, version, the scene JSON and a validation report.",
        _obj(
            {
                "prompt": PROMPT,
                "project_id": ID,
                "style": {"type": "string", "maxLength": 200},
                "camera_preset": {"type": "string", "maxLength": 64},
            },
            ["prompt"],
        ),
        _generate,
    ),
    Tool(
        "get_scene",
        "Get a scene",
        "Read a scene graph (latest version unless `version` is given).",
        _obj({"scene_id": ID, "version": {"type": "integer", "minimum": 1}}, ["scene_id"]),
        _get_scene,
        read_only=True,
    ),
    Tool(
        "chat_edit",
        "Edit a scene in natural language",
        "Apply an instruction such as 'move the car 2 m left' as a validated patch; creates a new version.",
        _obj(
            {"scene_id": ID, "instruction": PROMPT, "base_version": {"type": "integer", "minimum": 1}},
            ["scene_id", "instruction"],
        ),
        _chat_edit,
    ),
    Tool(
        "lock_scene",
        "Lock a scene version",
        "Freeze a scene version into an immutable lock (required before passes and renders).",
        _obj({"scene_id": ID, "version": {"type": "integer", "minimum": 1}}, ["scene_id"]),
        _lock,
    ),
    Tool(
        "render_passes",
        "Render control passes",
        "Start a job that renders depth/normal/edge/clay passes of a locked shot. Returns job_id.",
        _obj(
            {
                "lock_id": ID,
                "shot_id": ID,
                "passes": {
                    "type": "array",
                    "items": {"enum": ["depth", "normal", "edge", "clay", "seg"]},
                    "minItems": 1,
                },
                "frame_step": {"type": "integer", "minimum": 1, "maximum": 12},
                "preview_mp4": {"type": "boolean"},
                "idempotency_key": IDEM,
            },
            ["lock_id", "shot_id"],
        ),
        _passes,
    ),
    Tool(
        "render_shot",
        "Render a video shot",
        "Start a geometry-locked video render of a locked shot (scored with the Camera Lock Score). "
        "Returns job_id; poll get_job, then get_render.",
        _obj(
            {
                "lock_id": ID,
                "shot_id": ID,
                **RENDER_OPTS,
                "idempotency_key": IDEM,
            },
            ["lock_id", "shot_id"],
        ),
        _render,
        may_cost=True,
    ),
    Tool(
        "get_job",
        "Get a job",
        "Status, progress, result or error of a job.",
        _obj({"job_id": ID}, ["job_id"]),
        _job,
        read_only=True,
    ),
    Tool(
        "get_render",
        "Get a render",
        "A finished render: video URL, model versions, seed, GPU cost and Camera Lock Score.",
        _obj({"render_id": ID}, ["render_id"]),
        _get_render,
        read_only=True,
    ),
]
TOOLS.extend(
    [
        Tool(
            "wait_job",
            "Wait for a job",
            "Block until a job is succeeded/failed/cancelled or `timeout_s` passes (default 120, max 600). "
            "Returns the job with `timed_out`; call again to keep waiting.",
            _obj(
                {"job_id": ID, "timeout_s": {"type": "integer", "minimum": 1, "maximum": WAIT_MAX_S}},
                ["job_id"],
            ),
            _wait_job,
            read_only=True,
        ),
        Tool(
            "cancel_job",
            "Cancel a job",
            "Cancel a queued or running job.",
            _obj({"job_id": ID}, ["job_id"]),
            _post("/jobs/{job_id}/cancel", "job_id"),
        ),
        Tool(
            "retry_job",
            "Retry a job",
            "Re-run a failed or cancelled job with the same inputs. Returns the new job.",
            _obj({"job_id": ID}, ["job_id"]),
            _post("/jobs/{job_id}/retry", "job_id"),
            may_cost=True,
        ),
        Tool(
            "list_jobs",
            "List a project's jobs",
            "Recent jobs of a project, newest first.",
            _obj(
                {
                    "project_id": ID,
                    "status": {"enum": ["queued", "running", "succeeded", "failed", "cancelled"]},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                },
                ["project_id"],
            ),
            _list_jobs,
            read_only=True,
        ),
        Tool(
            "health",
            "API health",
            "Check the API is up: version, LLM provider and video executor (fake or modal).",
            _obj({}, []),
            _get("/health"),
            read_only=True,
        ),
        Tool(
            "list_projects",
            "List projects",
            "Projects, newest first.",
            _obj({}, []),
            _get("/projects"),
            read_only=True,
        ),
        Tool(
            "get_project",
            "Get a project",
            "A project and its scenes (ids, titles, latest versions).",
            _obj({"project_id": ID}, ["project_id"]),
            _get("/projects/{project_id}", "project_id"),
            read_only=True,
        ),
        Tool(
            "list_versions",
            "List scene versions",
            "Version history of a scene (who/what changed each version).",
            _obj({"scene_id": ID, "limit": {"type": "integer", "minimum": 1, "maximum": 200}}, ["scene_id"]),
            _versions,
            read_only=True,
        ),
        Tool(
            "patch_scene",
            "Patch a scene (structured)",
            "Apply exact, ID-addressed ops to a scene; validated, all-or-nothing, creates a new version. "
            + PATCH_OPS_DOC,
            _obj(
                {
                    "scene_id": ID,
                    "ops": {"type": "array", "items": {"type": "object"}, "minItems": 1, "maxItems": 200},
                    "base_version": BASE_VERSION,
                },
                ["scene_id", "ops"],
            ),
            _patch,
        ),
        Tool(
            "revert_scene",
            "Revert a scene",
            "Create a new version equal to an earlier `to_version` (history is kept).",
            _obj(
                {"scene_id": ID, "to_version": VERSION, "base_version": BASE_VERSION},
                ["scene_id", "to_version"],
            ),
            _revert,
        ),
        Tool(
            "apply_camera_preset",
            "Apply a camera preset",
            "Set a shot's camera move and regenerate its keyframes. Presets: static, orbit, dolly_in, "
            "dolly_out, pan, tilt, truck, crane, flythrough.",
            _obj(
                {
                    "scene_id": ID,
                    "shot_id": ID,
                    "preset": {
                        "enum": [
                            "static",
                            "orbit",
                            "dolly_in",
                            "dolly_out",
                            "pan",
                            "tilt",
                            "truck",
                            "crane",
                            "flythrough",
                        ]
                    },
                    "preset_params": {"type": "object", "description": 'Numeric params, e.g. {"radius": 6}.'},
                    "base_version": BASE_VERSION,
                },
                ["scene_id", "shot_id", "preset"],
            ),
            _preset,
        ),
        Tool(
            "validate_scene",
            "Validate a scene graph",
            "Dry-run the validator (V1-V9: schema, collisions, support, framing...) on a full scene JSON "
            "without saving it. Returns the validation report.",
            _obj({"scene_id": ID, "scene": {"type": "object"}}, ["scene_id", "scene"]),
            _validate,
            read_only=True,
        ),
        Tool(
            "export_camera",
            "Export a shot camera",
            "Per-frame camera of a shot for DCC tools: json (camjson-1), chan (Nuke/Houdini), usda (USD) or "
            "fbx_ascii. Non-JSON formats come back as text in `content`.",
            _obj(
                {
                    "scene_id": ID,
                    "shot_id": ID,
                    "format": {"enum": ["json", "chan", "usda", "fbx_ascii"]},
                    "version": VERSION,
                },
                ["scene_id", "shot_id"],
            ),
            _camera,
            read_only=True,
        ),
        Tool(
            "list_backends",
            "List video backends",
            "Video backends with fps, frame rule, tiers, `available` and `simulated` (simulated = runs "
            "locally for free under the fake executor).",
            _obj({}, []),
            _get("/backends"),
            read_only=True,
        ),
        Tool(
            "list_renders",
            "List renders of a lock",
            "All renders of a lock with video URLs and Camera Lock Scores.",
            _obj({"lock_id": ID}, ["lock_id"]),
            _get("/locks/{lock_id}/renders", "lock_id"),
            read_only=True,
        ),
        Tool(
            "score_render",
            "Score a render",
            "Recompute the Camera Lock Score of a render. Returns job_id.",
            _obj({"render_id": ID}, ["render_id"]),
            _post("/renders/{render_id}/score", "render_id"),
            may_cost=True,
        ),
        Tool(
            "list_upscalers",
            "List upscalers",
            "Upscale models (SeedVR2 3B/7B, FlashVSR, Lanczos) with license, GPU, `available`, `simulated`.",
            _obj({}, []),
            _get("/upscalers"),
            read_only=True,
        ),
        Tool(
            "upscale_render",
            "Upscale a render",
            "Upscale a finished render to 1080p, 1440p or 2160p (4K), keeping aspect. Returns "
            "{cached: true, upscale} when that variant exists, else {job_id}; then wait_job. The variant is "
            "watermarked and C2PA-labelled; the original take and its CLS are unchanged.",
            _obj({"render_id": ID, "target": TARGET, "model": UPSCALER}, ["render_id", "target"]),
            _upscale,
            may_cost=True,
        ),
        Tool(
            "get_provenance",
            "Verify provenance",
            "Verify a render's C2PA manifest and invisible watermark (or an upscaled variant's, with "
            "`upscale` = '<target>_<model>', e.g. '2160p_seedvr2_3b').",
            _obj({"render_id": ID, "upscale": {"type": "string", "maxLength": 80}}, ["render_id"]),
            _provenance,
            read_only=True,
        ),
        Tool(
            "stitch_sequence",
            "Stitch a sequence",
            "Join one render per shot in timeline order into a single video. Without `render_ids` "
            "({shot_id: render_id}) the latest passing render of each shot is used. Returns job_id.",
            _obj(
                {
                    "lock_id": ID,
                    "shot_ids": {"type": "array", "items": ID, "minItems": 1, "maxItems": 12},
                    "render_ids": {"type": "object"},
                },
                ["lock_id", "shot_ids"],
            ),
            _sequence,
        ),
        Tool(
            "get_sequence",
            "Get a sequence",
            "A stitched sequence: video URL, duration and the render used per shot.",
            _obj({"sequence_id": ID}, ["sequence_id"]),
            _get("/sequences/{sequence_id}", "sequence_id"),
            read_only=True,
        ),
        Tool(
            "rerender_changed",
            "Re-render changed shots",
            "Compare a new lock with `base_lock_id` and re-render only shots whose visible inputs changed. "
            "Render options as in render_shot. Returns {changed, unchanged, jobs}.",
            _obj({"lock_id": ID, "base_lock_id": ID, **RENDER_OPTS}, ["lock_id", "base_lock_id"]),
            _rerender,
            may_cost=True,
        ),
    ]
)
TOOL_MAP: Final = {t.name: t for t in TOOLS}

_TYPES: Final[dict[str, tuple[type, ...]]] = {
    "string": (str,),
    "integer": (int,),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


def validate_args(schema: JSON, args: Any) -> JSON:
    """Small JSON-Schema subset validator (type, required, additionalProperties, enum, bounds)."""
    if not isinstance(args, dict):
        raise ToolInputError("arguments must be an object")
    props: JSON = schema.get("properties", {})
    for req in schema.get("required", []):
        if req not in args:
            raise ToolInputError(f"missing required argument '{req}'")
    for k, v in args.items():
        if k not in props:
            raise ToolInputError(f"unknown argument '{k}'")
        _check(k, props[k], v)
    return args


def _check(name: str, spec: JSON, v: Any) -> None:
    if "enum" in spec and v not in spec["enum"]:
        raise ToolInputError(f"'{name}' must be one of {spec['enum']}")
    t = spec.get("type")
    if t and ((t == "integer" and isinstance(v, bool)) or not isinstance(v, _TYPES[t])):
        raise ToolInputError(f"'{name}' must be of type {t}")
    if isinstance(v, str) and not spec.get("minLength", 0) <= len(v) <= spec.get("maxLength", 10**9):
        raise ToolInputError(f"'{name}' has an invalid length")
    is_int = isinstance(v, int) and not isinstance(v, bool)
    if is_int and not spec.get("minimum", -(10**18)) <= v <= spec.get("maximum", 10**18):
        raise ToolInputError(f"'{name}' is out of range")
    if isinstance(v, list):
        if len(v) < spec.get("minItems", 0) or len(v) > spec.get("maxItems", 10**9):
            raise ToolInputError(f"'{name}' has an invalid number of items")
        for item in v:
            _check(name, spec.get("items", {}), item)


# ---------------------------------------------------------------- JSON-RPC
def _error(id_: Any, code: int, message: str, data: Any = None) -> JSON:
    err: JSON = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": id_, "error": err}


def _result(id_: Any, result: Any) -> JSON:
    return {"jsonrpc": "2.0", "id": id_, "result": result}


class McpServer:
    def __init__(self, api: DirectorApi) -> None:
        self.api = api
        self.initialized = False
        self.protocol_version = PROTOCOL_VERSIONS[0]

    def handle_raw(self, line: str) -> str | None:
        try:
            msg = json.loads(line)
        except ValueError:
            return json.dumps(_error(None, PARSE_ERROR, "Parse error"))
        if isinstance(msg, list):
            if not msg:
                return json.dumps(_error(None, INVALID_REQUEST, "Empty batch"))
            out = [r for r in (self.handle(m) for m in msg) if r is not None]
            return json.dumps(out) if out else None
        resp = self.handle(msg)
        return None if resp is None else json.dumps(resp)

    def handle(self, msg: Any) -> JSON | None:
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
            if isinstance(msg, dict) and "method" not in msg and ("result" in msg or "error" in msg):
                return None  # a response to a server request (we send none) — ignore
            return _error(
                msg.get("id") if isinstance(msg, dict) else None, INVALID_REQUEST, "Invalid Request"
            )
        method: str = msg["method"]
        is_notification = "id" not in msg
        id_ = msg.get("id")
        params = msg.get("params") or {}
        try:
            if method == "initialize":
                result = self._initialize(params)
            elif method == "notifications/initialized":
                self.initialized = True
                return None
            elif method.startswith("notifications/"):
                return None
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": [t.describe() for t in TOOLS]}
            elif method == "tools/call":
                result = self._call_tool(params)
            else:
                return (
                    None if is_notification else _error(id_, METHOD_NOT_FOUND, f"Method not found: {method}")
                )
        except ToolInputError as exc:
            return None if is_notification else _error(id_, INVALID_PARAMS, str(exc))
        except Exception as exc:  # never crash the stdio loop
            log.exception("mcp handler failed")
            return (
                None
                if is_notification
                else _error(id_, INTERNAL_ERROR, f"Internal error: {type(exc).__name__}")
            )
        return None if is_notification else _result(id_, result)

    def _initialize(self, params: JSON) -> JSON:
        requested = str(params.get("protocolVersion") or "")
        self.protocol_version = requested if requested in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
        return {
            "protocolVersion": self.protocol_version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": SERVER_INFO,
            "instructions": INSTRUCTIONS,
        }

    def _call_tool(self, params: JSON) -> JSON:
        name = params.get("name")
        tool = TOOL_MAP.get(str(name))
        if tool is None:
            raise ToolInputError(f"Unknown tool: {name}")
        args = validate_args(tool.input_schema, params.get("arguments") or {})
        try:
            data = tool.handler(self.api, args)
        except ApiCallError as exc:
            err = exc.body.get("error", exc.body) if isinstance(exc.body, dict) else exc.body
            text = json.dumps({"http_status": exc.status, "error": err}, ensure_ascii=False)
            return {"content": [{"type": "text", "text": text}], "isError": True}
        except httpx.HTTPError as exc:
            msg = (
                f"Could not reach the Director Engine API ({type(exc).__name__}). "
                f"Is the server running at {self.api.http.base_url} (DE_API_URL)? Start it with `make dev` "
                "(or `cd backend && ../.venv/bin/python -m uvicorn app.main:app --port 8000`)."
            )
            return {"content": [{"type": "text", "text": msg}], "isError": True}
        data = self.api.absolutize(data)
        text = json.dumps(data, ensure_ascii=False)
        out: JSON = {"content": [{"type": "text", "text": text}], "isError": False}
        if isinstance(data, dict):
            out["structuredContent"] = data
        return out

    def serve(self, stdin: IO[str], stdout: IO[str]) -> None:
        for line in stdin:
            if not line.strip():
                continue
            resp = self.handle_raw(line)
            if resp is not None:
                stdout.write(resp + "\n")
                stdout.flush()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(stream=sys.stderr, level=os.environ.get("DE_MCP_LOG_LEVEL", "WARNING"))
    api = DirectorApi(os.environ.get("DE_API_URL", DEFAULT_API_URL), os.environ.get("DE_API_KEY") or None)
    try:
        McpServer(api).serve(sys.stdin, sys.stdout)
    finally:
        api.close()
    return 0
