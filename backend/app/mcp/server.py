"""Stdio MCP server (FR-PLT-11), implemented with stdlib JSON-RPC 2.0 — no SDK dependency.

Transport: newline-delimited JSON-RPC messages on stdin/stdout (MCP stdio transport); logs go to
stderr only. Methods: `initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`
(batches accepted). Every tool calls the Director Engine REST API (`DE_API_URL`, default
`http://localhost:8000/api/v1`) with an optional API key (`DE_API_KEY` → `Authorization: Bearer`).

Tools: generate_scene, get_scene, chat_edit, lock_scene, render_passes, render_shot, get_job,
get_render. Long operations return a `job_id`; poll `get_job` until `status` is terminal.
"""

from __future__ import annotations

import json
import logging
import os
import sys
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
    "renders geometry-locked video with a Camera Lock Score. Typical flow: generate_scene -> chat_edit "
    "(optional) -> lock_scene -> render_shot -> get_job (poll) -> get_render. Generated videos are "
    "AI-generated and carry C2PA content credentials."
)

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

    def describe(self) -> JSON:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "inputSchema": self.input_schema,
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


def _render(api: DirectorApi, a: JSON) -> Any:
    body = {k: a[k] for k in ("backend", "tier", "seed", "shot_prompt_override", "controls") if k in a}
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


IDEM = {"type": "string", "maxLength": 255, "description": "Optional Idempotency-Key (safe retries)."}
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
                    "items": {"enum": ["depth", "normal", "edge", "clay"]},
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
                "backend": {"type": "string", "maxLength": 64},
                "tier": {"enum": ["draft", "standard", "high"]},
                "seed": {"type": "integer", "minimum": 0, "maximum": 2**31 - 2},
                "controls": {
                    "type": "array",
                    "items": {"enum": ["depth", "edge"]},
                    "minItems": 1,
                    "maxItems": 2,
                },
                "shot_prompt_override": {"type": "string", "maxLength": 1000},
                "idempotency_key": IDEM,
            },
            ["lock_id", "shot_id"],
        ),
        _render,
    ),
    Tool(
        "get_job",
        "Get a job",
        "Status, progress, result or error of a job.",
        _obj({"job_id": ID}, ["job_id"]),
        _job,
    ),
    Tool(
        "get_render",
        "Get a render",
        "A finished render: video URL, model versions, seed, GPU cost and Camera Lock Score.",
        _obj({"render_id": ID}, ["render_id"]),
        _get_render,
    ),
]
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
                "Is the server running at DE_API_URL?"
            )
            return {"content": [{"type": "text", "text": msg}], "isError": True}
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
