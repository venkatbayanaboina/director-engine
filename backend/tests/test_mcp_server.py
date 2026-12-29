"""MCP server (FR-PLT-11): JSON-RPC handling, tool schemas, tool calls against an in-process fake
REST API (httpx.MockTransport), and a stdio round trip of `python -m app.mcp`."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

from app.mcp.server import INVALID_PARAMS, METHOD_NOT_FOUND, PARSE_ERROR, TOOLS, DirectorApi, McpServer

BACKEND = Path(__file__).resolve().parents[1]


class FakeApi:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Any, dict[str, str]]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body: Any = json.loads(request.content) if request.content else {}
        self.calls.append((request.method, request.url.path, body, dict(request.headers)))
        p, m = request.url.path, request.method
        if m == "POST" and p == "/api/v1/projects":
            return httpx.Response(201, json={"id": "prj_1", "name": body["name"]})
        if m == "POST" and p.endswith("/scenes:generate"):
            return httpx.Response(
                201, json={"scene_id": "scn_1", "version": 1, "scene": {"shots": [{"id": "shot_1"}]}}
            )
        if m == "GET" and p == "/api/v1/scenes/scn_1":
            return httpx.Response(200, json={"scene_id": "scn_1", "version": 3})
        if m == "POST" and p == "/api/v1/scenes/scn_1/chat-edit":
            return httpx.Response(200, json={"scene_id": "scn_1", "version": body["base_version"] + 1})
        if m == "POST" and p == "/api/v1/scenes/scn_1/locks":
            return httpx.Response(201, json={"lock_id": "lck_1"})
        if m == "POST" and p.endswith("/passes"):
            return httpx.Response(202, json={"job_id": "job_p", "cached": False, "status": "queued"})
        if m == "POST" and p.endswith("/renders"):
            return httpx.Response(202, json={"job_id": "job_r", "seed": 5, "status": "queued"})
        if m == "GET" and p == "/api/v1/jobs/job_r":
            return httpx.Response(
                200, json={"id": "job_r", "status": "succeeded", "result": {"render_id": "rnd_1"}}
            )
        if m == "GET" and p == "/api/v1/renders/rnd_1":
            return httpx.Response(200, json={"render_id": "rnd_1", "camera_lock": {"score": 91.0}})
        return httpx.Response(404, json={"error": {"code": "not_found", "message": "nope", "details": []}})


def make_server(api_key: str | None = "de_test_abc") -> tuple[McpServer, FakeApi]:
    fake = FakeApi()
    api = DirectorApi("http://testserver/api/v1", api_key, transport=httpx.MockTransport(fake))
    return McpServer(api), fake


def rpc(server: McpServer, method: str, params: Any = None, id_: int = 1) -> dict[str, Any]:
    msg: dict[str, Any] = {"jsonrpc": "2.0", "id": id_, "method": method}
    if params is not None:
        msg["params"] = params
    resp = server.handle(msg)
    assert resp is not None
    return resp


def call(server: McpServer, name: str, args: dict[str, Any]) -> dict[str, Any]:
    r = rpc(server, "tools/call", {"name": name, "arguments": args})
    assert "result" in r, r
    res: dict[str, Any] = r["result"]
    return res


def test_initialize_and_list() -> None:
    s, _ = make_server()
    r = rpc(
        s, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t"}}
    )
    assert r["result"]["protocolVersion"] == "2025-03-26"
    assert r["result"]["capabilities"] == {"tools": {"listChanged": False}}
    assert r["result"]["serverInfo"]["name"] == "director-engine"
    assert (
        rpc(s, "initialize", {"protocolVersion": "1999-01-01"})["result"]["protocolVersion"] == "2025-06-18"
    )
    assert s.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None and s.initialized
    assert rpc(s, "ping")["result"] == {}
    tools = rpc(s, "tools/list")["result"]["tools"]
    names = [t["name"] for t in tools]
    assert names == [
        "generate_scene",
        "get_scene",
        "chat_edit",
        "lock_scene",
        "render_passes",
        "render_shot",
        "get_job",
        "get_render",
    ]
    for t in tools:
        sch = t["inputSchema"]
        assert sch["type"] == "object" and sch["additionalProperties"] is False and t["description"]
        assert set(sch["required"]) <= set(sch["properties"])
    assert len(TOOLS) == 8


def test_jsonrpc_errors() -> None:
    s, _ = make_server()
    assert json.loads(s.handle_raw("{not json") or "")["error"]["code"] == PARSE_ERROR
    assert rpc(s, "nope/method")["error"]["code"] == METHOD_NOT_FOUND
    assert rpc(s, "tools/call", {"name": "missing_tool"})["error"]["code"] == INVALID_PARAMS
    r = rpc(s, "tools/call", {"name": "get_job", "arguments": {}})
    assert r["error"]["code"] == INVALID_PARAMS and "job_id" in r["error"]["message"]
    r = rpc(
        s,
        "tools/call",
        {"name": "render_shot", "arguments": {"lock_id": "l", "shot_id": "s", "tier": "ultra"}},
    )
    assert r["error"]["code"] == INVALID_PARAMS
    r = rpc(s, "tools/call", {"name": "get_job", "arguments": {"job_id": "j", "extra": 1}})
    assert r["error"]["code"] == INVALID_PARAMS
    assert s.handle({"jsonrpc": "2.0", "method": "unknown/notification"}) is None
    assert s.handle({"id": 1, "method": "ping"})["error"]["code"] == -32600  # type: ignore[index]
    batch = s.handle_raw(
        json.dumps(
            [
                {"jsonrpc": "2.0", "id": 1, "method": "ping"},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
            ]
        )
    )
    assert batch is not None and [m["id"] for m in json.loads(batch)] == [1]


def test_tool_flow_against_fake_api() -> None:
    s, fake = make_server()
    g = call(s, "generate_scene", {"prompt": "a red car at dusk"})
    assert g["isError"] is False and g["structuredContent"]["project_id"] == "prj_1"
    assert json.loads(g["content"][0]["text"])["scene_id"] == "scn_1"
    assert (
        fake.calls[0][1] == "/api/v1/projects" and fake.calls[0][3]["authorization"] == "Bearer de_test_abc"
    )
    assert fake.calls[1][2] == {"prompt": "a red car at dusk"}
    e = call(s, "chat_edit", {"scene_id": "scn_1", "instruction": "move the car left"})
    assert e["structuredContent"]["version"] == 4  # base_version fetched (3) + 1
    assert call(s, "get_scene", {"scene_id": "scn_1"})["structuredContent"]["version"] == 3
    assert call(s, "lock_scene", {"scene_id": "scn_1"})["structuredContent"]["lock_id"] == "lck_1"
    p = call(s, "render_passes", {"lock_id": "lck_1", "shot_id": "shot_1", "passes": ["depth"]})
    assert p["structuredContent"]["job_id"] == "job_p"
    r = call(s, "render_shot", {"lock_id": "lck_1", "shot_id": "shot_1", "tier": "draft", "seed": 5})
    assert r["structuredContent"]["job_id"] == "job_r"
    render_req = fake.calls[-1]
    assert render_req[2] == {"tier": "draft", "seed": 5} and render_req[3]["idempotency-key"].startswith(
        "mcp-"
    )
    assert call(s, "get_job", {"job_id": "job_r"})["structuredContent"]["status"] == "succeeded"
    assert call(s, "get_render", {"render_id": "rnd_1"})["structuredContent"]["camera_lock"]["score"] == 91.0
    err = call(s, "get_render", {"render_id": "rnd_404"})
    assert err["isError"] is True and json.loads(err["content"][0]["text"])["http_status"] == 404
    # generate into an existing project with style
    call(s, "generate_scene", {"prompt": "x", "project_id": "prj_9", "style": "noir"})
    assert (
        fake.calls[-1][1] == "/api/v1/projects/prj_9/scenes:generate" and fake.calls[-1][2]["style"] == "noir"
    )


def test_unreachable_api_is_a_tool_error() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    s = McpServer(DirectorApi("http://localhost:1/api/v1", None, transport=httpx.MockTransport(down)))
    r = call(s, "get_job", {"job_id": "j"})
    assert r["isError"] is True and "DE_API_URL" in r["content"][0]["text"]


def test_stdio_serve_loop() -> None:
    s, _ = make_server()
    lines = (
        "\n".join(
            json.dumps(m)
            for m in (
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-06-18"},
                },
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "get_job", "arguments": {"job_id": "job_r"}},
                },
            )
        )
        + "\n\n"
    )
    out = io.StringIO()
    s.serve(io.StringIO(lines), out)
    replies = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [r["id"] for r in replies] == [1, 2] and replies[1]["result"]["isError"] is False


def test_python_m_app_mcp_subprocess() -> None:
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    proc = subprocess.run(
        [sys.executable, "-m", "app.mcp"],
        input="".join(json.dumps(m) + "\n" for m in msgs),
        capture_output=True,
        text=True,
        cwd=BACKEND,
        timeout=60,
        env={"PATH": "/usr/bin:/bin", "DE_API_URL": "http://127.0.0.1:9/api/v1"},
    )
    assert proc.returncode == 0, proc.stderr
    replies = [json.loads(x) for x in proc.stdout.splitlines()]
    assert replies[0]["result"]["serverInfo"]["name"] == "director-engine"
    assert len(replies[1]["result"]["tools"]) == 8
