# MCP server (FR-PLT-11)

Director Engine ships a Model Context Protocol server so agents (Claude Desktop, Claude Code, other MCP
clients) can generate scenes, edit them in natural language, lock them and start renders.

- Transport: **stdio**, newline-delimited JSON-RPC 2.0 (no SDK dependency). Logs go to stderr.
- Protocol versions: `2025-06-18` (default), `2025-03-26`, `2024-11-05`.
- Capabilities: `tools` only.
- Every tool calls the REST API, so auth, quotas, moderation and idempotency apply unchanged.

## Run

```bash
cd backend
DE_API_URL=http://localhost:8000/api/v1 DE_API_KEY=de_test_… ../.venv/bin/python -m app.mcp
```

| Variable | Default | |
|---|---|---|
| `DE_API_URL` | `http://localhost:8000/api/v1` | REST base URL |
| `DE_API_KEY` | — | Sent as `Authorization: Bearer`; needed when `DE_AUTH_ENABLED=true`. Use a `de_test_` key for development (fake backend only). |
| `DE_MCP_LOG_LEVEL` | `WARNING` | stderr log level |

### Client configuration (example)

```json
{
  "mcpServers": {
    "director-engine": {
      "command": "/path/to/repo/.venv/bin/python",
      "args": ["-m", "app.mcp"],
      "cwd": "/path/to/repo/backend",
      "env": {"DE_API_URL": "http://localhost:8000/api/v1", "DE_API_KEY": "de_test_…"}
    }
  }
}
```

## Tools

| Tool | REST call | Notes |
|---|---|---|
| `generate_scene(prompt, project_id?, style?, camera_preset?)` | `POST /projects` (if no project) + `POST /projects/{id}/scenes:generate` | returns `project_id`, `scene_id`, `version`, scene |
| `get_scene(scene_id, version?)` | `GET /scenes/{id}` | |
| `chat_edit(scene_id, instruction, base_version?)` | `POST /scenes/{id}/chat-edit` | fetches the latest version when `base_version` is omitted |
| `lock_scene(scene_id, version?)` | `POST /scenes/{id}/locks` | |
| `render_passes(lock_id, shot_id, passes?, frame_step?, preview_mp4?, idempotency_key?)` | `POST /locks/{id}/shots/{shot}/passes` | returns `job_id` |
| `render_shot(lock_id, shot_id, backend?, tier?, seed?, controls?, shot_prompt_override?, idempotency_key?)` | `POST /locks/{id}/shots/{shot}/renders` | always sends an `Idempotency-Key` (generated if missing) |
| `get_job(job_id)` | `GET /jobs/{id}` | poll until `succeeded` / `failed` / `cancelled` |
| `get_render(render_id)` | `GET /renders/{id}` | video URL, seed, models, Camera Lock Score |

Results come back as `content[0].text` (JSON) plus `structuredContent`. API errors come back as
`isError: true` with `{http_status, error}`. Invalid arguments are JSON-RPC `-32602` errors. Tool
arguments are validated against each tool's `inputSchema` before any HTTP call.

Tests: `backend/tests/test_mcp_server.py` (httpx `MockTransport`; a stdio subprocess run of
`python -m app.mcp`). No network is used.
