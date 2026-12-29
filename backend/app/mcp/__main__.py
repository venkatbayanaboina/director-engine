"""`python -m app.mcp` — stdio MCP server (see docs/ops/mcp.md)."""

from app.mcp.server import main

if __name__ == "__main__":
    raise SystemExit(main())
