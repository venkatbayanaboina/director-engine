"""`python -m app` (from `backend/`): run the API server on http://localhost:8000.

Equivalent to `uvicorn app.main:app --port 8000`; add `--reload` during development:
    ../.venv/bin/python -m app --reload
"""

from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Director Engine API server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    uvicorn.run("app.main:app", host=args.host, port=args.port, reload=args.reload, log_config=None)


if __name__ == "__main__":
    main()
