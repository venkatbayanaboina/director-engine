"""Shared HTTP plumbing for hosted providers: retries on 429/5xx/connect errors, error mapping.

Error messages never include request headers (which carry API keys).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

import httpx

from app.llm.errors import LLMOutputInvalid, LLMUnavailable

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504, 529})
DEFAULT_BACKOFF_S = 1.0
MAX_BACKOFF_S = 10.0

Sleep = Callable[[float], None]


def _retry_after(resp: httpx.Response) -> float:
    raw = resp.headers.get("retry-after")
    if raw:
        try:
            return min(max(float(raw), 0.0), MAX_BACKOFF_S)
        except ValueError:
            pass
    return DEFAULT_BACKOFF_S


def _error_excerpt(resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return resp.text[:300]
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            return str(err["message"])[:300]
        if isinstance(err, str):
            return err[:300]
    return json.dumps(body)[:300]


def post_json(
    *,
    provider: str,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout_s: float,
    key_hint: str,
    transport: httpx.BaseTransport | None = None,
    sleep: Sleep = time.sleep,
    attempts: int = 2,
) -> dict[str, Any]:
    """POST `body`; returns the decoded JSON object. Raises LLMUnavailable / LLMOutputInvalid.
    Retryable failures (429/5xx/connect) are retried up to `attempts` in total, backing off
    `retry-after` (or 1 s) doubled per retry, capped at MAX_BACKOFF_S."""
    last_error = ""
    for attempt in range(attempts):
        last = attempt == attempts - 1
        try:
            with httpx.Client(transport=transport, timeout=timeout_s) as client:
                resp = client.post(url, headers=headers, json=body)
        except httpx.TimeoutException as e:
            raise LLMUnavailable(
                f"{provider} request timed out after {timeout_s:g} s (raise DE_LLM_TIMEOUT_S or retry)."
            ) from e
        except httpx.TransportError as e:
            last_error = f"{provider} is unreachable ({type(e).__name__})."
            if not last:
                sleep(min(DEFAULT_BACKOFF_S * 2**attempt, MAX_BACKOFF_S))
                continue
            raise LLMUnavailable(last_error) from e
        if resp.status_code in RETRY_STATUSES:
            last_error = f"{provider} returned HTTP {resp.status_code}: {_error_excerpt(resp)}"
            if not last:
                sleep(min(_retry_after(resp) * 2**attempt, MAX_BACKOFF_S))
                continue
            raise LLMUnavailable(last_error)
        if resp.status_code in (401, 403):
            raise LLMUnavailable(
                f"{provider} rejected the credentials (HTTP {resp.status_code}). Check {key_hint} in .env "
                "or use DE_LLM_PROVIDER=mock."
            )
        if resp.status_code >= 400:
            raise LLMUnavailable(f"{provider} returned HTTP {resp.status_code}: {_error_excerpt(resp)}")
        try:
            data = resp.json()
        except ValueError as e:
            raise LLMOutputInvalid(f"{provider} returned a non-JSON response body.") from e
        if not isinstance(data, dict):
            raise LLMOutputInvalid(f"{provider} returned an unexpected response shape.")
        return data
    raise LLMUnavailable(last_error or f"{provider} request failed.")  # pragma: no cover


def parse_json_text(text: str, provider: str) -> dict[str, Any]:
    """Parse a model's JSON text (tolerates a ```json fence or surrounding prose)."""
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        if s.startswith("json"):
            s = s[4:]
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        start, end = s.find("{"), s.rfind("}")
        if start < 0 or end <= start:
            raise LLMOutputInvalid(f"{provider} output is not JSON.", raw_output=text) from None
        try:
            obj = json.loads(s[start : end + 1])
        except json.JSONDecodeError as e:
            raise LLMOutputInvalid(f"{provider} output is not valid JSON: {e.msg}.", raw_output=text) from e
    if not isinstance(obj, dict):
        raise LLMOutputInvalid(f"{provider} output is not a JSON object.", raw_output=text)
    return obj


def as_int(v: Any) -> int:
    return int(v) if isinstance(v, int | float) else 0
