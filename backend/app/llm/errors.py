"""LLM gateway errors. Codes match the API error codes (docs/06-api-spec.md)."""

from __future__ import annotations

from typing import Any


class LLMError(Exception):
    code: str = "llm_error"

    def __init__(self, message: str, *, details: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: list[dict[str, Any]] = details or []

    def __repr__(self) -> str:
        return f"{type(self).__name__}(code={self.code!r}, message={self.message!r})"


class LLMUnavailable(LLMError):
    """Network error, timeout, 5xx/429 after retry, auth failure or missing configuration."""

    code = "llm_unavailable"


class LLMOutputInvalid(LLMError):
    """The model's output could not be turned into a valid scene / patch (after retries)."""

    code = "llm_output_invalid"

    def __init__(
        self,
        message: str,
        *,
        details: list[dict[str, Any]] | None = None,
        raw_output: str = "",
    ) -> None:
        super().__init__(message, details=details)
        self.raw_output = raw_output
