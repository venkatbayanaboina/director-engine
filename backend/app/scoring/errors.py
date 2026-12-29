"""Scoring errors (docs/06 §2 codes)."""

from __future__ import annotations


class ScoringError(Exception):
    """code: ``gpu_unavailable`` | ``blocked_model`` | ``invalid_input``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
