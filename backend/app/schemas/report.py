"""Validation report (FR-VAL-06): fixes, warnings, errors."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Fix(BaseModel):
    rule: str  # "V2".."V9" or "normalize"
    id: str  # node id the fix applies to
    field: str = "position"
    before: Any = None
    after: Any = None
    message: str = ""


class Issue(BaseModel):
    rule: str
    id: str | None = None
    path: str | None = None
    message: str


class ValidationReport(BaseModel):
    fixes: list[Fix] = Field(default_factory=list)
    warnings: list[Issue] = Field(default_factory=list)
    errors: list[Issue] = Field(default_factory=list)
    # look advice for the video model (L1–L3: palette, dark sky, nothing glowing); never fixed
    advice: list[Issue] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        """Human summary, e.g. '2 objects snapped to ground, 1 overlap resolved'."""
        names = {
            "V2": "snapped to ground",
            "V3": "placed on support",
            "V4": "overlap resolved",
            "V5": "clamped into bounds",
            "V6": "camera moved for line of sight",
            "V7": "camera moved out of object",
            "normalize": "defaults filled",
        }
        counts: dict[str, int] = {}
        for f in self.fixes:
            counts[f.rule] = counts.get(f.rule, 0) + 1
        parts = [f"{n} {names.get(r, r)}" for r, n in sorted(counts.items()) if r != "normalize"]
        if self.warnings:
            parts.append(f"{len(self.warnings)} warning(s)")
        return ", ".join(parts) if parts else "no fixes needed"
