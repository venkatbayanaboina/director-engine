"""Prompt and output moderation (FR-PLT-07).

- `Moderator` interface; `RuleModerator` = versioned rule policy (`policy_v1.json`): regexes with word
  boundaries, proximity rules (term A within N characters of term B) and hashed exact terms.
  Text is NFKC-normalized, lower-cased, whitespace-collapsed and common obfuscations are undone
  (`s3x` → `sex`, `p0rn` → `porn`, `n.u.d.e` → `nude`) before matching.
- Applied by the platform middleware to prompts (`scenes:generate`), chat-edit instructions and
  render `shot_prompt_override` (plus every string of imported scenes / patches); a block returns
  400 `content_blocked` and is logged (`platform_moderation_log`: decision, rule, policy version and
  a SHA-256 of the text — not the text itself, NFR-PRIV).
- `OutputModerator` (frames) is an interface; `PendingOutputModerator` allows and reports
  `pending=True` until a vision safety model is chosen (PENDING, docs/ops/production.md).
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal, Protocol

import numpy as np
import numpy.typing as npt

from app.platform.db import platform_id, utc_now
from app.store.db import Database

Decision = Literal["allow", "flag", "block"]
_RANK: Final[dict[str, int]] = {"allow": 0, "flag": 1, "block": 2}
_LEET: Final = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "@": "a", "$": "s", "7": "t"})
_SPACED_RE: Final = re.compile(r"\b(?:[a-z][.\-_*] ?){2,}[a-z]\b")


@dataclass(frozen=True)
class ModerationResult:
    decision: Decision
    category: str | None = None
    rule_id: str | None = None
    message: str = ""
    policy_version: str = ""
    matches: list[dict[str, str]] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return self.decision == "block"


class Moderator(Protocol):
    version: str

    def check_text(self, text: str) -> ModerationResult: ...


@dataclass(frozen=True)
class _Rule:
    id: str
    category: str
    action: Decision
    message: str
    pattern: re.Pattern[str] | None = None
    near_a: re.Pattern[str] | None = None
    near_b: re.Pattern[str] | None = None
    window: int = 0


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Cf")  # zero-width joiners etc.
    t = _SPACED_RE.sub(lambda m: re.sub(r"[.\-_* ]", "", m.group(0)), t)  # n.u.d.e -> nude
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _deleet(text: str) -> str:
    """Undo digit/symbol substitutions only inside words that mix letters and substitutes."""

    def fix(m: re.Match[str]) -> str:
        w = m.group(0)
        return w.translate(_LEET) if re.search(r"[a-z]", w) and re.search(r"[013457@$]", w) else w

    return re.sub(r"[a-z0-9@$]+", fix, text)


class RuleModerator:
    def __init__(self, policy: dict[str, Any]) -> None:
        self.version = str(policy["version"])
        self.rules: list[_Rule] = []
        for cat in policy["categories"]:
            for r in cat["rules"]:
                base = {
                    "id": r["id"],
                    "category": cat["id"],
                    "action": cat["action"],
                    "message": cat["message"],
                }
                if "near" in r:
                    near = r["near"]
                    self.rules.append(
                        _Rule(
                            **base,
                            near_a=re.compile(near["a"], re.I),
                            near_b=re.compile(near["b"], re.I),
                            window=int(near["window"]),
                        )
                    )
                else:
                    self.rules.append(_Rule(**base, pattern=re.compile(r["pattern"], re.I)))
        self.hashed_terms: set[str] = {str(h) for h in policy.get("hashed_terms", [])}

    @classmethod
    def from_file(cls, path: Path) -> RuleModerator:
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def check_text(self, text: str) -> ModerationResult:
        norm = normalize(text)
        variants = dict.fromkeys([norm, _deleet(norm)])
        best = ModerationResult("allow", policy_version=self.version)
        matches: list[dict[str, str]] = []
        for v in variants:
            for rule in self.rules:
                if self._match(rule, v):
                    matches.append({"category": rule.category, "rule_id": rule.id, "decision": rule.action})
                    if _RANK[rule.action] > _RANK[best.decision]:
                        best = ModerationResult(
                            rule.action, rule.category, rule.id, rule.message, self.version
                        )
            if self.hashed_terms:
                for tok in re.findall(r"[a-z]+", v):
                    if hashlib.sha256(tok.encode()).hexdigest() in self.hashed_terms:
                        matches.append({"category": "hate", "rule_id": "hashed-term", "decision": "block"})
                        best = ModerationResult(
                            "block", "hate", "hashed-term", "Hateful language is not allowed.", self.version
                        )
        return ModerationResult(
            best.decision, best.category, best.rule_id, best.message, self.version, matches
        )

    @staticmethod
    def _match(rule: _Rule, text: str) -> bool:
        if rule.pattern is not None:
            return rule.pattern.search(text) is not None
        assert rule.near_a is not None and rule.near_b is not None
        a_spans = [m.span() for m in rule.near_a.finditer(text)]
        if not a_spans:
            return False
        for mb in rule.near_b.finditer(text):
            for a0, a1 in a_spans:
                gap = max(mb.start() - a1, a0 - mb.end(), 0)
                if gap <= rule.window:
                    return True
        return False


def block_message(result: ModerationResult) -> str:
    return (
        f"This request was blocked by the content policy ({result.category}): {result.message} "
        "Rephrase the prompt without this content. If you think this is a mistake, contact support "
        f"with the request id (policy {result.policy_version})."
    )


def log_decision(
    db: Database, result: ModerationResult, *, principal: str | None, route: str, text: str
) -> None:
    db.execute(
        "INSERT INTO platform_moderation_log(id, created_at, principal, route, decision, category, rule_id, "
        "policy_version, text_sha256) VALUES (?,?,?,?,?,?,?,?,?)",
        (
            platform_id("mod"),
            utc_now(),
            principal,
            route,
            result.decision,
            result.category,
            result.rule_id,
            result.policy_version,
            hashlib.sha256(text.encode()).hexdigest(),
        ),
    )


# ---------------------------------------------------------------- request bodies
_GENERATE_RE: Final = re.compile(r"^/api/v1/projects/[^/]+/scenes:generate/?$")
_IMPORT_RE: Final = re.compile(r"^/api/v1/projects/[^/]+/scenes:import/?$")
_CHAT_RE: Final = re.compile(r"^/api/v1/scenes/[^/]+/chat-edit/?$")
_PATCH_RE: Final = re.compile(r"^/api/v1/scenes/[^/]+/patch/?$")
_RENDER_RE: Final = re.compile(r"^/api/v1/locks/[^/]+/shots/[^/]+/renders/?$")
MAX_TEXT: Final = 20_000


def moderated_route(method: str, path: str) -> bool:
    return method.upper() == "POST" and any(
        r.match(path) for r in (_GENERATE_RE, _IMPORT_RE, _CHAT_RE, _PATCH_RE, _RENDER_RE)
    )


def _strings(value: Any, out: list[str]) -> None:
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, dict):
        for v in value.values():
            _strings(v, out)
    elif isinstance(value, list):
        for v in value:
            _strings(v, out)


def texts_to_moderate(path: str, body: Any) -> list[str]:
    """User-authored text of a request body (fields per route; every string for imports/patches)."""
    if not isinstance(body, dict):
        return []
    out: list[str] = []
    if _GENERATE_RE.match(path):
        out += [str(body.get(k) or "") for k in ("prompt", "style")]
    elif _CHAT_RE.match(path):
        out.append(str(body.get("instruction") or ""))
    elif _RENDER_RE.match(path):
        out.append(str(body.get("shot_prompt_override") or ""))
    else:  # imports and patches carry free text in titles, prompts, descriptions
        _strings(body, out)
    joined = [t for t in out if t.strip()]
    total = 0
    clipped: list[str] = []
    for t in joined:
        clipped.append(t[: MAX_TEXT - total])
        total += len(clipped[-1])
        if total >= MAX_TEXT:
            break
    return clipped


# ---------------------------------------------------------------- outputs (PENDING model)
class OutputModerator(Protocol):
    version: str

    def check_frames(self, frames: list[npt.NDArray[np.uint8]]) -> ModerationResult: ...


class PendingOutputModerator:
    """Allows every output and says so. PENDING: a frame classifier (NSFW / gore / CSAM hash matching
    via an industry hash list such as PhotoDNA — requires an agreement) sampled at ~1 fps."""

    version = "output-pending"
    pending = True

    def check_frames(self, frames: list[npt.NDArray[np.uint8]]) -> ModerationResult:
        return ModerationResult("allow", None, None, "output moderation model PENDING", self.version)


def load_moderator(path: Path) -> RuleModerator:
    return RuleModerator.from_file(path)
