"""License-clean teacher hook (FR-MDL-02 task 7.1d, CMP-03, docs/09 §2.1). DISABLED by default.

A teacher model may only PARAPHRASE procedural prompts; scene/patch targets always come from the
procedural generator + validator. Only the approved teachers are accepted:
  - Qwen3-Coder-30B-A3B (Apache-2.0)   - DeepSeek-V3.2 (MIT)
served behind an OpenAI-compatible endpoint (e.g. vLLM on a rented GPU, or the vendor's own API for
DeepSeek). CMP-03: outputs of closed APIs (OpenAI, Anthropic, Google) must never become training
data, so `check_teacher` refuses their hosts and model names outright (hard guard, not a warning).

Environment (all optional; nothing is called unless DE_TEACHER_ENABLED=1):
  DE_TEACHER_ENABLED=1   DE_TEACHER_BASE_URL=http://host:8001/v1
  DE_TEACHER_MODEL=Qwen/Qwen3-Coder-30B-A3B-Instruct
  DE_TEACHER_API_KEY=... (optional)   DE_TEACHER_TIMEOUT_S=60
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx

TEACHER_HOOK_VERSION = "teacher-hook-1"
APPROVED_TEACHERS: dict[str, str] = {
    # normalized model-id substring -> license
    "qwen3coder30ba3b": "Apache-2.0",
    "deepseekv32": "MIT",
}
BLOCKED_HOST_SUFFIXES = (
    "openai.com",
    "openai.azure.com",
    "chatgpt.com",
    "anthropic.com",
    "claude.ai",
    "googleapis.com",
    "google.com",
    "gemini.google",
    "aistudio.google.com",
    "amazonaws.com",  # Bedrock serves Anthropic models
    "x.ai",
)
BLOCKED_MODEL_RE = re.compile(
    r"(^|[/:_\-\s])(gpt|chatgpt|o1|o3|o4|davinci|claude|anthropic|gemini|bard|palm|bison|grok)",
    re.IGNORECASE,
)
PARAPHRASE_SYSTEM = (
    "You rewrite short film-shot descriptions for a 3D scene generator. Return JSON "
    '{"paraphrases": ["...", ...]}. Keep every object, every count, the time of day, the weather, '
    "the camera move, lens and duration exactly; change only wording, order and style. No new objects."
)


class TeacherRefused(Exception):
    """The configured teacher is not license-clean (CMP-03) or not approved (docs/09 §2.1)."""


def _norm_model(model: str) -> str:
    return re.sub(r"[^a-z0-9]", "", model.lower())


def check_teacher(base_url: str, model: str) -> str:
    """Raise TeacherRefused unless (base_url, model) is an approved, license-clean teacher.

    Returns the teacher's license."""
    host = (urlparse(base_url).hostname or "").lower()
    if not host:
        raise TeacherRefused(f"teacher base URL {base_url!r} has no host")
    for suffix in BLOCKED_HOST_SUFFIXES:
        if host == suffix or host.endswith("." + suffix) or suffix in host:
            raise TeacherRefused(
                f"teacher host {host!r} is a closed-API provider; "
                "its outputs must never be training data (CMP-03)"
            )
    if BLOCKED_MODEL_RE.search(model):
        raise TeacherRefused(f"teacher model {model!r} is a closed-API model (CMP-03)")
    norm = _norm_model(model)
    for key, lic in APPROVED_TEACHERS.items():
        if key in norm:
            return lic
    raise TeacherRefused(
        f"teacher model {model!r} is not approved; use Qwen3-Coder-30B-A3B or DeepSeek-V3.2 (docs/09 §2.1)"
    )


def _keeps(text: str, words: list[str]) -> bool:
    low = text.lower()
    return all(w.lower().split()[-1][:5] in low for w in words if w)


@dataclass
class TeacherClient:
    base_url: str
    model: str
    api_key: str | None = None
    timeout_s: float = 60.0
    transport: httpx.BaseTransport | None = None

    def __post_init__(self) -> None:
        self.license = check_teacher(self.base_url, self.model)

    def __repr__(self) -> str:
        key_set = self.api_key is not None
        return f"TeacherClient(model={self.model!r}, base_url={self.base_url!r}, key_set={key_set})"

    def paraphrase(self, prompt: str, n: int, must_keep: list[str]) -> list[str]:
        """Up to n paraphrases that still mention every word in `must_keep` (others are dropped)."""
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": PARAPHRASE_SYSTEM},
                {"role": "user", "content": f"Give {n} paraphrases of: {prompt}"},
            ],
            "temperature": 0.8,
            "max_tokens": 800,
            "response_format": {"type": "json_object"},
        }
        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"
        url = self.base_url.rstrip("/") + "/chat/completions"
        with httpx.Client(timeout=self.timeout_s, transport=self.transport, follow_redirects=False) as client:
            resp = client.post(url, json=body, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        served = str(data.get("model") or self.model)
        check_teacher(self.base_url, served)  # the server must not have swapped in another model
        try:
            content = data["choices"][0]["message"]["content"]
            items = json.loads(content).get("paraphrases", [])
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            return []
        out: list[str] = []
        for t in items if isinstance(items, list) else []:
            if not isinstance(t, str):
                continue
            t = " ".join(t.split())
            if 10 <= len(t) <= 1500 and t.lower() != prompt.lower() and _keeps(t, must_keep) and "{" not in t:
                out.append(t)
        return out[:n]


def teacher_from_env(env: dict[str, str] | None = None) -> TeacherClient | None:
    """The configured teacher, or None when disabled. Raises TeacherRefused for a non-approved teacher."""
    e = env if env is not None else dict(os.environ)
    if e.get("DE_TEACHER_ENABLED", "0").strip().lower() not in ("1", "true", "yes"):
        return None
    base_url = e.get("DE_TEACHER_BASE_URL", "").strip()
    model = e.get("DE_TEACHER_MODEL", "").strip()
    if not base_url or not model:
        raise TeacherRefused("DE_TEACHER_ENABLED=1 needs DE_TEACHER_BASE_URL and DE_TEACHER_MODEL")
    return TeacherClient(
        base_url=base_url,
        model=model,
        api_key=e.get("DE_TEACHER_API_KEY") or None,
        timeout_s=float(e.get("DE_TEACHER_TIMEOUT_S", "60")),
    )
