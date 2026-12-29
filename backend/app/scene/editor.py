"""Chat editor (FR-EDT-03): scene summary + instruction -> LLM -> patch ops that apply cleanly.

The ops are checked with `apply_patch` (atomic); on PatchError the error is appended and the call
retried (at most 2 retries). The validator is NOT run here; the caller applies + validates.
LLM output is untrusted data: only parsed into PatchOp models, never executed (NFR-SEC-02).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ValidationError

from app.llm.errors import LLMOutputInvalid, LLMUnavailable
from app.llm.gateway import LLMProvider
from app.llm.prompting import (
    EDITOR_PROMPT_VERSION,
    editor_prompt_version,
    editor_system_prompt,
    editor_user_message,
    prompt_hash,
    with_errors,
)
from app.llm.schema_utils import editor_json_schema
from app.scene.patch_engine import PatchError, apply_patch, error_path
from app.scene.summary import scene_summary_json
from app.schemas.patch import ChatEditResult, PatchOp
from app.schemas.scene import SceneGraph

PROMPT_VERSION = EDITOR_PROMPT_VERSION
MAX_RETRIES = 2
MAX_TOKENS = 4000
TEMPERATURE = 0.0
NO_EDIT_HINT = "I couldn't map that instruction to an edit; try 'move the car left by 2 m'."

LogFn = Callable[[dict[str, Any]], None]


class EditResult(BaseModel):
    ops: list[PatchOp]
    assistant_message: str
    raw_output: str
    attempts: int
    timings_ms: dict[str, float]
    model: str
    provider: str


def _parse_ops(parsed: dict[str, Any] | None) -> tuple[ChatEditResult | None, list[str], str | None]:
    """-> (result, errors, no-edit message). An empty ops list is a deliberate 'cannot map' answer."""
    if parsed is None:
        return None, ["output is not a JSON object"], None
    ops = parsed.get("ops")
    msg = parsed.get("assistant_message")
    if isinstance(ops, list) and not ops:
        text = msg.strip() if isinstance(msg, str) and msg.strip() else NO_EDIT_HINT
        return None, [], text
    try:
        return ChatEditResult.model_validate(parsed), [], None
    except ValidationError as e:
        errs = [f"{error_path(err['loc'])}: {err['msg']}" for err in e.errors(include_url=False)[:30]]
        return None, errs, None


def chat_edit(
    scene: SceneGraph,
    instruction: str,
    *,
    provider: LLMProvider,
    log: LogFn | None = None,
) -> EditResult:
    t_total = time.perf_counter()
    timings = {"llm": 0.0, "apply": 0.0, "total": 0.0}
    system = editor_system_prompt()
    base_user = editor_user_message(scene_summary_json(scene), instruction)
    user = base_user
    schema = editor_json_schema()
    errors: list[str] = []
    raw = ""
    for attempt in range(1, MAX_RETRIES + 2):
        if errors:
            user = with_errors(base_user, errors, raw)
        entry: dict[str, Any] = {
            "purpose": "chat_edit",
            "provider": getattr(provider, "name", "unknown"),
            "prompt_version": editor_prompt_version(),
            "prompt_hash": prompt_hash(system, user),
            "attempt": attempt,
            "scene_id": scene.scene_id,
        }
        t0 = time.perf_counter()
        try:
            result = provider.generate_json(
                system,
                user,
                schema,
                schema_name="ChatEditResult",
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
            )
        except LLMUnavailable as e:
            _emit(
                log,
                {
                    **entry,
                    "ok": False,
                    "error": e.code,
                    "errors": [e.message],
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                },
            )
            raise
        except LLMOutputInvalid as e:
            timings["llm"] += (time.perf_counter() - t0) * 1000.0
            raw, errors = e.raw_output, [e.message]
            _emit(
                log,
                {
                    **entry,
                    "ok": False,
                    "raw_output": raw,
                    "errors": errors,
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                },
            )
            continue
        timings["llm"] += (time.perf_counter() - t0) * 1000.0
        raw = result.text
        entry.update(
            model=result.model,
            provider=result.provider,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            latency_ms=result.latency_ms,
            raw_output=raw,
        )
        parsed, errors, no_edit = _parse_ops(result.parsed)
        if no_edit is not None:
            _emit(log, {**entry, "ok": False, "errors": [no_edit]})
            raise LLMOutputInvalid(no_edit, details=[{"message": no_edit}], raw_output=raw)
        if parsed is not None:
            ta = time.perf_counter()
            try:
                apply_patch(scene, parsed.ops)
            except PatchError as e:
                errors = [f"{e.code}: {e.message}"] + [
                    f"{d.get('path', '')} {d.get('message', '')}".strip() for d in e.details[:10]
                ]
            timings["apply"] += (time.perf_counter() - ta) * 1000.0
        _emit(log, {**entry, "ok": not errors, "errors": errors})
        if parsed is not None and not errors:
            timings["total"] = (time.perf_counter() - t_total) * 1000.0
            return EditResult(
                ops=list(parsed.ops),
                assistant_message=parsed.assistant_message,
                raw_output=raw,
                attempts=attempt,
                timings_ms={k: round(v, 3) for k, v in timings.items()},
                model=result.model,
                provider=result.provider,
            )
    raise LLMOutputInvalid(
        f"The model could not produce a valid edit after {MAX_RETRIES + 1} attempts: "
        + "; ".join(errors[:3]),
        details=[{"message": e} for e in errors[:30]],
        raw_output=raw,
    )


def _emit(log: LogFn | None, entry: dict[str, Any]) -> None:
    if log is not None:
        log(entry)
