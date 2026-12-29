"""P7 QLoRA trainer (config, data conversion, cost arithmetic, dry run) and model comparison (mock vs mock).

Nothing here imports torch/transformers/trl; the GPU code paths are never run locally.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(ROOT / "eval"))

import model_compare as mc  # noqa: E402
import pytest  # noqa: E402
import yaml  # type: ignore[import-untyped]  # noqa: E402
from pydantic import ValidationError  # noqa: E402
from training.common import write_jsonl  # noqa: E402
from training.train_qlora import (  # noqa: E402
    TrainConfig,
    check_template_alignment,
    dry_run,
    estimate_cost,
    load_config,
    to_prompt_completion,
)

from app.llm.providers.mock import MockProvider  # noqa: E402

CONFIG = ROOT / "training" / "configs" / "scene_director_qwen3_8b.yaml"


def test_config_loads_and_is_allowlisted() -> None:
    cfg = load_config(CONFIG)
    assert cfg.base_model == "Qwen/Qwen3-8B" and cfg.quantization.load_in_4bit
    assert cfg.chat_template["enable_thinking"] is False
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["base_model"] = "meta-llama/Llama-3.1-8B-Instruct"
    with pytest.raises(ValidationError):
        TrainConfig.model_validate(raw)


def test_cost_arithmetic() -> None:
    est = estimate_cost(43_092_771, 3, (2500.0, 4500.0), (0.001097, 0.00119), overhead_factor=1.0)
    # 129.28M tokens / 4500 tok/s = 28,728 s (7.98 h) x $0.001097 = $31.51
    # 129.28M tokens / 2500 tok/s = 51,711 s (14.36 h) x $0.00119 = $61.54
    assert est["gpu_hours_low"] == pytest.approx(7.98, abs=0.01)
    assert est["gpu_hours_high"] == pytest.approx(14.36, abs=0.01)
    assert est["usd_low"] == pytest.approx(31.51, abs=0.02)
    assert est["usd_high"] == pytest.approx(61.54, abs=0.02)


def _row(i: int) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": f"prompt {i}"},
            {"role": "assistant", "content": json.dumps({"objects": [], "i": i})},
        ],
        "meta": {"id": f"s{i}", "task": "plan"},
    }


def test_prompt_completion_and_dry_run(tmp_path: Path) -> None:
    pc = to_prompt_completion(_row(1))
    assert [m["role"] for m in pc["prompt"]] == ["system", "user"] and pc["completion"][0][
        "role"
    ] == "assistant"
    with pytest.raises(ValueError):
        to_prompt_completion({"messages": [{"role": "user", "content": "x"}]})
    data = tmp_path / "v1"
    write_jsonl(data / "train.jsonl.gz", [_row(i) for i in range(20)], gz=True)
    write_jsonl(data / "heldout.jsonl.gz", [_row(i) for i in range(3)], gz=True)
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["data"]["dir"] = str(data)
    plan = dry_run(TrainConfig.model_validate(raw))
    assert plan["status"] == "NOT YET RUN" and plan["train_samples"] == 20
    assert plan["cost_estimate"]["usd_low"] >= 0 and plan["system_profile"] == "compact"
    (data / "manifest.json").write_text(
        json.dumps(
            {"system_profile": "full", "splits": {"train": {"samples": 20, "approx_tokens_total": 900}}}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="system profile"):
        dry_run(TrainConfig.model_validate(raw))


class _FakeTokenizer:
    def __init__(self, think_tag_on_prompt: bool) -> None:
        self.think = think_tag_on_prompt

    def apply_chat_template(
        self, messages: list[dict[str, str]], *, tokenize: bool, add_generation_prompt: bool, **kw: Any
    ) -> str:
        text = "".join(
            f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages if m["role"] != "assistant"
        )
        if add_generation_prompt:
            return text + "<assistant>" + ("<think></think>" if self.think else "")
        return text + "".join(f"<assistant>{m['content']}" for m in messages if m["role"] == "assistant")


def test_template_alignment_check() -> None:
    ex = to_prompt_completion(_row(2))
    check_template_alignment(_FakeTokenizer(False), ex, {"enable_thinking": False})
    with pytest.raises(RuntimeError, match="template mismatch"):
        check_template_alignment(_FakeTokenizer(True), ex, {"enable_thinking": False})


def test_model_compare_mock_vs_mock(tmp_path: Path) -> None:
    out = tmp_path / "cmp.md"
    rep = mc.compare(MockProvider(), MockProvider(), suites=["ev1", "ev2"], limit=4, out_md=out)
    fa, fb = rep["metrics"]["a"], rep["metrics"]["b"]
    for k in ("json_validity", "object_recall", "edit_accuracy"):
        assert fa[k] == fb[k], k
    assert fa["calls"] == fb["calls"] > 0 and fa["usd_per_call"] == 0.0
    assert fa["llm_latency_p50_ms"] is not None and fa["llm_latency_p95_ms"] >= fa["llm_latency_p50_ms"]
    assert out.is_file() and out.with_suffix(".json").is_file()
    assert "| json_validity |" in out.read_text(encoding="utf-8")


def test_model_compare_cost_and_verdict() -> None:
    call = mc.Call("SceneGraph", 1000.0, 2000.0, 3000, 500, True)
    api = mc.call_cost(call, {"usd_per_1m_input": 1.0, "usd_per_1m_output": 4.0})
    assert api == pytest.approx((3000 * 1.0 + 500 * 4.0) / 1e6)
    gpu = mc.call_cost(call, {"gpu_usd_per_s": 0.000542, "concurrency": 8.0})
    assert gpu == pytest.approx(2.0 * 0.000542 / 8)
    assert mc.call_cost(call, None) is None
    a = {"json_validity": 98.0, "edit_accuracy": 90.0, "llm_latency_p50_ms": 4000.0, "usd_per_call": 0.002}
    assert "met" in mc.verdict(a, {**a, "llm_latency_p50_ms": 1500.0}) and "not met" not in mc.verdict(
        a, {**a, "llm_latency_p50_ms": 1500.0}
    )
    assert "below A" in mc.verdict(a, {**a, "json_validity": 90.0})
    assert "not met" in mc.verdict(a, dict(a))
