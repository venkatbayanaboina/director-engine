"""QLoRA SFT of the Scene-Director (FR-MDL-03, task 7.2). **NOT YET RUN** — needs a rented GPU + budget.

    # on the Mac (no GPU, no downloads): validate config + data, print plan and cost estimate
    .venv/bin/python training/train_qlora.py --config training/configs/scene_director_qwen3_8b.yaml --dry-run
    # on the GPU worker (backend/gpu/train_app.py calls run_training):
    python training/train_qlora.py --config ... [--data-root /data]
    # after serving the adapter with vLLM (OpenAI-compatible), evaluate it:
    python training/train_qlora.py --config ... --eval-only --endpoint https://.../v1

Stack (GPU image only): torch, transformers, peft, trl, bitsandbytes, datasets, accelerate. All of them
are imported inside functions, so this module imports, lints and type-checks without them.
Base model must pass training/models.py (Apache-2.0 allowlist; Qwen2.5-3B/72B, Llama, NC and closed
models are refused). Data: chat-format JSONL from training/dataset_gen.py, converted to
prompt/completion so the loss covers only the assistant JSON.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from collections.abc import Iterator  # noqa: E402
from typing import Any  # noqa: E402

from pydantic import BaseModel, ConfigDict, Field, field_validator  # noqa: E402

from training.common import ROOT, read_jsonl  # noqa: E402
from training.models import check_base_model  # noqa: E402

TRAINER_VERSION = "qlora-sft-1"


class _C(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataCfg(_C):
    dir: str
    train: str = "train.jsonl.gz"
    eval: str = "heldout.jsonl.gz"
    max_eval_samples: int = 400
    system_profile: str = "compact"  # must equal the dataset manifest's; the adapter is served with it


class QuantCfg(_C):
    load_in_4bit: bool = True
    quant_type: str = "nf4"
    double_quant: bool = True
    compute_dtype: str = "bfloat16"


class LoraCfg(_C):
    r: int = Field(32, ge=1, le=512)
    alpha: int = Field(64, ge=1)
    dropout: float = Field(0.05, ge=0, lt=1)
    bias: str = "none"
    target_modules: list[str]


class TrainCfg(_C):
    epochs: float = Field(3, gt=0)
    learning_rate: float = Field(2e-4, gt=0)
    lr_scheduler: str = "cosine"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    per_device_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 4096
    packing: bool = True
    completion_only_loss: bool = True
    gradient_checkpointing: bool = True
    bf16: bool = True
    seed: int = 0
    logging_steps: int = 10
    eval_steps: int = 250
    save_steps: int = 500
    save_total_limit: int = 3


class EvalCfg(_C):
    served_model_name: str = "scene-director"
    suites: list[str] = Field(default_factory=lambda: ["ev1", "ev2"])
    limit: int | None = None
    heldout_reward_samples: int = 200


class CostCfg(_C):
    gpu: str = "H100"
    usd_per_second: tuple[float, float] = (0.001097, 0.00119)
    tokens_per_second: tuple[float, float] = (2500.0, 4500.0)
    overhead_factor: float = 1.15


class TrainConfig(_C):
    run_name: str
    task: str = "scene_director"
    base_model: str
    base_revision: str = "main"
    data: DataCfg
    quantization: QuantCfg = Field(default_factory=QuantCfg)
    lora: LoraCfg
    training: TrainCfg = Field(default_factory=TrainCfg)
    chat_template: dict[str, Any] = Field(default_factory=lambda: {"enable_thinking": False})
    output_dir: str
    eval: EvalCfg = Field(default_factory=EvalCfg)
    cost: CostCfg = Field(default_factory=CostCfg)

    @field_validator("base_model")
    @classmethod
    def _allowed(cls, v: str) -> str:
        check_base_model(v, "scene_director")
        return v

    def data_path(self, name: str, data_root: Path | None = None) -> Path:
        base = Path(self.data.dir)
        if data_root is not None:
            base = data_root / base.name
        elif not base.is_absolute():
            base = ROOT / base
        return base / name


def load_config(path: Path) -> TrainConfig:
    import yaml  # type: ignore[import-untyped]

    return TrainConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


# ---------------------------------------------------------------- cost estimate
def estimate_cost(
    train_tokens_per_epoch: float,
    epochs: float,
    tokens_per_second: tuple[float, float],
    usd_per_second: tuple[float, float],
    overhead_factor: float = 1.0,
) -> dict[str, float]:
    """GPU hours and USD range: tokens·epochs / throughput × overhead × price (estimate only)."""
    total = train_tokens_per_epoch * epochs
    s_lo = total / tokens_per_second[1] * overhead_factor
    s_hi = total / tokens_per_second[0] * overhead_factor
    return {
        "train_tokens_total": total,
        "gpu_hours_low": round(s_lo / 3600, 2),
        "gpu_hours_high": round(s_hi / 3600, 2),
        "usd_low": round(s_lo * usd_per_second[0], 2),
        "usd_high": round(s_hi * usd_per_second[1], 2),
    }


def dataset_tokens(cfg: TrainConfig, data_root: Path | None = None) -> tuple[int, int]:
    """(samples, approx tokens) of the train split, from the dataset manifest when present."""
    man = cfg.data_path("manifest.json", data_root)
    if man.is_file():
        tr = json.loads(man.read_text(encoding="utf-8"))["splits"]["train"]
        return int(tr["samples"]), int(tr["approx_tokens_total"])
    n, chars = 0, 0
    for row in read_jsonl(cfg.data_path(cfg.data.train, data_root)):
        n += 1
        chars += sum(len(m["content"]) for m in row["messages"])
    return n, round(chars / 3.6)


# ---------------------------------------------------------------- data
def to_prompt_completion(row: dict[str, Any]) -> dict[str, Any]:
    """Chat row -> TRL conversational prompt/completion (loss only on the completion)."""
    msgs = row["messages"]
    if [m["role"] for m in msgs] != ["system", "user", "assistant"]:
        raise ValueError(f"sample {row.get('meta', {}).get('id')}: expected system, user, assistant")
    json.loads(msgs[2]["content"])  # targets must be JSON
    return {"prompt": msgs[:2], "completion": msgs[2:], "id": row.get("meta", {}).get("id", "")}


def iter_examples(path: Path, limit: int | None = None) -> Iterator[dict[str, Any]]:
    for n, row in enumerate(read_jsonl(path)):
        if limit is not None and n >= limit:
            return
        yield to_prompt_completion(row)


def dry_run(cfg: TrainConfig, data_root: Path | None = None) -> dict[str, Any]:
    train_path = cfg.data_path(cfg.data.train, data_root)
    eval_path = cfg.data_path(cfg.data.eval, data_root)
    for p in (train_path, eval_path):
        if not p.is_file():
            raise FileNotFoundError(f"{p} missing: run training/dataset_gen.py first")
    checked = sum(1 for _ in iter_examples(train_path, limit=200))
    man = cfg.data_path("manifest.json", data_root)
    if man.is_file():
        got = json.loads(man.read_text(encoding="utf-8")).get("system_profile", "full")
        if got != cfg.data.system_profile:
            raise ValueError(
                f"dataset system profile {got!r} != config data.system_profile {cfg.data.system_profile!r}"
            )
    n, tokens = dataset_tokens(cfg, data_root)
    t = cfg.training
    eff_batch = t.per_device_batch_size * t.gradient_accumulation_steps
    steps = (
        math.ceil(tokens / (t.max_seq_length * eff_batch) * t.epochs)
        if t.packing
        else math.ceil(n / eff_batch * t.epochs)
    )
    cost = estimate_cost(
        tokens, t.epochs, cfg.cost.tokens_per_second, cfg.cost.usd_per_second, cfg.cost.overhead_factor
    )
    return {
        "status": "NOT YET RUN",
        "run_name": cfg.run_name,
        "base_model": cfg.base_model,
        "license": check_base_model(cfg.base_model, cfg.task),
        "system_profile": cfg.data.system_profile,
        "train_samples": n,
        "approx_train_tokens_per_epoch": tokens,
        "checked_rows": checked,
        "optimizer_steps": steps,
        "cost_estimate": {"gpu": cfg.cost.gpu, **cost},
    }


# ---------------------------------------------------------------- training (GPU only)
def check_template_alignment(tokenizer: Any, example: dict[str, Any], chat_kwargs: dict[str, Any]) -> None:
    """The rendered training text must start with the exact inference prompt (same template/kwargs)."""
    prompt = tokenizer.apply_chat_template(
        example["prompt"], tokenize=False, add_generation_prompt=True, **chat_kwargs
    )
    full = tokenizer.apply_chat_template(
        example["prompt"] + example["completion"], tokenize=False, add_generation_prompt=False, **chat_kwargs
    )
    if not str(full).startswith(str(prompt)):
        raise RuntimeError(
            "chat template mismatch: the training text does not start with the inference prompt; "
            "check chat_template kwargs (Qwen3 enable_thinking) before spending GPU time"
        )


def run_training(cfg: TrainConfig, data_root: Path | None = None) -> Path:  # pragma: no cover - GPU only
    import torch  # type: ignore[import-not-found]
    from datasets import Dataset  # type: ignore[import-not-found]
    from peft import LoraConfig  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore[import-not-found]
    from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]

    check_base_model(cfg.base_model, cfg.task)
    t = cfg.training
    tok = AutoTokenizer.from_pretrained(cfg.base_model, revision=cfg.base_revision)
    train_rows = list(iter_examples(cfg.data_path(cfg.data.train, data_root)))
    eval_rows = list(iter_examples(cfg.data_path(cfg.data.eval, data_root), cfg.data.max_eval_samples))
    check_template_alignment(tok, train_rows[0], cfg.chat_template)
    q = cfg.quantization
    quant = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=q.quant_type,
            bnb_4bit_use_double_quant=q.double_quant,
            bnb_4bit_compute_dtype=getattr(torch, q.compute_dtype),
        )
        if q.load_in_4bit
        else None
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        revision=cfg.base_revision,
        quantization_config=quant,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    lora = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        bias=cfg.lora.bias,
        target_modules=cfg.lora.target_modules,
        task_type="CAUSAL_LM",
    )
    args = SFTConfig(  # TODO-verify field names against the pinned TRL version on first run
        output_dir=cfg.output_dir,
        run_name=cfg.run_name,
        num_train_epochs=t.epochs,
        learning_rate=t.learning_rate,
        lr_scheduler_type=t.lr_scheduler,
        warmup_ratio=t.warmup_ratio,
        weight_decay=t.weight_decay,
        per_device_train_batch_size=t.per_device_batch_size,
        per_device_eval_batch_size=t.per_device_batch_size,
        gradient_accumulation_steps=t.gradient_accumulation_steps,
        max_length=t.max_seq_length,
        packing=t.packing,
        completion_only_loss=t.completion_only_loss,
        gradient_checkpointing=t.gradient_checkpointing,
        bf16=t.bf16,
        seed=t.seed,
        logging_steps=t.logging_steps,
        eval_strategy="steps",
        eval_steps=t.eval_steps,
        save_steps=t.save_steps,
        save_total_limit=t.save_total_limit,
        report_to="none",
        chat_template_kwargs=cfg.chat_template,
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=Dataset.from_list(eval_rows),
        processing_class=tok,
        peft_config=lora,
    )
    trainer.train()
    out = Path(cfg.output_dir) / "final"
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    (out / "de_training.json").write_text(
        json.dumps({"trainer": TRAINER_VERSION, "config": cfg.model_dump(mode="json")}, indent=1),
        encoding="utf-8",
    )
    return out


# ---------------------------------------------------------------- evaluation (needs a served endpoint)
def evaluate_endpoint(
    cfg: TrainConfig, endpoint: str, baseline: str = "mock", out_dir: Path | None = None
) -> dict[str, Any]:
    """EV-1/EV-2 vs a baseline provider (eval/model_compare.py) + mean validator reward on held-out rows."""
    from pydantic import SecretStr

    from app.llm.gateway import get_provider
    from app.llm.providers.openai import OpenAICompatibleProvider
    from app.llm.schema_utils import editor_json_schema, planner_json_schema
    from training.common import EVAL_DIR
    from training.reward import sample_reward

    sys.path.insert(0, str(EVAL_DIR))
    import model_compare

    own = OpenAICompatibleProvider(
        api_key=SecretStr("unused"), model=cfg.eval.served_model_name, base_url=endpoint, timeout_s=120.0
    )
    base = get_provider(baseline)
    report = model_compare.compare(base, own, suites=cfg.eval.suites, limit=cfg.eval.limit, out_dir=out_dir)
    rewards: dict[str, list[float]] = {"plan": [], "edit": []}
    for n, row in enumerate(read_jsonl(cfg.data_path(cfg.data.eval))):
        if n >= cfg.eval.heldout_reward_samples:
            break
        meta = row["meta"]
        system, user = row["messages"][0]["content"], row["messages"][1]["content"]
        plan = meta["task"] == "plan"
        schema = planner_json_schema() if plan else editor_json_schema()
        try:
            res = own.generate_json(
                system,
                user,
                schema,
                schema_name="SceneGraph" if plan else "ChatEditResult",
                max_tokens=8000,
                temperature=0.0,
            )
            rewards[meta["task"]].append(sample_reward(res.text, meta).total)
        except Exception:
            rewards[meta["task"]].append(0.0)
    report["heldout_reward"] = {k: (sum(v) / len(v) if v else None) for k, v in rewards.items()}
    return dict(report)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=None, help="dataset parent dir on the GPU volume")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--endpoint", default=None, help="OpenAI-compatible base URL of the served adapter")
    ap.add_argument("--baseline", default="mock")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.dry_run:
        print(json.dumps(dry_run(cfg, a.data_root), indent=1))
        return 0
    if a.eval_only:
        if not a.endpoint:
            ap.error("--eval-only needs --endpoint")
        print(json.dumps(evaluate_endpoint(cfg, a.endpoint, a.baseline), indent=1, default=str)[:4000])
        return 0
    out = run_training(cfg, a.data_root)
    print(f"adapter saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
