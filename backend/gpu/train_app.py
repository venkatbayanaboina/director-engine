"""Modal app for own-model training and serving (P7, tasks 7.2 / 7.4 / 7.5). **NOT YET RUN** — needs a
Modal account + token and an approved GPU budget (training/README.md has the cost estimate). Never
imported by the local test suite; excluded from mypy like the other gpu/ apps.

    modal volume put director-engine-train-data training/data/v1 /v1            # upload the dataset
    modal run backend/gpu/train_app.py::train_scene_director \
        --config training/configs/scene_director_qwen3_8b.yaml
    modal deploy backend/gpu/train_app.py                                     # serving endpoint
    export DE_LLM_PROVIDER=openai_compatible
    export DE_LLM_BASE_URL=https://<workspace>--director-engine-train-serve.modal.run/v1
    export DE_LLM_MODEL=scene-director

Functions
  train_scene_director  1×H100 80 GB (A100-80GB fallback), 24 h timeout, checkpoints on a Volume.
  train_adherence_lora  Wan 2.2 VACE depth-conditioned LoRA (training/adherence_lora/train_wan_lora.py).
  serve                 vLLM OpenAI-compatible server: base model + the LoRA adapter as
                        `scene-director`, structured output (guided JSON) on, scale to zero.
APIs assumed (TODO-verify on first deploy): modal >= 0.73 (`App`, `Image.add_local_dir`,
`Volume.from_name`, `@modal.web_server`, `scaledown_window`), vLLM >= 0.10 (`--enable-lora`,
`--lora-modules`, `--default-chat-template-kwargs`, `response_format: json_schema`).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import modal

APP_NAME = "director-engine-train"
REPO = "/repo"
CKPT = "/checkpoints"
DATA = "/data"
HF_CACHE = "/hf"
BASE_MODEL = "Qwen/Qwen3-8B"  # must match the config; checked again by training/models.py
ADAPTER_NAME = "scene-director"
ADAPTER_DIR = f"{CKPT}/scene-director-qwen3-8b-v1/final"
_ROOT = Path(__file__).resolve().parents[2]

train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.8.0",
        "transformers==4.57.1",
        "peft==0.17.1",
        "trl==0.24.0",
        "bitsandbytes==0.48.1",
        "datasets==4.2.0",
        "accelerate==1.10.1",
        "diffusers==0.43.0",
        "safetensors==0.6.2",
        "huggingface_hub[hf_transfer]==0.35.3",
        "pydantic==2.11.9",
        "pydantic-settings==2.11.0",
        "pyyaml==6.0.3",
        "numpy==2.2.6",
        "httpx==0.28.1",
        "opencv-python-headless==4.12.0.88",
        "pillow==11.3.0",
    )  # TODO-verify pins together on the first build
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": HF_CACHE, "PYTHONPATH": f"{REPO}:{REPO}/backend"})
    .add_local_dir(str(_ROOT / "training"), f"{REPO}/training", ignore=["data/**", "adherence_lora/out/**"])
    .add_local_dir(str(_ROOT / "backend" / "app"), f"{REPO}/backend/app")
    .add_local_dir(str(_ROOT / "eval"), f"{REPO}/eval", ignore=["reports/**"])
)
serve_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.11.0", "huggingface_hub[hf_transfer]==0.35.3")  # TODO-verify
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": HF_CACHE})
)
checkpoints = modal.Volume.from_name("director-engine-checkpoints", create_if_missing=True)
train_data = modal.Volume.from_name("director-engine-train-data", create_if_missing=True)
hf_cache = modal.Volume.from_name("director-engine-hf-cache", create_if_missing=True)
app = modal.App(APP_NAME)


@app.function(
    image=train_image,
    gpu="H100",  # "A100-80GB" also fits QLoRA 8B; H100 is ~1.5-2x faster per $ in our estimate
    timeout=24 * 3600,
    volumes={CKPT: checkpoints, DATA: train_data, HF_CACHE: hf_cache},
    retries=0,
)
def train_scene_director(config: str = "training/configs/scene_director_qwen3_8b.yaml") -> dict[str, Any]:
    import sys

    sys.path[:0] = [REPO, f"{REPO}/backend"]
    from training.train_qlora import dry_run, load_config, run_training

    cfg = load_config(Path(REPO) / config)
    plan = dry_run(cfg, Path(DATA))
    print(json.dumps(plan, indent=1))
    out = run_training(cfg, Path(DATA))
    checkpoints.commit()
    return {"adapter_dir": str(out), "plan": plan}


@app.function(
    image=train_image,
    gpu="H100",
    timeout=24 * 3600,
    volumes={CKPT: checkpoints, DATA: train_data, HF_CACHE: hf_cache},
    retries=0,
)
def train_adherence_lora(pairs_dir: str = f"{DATA}/adherence_pairs", steps: int = 1500) -> dict[str, Any]:
    import sys

    sys.path[:0] = [REPO, f"{REPO}/backend"]
    from training.adherence_lora.train_wan_lora import WanLoraConfig, run_training

    cfg = WanLoraConfig(pairs_dir=pairs_dir, output_dir=f"{CKPT}/wan-adherence-lora-v1", max_steps=steps)
    out = run_training(cfg)
    checkpoints.commit()
    return {"adapter_dir": str(out)}


@app.function(
    image=serve_image,
    gpu="L40S",  # 8B bf16 + LoRA + KV cache fits in 48 GB; ~$0.000542/s, scales to zero
    timeout=3600,
    scaledown_window=300,
    min_containers=0,
    volumes={CKPT: checkpoints, HF_CACHE: hf_cache},
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=8000, startup_timeout=900)
def serve() -> None:
    cmd = [
        "vllm",
        "serve",
        BASE_MODEL,
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--max-model-len",
        "8192",
        "--enable-lora",
        "--max-lora-rank",
        "32",
        "--lora-modules",
        f"{ADAPTER_NAME}={ADAPTER_DIR}",
        "--enable-prefix-caching",  # the fixed system prompts dominate prefill
        "--default-chat-template-kwargs",
        json.dumps({"enable_thinking": False}),
    ]
    subprocess.Popen(cmd)
