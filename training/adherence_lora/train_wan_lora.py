"""Wan 2.2 VACE depth-conditioned adherence LoRA (task 7.5, FR-MDL-04). **NOT YET RUN** — GPU + budget.

    # Mac: validate pairs + config, print plan and cost estimate (no torch/diffusers needed)
    .venv/bin/python training/adherence_lora/train_wan_lora.py \
        --pairs training/adherence_lora/out/sample --dry-run
    # GPU worker (backend/gpu/train_app.py::train_adherence_lora):
    python training/adherence_lora/train_wan_lora.py --pairs /data/adherence_pairs --steps 2000
    # after both variants rendered EV-3 through the video pipeline + scorer:
    .venv/bin/python training/adherence_lora/train_wan_lora.py --delta-cls baseline.json lora.json

Training (flow matching, as Wan is trained): VAE-encode the target clip x0, sample t ~ U(0,1) (shifted),
x_t = (1 − t)·x0 + t·ε, the transformer predicts v = ε − x0 given (x_t, t, prompt embedding, VACE
context = VAE-encoded depth video [+ edge]); loss = MSE(v̂, v). Only LoRA weights on the transformer's
attention/FFN projections train; text encoder, VAE and VACE blocks stay frozen. torch / diffusers /
peft are imported inside run_training only (GPU image).

Measure plan (FR-MDL-04 acceptance): render all 20 EV-3 scenes with the same seeds through the
production Wan VACE backend twice — base vs base+LoRA — score every clip with app.scoring.camera_lock
(score_video against the scene's pass set), then `delta_cls()` gives the paired mean ΔCLS with a
bootstrap 95% CI. Ship the LoRA only if the CI lower bound > 0 and the reject rate does not rise.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
from typing import Any  # noqa: E402

from pydantic import BaseModel, ConfigDict, Field, field_validator  # noqa: E402

from training.models import check_base_model  # noqa: E402

WAN_TRAINER_VERSION = "wan-lora-1"


class WanLoraConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_model: str = (
        "Wan-AI/Wan2.1-VACE-14B-diffusers"  # TODO: switch to the Wan 2.2 VACE diffusers id once pinned
    )
    base_revision: str = "main"  # TODO: pin
    pairs_dir: str
    output_dir: str
    conditioning: list[str] = Field(default_factory=lambda: ["depth"])
    rank: int = Field(32, ge=1, le=256)
    alpha: int = 32
    target_modules: list[str] = Field(
        default_factory=lambda: ["to_q", "to_k", "to_v", "to_out.0", "ffn.net.0.proj", "ffn.net.2"]
    )
    learning_rate: float = 1e-4
    max_steps: int = Field(1500, ge=1)
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    resolution: tuple[int, int] = (832, 480)
    num_frames: int = 49  # 4k+1 frames for the Wan VAE
    timestep_shift: float = 5.0
    seed: int = 0
    save_steps: int = 500
    seconds_per_step: tuple[float, float] = (6.0, 12.0)  # estimate, 1×H100, 14B, 480p, 49 frames, bf16
    usd_per_second: tuple[float, float] = (0.001097, 0.00119)

    @field_validator("base_model")
    @classmethod
    def _allowed(cls, v: str) -> str:
        check_base_model(v, "adherence_lora")
        return v


def load_pairs(pairs_dir: Path) -> list[dict[str, Any]]:
    """pair.json files under `pairs_dir`, each checked for matching control/target frame lists."""
    pairs: list[dict[str, Any]] = []
    for pj in sorted(pairs_dir.glob("pair_*/pair.json")):
        pair: dict[str, Any] = json.loads(pj.read_text(encoding="utf-8"))
        root = pj.parent
        frames = pair["frames"]
        for name in frames:
            if not (root / "target" / name).is_file():
                raise FileNotFoundError(f"{pair['id']}: missing target/{name}")
            for p in pair["passes"]:
                if not (root / "passes" / p / name).is_file():
                    raise FileNotFoundError(f"{pair['id']}: missing passes/{p}/{name}")
        pair["dir"] = str(root)
        pairs.append(pair)
    return pairs


def dry_run(cfg: WanLoraConfig) -> dict[str, Any]:
    pairs = load_pairs(Path(cfg.pairs_dir))
    missing = sorted({c for c in cfg.conditioning for p in pairs if c not in p["passes"]})
    if missing:
        raise ValueError(f"pairs lack conditioning passes {missing}")
    lo = cfg.max_steps * cfg.gradient_accumulation_steps * cfg.seconds_per_step[0]
    hi = cfg.max_steps * cfg.gradient_accumulation_steps * cfg.seconds_per_step[1]
    return {
        "status": "NOT YET RUN",
        "base_model": cfg.base_model,
        "license": check_base_model(cfg.base_model, "adherence_lora"),
        "pairs": len(pairs),
        "frames": sum(len(p["frames"]) for p in pairs),
        "conditioning": cfg.conditioning,
        "cost_estimate": {
            "gpu": "H100",
            "gpu_hours_low": round(lo / 3600, 2),
            "gpu_hours_high": round(hi / 3600, 2),
            "usd_low": round(lo * cfg.usd_per_second[0], 2),
            "usd_high": round(hi * cfg.usd_per_second[1], 2),
        },
    }


def flow_matching_target(x0: Any, noise: Any, t: Any) -> tuple[Any, Any]:
    """(x_t, v): rectified-flow interpolation and velocity target (works on floats or tensors)."""
    return (1 - t) * x0 + t * noise, noise - x0


def shifted_timestep(u: float, shift: float) -> float:
    """SD3/Wan timestep shift: t = s·u / (1 + (s − 1)·u)."""
    return shift * u / (1 + (shift - 1) * u)


def run_training(cfg: WanLoraConfig) -> Path:  # pragma: no cover - GPU only
    import numpy as np
    import torch  # type: ignore[import-not-found]
    from diffusers import WanVACEPipeline  # type: ignore[import-not-found]
    from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
    from PIL import Image

    check_base_model(cfg.base_model, "adherence_lora")
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    pipe = WanVACEPipeline.from_pretrained(
        cfg.base_model, revision=cfg.base_revision, torch_dtype=torch.bfloat16
    )
    pipe.to("cuda")
    for m in (pipe.vae, pipe.text_encoder):
        m.requires_grad_(False)
    tr = get_peft_model(
        pipe.transformer, LoraConfig(r=cfg.rank, lora_alpha=cfg.alpha, target_modules=cfg.target_modules)
    )
    tr.enable_gradient_checkpointing()
    opt = torch.optim.AdamW([p for p in tr.parameters() if p.requires_grad], lr=cfg.learning_rate)
    pairs = load_pairs(Path(cfg.pairs_dir))
    w, h = cfg.resolution

    def clip(folder: Path, names: list[str]) -> Any:
        frames = [np.asarray(Image.open(folder / n).convert("RGB").resize((w, h))) for n in names]
        while len(frames) < cfg.num_frames:  # pad by holding the last frame (pairs are rendered at 4k+1)
            frames.append(frames[-1])
        arr = torch.from_numpy(np.stack(frames[: cfg.num_frames])).float() / 127.5 - 1.0
        return arr.permute(3, 0, 1, 2).unsqueeze(0).to("cuda", torch.bfloat16)  # B C T H W

    for step in range(cfg.max_steps):
        for _ in range(cfg.gradient_accumulation_steps):
            pair = rng.choice(pairs)
            root = Path(pair["dir"])
            with torch.no_grad():
                x0 = pipe.vae.encode(clip(root / "target", pair["frames"])).latent_dist.sample()
                ctrl = pipe.vae.encode(
                    clip(root / "passes" / cfg.conditioning[0], pair["frames"])
                ).latent_dist.sample()
                prompt_emb = pipe.encode_prompt(pair["prompt"], device="cuda")[0]
            t = torch.tensor(
                [shifted_timestep(rng.random(), cfg.timestep_shift)], device="cuda", dtype=torch.bfloat16
            )
            noise = torch.randn_like(x0)
            xt, v = flow_matching_target(x0, noise, t.view(-1, 1, 1, 1, 1))
            # TODO-verify: WanVACETransformer3DModel forward signature and VACE context layout
            # on the pinned diffusers version
            pred = tr(
                hidden_states=xt,
                timestep=t * 1000,
                encoder_hidden_states=prompt_emb,
                control_hidden_states=ctrl,
            ).sample
            loss = torch.nn.functional.mse_loss(pred.float(), v.float()) / cfg.gradient_accumulation_steps
            loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % cfg.save_steps == 0:
            tr.save_pretrained(str(Path(cfg.output_dir) / f"step_{step + 1}"))
    out = Path(cfg.output_dir) / "final"
    tr.save_pretrained(str(out))
    (out / "de_training.json").write_text(
        json.dumps({"trainer": WAN_TRAINER_VERSION, "config": cfg.model_dump(mode="json")}, indent=1),
        encoding="utf-8",
    )
    return out


# ---------------------------------------------------------------- ΔCLS measurement
def delta_cls(
    baseline: dict[str, float],
    lora: dict[str, float],
    *,
    n_boot: int = 10000,
    seed: int = 0,
    threshold: float = 70.0,
) -> dict[str, Any]:
    """Paired ΔCLS (lora − baseline) over items scored in both runs, with a bootstrap 95% CI."""
    ids = sorted(set(baseline) & set(lora))
    if not ids:
        raise ValueError("no common EV-3 items")
    diffs = [lora[i] - baseline[i] for i in ids]
    mean = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
    lo, hi = boots[int(0.025 * n_boot)], boots[min(int(0.975 * n_boot), n_boot - 1)]
    rej_b = sum(1 for i in ids if baseline[i] < threshold) / len(ids)
    rej_l = sum(1 for i in ids if lora[i] < threshold) / len(ids)
    return {
        "n": len(ids),
        "delta_mean": round(mean, 3),
        "ci95": [round(lo, 3), round(hi, 3)],
        "reject_rate_baseline": round(rej_b, 3),
        "reject_rate_lora": round(rej_l, 3),
        "ship": lo > 0 and rej_l <= rej_b,
    }


def score_clip(video: Path, pass_dir: Path, estimator: Any, pose_estimator: Any) -> float:
    """CLS of one rendered clip against its pass set (the production scorer, unchanged)."""
    from app.media.passes import read_camera_json
    from app.scoring.camera_lock import score_video

    cam = read_camera_json(pass_dir / "camera.json") if (pass_dir / "camera.json").is_file() else None
    return float(score_video(video, pass_dir, estimator, pose_estimator, camera_json=cam).camera_lock_score)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, default=None)
    ap.add_argument("--out", default="/checkpoints/wan-adherence-lora-v1")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--delta-cls", nargs=2, type=Path, metavar=("BASELINE_JSON", "LORA_JSON"))
    a = ap.parse_args(argv)
    if a.delta_cls:
        b, lo = (json.loads(p.read_text(encoding="utf-8")) for p in a.delta_cls)
        print(json.dumps(delta_cls(b, lo), indent=1))
        return 0
    if a.pairs is None:
        ap.error("--pairs is required")
    cfg = WanLoraConfig(pairs_dir=str(a.pairs), output_dir=a.out, max_steps=a.steps)
    if a.dry_run:
        print(json.dumps(dry_run(cfg), indent=1))
        return 0
    print(f"adapter saved to {run_training(cfg)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
