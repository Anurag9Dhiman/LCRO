"""
Step 6: Run LCRO DPO training for one (model, dataset) pair.

Uses LCROTrainer (extends TRL's DPOTrainer) with:
  - Pre-cached reference log-probs (no ref forward pass during training)
  - Consistency regularization: λ_c * relu(v_rejected - v_chosen).mean()
  - Uncertainty regularization: λ_u * var(v_scores).mean()
  - LoRA on top of bfloat16 base model (no quantization)
  - WalltimeGuard: saves checkpoint 30min before PBS walltime limit

Outputs: checkpoints/dpo/<model>/<dataset>/
         logs/app/dpo_<model>.jsonl  (TensorBoard-compatible step logs)

Usage:
    python scripts/run_dpo_training.py
        --model   llama|mistral|qwen
        --dataset gsm8k|math|bbh
        [--config           configs/lcro_config.json]
        [--pairs_dir        data/pairs]
        [--ref_cache_dir    data/ref_logprobs]
        [--verifier_ckpt    checkpoints/verifier/best_model.pt]
        [--output_dir       checkpoints/dpo]
        [--model_path       /path/to/model]
        [--log_dir          logs/app]
        [--resume]
        [--walltime_hours   47.5]
        [--device           cuda]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.logging_utils import JSONLLogger
from src.reproducibility import set_global_seed

VALID_MODELS   = ["llama", "mistral", "qwen"]
VALID_DATASETS = ["gsm8k", "math", "bbh"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LCRO DPO training")
    p.add_argument("--model",           required=True, choices=VALID_MODELS)
    p.add_argument("--dataset",         required=True, choices=VALID_DATASETS)
    p.add_argument("--config",          default="configs/lcro_config.json")
    p.add_argument("--pairs_dir",       default="data/pairs")
    p.add_argument("--ref_cache_dir",   default="data/ref_logprobs")
    p.add_argument("--verifier_ckpt",   default="checkpoints/verifier/best_model.pt")
    p.add_argument("--output_dir",      default="checkpoints/dpo")
    p.add_argument("--model_path",      default=None)
    p.add_argument("--log_dir",         default="logs/app")
    p.add_argument("--resume",          action="store_true",
                   help="Resume from latest checkpoint")
    p.add_argument("--walltime_hours",  type=float, default=47.5,
                   help="PBS walltime in hours; triggers save 30min before limit")
    p.add_argument("--device",          default="cuda")
    # Variant overrides — allow ablations/baselines without a separate config file
    p.add_argument("--variant",    default="lcro",
                   help="Name tag for the run (lcro|vanilla_dpo|no_consistency|no_sft)")
    p.add_argument("--lambda_c",   type=float, default=None,
                   help="Override config lambda_c (0.0 = disable consistency term)")
    p.add_argument("--lambda_u",   type=float, default=None,
                   help="Override config lambda_u (0.0 = disable uncertainty term)")
    p.add_argument("--sft_alpha",  type=float, default=None,
                   help="Override config sft_alpha (0.0 = pure DPO, no SFT mixing)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    os.makedirs(args.log_dir, exist_ok=True)
    logger = JSONLLogger(
        log_path=os.path.join(args.log_dir, f"dpo_{args.model}.jsonl"),
        stage="dpo_train",
        run_id=cfg.get("run_id", "lcro"),
    )

    set_global_seed(cfg.get("seed", 42))

    model_cfgs = {m["slug"]: m for m in cfg.get("models", [])}
    model_info = model_cfgs.get(args.model, {})
    model_path = args.model_path or model_info.get("hf_name")
    if model_path is None:
        raise ValueError(
            f"No model path for '{args.model}'. Pass --model_path or set hf_name in config."
        )

    tcfg  = dict(cfg.get("training", {}))
    rcfg  = cfg.get("reward", {})
    vcfg  = cfg.get("verifier", {})

    # Apply variant overrides — CLI wins over config
    if args.lambda_c  is not None: tcfg["lambda_c"]  = args.lambda_c
    if args.lambda_u  is not None: tcfg["lambda_u"]  = args.lambda_u
    if args.sft_alpha is not None: tcfg["sft_alpha"] = args.sft_alpha

    logger.info("start",
                model=args.model, dataset=args.dataset,
                model_path=model_path,
                lambda_c=tcfg.get("lambda_c", 0.1),
                lambda_u=tcfg.get("lambda_u", 0.05),
                beta_dpo=tcfg.get("beta_dpo", 0.1),
                lr=tcfg.get("lr", 5e-5),
                epochs=tcfg.get("num_train_epochs", 1),
                resume=args.resume)

    from src.dpo.lcro_trainer import run_lcro_training

    pairs_dir      = os.path.join(args.pairs_dir,     args.model, args.dataset)
    ref_cache_path = os.path.join(args.ref_cache_dir, args.model, args.dataset, "ref_logprobs.pt")
    # Each variant gets its own output dir so checkpoints don't overwrite each other
    output_dir     = os.path.join(args.output_dir, args.variant, args.model, args.dataset)

    run_lcro_training(
        model_path=model_path,
        model_slug=args.model,
        dataset=args.dataset,
        pairs_dir=pairs_dir,
        ref_cache_path=ref_cache_path,
        verifier_ckpt=args.verifier_ckpt,
        verifier_model_name=vcfg.get("model_name", "microsoft/deberta-v3-large"),
        output_dir=output_dir,
        training_cfg=tcfg,
        reward_cfg=rcfg,
        lora_cfg=cfg.get("lora", {}),
        resume=args.resume,
        walltime_hours=args.walltime_hours,
        device=args.device,
        logger=logger,
        seed=cfg.get("seed", 42),
    )

    logger.info("done", model=args.model, dataset=args.dataset, output_dir=output_dir)
    print(f"[dpo_training] Done. Model checkpoint → {output_dir}/")


if __name__ == "__main__":
    main()
