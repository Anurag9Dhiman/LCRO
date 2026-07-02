"""
Step 3: Score trajectories with V_phi to compute r_logic.

For each trajectory shard, extracts consecutive step pairs, deduplicates them,
scores all unique pairs with V_phi in one pass, then assigns r_logic to each
trajectory using: r_logic(τ) = r_task + β*(C(τ) - λ*V(τ))

Output: data/scored/<model>/<dataset>/scored_<shard>.jsonl.gz

Usage:
    python scripts/run_score_trajectories.py
        --model   llama|mistral|qwen
        --dataset gsm8k|math|bbh
        [--config          configs/lcro_config.json]
        [--traj_dir        data/trajectories]
        [--output_dir      data/scored]
        [--verifier_ckpt   checkpoints/verifier/best_model.pt]
        [--log_dir         logs/app]
        [--batch_size      64]
        [--device          cuda]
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
    p = argparse.ArgumentParser(description="Score LCRO trajectories with V_phi")
    p.add_argument("--model",          required=True, choices=VALID_MODELS)
    p.add_argument("--dataset",        required=True, choices=VALID_DATASETS)
    p.add_argument("--config",         default="configs/lcro_config.json")
    p.add_argument("--traj_dir",       default="data/trajectories")
    p.add_argument("--output_dir",     default="data/scored")
    p.add_argument("--verifier_ckpt",  default="checkpoints/verifier/best_model.pt")
    p.add_argument("--log_dir",        default="logs/app")
    p.add_argument("--batch_size",     type=int, default=64)
    p.add_argument("--device",         default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    os.makedirs(args.log_dir, exist_ok=True)
    logger = JSONLLogger(
        log_path=os.path.join(args.log_dir, "score_trajectories.jsonl"),
        stage="score",
        run_id=cfg.get("run_id", "lcro"),
    )

    set_global_seed(cfg.get("seed", 42))

    rcfg = cfg.get("reward", {})
    vcfg = cfg.get("verifier", {})

    logger.info("start",
                model=args.model, dataset=args.dataset,
                verifier_ckpt=args.verifier_ckpt,
                beta_logic=rcfg.get("beta_logic", 0.5),
                lambda_u=rcfg.get("lambda_u", 0.3))

    from src.verifier.scorer import score_all_trajectories

    traj_dir   = os.path.join(args.traj_dir,   args.model, args.dataset)
    output_dir = os.path.join(args.output_dir, args.model, args.dataset)
    os.makedirs(output_dir, exist_ok=True)

    output_path       = os.path.join(output_dir, "scored.jsonl.gz")
    dedup_manifest    = os.path.join(output_dir, "dedup_manifest.json")

    score_all_trajectories(
        trajectory_dir=traj_dir,
        verifier_checkpoint=args.verifier_ckpt,
        verifier_model_name=vcfg.get("model_name", "microsoft/deberta-v3-large"),
        output_path=output_path,
        dedup_manifest_path=dedup_manifest,
        batch_size=args.batch_size,
        max_length=int(vcfg.get("max_length", 512)),
        logger=logger,
    )

    logger.info("done", model=args.model, dataset=args.dataset, output_path=output_path)
    print(f"[score] Done. Scored trajectories → {output_path}")


if __name__ == "__main__":
    main()
