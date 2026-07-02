"""
Step 1: Train the step-consistency verifier V_phi.

Trains DeBERTa-v3-large as a cross-encoder to score consecutive reasoning step
pairs as consistent (1.0) or inconsistent (0.0). Uses gold reasoning chains from
preprocessed datasets as positive pairs, and shuffled/reversed chains as negatives.

After training, temperature-scales V_phi and computes ECE calibration.

Usage:
    python scripts/run_train_verifier.py [--config configs/lcro_config.json]
                                         [--data_dir data/processed]
                                         [--output_dir checkpoints/verifier]
                                         [--log_dir logs/app]
                                         [--resume]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.logging_utils import JSONLLogger
from src.reproducibility import set_global_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train LCRO step-consistency verifier")
    p.add_argument("--config",     default="configs/lcro_config.json")
    p.add_argument("--data_dir",   default="data/processed")
    p.add_argument("--output_dir", default="checkpoints/verifier")
    p.add_argument("--log_dir",    default="logs/app")
    p.add_argument("--resume",     action="store_true",
                   help="Resume from latest checkpoint in output_dir")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    os.makedirs(args.log_dir, exist_ok=True)
    logger = JSONLLogger(
        log_path=os.path.join(args.log_dir, "train_verifier.jsonl"),
        stage="verifier_train",
        run_id=cfg.get("run_id", "lcro"),
    )

    set_global_seed(cfg.get("seed", 42))
    logger.info("start", config=args.config, data_dir=args.data_dir,
                output_dir=args.output_dir, resume=args.resume)

    vcfg = cfg.get("verifier", {})

    from src.dataset.preprocessor import load_processed
    from src.verifier.trainer import train_verifier

    # Load gold steps from all preprocessed datasets
    trajectories = []
    for dataset in cfg.get("datasets", ["gsm8k", "math", "bbh"]):
        split = "test" if dataset == "bbh" else "train"
        trajectories.extend(load_processed(args.data_dir, dataset, split))

    train_verifier(
        model_name=vcfg.get("model_name", "microsoft/deberta-v3-large"),
        trajectories=trajectories,
        output_dir=args.output_dir,
        config=vcfg,
        logger=logger,
        walltime=cfg.get("walltime", "48:00:00"),
        resume=args.resume,
    )

    logger.info("verifier_train_done", output_dir=args.output_dir)
    print(f"[train_verifier] Done. Checkpoint saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
