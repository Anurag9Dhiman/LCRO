"""
Step 4: Build DPO preference pairs from scored trajectories.

Groups scored trajectories by problem, selects (chosen, rejected) pairs using
the configured pairing strategy (margin / top_bottom / hard), pre-tokenizes
them for the target model, and writes the preference dataset to disk.

Also checks for train/test leakage and enforces a truncation rate < 5% guard.

Usage:
    python scripts/run_build_pairs.py
        --model   llama|mistral|qwen
        --dataset gsm8k|math|bbh
        [--config         configs/lcro_config.json]
        [--scored_dir     data/scored]
        [--output_dir     data/pairs]
        [--model_path     /path/to/model]
        [--log_dir        logs/app]
        [--strategy       margin|top_bottom|hard]
        [--max_length     1024]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.logging_utils import JSONLLogger
from src.reproducibility import set_global_seed

VALID_MODELS    = ["llama", "mistral", "qwen"]
VALID_DATASETS  = ["gsm8k", "math", "bbh"]
VALID_STRATEGIES = ["margin", "top_bottom", "hard"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build LCRO DPO preference pairs")
    p.add_argument("--model",      required=True, choices=VALID_MODELS)
    p.add_argument("--dataset",    required=True, choices=VALID_DATASETS)
    p.add_argument("--config",     default="configs/lcro_config.json")
    p.add_argument("--scored_dir", default="data/scored")
    p.add_argument("--output_dir", default="data/pairs")
    p.add_argument("--model_path", default=None,
                   help="Local path to tokenizer/model (for pre-tokenization)")
    p.add_argument("--log_dir",    default="logs/app")
    p.add_argument("--strategy",   default="margin", choices=VALID_STRATEGIES)
    p.add_argument("--max_length", type=int, default=1024)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    os.makedirs(args.log_dir, exist_ok=True)
    logger = JSONLLogger(
        log_path=os.path.join(args.log_dir, "build_pairs.jsonl"),
        stage="pair_build",
        run_id=cfg.get("run_id", "lcro"),
    )

    set_global_seed(cfg.get("seed", 42))

    rcfg = cfg.get("reward", {})

    logger.info("start",
                model=args.model, dataset=args.dataset,
                strategy=args.strategy)

    from src.dataset.preference_builder import build_preference_dataset

    scored_path = os.path.join(args.scored_dir, args.model, args.dataset, "scored.jsonl.gz")
    output_dir  = os.path.join(args.output_dir, args.model, args.dataset)

    train_path, val_path = build_preference_dataset(
        scored_path=scored_path,
        output_dir=output_dir,
        strategy=args.strategy,
        margin_threshold=float(rcfg.get("margin_threshold", 0.05)),
        seed=cfg.get("seed", 42),
        logger=logger,
    )

    logger.info("done", model=args.model, dataset=args.dataset,
                train_path=train_path, val_path=val_path)
    print(f"[build_pairs] Done. Pairs → {output_dir}/")


if __name__ == "__main__":
    main()
