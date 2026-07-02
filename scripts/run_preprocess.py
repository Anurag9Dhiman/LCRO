"""
Step 0: Preprocess all datasets.

Downloads GSM8K, MATH, and BIG-Bench Hard, parses answers and reasoning steps,
and writes normalized JSONL files to data/processed/.

Run once before any other script.

Usage:
    python scripts/run_preprocess.py [--config configs/lcro_config.json]
                                     [--output_dir data/processed]
                                     [--log_dir logs/app]
"""

import argparse
import json
import os
import sys

# Ensure repo root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.logging_utils import JSONLLogger
from src.reproducibility import set_global_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Preprocess LCRO datasets")
    p.add_argument("--config",     default="configs/lcro_config.json")
    p.add_argument("--output_dir", default="data/processed")
    p.add_argument("--log_dir",    default="logs/app")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    os.makedirs(args.log_dir, exist_ok=True)
    logger = JSONLLogger(
        log_path=os.path.join(args.log_dir, "preprocess.jsonl"),
        stage="preprocess",
        run_id=cfg.get("run_id", "lcro"),
    )

    set_global_seed(cfg.get("seed", 42))
    logger.info("start", config=args.config, output_dir=args.output_dir)

    from src.dataset.preprocessor import preprocess_all

    preprocess_all(output_dir=args.output_dir, logger=logger)

    logger.info("done", output_dir=args.output_dir)
    print(f"[preprocess] Done. Files written to {args.output_dir}/")


if __name__ == "__main__":
    main()
