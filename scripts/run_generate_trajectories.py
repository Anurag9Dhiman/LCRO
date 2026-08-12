"""
Step 2: Generate K trajectories per problem for each (model, dataset) combination.

For each problem in the training split, generates K=8 diverse reasoning trajectories
using temperature sampling (T=0.7). Output is written as sharded gzipped JSONL files.

Supports resume: skips already-completed problems using a progress tracking file.

Usage:
    python scripts/run_generate_trajectories.py
        --model   llama|mistral|qwen
        --dataset gsm8k|math|bbh
        [--config      configs/lcro_config.json]
        [--data_dir    data/processed]
        [--output_dir  data/trajectories]
        [--log_dir     logs/app]
        [--model_path  /path/to/model]  # required on offline cluster
        [--shard_size  500]
        [--resume]

One PBS job per (model, dataset) pair — 9 jobs total.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.logging_utils import JSONLLogger
from src.reproducibility import set_global_seed

VALID_DATASETS = ["gsm8k", "math", "bbh"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate LCRO training trajectories")
    p.add_argument("--model",      required=True)   # any slug from lcro_config.json
    p.add_argument("--dataset",    required=True, choices=VALID_DATASETS)
    p.add_argument("--config",     default="configs/lcro_config.json")
    p.add_argument("--data_dir",   default="data/processed")
    p.add_argument("--output_dir", default="data/trajectories")
    p.add_argument("--log_dir",    default="logs/app")
    p.add_argument("--model_path", default=None,
                   help="Local path to model weights (required when TRANSFORMERS_OFFLINE=1)")
    p.add_argument("--shard_size", type=int, default=500,
                   help="Problems per output shard file")
    p.add_argument("--resume",     action="store_true",
                   help="Skip already-completed problems")
    p.add_argument("--device",     default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    os.makedirs(args.log_dir, exist_ok=True)
    logger = JSONLLogger(
        log_path=os.path.join(args.log_dir, "generate_trajectories.jsonl"),
        stage="generate",
        run_id=cfg.get("run_id", "lcro"),
    )

    set_global_seed(cfg.get("seed", 42))

    gcfg  = cfg.get("generation", {})
    model_cfgs = {m["slug"]: m for m in cfg.get("models", [])}
    model_info = model_cfgs.get(args.model, {})

    # Resolve model path: CLI arg > local_path in config > hf_name > error
    model_path = args.model_path or model_info.get("local_path") or model_info.get("hf_name")
    if model_path is None:
        raise ValueError(
            f"No model path for '{args.model}'. "
            "Pass --model_path or set local_path/hf_name in config."
        )
    trust_remote_code = model_info.get("trust_remote_code", False)

    logger.info("start",
                model=args.model, dataset=args.dataset,
                model_path=model_path,
                K=gcfg.get("K", 8),
                temperature=gcfg.get("temperature", 0.7),
                resume=args.resume)

    from src.dataset.preprocessor import load_processed
    from src.trajectory.generator import generate_trajectories

    split = "train"  # BBH uses a deterministic 70/30 split inside load_processed
    max_train = gcfg.get("max_train_problems", None)
    problems = load_processed(args.data_dir, args.dataset, split, max_problems=max_train)

    # Dataset-specific token budget: MATH needs longer chains than GSM8K/BBH
    gcfg_run = dict(gcfg)
    token_key = f"max_new_tokens_{args.dataset}"
    gcfg_run["max_new_tokens"] = gcfg.get(token_key, gcfg.get("max_new_tokens", 256))

    output_dir       = os.path.join(args.output_dir, args.model, args.dataset)
    resume_state_path = os.path.join(
        "data/trajectory_state", f"{args.model}_{args.dataset}.json"
    )
    os.makedirs("data/trajectory_state", exist_ok=True)

    generate_trajectories(
        problems=problems,
        model_name=model_path,
        dataset_name=args.dataset,
        output_dir=output_dir,
        resume_state_path=resume_state_path,
        config=gcfg_run,
        logger=logger,
        n_shards=1,
        shard_idx=0,
        trust_remote_code=trust_remote_code,
    )

    logger.info("done", model=args.model, dataset=args.dataset, output_dir=output_dir)
    print(f"[generate] Done → {output_dir}/")


if __name__ == "__main__":
    main()
