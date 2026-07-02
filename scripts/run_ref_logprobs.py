"""
Step 5: Pre-compute reference model log-probabilities.

Runs the frozen reference model (before LoRA) over all preference pairs and
caches {pair_id: {chosen_logp, rejected_logp}} to disk. This eliminates the
need to forward the reference model during DPO training, saving ~40% compute.

Also validates the cache against a live reference forward pass (50 random pairs,
MAE < 0.01 required) before returning.

Usage:
    python scripts/run_ref_logprobs.py
        --model   llama|mistral|qwen
        --dataset gsm8k|math|bbh
        [--config       configs/lcro_config.json]
        [--pairs_dir    data/pairs]
        [--output_dir   data/ref_logprobs]
        [--model_path   /path/to/model]
        [--log_dir      logs/app]
        [--batch_size   4]
        [--device       cuda]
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
    p = argparse.ArgumentParser(description="Pre-compute reference log-probs for LCRO")
    p.add_argument("--model",      required=True, choices=VALID_MODELS)
    p.add_argument("--dataset",    required=True, choices=VALID_DATASETS)
    p.add_argument("--config",     default="configs/lcro_config.json")
    p.add_argument("--pairs_dir",  default="data/pairs")
    p.add_argument("--output_dir", default="data/ref_logprobs")
    p.add_argument("--model_path", default=None)
    p.add_argument("--log_dir",    default="logs/app")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--device",     default="cuda")
    p.add_argument("--skip_validate", action="store_true",
                   help="Skip cache validation check (not recommended)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    os.makedirs(args.log_dir, exist_ok=True)
    logger = JSONLLogger(
        log_path=os.path.join(args.log_dir, "ref_logprobs.jsonl"),
        stage="ref_logprobs",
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

    logger.info("start", model=args.model, dataset=args.dataset,
                model_path=model_path, batch_size=args.batch_size)

    from src.dpo.ref_logprobs import precompute_ref_logprobs, validate_ref_cache

    pairs_dir  = os.path.join(args.pairs_dir,  args.model, args.dataset)
    output_dir = os.path.join(args.output_dir, args.model, args.dataset)
    os.makedirs(output_dir, exist_ok=True)

    pairs_path = os.path.join(pairs_dir, "pairs_train.jsonl.gz")
    cache_path = os.path.join(output_dir, "ref_logprobs.pt")

    precompute_ref_logprobs(
        pairs_path=pairs_path,
        model_name=model_path,
        output_path=cache_path,
        batch_size=args.batch_size,
        logger=logger,
    )

    if not args.skip_validate:
        logger.info("validating_cache", cache_path=cache_path)
        validate_ref_cache(
            cache_path=cache_path,
            pairs_path=pairs_path,
            model_name=model_path,
            n_samples=50,
            logger=logger,
        )
        logger.info("cache_validated_ok")

    logger.info("done", model=args.model, dataset=args.dataset, cache_path=cache_path)
    print(f"[ref_logprobs] Done. Cache → {cache_path}")


if __name__ == "__main__":
    main()
