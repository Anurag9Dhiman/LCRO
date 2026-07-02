"""
Step 7: Evaluate trained LCRO models and baselines.

For each (model, dataset) combination runs n_seeds=5 evaluation seeds with
greedy decoding (T=0), computes:
  - Task Accuracy with 95% bootstrap CI
  - Contradiction Rate V(τ)
  - Uncertainty σ(τ)
  - Wilcoxon significance test vs Vanilla DPO baseline

Results are written to logs/app/evaluate.jsonl as `dataset_result` events.

Usage:
    python scripts/run_evaluation.py
        [--config            configs/lcro_config.json]
        [--model             llama|mistral|qwen]        # optional: limit to one model
        [--dataset           gsm8k|math|bbh]            # optional: limit to one dataset
        [--checkpoint_dir    checkpoints/dpo]
        [--data_dir          data/processed]
        [--verifier_ckpt     checkpoints/verifier/best_model.pt]
        [--log_dir           logs/app]
        [--n_seeds           5]
        [--model_path        /path/to/model]
        [--device            cuda]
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
    p = argparse.ArgumentParser(description="Evaluate LCRO models")
    p.add_argument("--config",          default="configs/lcro_config.json")
    p.add_argument("--model",           default=None, choices=VALID_MODELS + [None],
                   help="Limit to one model (default: all)")
    p.add_argument("--dataset",         default=None, choices=VALID_DATASETS + [None],
                   help="Limit to one dataset (default: all)")
    p.add_argument("--checkpoint_dir",  default="checkpoints/dpo")
    p.add_argument("--data_dir",        default="data/processed")
    p.add_argument("--verifier_ckpt",   default="checkpoints/verifier/best_model.pt")
    p.add_argument("--log_dir",         default="logs/app")
    p.add_argument("--n_seeds",         type=int, default=5)
    p.add_argument("--model_path",      default=None,
                   help="Base model path (required for baselines; LCRO uses checkpoint_dir)")
    p.add_argument("--device",          default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    os.makedirs(args.log_dir, exist_ok=True)
    logger = JSONLLogger(
        log_path=os.path.join(args.log_dir, "evaluate.jsonl"),
        stage="eval",
        run_id=cfg.get("run_id", "lcro"),
    )

    set_global_seed(cfg.get("seed", 42))

    # CLI --n_seeds overrides whatever is in the config
    cfg.setdefault("evaluation", {})["n_seeds"] = args.n_seeds

    model_cfgs = {m["slug"]: m for m in cfg.get("models", [])}
    models   = [args.model]   if args.model   else [m for m in VALID_MODELS if m in {x["slug"] for x in cfg.get("models", [])}]
    datasets = [args.dataset] if args.dataset else VALID_DATASETS

    vcfg = cfg.get("verifier", {})

    from src.evaluation.evaluator import run_evaluation

    for model_slug in models:
        model_info = model_cfgs.get(model_slug, {})
        base_model_path = args.model_path or model_info.get("hf_name")
        if base_model_path is None:
            logger.warning("no_model_path", model=model_slug)
            continue

        for dataset in datasets:
            adapter_path = os.path.join(args.checkpoint_dir, model_slug, dataset, "final_adapter")
            output_dir   = os.path.join("results", model_slug, dataset)
            os.makedirs(output_dir, exist_ok=True)

            logger.info("eval_start", model=model_slug, dataset=dataset,
                        adapter_path=adapter_path)

            run_evaluation(
                model_name=base_model_path,
                checkpoint_path=adapter_path,
                verifier_model_name=vcfg.get("model_name", "microsoft/deberta-v3-large"),
                verifier_checkpoint=args.verifier_ckpt,
                data_dir=args.data_dir,
                datasets=[dataset],
                output_dir=output_dir,
                config=cfg,
                logger=logger,
            )

    logger.info("all_done", models=models, datasets=datasets)
    print(f"[evaluation] Done. Results logged to {args.log_dir}/evaluate.jsonl")


if __name__ == "__main__":
    main()
