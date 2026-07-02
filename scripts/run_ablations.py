"""
Step 8: Run ablation studies.

For each ablation in ABLATION_DESCRIPTIONS:
  1. Apply the ablated config (disabling one component at a time)
  2. Re-run DPO training from scratch with the ablated config
  3. Evaluate and compute delta metrics vs full LCRO baseline

Results written to:
  logs/app/ablations.jsonl   (ablation_result events per ablation × model × dataset)
  results/ablations.csv      (summary table)

Usage:
    python scripts/run_ablations.py
        [--config           configs/lcro_config.json]
        [--ablations        no_consistency no_contradiction ...]   # subset, or all
        [--model            llama|mistral|qwen]   # limit to one model (default: all)
        [--dataset          gsm8k|math|bbh]       # limit to one dataset (default: all)
        [--pairs_dir        data/pairs]
        [--ref_cache_dir    data/ref_logprobs]
        [--verifier_ckpt    checkpoints/verifier/best_model.pt]
        [--baseline_log     logs/app/evaluate.jsonl]
        [--output_dir       checkpoints/ablations]
        [--results_dir      results]
        [--model_path       /path/to/model]
        [--log_dir          logs/app]
        [--device           cuda]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.logging_utils import JSONLLogger
from src.reproducibility import set_global_seed
from src.evaluation.ablation import (
    ABLATION_DESCRIPTIONS,
    apply_ablation,
    summarize_ablations,
)

VALID_MODELS      = ["llama", "mistral", "qwen"]
VALID_DATASETS    = ["gsm8k", "math", "bbh"]
ALL_ABLATIONS     = list(ABLATION_DESCRIPTIONS.keys())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run LCRO ablation studies")
    p.add_argument("--config",          default="configs/lcro_config.json")
    p.add_argument("--ablations",       nargs="+", default=ALL_ABLATIONS,
                   choices=ALL_ABLATIONS, metavar="ABLATION")
    p.add_argument("--model",           default=None, choices=VALID_MODELS + [None])
    p.add_argument("--dataset",         default=None, choices=VALID_DATASETS + [None])
    p.add_argument("--pairs_dir",       default="data/pairs")
    p.add_argument("--ref_cache_dir",   default="data/ref_logprobs")
    p.add_argument("--verifier_ckpt",   default="checkpoints/verifier/best_model.pt")
    p.add_argument("--baseline_log",    default="logs/app/evaluate.jsonl")
    p.add_argument("--output_dir",      default="checkpoints/ablations")
    p.add_argument("--results_dir",     default="results")
    p.add_argument("--model_path",      default=None)
    p.add_argument("--log_dir",         default="logs/app")
    p.add_argument("--device",          default="cuda")
    return p.parse_args()


def _load_baseline_results(baseline_log: str):
    """Load evaluate.jsonl dataset_result rows as a list of dicts."""
    if not os.path.exists(baseline_log):
        return []
    import json as _json
    rows = []
    with open(baseline_log) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = _json.loads(line)
            except _json.JSONDecodeError:
                continue
            if rec.get("event") == "dataset_result":
                rows.append(rec)
    return rows


def main() -> None:
    args = parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    logger = JSONLLogger(
        log_path=os.path.join(args.log_dir, "ablations.jsonl"),
        stage="ablation",
        run_id=cfg.get("run_id", "lcro"),
    )

    set_global_seed(cfg.get("seed", 42))

    model_cfgs = {m["slug"]: m for m in cfg.get("models", [])}
    models   = [args.model]   if args.model   else [m["slug"] for m in cfg.get("models", [])]
    datasets = [args.dataset] if args.dataset else VALID_DATASETS

    vcfg = cfg.get("verifier", {})
    tcfg = cfg.get("training", {})

    baseline_results = _load_baseline_results(args.baseline_log)
    all_ablation_results = []

    from src.dpo.lcro_trainer import run_lcro_training
    from src.evaluation.evaluator import run_evaluation

    for ablation_name in args.ablations:
        abl_cfg = apply_ablation(cfg, ablation_name)
        logger.info("ablation_start", ablation=ablation_name,
                    description=ABLATION_DESCRIPTIONS[ablation_name])

        for model_slug in models:
            model_info = model_cfgs.get(model_slug, {})
            model_path = args.model_path or model_info.get("hf_name")
            if model_path is None:
                logger.warning("no_model_path", model=model_slug, ablation=ablation_name)
                continue

            for dataset in datasets:
                output_dir = os.path.join(
                    args.output_dir, ablation_name, model_slug, dataset
                )
                pairs_dir      = os.path.join(args.pairs_dir,     model_slug, dataset)
                ref_cache_path = os.path.join(args.ref_cache_dir, model_slug, dataset, "ref_logprobs.pt")
                adapter_path   = os.path.join(output_dir, "final_adapter")
                eval_output    = os.path.join("results", "ablations", ablation_name, model_slug, dataset)
                os.makedirs(eval_output, exist_ok=True)

                logger.info("ablation_train_start",
                            ablation=ablation_name, model=model_slug, dataset=dataset)

                # Train with ablated config
                run_lcro_training(
                    model_path=model_path,
                    model_slug=model_slug,
                    dataset=dataset,
                    pairs_dir=pairs_dir,
                    ref_cache_path=ref_cache_path,
                    verifier_ckpt=args.verifier_ckpt,
                    verifier_model_name=vcfg.get("model_name", "microsoft/deberta-v3-large"),
                    output_dir=output_dir,
                    training_cfg=abl_cfg.get("training", tcfg),
                    reward_cfg=abl_cfg.get("reward", cfg.get("reward", {})),
                    lora_cfg=abl_cfg.get("lora", cfg.get("lora", {})),
                    resume=False,
                    walltime_hours=96.0,
                    device=args.device,
                    logger=logger,
                    seed=cfg.get("seed", 42),
                )

                # Evaluate ablated model
                run_evaluation(
                    model_name=model_path,
                    checkpoint_path=adapter_path,
                    verifier_model_name=vcfg.get("model_name", "microsoft/deberta-v3-large"),
                    verifier_checkpoint=args.verifier_ckpt,
                    data_dir="data/processed",
                    datasets=[dataset],
                    output_dir=eval_output,
                    config=abl_cfg,
                    logger=logger,
                )

                all_ablation_results.append({
                    "ablation_name": ablation_name,
                    "model":         model_slug,
                    "dataset":       dataset,
                    "eval_output":   eval_output,
                })

    # Write summary CSV
    summary_path = os.path.join(args.results_dir, "ablations.csv")
    summarize_ablations(
        all_ablation_results=all_ablation_results,
        baseline_results=baseline_results,
        output_path=summary_path,
        logger=logger,
    )

    logger.info("all_ablations_done", n_ablations=len(args.ablations),
                summary_path=summary_path)
    print(f"[ablations] Done. Summary → {summary_path}")


if __name__ == "__main__":
    main()
