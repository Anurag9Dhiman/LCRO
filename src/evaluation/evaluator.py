"""
Evaluation module for LCRO.

Computes the three research metrics across n_seeds runs:
  - Task accuracy:       Acc = E[M_theta(a(x) = y)]
  - Contradiction rate:  V(tau) = (1/T) * sum_i max(0, V_phi(a_{i-1}) - V_phi(a_i))
  - Uncertainty:         sigma(tau) = Var[V_phi(a_i, a_{i-1})]

Also computes bootstrap 95% CI and Wilcoxon signed-rank significance tests
for all model-baseline comparisons.
"""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.dataset.preprocessor import load_processed
from src.logging_utils import JSONLLogger
from src.reproducibility import set_global_seed
from src.trajectory.generator import extract_answer, format_prompt, is_correct
from src.verifier.model import load_verifier


# ---------------------------------------------------------------------------
# Causal evaluation helpers (Section 4.4)
# ---------------------------------------------------------------------------

def corrupt_steps(
    steps: List[str],
    all_steps_pool: List[str],
    corruption_ratio: float = 0.5,
    rng: Optional[np.random.RandomState] = None,
) -> List[str]:
    """
    Corrupt a trajectory's intermediate steps by replacing `corruption_ratio`
    of them with randomly sampled steps from a pool drawn from other problems.

    The first and last steps are kept intact to preserve the problem framing
    and answer-format cue.  Only middle steps (indices 1 .. T-2) are eligible
    for replacement.
    """
    if rng is None:
        rng = np.random.RandomState(0)

    if len(steps) < 3 or not all_steps_pool:
        return steps[:]

    corrupted   = steps[:]
    middle_idxs = list(range(1, len(steps) - 1))
    n_corrupt   = max(1, int(len(middle_idxs) * corruption_ratio))
    to_corrupt  = rng.choice(middle_idxs, size=n_corrupt, replace=False).tolist()

    for idx in to_corrupt:
        corrupted[idx] = rng.choice(all_steps_pool)

    return corrupted


def evaluate_causal(
    model,
    tokenizer,
    problems: List[Dict],
    dataset_name: str,
    device: torch.device,
    seed: int = 42,
    n_corruptions: int = 3,
    corruption_ratio: float = 0.5,
    max_new_tokens: int = 128,
) -> Dict[str, Any]:
    """
    Causal evaluation (paper Section 4.4).

    For each problem we generate an original greedy trajectory τ, then produce
    n_corruptions perturbed variants τ' by replacing a fraction of intermediate
    steps with steps sampled from other problems.  We then measure:

        Δ = E[ |correct(ŷ(τ)) − correct(ŷ(τ'))| ]

    A larger Δ means the model's final answer is sensitive to its intermediate
    reasoning — i.e., it is actually "thinking" rather than ignoring the steps.

    Returns a dict with causal_delta and diagnostic counts.
    """
    from src.dataset.preprocessor import parse_steps  # deferred to avoid fork issues

    rng = np.random.RandomState(seed)
    set_global_seed(seed)
    model.eval()

    # Build a cross-problem step pool from gold_steps (if available)
    all_steps_pool: List[str] = []
    for prob in problems:
        all_steps_pool.extend(prob.get("gold_steps", []))

    deltas: List[float] = []

    for problem in problems:
        prompt = format_prompt(problem["problem"])
        enc    = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
        enc    = {k: v.to(device) for k, v in enc.items()}

        # Original greedy trajectory
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        orig_text  = tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        orig_steps = parse_steps(orig_text)
        orig_ans   = extract_answer(orig_text, dataset_name)
        orig_correct = float(is_correct(orig_ans, problem["answer"], dataset_name))

        if len(orig_steps) < 3:
            # Not enough intermediate steps to corrupt meaningfully — skip
            continue

        problem_deltas: List[float] = []
        for _ in range(n_corruptions):
            corrupted_steps   = corrupt_steps(orig_steps, all_steps_pool, corruption_ratio, rng)
            corrupted_context = "\n".join(corrupted_steps)
            # Prompt: problem statement + corrupted reasoning chain → ask for answer
            corrupted_prompt  = (
                f"{prompt}\n\nReasoning steps:\n{corrupted_context}\n\nFinal answer:"
            )
            enc_c = tokenizer(
                corrupted_prompt, return_tensors="pt", truncation=True, max_length=512,
            )
            enc_c = {k: v.to(device) for k, v in enc_c.items()}

            with torch.no_grad():
                out_c = model.generate(
                    **enc_c,
                    max_new_tokens=64,          # only needs to emit the answer token(s)
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            corr_text    = tokenizer.decode(out_c[0][enc_c["input_ids"].shape[1]:], skip_special_tokens=True)
            corr_ans     = extract_answer(corr_text, dataset_name)
            corr_correct = float(is_correct(corr_ans, problem["answer"], dataset_name))

            problem_deltas.append(abs(orig_correct - corr_correct))

        if problem_deltas:
            deltas.append(float(np.mean(problem_deltas)))

    causal_delta = float(np.mean(deltas)) if deltas else 0.0
    return {
        "causal_delta":           round(causal_delta, 6),
        "n_problems_evaluated":   len(deltas),
        "n_problems_skipped":     len(problems) - len(deltas),
    }


# ---------------------------------------------------------------------------
# Metric functions (exact formulas from paper)
# ---------------------------------------------------------------------------

def task_accuracy(predictions: List[str], gold: List[str], dataset: str) -> float:
    """Acc = E[M_theta(a(x) = y)]"""
    correct = sum(
        is_correct(pred, g, dataset)
        for pred, g in zip(predictions, gold)
    )
    return correct / max(len(predictions), 1)


def contradiction_rate(v_phi_scores: List[float]) -> float:
    """V(tau) = (1/T) * sum_i max(0, V_phi(a_{i-1}) - V_phi(a_i))"""
    T = len(v_phi_scores)
    if T < 2:
        return 0.0
    violations = [
        max(0.0, v_phi_scores[i - 1] - v_phi_scores[i])
        for i in range(1, T)
    ]
    return sum(violations) / T


def uncertainty(v_phi_scores: List[float]) -> float:
    """sigma(tau) = Var[V_phi(a_i, a_{i-1})] — variance of raw V_phi scores (paper Eq 10)."""
    if len(v_phi_scores) < 2:
        return 0.0
    return float(np.var(v_phi_scores))


# ---------------------------------------------------------------------------
# Statistical tools
# ---------------------------------------------------------------------------

def bootstrap_ci(
    values: np.ndarray,
    n: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Bootstrap confidence interval. Returns (mean, ci_lower, ci_upper)."""
    rng   = np.random.RandomState(seed)
    means = [rng.choice(values, len(values), replace=True).mean() for _ in range(n)]
    alpha = 1.0 - ci
    return (
        float(values.mean()),
        float(np.percentile(means, 100 * alpha / 2)),
        float(np.percentile(means, 100 * (1 - alpha / 2))),
    )


def wilcoxon_test(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    """Paired Wilcoxon signed-rank test + Cohen's d effect size."""
    if len(a) < 2 or len(set(a - b)) < 2:
        return {"p_value": 1.0, "significant_at_0.05": False,
                "significant_at_0.01": False, "effect_size_cohens_d": 0.0}
    stat, p = stats.wilcoxon(a, b, alternative="greater")
    pooled  = np.sqrt((a.std() ** 2 + b.std() ** 2) / 2)
    d = float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0
    return {
        "statistic":            float(stat),
        "p_value":              float(p),
        "significant_at_0.05": bool(p < 0.05),
        "significant_at_0.01": bool(p < 0.01),
        "effect_size_cohens_d": round(d, 4),
    }


# ---------------------------------------------------------------------------
# Single-seed evaluation
# ---------------------------------------------------------------------------

def evaluate_one_seed(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    verifier,
    verifier_tokenizer,
    problems: List[Dict],
    dataset_name: str,
    device: torch.device,
    seed: int,
    max_new_tokens: int = 256,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """
    Generate one greedy trajectory per problem and compute all three metrics.
    Uses batched generation (batch_size=8) for ~6x speedup.
    """
    from src.dataset.preprocessor import parse_steps  # noqa: PLC0415
    set_global_seed(seed)
    model.eval()

    per_problem = []

    for i in range(0, len(problems), batch_size):
        batch = problems[i : i + batch_size]
        prompts = [format_prompt(p["problem"]) for p in batch]

        enc = tokenizer(
            prompts,
            return_tensors="pt",
            truncation=True,
            max_length=256,
            padding=True,
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        for j, problem in enumerate(batch):
            # with left-padding, all prompts end at the same position
            gen_ids = out[j][enc["input_ids"].shape[1]:]
            text    = tokenizer.decode(gen_ids, skip_special_tokens=True)

            steps = parse_steps(text)
            pred  = extract_answer(text, dataset_name)
            corr  = is_correct(pred, problem["answer"], dataset_name)

            vscores = []
            for k in range(1, len(steps)):
                s = verifier.score_pair(steps[k - 1], steps[k], verifier_tokenizer, device)
                vscores.append(s)

            per_problem.append({
                "problem_id":         problem["problem_id"],
                "is_correct":         bool(corr),
                "predicted_answer":   pred,
                "n_steps":            len(steps),
                "contradiction_rate": contradiction_rate(vscores),
                "uncertainty":        uncertainty(vscores),
            })

    acc  = float(np.mean([p["is_correct"] for p in per_problem]))
    cr   = float(np.mean([p["contradiction_rate"] for p in per_problem]))
    unc  = float(np.mean([p["uncertainty"] for p in per_problem]))

    return {
        "seed":                 seed,
        "task_accuracy":        round(acc, 6),
        "contradiction_rate":   round(cr, 6),
        "uncertainty":          round(unc, 6),
        "n_correct":            sum(p["is_correct"] for p in per_problem),
        "n_total":              len(per_problem),
        "per_problem":          per_problem,
    }


# ---------------------------------------------------------------------------
# Full evaluation runner
# ---------------------------------------------------------------------------

def run_evaluation(
    model_name: str,
    checkpoint_path: str,
    verifier_model_name: str,
    verifier_checkpoint: str,
    data_dir: str,
    datasets: List[str],
    output_dir: str,
    config: Dict[str, Any],
    logger: JSONLLogger,
) -> None:
    """
    Run full evaluation for one model across all datasets and n_seeds.
    Writes per-seed and aggregate results to output_dir as JSONL + CSV.
    """
    os.makedirs(output_dir, exist_ok=True)
    eval_cfg = config.get("evaluation", {})
    n_seeds    = eval_cfg.get("n_seeds", 5)
    bootstrap_n = eval_cfg.get("bootstrap_n", 1000)

    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load LCRO model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    if os.path.isdir(checkpoint_path):
        model = PeftModel.from_pretrained(base_model, checkpoint_path)
        model = model.merge_and_unload()
        logger.info("adapter_loaded", checkpoint_path=checkpoint_path)
    else:
        # No adapter — evaluate the base model directly (baseline row in paper)
        model = base_model
        logger.info("base_model_eval", note="no adapter found, evaluating base model")
    model.eval()

    # Load verifier
    verifier, v_tokenizer = load_verifier(
        verifier_model_name, verifier_checkpoint, device, dtype=torch.bfloat16
    )

    for dataset_name in datasets:
        split = "test"
        max_eval = eval_cfg.get("max_eval_problems", None)
        problems = load_processed(data_dir, dataset_name, split, max_problems=max_eval)
        max_new_tokens = eval_cfg.get(
            f"max_new_tokens_{dataset_name}",
            eval_cfg.get("max_new_tokens", 256),
        )

        seed_results = []
        for seed in range(n_seeds):
            logger.info("eval_seed_start", model=model_name, dataset=dataset_name, seed=seed)
            result = evaluate_one_seed(
                model, tokenizer, verifier, v_tokenizer,
                problems, dataset_name, device, seed,
                max_new_tokens=max_new_tokens,
            )
            seed_results.append(result)
            logger.info(
                "seed_result",
                model=model_name,
                dataset=dataset_name,
                split=split,
                seed=seed,
                task_accuracy=result["task_accuracy"],
                contradiction_rate=result["contradiction_rate"],
                uncertainty=result["uncertainty"],
                n_correct=result["n_correct"],
                n_total=result["n_total"],
            )

        # Aggregate across seeds with bootstrap CI
        accs  = np.array([r["task_accuracy"]      for r in seed_results])
        crs   = np.array([r["contradiction_rate"]  for r in seed_results])
        uncs  = np.array([r["uncertainty"]         for r in seed_results])

        acc_mean, acc_lo, acc_hi = bootstrap_ci(accs,  n=bootstrap_n)
        cr_mean,  cr_lo,  cr_hi  = bootstrap_ci(crs,   n=bootstrap_n)
        unc_mean, unc_lo, unc_hi = bootstrap_ci(uncs,  n=bootstrap_n)

        # Causal evaluation (Section 4.4) — single run, deterministic (seed=0)
        logger.info("causal_eval_start", model=model_name, dataset=dataset_name)
        causal_result = evaluate_causal(
            model, tokenizer, problems, dataset_name, device,
            seed=0,
            n_corruptions=eval_cfg.get("causal_n_corruptions", 3),
            corruption_ratio=eval_cfg.get("causal_corruption_ratio", 0.5),
            max_new_tokens=max_new_tokens,
        )

        logger.info(
            "dataset_result",
            model=model_name,
            dataset=dataset_name,
            split=split,
            n_seeds=n_seeds,
            task_accuracy_mean=round(acc_mean, 6),
            task_accuracy_std=round(float(accs.std()), 6),
            task_accuracy_ci_lower=round(acc_lo, 6),
            task_accuracy_ci_upper=round(acc_hi, 6),
            contradiction_rate_mean=round(cr_mean, 6),
            contradiction_rate_std=round(float(crs.std()), 6),
            uncertainty_mean=round(unc_mean, 6),
            uncertainty_std=round(float(uncs.std()), 6),
            causal_delta=causal_result["causal_delta"],
            causal_n_evaluated=causal_result["n_problems_evaluated"],
        )

        # Save per-seed results to JSONL
        out_path = os.path.join(output_dir, f"{model_name.replace('/', '_')}_{dataset_name}.jsonl")
        with open(out_path, "w") as f:
            for r in seed_results:
                # Don't write per_problem in aggregate file (too large)
                r_slim = {k: v for k, v in r.items() if k != "per_problem"}
                f.write(json.dumps(r_slim) + "\n")

    logger.info("stage_complete", model=model_name, datasets=datasets)
