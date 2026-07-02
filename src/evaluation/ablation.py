"""
Ablation study runner for LCRO.

Systematically disables one component at a time and re-runs evaluation,
logging delta metrics vs. the full LCRO model for each ablation.

6 ablations defined in lcro_config.json:
  1. no_consistency    — lambda_c = 0  (no consistency regularization)
  2. no_contradiction  — lambda_u = 0  (no uncertainty/contradiction penalty)
  3. no_uncertainty    — beta_logic= 0 (no logical signal in reward)
  4. random_verifier   — V_phi replaced with uniform [0,1] random scores
  5. task_only_pairs   — pairs built on r_task only, ignoring C_tau/V_tau
  6. k4_trajectories   — K=4 instead of K=8 during generation

Each ablation trains a new model from scratch using the ablated config,
then evaluates it. Results are compared to the full LCRO baseline.
"""

import copy
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np

from src.logging_utils import JSONLLogger


# ---------------------------------------------------------------------------
# Ablation config modification
# ---------------------------------------------------------------------------

ABLATION_DESCRIPTIONS = {
    "no_consistency":   "lambda_c=0 — removes consistency regularization term",
    "no_contradiction": "lambda_u=0 — removes uncertainty/contradiction penalty",
    "no_uncertainty":   "beta_logic=0 — removes all logical signal from reward",
    "random_verifier":  "V_phi replaced with uniform random scorer",
    "task_only_pairs":  "Preference pairs built on r_task only (ignores C_tau/V_tau)",
    "k4_trajectories":  "K=4 trajectories per problem instead of K=8",
}


def apply_ablation(config: Dict[str, Any], ablation_name: str) -> Dict[str, Any]:
    """
    Return a modified copy of config with one component ablated.
    Original config is not modified.
    """
    cfg = copy.deepcopy(config)

    if ablation_name == "no_consistency":
        cfg["training"]["lambda_c"] = 0.0

    elif ablation_name == "no_contradiction":
        cfg["training"]["lambda_u"] = 0.0

    elif ablation_name == "no_uncertainty":
        cfg["reward"]["beta_logic"] = 0.0

    elif ablation_name == "random_verifier":
        cfg["_ablation_random_verifier"] = True

    elif ablation_name == "task_only_pairs":
        cfg["_ablation_task_only_pairs"] = True
        # r_logic = r_task only (beta_logic = 0 collapses C/V contribution)
        cfg["reward"]["beta_logic"] = 0.0

    elif ablation_name == "k4_trajectories":
        cfg["generation"]["K"] = 4

    else:
        raise ValueError(f"Unknown ablation: {ablation_name!r}")

    cfg["_ablation_name"] = ablation_name
    return cfg


# ---------------------------------------------------------------------------
# Results comparison
# ---------------------------------------------------------------------------

def compute_deltas(
    ablation_results: Dict[str, Any],
    baseline_results: Dict[str, Any],
) -> Dict[str, float]:
    """
    Compute delta metrics: ablation - baseline.
    Negative delta_accuracy means the ablation hurts accuracy.
    Positive delta_contradiction means the ablation increases contradictions (worse).
    """
    metrics = ["task_accuracy_mean", "contradiction_rate_mean", "uncertainty_mean"]
    deltas = {}
    for m in metrics:
        abl_val  = ablation_results.get(m, 0.0)
        base_val = baseline_results.get(m, 0.0)
        key = m.replace("_mean", "")
        deltas[f"delta_{key}"] = round(abl_val - base_val, 6)
    return deltas


def summarize_ablations(
    all_ablation_results: List[Dict[str, Any]],
    baseline_results: Dict[str, Any],
    output_path: str,
    logger: Optional[JSONLLogger] = None,
) -> None:
    """
    Write a summary CSV comparing all ablations to the baseline.
    Columns: ablation_name, dataset, model, delta_accuracy, delta_contradiction, delta_uncertainty
    """
    import csv

    rows = []
    for res in all_ablation_results:
        ablation_name = res.get("ablation_name", "unknown")
        model         = res.get("model", "")
        dataset       = res.get("dataset", "")

        # Find matching baseline entry
        baseline = next(
            (b for b in baseline_results
             if b.get("model") == model and b.get("dataset") == dataset),
            {}
        )
        deltas = compute_deltas(res, baseline)

        row = {
            "ablation_name":         ablation_name,
            "description":           ABLATION_DESCRIPTIONS.get(ablation_name, ""),
            "model":                 model,
            "dataset":               dataset,
            "task_accuracy_mean":    res.get("task_accuracy_mean", 0.0),
            "contradiction_rate_mean": res.get("contradiction_rate_mean", 0.0),
            "uncertainty_mean":      res.get("uncertainty_mean", 0.0),
            **deltas,
        }
        rows.append(row)

        if logger:
            logger.info("ablation_result", ablation_name=ablation_name, model=model,
                        dataset=dataset, **deltas,
                        task_accuracy_mean=res.get("task_accuracy_mean", 0.0))

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fieldnames = [
        "ablation_name", "description", "model", "dataset",
        "task_accuracy_mean", "contradiction_rate_mean", "uncertainty_mean",
        "delta_task_accuracy", "delta_contradiction_rate", "delta_uncertainty",
    ]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    if logger:
        logger.info("ablation_summary_written", path=output_path, n_rows=len(rows))


# ---------------------------------------------------------------------------
# Random verifier (ablation 4)
# ---------------------------------------------------------------------------

class RandomVerifier:
    """
    Drop-in replacement for StepConsistencyVerifier that returns
    uniform random scores. Used for 'random_verifier' ablation.
    """
    import random as _random

    def score_pair(self, step_prev, step_curr, tokenizer, device, max_length=512):
        import random
        return random.uniform(0.0, 1.0)

    def score_batch(self, pairs, tokenizer, device, batch_size=64, max_length=512):
        import random
        return [random.uniform(0.0, 1.0) for _ in pairs]

    def eval(self):
        return self

    def to(self, *args, **kwargs):
        return self
