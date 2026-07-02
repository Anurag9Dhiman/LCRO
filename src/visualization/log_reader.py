"""
JSONL log reader for LCRO visualization.

Loads structured logs from logs/app/*.jsonl into pandas DataFrames.
All visualization code reads through this module — field names must
match exactly what JSONLLogger writes.

Compatible with: pandas==2.1.4, numpy<2.0 (no pandas 2.x API)
"""

import json
import os
from typing import Dict, List, Optional

import pandas as pd


def load_jsonl(
    path: str,
    stage: Optional[str] = None,
    event: Optional[str] = None,
    model: Optional[str] = None,
    dataset: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load a JSONL log file into a DataFrame, with optional filters.

    Args:
        path:    path to .jsonl log file
        stage:   filter by 'stage' field (e.g. "dpo_train", "eval")
        event:   filter by 'event' field (e.g. "step", "dataset_result")
        model:   filter by 'model' field
        dataset: filter by 'dataset' field

    Returns:
        DataFrame with one row per matching log record.
        'ts' column is parsed as UTC datetime if present.
    """
    if not os.path.exists(path):
        return pd.DataFrame()

    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if stage   and rec.get("stage")   != stage:   continue
            if event   and rec.get("event")   != event:   continue
            if model   and rec.get("model")   != model:   continue
            if dataset and rec.get("dataset") != dataset: continue
            records.append(rec)

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    if "ts" in df.columns:
        df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    return df


def load_all_logs(log_dir: str) -> Dict[str, pd.DataFrame]:
    """
    Load all .jsonl files from log_dir into a dict of DataFrames.
    Keys are file stems (e.g. 'dpo_llama', 'evaluate').
    """
    result = {}
    if not os.path.isdir(log_dir):
        return result
    for fname in sorted(os.listdir(log_dir)):
        if fname.endswith(".jsonl"):
            key = fname.replace(".jsonl", "")
            result[key] = load_jsonl(os.path.join(log_dir, fname))
    return result


def get_training_steps(log_dir: str, model_slug: str) -> pd.DataFrame:
    """
    Load per-step training metrics for one model.
    Returns DataFrame with: step, loss_total, loss_dpo, loss_consistency,
    loss_uncertainty, chosen_reward, rejected_reward, reward_margin, kl_div
    """
    path = os.path.join(log_dir, f"dpo_{model_slug}.jsonl")
    return load_jsonl(path, event="step")


def get_eval_results(log_dir: str) -> pd.DataFrame:
    """
    Load aggregate evaluation results (dataset_result events) from evaluate.jsonl.
    Returns DataFrame with: model, dataset, task_accuracy_mean, task_accuracy_std,
    task_accuracy_ci_lower, task_accuracy_ci_upper, contradiction_rate_mean, uncertainty_mean
    """
    path = os.path.join(log_dir, "evaluate.jsonl")
    return load_jsonl(path, event="dataset_result")


def get_ablation_results(log_dir: str) -> pd.DataFrame:
    """Load ablation results from ablations.jsonl."""
    path = os.path.join(log_dir, "ablations.jsonl")
    return load_jsonl(path, event="ablation_result")


def get_verifier_training(log_dir: str) -> pd.DataFrame:
    """Load verifier training steps from verifier_train.jsonl."""
    path = os.path.join(log_dir, "verifier_train.jsonl")
    return load_jsonl(path, event="step")


def get_calibration(log_dir: str) -> pd.DataFrame:
    """Load verifier calibration records."""
    path = os.path.join(log_dir, "verifier_train.jsonl")
    return load_jsonl(path, event="calibration")
