"""
Consolidated V_phi scoring for LCRO.

Scores ALL step pairs from ALL models and datasets in one batched job.
Uses exact SHA-256 deduplication: two pairs are the same only if
character-for-character identical (no normalization, no fuzzy matching).
"""

import gzip
import hashlib
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

from src.logging_utils import JSONLLogger
from src.verifier.model import StepConsistencyVerifier, load_verifier


def _pair_key(step_prev: str, step_curr: str) -> str:
    """Exact SHA-256 key for a step pair. No normalization applied."""
    content = f"|||SEP|||".join([step_prev, step_curr])
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def score_all_trajectories(
    trajectory_dir: str,
    verifier_checkpoint: str,
    verifier_model_name: str,
    output_path: str,
    dedup_manifest_path: str,
    logger: JSONLLogger,
    batch_size: int = 128,
    max_length: int = 512,
) -> None:
    """
    Main scoring entry point. Called from scripts/run_score_trajectories.py.

    Steps:
    1. Walk trajectory_dir, collect all step pairs with SHA-256 dedup
    2. Score unique pairs with V_phi in batches
    3. Write scored trajectories (all r_logic fields populated) to output_path
    4. Write dedup manifest to dedup_manifest_path

    Directory structure expected::

        trajectory_dir/
          llama-3-8b/gsm8k_shard_000.jsonl.gz
          llama-3-8b/gsm8k_shard_001.jsonl.gz
          ...
          mistral-7b/...
          qwen2-7b/...
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load verifier
    verifier, tokenizer = load_verifier(
        verifier_model_name,
        checkpoint_path=verifier_checkpoint,
        device=device,
        dtype=torch.bfloat16,
    )
    verifier.eval()

    # ----- Pass 1: collect all step pairs with deduplication -----
    pair_registry: Dict[str, Tuple[str, str]] = {}      # key -> (prev, curr)
    traj_pair_map: List[Dict] = []                       # per-trajectory pair index list

    all_trajectory_records: List[Dict] = []

    logger.info("collection_start", trajectory_dir=trajectory_dir)
    total_trajs = 0

    for root, _, files in os.walk(trajectory_dir):
        for fname in sorted(files):
            if not fname.endswith(".jsonl.gz"):
                continue
            fpath = os.path.join(root, fname)
            with gzip.open(fpath, "rt") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    for traj in rec.get("trajectories", []):
                        steps = traj.get("steps", [])
                        pair_keys = []
                        for i in range(1, len(steps)):
                            key = _pair_key(steps[i - 1], steps[i])
                            if key not in pair_registry:
                                pair_registry[key] = (steps[i - 1], steps[i])
                            pair_keys.append(key)
                        traj["_pair_keys"] = pair_keys
                        traj["problem_id"] = rec["problem_id"]
                        traj["dataset"]    = rec.get("dataset", "")
                        traj["model"]      = rec.get("model", "")
                        all_trajectory_records.append(traj)
                        total_trajs += 1

    unique_count = len(pair_registry)
    total_pairs  = sum(len(t["_pair_keys"]) for t in all_trajectory_records)

    logger.info(
        "dedup",
        total_trajectories=total_trajs,
        total_step_pairs=total_pairs,
        unique_step_pairs=unique_count,
        dedup_pct=round((1 - unique_count / max(total_pairs, 1)) * 100, 2),
    )

    # ----- Pass 2: score unique pairs in batches -----
    keys_list   = list(pair_registry.keys())
    pairs_list  = [pair_registry[k] for k in keys_list]
    score_cache: Dict[str, float] = {}

    logger.info("scoring_start", n_unique_pairs=unique_count, batch_size=batch_size)
    t0 = time.time()

    for start in range(0, len(pairs_list), batch_size):
        chunk_pairs = pairs_list[start : start + batch_size]
        chunk_keys  = keys_list[start : start + batch_size]

        prevs = [p[0] for p in chunk_pairs]
        currs = [p[1] for p in chunk_pairs]

        enc = tokenizer(
            prevs, currs,
            max_length=max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            batch_scores = verifier(**enc).cpu().tolist()

        for key, score in zip(chunk_keys, batch_scores):
            score_cache[key] = float(score)

        if (start // batch_size) % 50 == 0:
            elapsed = time.time() - t0
            done = start + len(chunk_pairs)
            logger.info(
                "batch_scored",
                pairs_done=done,
                total_pairs=unique_count,
                throughput_per_sec=round(done / max(elapsed, 1), 1),
            )

    # ----- Pass 3: compute r_logic for each trajectory -----
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    r_logic_values = []

    with gzip.open(output_path, "wt") as fout:
        for traj in all_trajectory_records:
            pair_keys  = traj.pop("_pair_keys", [])
            step_scores = [score_cache[k] for k in pair_keys]

            C_tau, V_tau = _compute_consistency_scores(step_scores)

            r_task  = float(traj.get("r_task", 0.0))
            r_logic = _compute_r_logic(r_task, C_tau, V_tau, beta=0.5, lam=0.3)

            traj["step_scores"] = [round(s, 6) for s in step_scores]
            traj["C_tau"]       = round(C_tau, 6)
            traj["V_tau"]       = round(V_tau, 6)
            traj["r_logic"]     = round(r_logic, 6)
            r_logic_values.append(r_logic)

            fout.write(json.dumps(traj) + "\n")

    # ----- Write dedup manifest -----
    import numpy as np
    manifest = {
        "total_trajectories":  total_trajs,
        "total_step_pairs":    total_pairs,
        "unique_step_pairs":   unique_count,
        "dedup_pct":           round((1 - unique_count / max(total_pairs, 1)) * 100, 2),
        "r_logic_mean":        round(float(np.mean(r_logic_values)), 4),
        "r_logic_std":         round(float(np.std(r_logic_values)), 4),
        "r_logic_p25":         round(float(np.percentile(r_logic_values, 25)), 4),
        "r_logic_p50":         round(float(np.percentile(r_logic_values, 50)), 4),
        "r_logic_p75":         round(float(np.percentile(r_logic_values, 75)), 4),
    }
    with open(dedup_manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    logger.info("stage_complete", output_path=output_path, **manifest)


# ---------------------------------------------------------------------------
# Reward computation helpers
# ---------------------------------------------------------------------------

def _compute_consistency_scores(step_scores: List[float]) -> Tuple[float, float]:
    """
    C(tau) = mean V_phi score across consecutive pairs
    V(tau) = (1/T) * sum max(0, score_{i-1} - score_i)   [contradiction rate]
    """
    if not step_scores:
        return 0.0, 0.0

    C_tau = float(sum(step_scores) / len(step_scores))

    if len(step_scores) < 2:
        return C_tau, 0.0

    V_tau = float(
        sum(max(0.0, step_scores[i - 1] - step_scores[i])
            for i in range(1, len(step_scores)))
        / len(step_scores)
    )
    return C_tau, V_tau


def _compute_r_logic(
    r_task: float,
    C_tau: float,
    V_tau: float,
    beta: float = 0.5,
    lam: float = 0.3,
) -> float:
    """
    r_logic(tau) = r_task + beta * (C(tau) - lambda * V(tau))
    """
    return r_task + beta * (C_tau - lam * V_tau)
