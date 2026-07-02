"""
Preference pair construction for LCRO.

Builds (tau+, tau-) pairs from scored trajectories based on r_logic.
Three strategies:
  - margin:     all pairs where r_logic(chosen) - r_logic(rejected) > threshold
  - top_bottom: best vs worst per problem
  - hard:       both correct (r_task=1) but different consistency scores

Also pre-tokenizes pairs and validates truncation rate before saving.
"""

import gzip
import hashlib
import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from transformers import PreTrainedTokenizer

from src.logging_utils import JSONLLogger


# ---------------------------------------------------------------------------
# Pair construction
# ---------------------------------------------------------------------------

def build_pairs(
    scored_trajectories: List[Dict[str, Any]],
    strategy: str = "margin",
    margin_threshold: float = 0.05,
    hard_pair_min_margin: float = 0.3,
    max_pairs_per_problem: int = 8,
    rng: Optional[random.Random] = None,
) -> List[Dict[str, Any]]:
    """
    Build preference pairs from scored trajectories for a single problem.

    Args:
        scored_trajectories: list of trajectory dicts, each with keys:
            r_logic, r_task, C_tau, V_tau, steps, raw_text, problem_id
        strategy: "margin" | "top_bottom" | "hard"
        margin_threshold: minimum r_logic gap to form a pair
        hard_pair_min_margin: minimum C_tau gap for hard pairs
        max_pairs_per_problem: cap to avoid O(K^2) explosion
        rng: optional seeded Random instance for reproducible sampling

    Returns:
        list of pair dicts with keys: chosen, rejected, margin, is_hard
    """
    if rng is None:
        rng = random.Random(42)

    pairs = []

    if strategy == "top_bottom":
        if len(scored_trajectories) < 2:
            return []
        best  = max(scored_trajectories, key=lambda t: t["r_logic"])
        worst = min(scored_trajectories, key=lambda t: t["r_logic"])
        if best["r_logic"] - worst["r_logic"] > margin_threshold:
            pairs.append(_make_pair(best, worst))

    elif strategy == "margin":
        candidates = []
        for i, tau_plus in enumerate(scored_trajectories):
            for j, tau_minus in enumerate(scored_trajectories):
                if i == j:
                    continue
                margin = tau_plus["r_logic"] - tau_minus["r_logic"]
                if margin > margin_threshold:
                    candidates.append(_make_pair(tau_plus, tau_minus, is_hard=False))
        # Shuffle and cap
        rng.shuffle(candidates)
        pairs = candidates[:max_pairs_per_problem]

    elif strategy == "hard":
        # Among correct trajectories: high C_tau vs low C_tau
        correct = [t for t in scored_trajectories if t.get("r_task", 0) == 1.0]
        if len(correct) >= 2:
            correct_sorted = sorted(correct, key=lambda t: t["C_tau"], reverse=True)
            best_c  = correct_sorted[0]
            worst_c = correct_sorted[-1]
            if best_c["C_tau"] - worst_c["C_tau"] >= hard_pair_min_margin:
                pairs.append(_make_pair(best_c, worst_c, is_hard=True))

    return pairs


def _make_pair(
    chosen: Dict[str, Any],
    rejected: Dict[str, Any],
    is_hard: bool = False,
) -> Dict[str, Any]:
    # Step-level variance (paper Eq 10): Var[V_phi scores within a trajectory].
    # Precomputed here so the trainer receives a scalar per trajectory rather
    # than a variable-length list, which DataLoader cannot collate easily.
    chosen_ss   = chosen.get("step_scores", [])
    rejected_ss = rejected.get("step_scores", [])
    chosen_step_var   = float(np.var(chosen_ss))   if len(chosen_ss)   >= 2 else 0.0
    rejected_step_var = float(np.var(rejected_ss)) if len(rejected_ss) >= 2 else 0.0

    return {
        "pair_id":            _pair_id(chosen, rejected),
        "problem_id":         chosen["problem_id"],
        "dataset":            chosen.get("dataset", ""),
        "model":              chosen.get("model", ""),
        "chosen_text":        chosen["raw_text"],
        "rejected_text":      rejected["raw_text"],
        "chosen_steps":       chosen["steps"],
        "rejected_steps":     rejected["steps"],
        "chosen_r_logic":     chosen["r_logic"],
        "rejected_r_logic":   rejected["r_logic"],
        "chosen_r_task":      chosen.get("r_task", 0.0),
        "rejected_r_task":    rejected.get("r_task", 0.0),
        "chosen_C_tau":       chosen.get("C_tau", 0.0),
        "rejected_C_tau":     rejected.get("C_tau", 0.0),
        "chosen_V_tau":       chosen.get("V_tau", 0.0),
        "rejected_V_tau":     rejected.get("V_tau", 0.0),
        "chosen_step_var":    chosen_step_var,
        "rejected_step_var":  rejected_step_var,
        "margin":             round(chosen["r_logic"] - rejected["r_logic"], 6),
        "is_hard":            is_hard,
    }


def _pair_id(chosen: Dict, rejected: Dict) -> str:
    key = f"{chosen['problem_id']}|{chosen['raw_text'][:64]}|{rejected['raw_text'][:64]}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Pre-tokenization
# ---------------------------------------------------------------------------

def tokenize_pairs(
    pairs: List[Dict[str, Any]],
    tokenizer: PreTrainedTokenizer,
    max_length: int = 1024,
    max_prompt_length: int = 256,
    max_truncation_rate: float = 0.05,
    logger: Optional[JSONLLogger] = None,
) -> List[Dict[str, Any]]:
    """
    Tokenize all pairs. Checks truncation rate and raises if too high.
    Tokenizer must use left-padding (required for DPO log-prob computation).
    """
    assert tokenizer.padding_side == "left", (
        "tokenizer.padding_side must be 'left' for correct DPO loss computation."
    )

    tokenized = []
    truncation_counts = {"chosen": 0, "rejected": 0}
    total = len(pairs)

    for pair in pairs:
        prompt = pair["problem_id"]  # used as placeholder; actual prompt comes from dataset
        row = {}
        for side in ("chosen", "rejected"):
            text = pair[f"{side}_text"]
            enc = tokenizer(
                text,
                max_length=max_length,
                truncation=True,
                padding=False,
                return_tensors=None,
            )
            ids = enc["input_ids"]
            # Detect truncation: last token should be EOS if not truncated
            if len(ids) == max_length and ids[-1] != tokenizer.eos_token_id:
                truncation_counts[side] += 1
            row[f"{side}_input_ids"]      = ids
            row[f"{side}_attention_mask"] = enc["attention_mask"]

        # Copy scalar metadata that survives into the training batch
        row["pair_id"]               = pair["pair_id"]
        row["chosen_v_phi_score"]    = float(pair.get("chosen_C_tau", 0.0))
        row["rejected_v_phi_score"]  = float(pair.get("rejected_C_tau", 0.0))
        # Step-level variance (paper Eq 10) — used by LCROTrainer for Fix 1 + Fix 2
        row["chosen_step_var"]       = float(pair.get("chosen_step_var", 0.0))
        row["rejected_step_var"]     = float(pair.get("rejected_step_var", 0.0))
        row["margin"]                = float(pair["margin"])
        row["is_hard"]               = int(pair["is_hard"])
        tokenized.append(row)

    # Research guard: fail loudly if truncation is too high
    for side in ("chosen", "rejected"):
        rate = truncation_counts[side] / max(total, 1)
        if logger:
            logger.info("truncation_check", side=side, rate=round(rate, 4), total=total)
        if rate > max_truncation_rate:
            raise RuntimeError(
                f"Truncation rate for '{side}' is {rate:.2%} > {max_truncation_rate:.0%}.\n"
                f"Increase max_length={max_length} or filter long sequences.\n"
                f"High truncation corrupts LCRO loss — aborting."
            )
    return tokenized


# ---------------------------------------------------------------------------
# Dataset-level builder (called from run_build_pairs.py)
# ---------------------------------------------------------------------------

def build_preference_dataset(
    scored_path: str,
    output_dir: str,
    strategy: str = "margin",
    margin_threshold: float = 0.05,
    val_fraction: float = 0.1,
    seed: int = 42,
    logger: Optional[JSONLLogger] = None,
) -> Tuple[str, str]:
    """
    Read all scored trajectories, group by problem_id, build pairs,
    split into train/val, write gzipped JSONL.

    Returns (train_path, val_path).
    """
    os.makedirs(output_dir, exist_ok=True)
    rng = random.Random(seed)

    # Load scored trajectories
    by_problem: Dict[str, List[Dict]] = {}
    with gzip.open(scored_path, "rt") as f:
        for line in f:
            rec = json.loads(line)
            pid = rec["problem_id"]
            by_problem.setdefault(pid, []).append(rec)

    all_pairs: List[Dict] = []
    n_hard = 0
    n_skipped_no_diversity = 0
    margins: List[float] = []

    for problem_id_key, trajs in by_problem.items():
        n_correct = sum(1 for t in trajs if t.get("r_task", 0.0) >= 1.0)

        if n_correct == len(trajs):
            # All correct — skip, no useful signal
            n_skipped_no_diversity += 1
            continue
        elif n_correct == 0:
            # All incorrect — fallback: pair by C_tau (consistency signal only).
            # Chosen = highest C_tau, rejected = lowest C_tau.
            # This keeps the V_phi consistency signal even without task reward.
            sorted_trajs = sorted(trajs, key=lambda t: t.get("C_tau", 0.0), reverse=True)
            if len(sorted_trajs) >= 2:
                best  = sorted_trajs[0]
                worst = sorted_trajs[-1]
                if best.get("C_tau", 0.0) - worst.get("C_tau", 0.0) >= margin_threshold:
                    all_pairs.append(_make_pair(best, worst, is_hard=False))
            continue

        pairs = build_pairs(
            trajs,
            strategy=strategy,
            margin_threshold=margin_threshold,
            rng=rng,
        )
        all_pairs.extend(pairs)
        for p in pairs:
            if p["is_hard"]:
                n_hard += 1
            margins.append(p["margin"])

    if logger:
        logger.info(
            "dataset_summary",
            n_problems=len(by_problem),
            n_problems_skipped_no_diversity=n_skipped_no_diversity,
            n_pairs_total=len(all_pairs),
            n_hard_pairs=n_hard,
            hard_pair_pct=round(n_hard / max(len(all_pairs), 1) * 100, 2),
            margin_mean=round(float(np.mean(margins)), 4) if margins else 0.0,
            margin_p50=round(float(np.percentile(margins, 50)), 4) if margins else 0.0,
            margin_p25=round(float(np.percentile(margins, 25)), 4) if margins else 0.0,
            margin_p75=round(float(np.percentile(margins, 75)), 4) if margins else 0.0,
        )

    # Train / val split (by problem, not by pair — prevents leakage)
    problem_ids = list(by_problem.keys())
    rng.shuffle(problem_ids)
    n_val_problems = max(1, int(len(problem_ids) * val_fraction))
    val_pids = set(problem_ids[:n_val_problems])

    train_pairs = [p for p in all_pairs if p["problem_id"] not in val_pids]
    val_pairs   = [p for p in all_pairs if p["problem_id"] in val_pids]

    train_path = os.path.join(output_dir, "pairs_train.jsonl.gz")
    val_path   = os.path.join(output_dir, "pairs_val.jsonl.gz")

    for path, data in [(train_path, train_pairs), (val_path, val_pairs)]:
        with gzip.open(path, "wt") as f:
            for pair in data:
                f.write(json.dumps(pair) + "\n")

    if logger:
        logger.info(
            "stage_complete",
            total_pairs_train=len(train_pairs),
            total_pairs_val=len(val_pairs),
            hard_pairs_total=n_hard,
            train_path=train_path,
            val_path=val_path,
        )

    return train_path, val_path


def load_pairs_gz(path: str) -> List[Dict[str, Any]]:
    """Load a gzipped JSONL preference file."""
    pairs = []
    with gzip.open(path, "rt") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    return pairs
