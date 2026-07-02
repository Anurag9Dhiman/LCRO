"""
Reference model log-probability precomputation for LCRO.

Pre-computes log π_ref(τ|x) for all preference pairs once and caches to disk.
During LCRO training, the cache is loaded and used directly — the frozen
reference model never runs a forward pass during training, saving ~40% compute.

Validation: before training, 50 random pairs are re-computed from the live
reference model and compared against the cache. If MAE > 0.01 the cache is
rejected and training is aborted.

Compatible with: transformers==4.45.0, torch==2.0.1+cu117, bfloat16 (no fp16)
"""

import gzip
import hashlib
import json
import os
import time
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# Core log-probability computation
# ---------------------------------------------------------------------------

def compute_sequence_logprob(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Compute per-sequence log-probability from model logits.

    Args:
        logits:        (B, L, V) — raw logits from model forward pass
        input_ids:     (B, L)   — token IDs
        attention_mask:(B, L)   — 1 for real tokens, 0 for padding

    Returns:
        log_probs: (B,) — sum of token log-probs over non-padding positions
    """
    # Shift: predict token t+1 from position t
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    shift_mask   = attention_mask[:, 1:].contiguous()

    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_lp  = log_probs.gather(2, shift_labels.unsqueeze(2)).squeeze(2)

    # Zero out padding positions, then sum
    token_lp = token_lp * shift_mask.float()
    return token_lp.sum(dim=-1)


# ---------------------------------------------------------------------------
# Cache builder
# ---------------------------------------------------------------------------

def precompute_ref_logprobs(
    pairs_path: str,
    model_name: str,
    output_path: str,
    batch_size: int = 4,
    max_length: int = 1024,
    logger=None,
) -> None:
    """
    For each (chosen, rejected) pair in pairs_path, compute
    log π_ref(chosen|x) and log π_ref(rejected|x) under the frozen
    reference model, and save to output_path as a .pt file.

    Args:
        pairs_path:  gzipped JSONL preference pairs file
        model_name:  HF model ID (loaded from offline cache)
        output_path: destination .pt file for the cache
        batch_size:  pairs per forward pass (1 chosen + 1 rejected = 2 sequences)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load reference model — read-only, no LoRA
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = "left"

    ref_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Load pairs
    pairs = _load_pairs(pairs_path)
    if logger:
        logger.info("start", model=model_name, n_pairs=len(pairs), batch_size=batch_size)

    cache: Dict[str, Dict[str, float]] = {}
    t0 = time.time()

    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]

        for pair in chunk:
            pair_id = pair["pair_id"]
            result  = {}

            for side in ("chosen", "rejected"):
                text = pair[f"{side}_text"]
                text_hash = hashlib.sha256(text.encode()).hexdigest()[:16]

                enc = tokenizer(
                    text,
                    max_length=max_length,
                    truncation=True,
                    padding="max_length",
                    return_tensors="pt",
                )
                enc = {k: v.to(device) for k, v in enc.items()}

                with torch.no_grad():
                    out = ref_model(**enc)

                lp = compute_sequence_logprob(
                    out.logits, enc["input_ids"], enc["attention_mask"]
                )
                result[f"{side}_logp"]  = round(float(lp.item()), 8)
                result[f"{side}_hash"]  = text_hash  # for cache invalidation

            cache[pair_id] = result

        done = start + len(chunk)
        if (done // batch_size) % 100 == 0 and logger:
            elapsed = time.time() - t0
            logger.info(
                "batch_done",
                model=model_name,
                pairs_done=done,
                total=len(pairs),
                throughput_per_sec=round(done / max(elapsed, 1), 2),
            )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    torch.save({"model": model_name, "cache": cache}, output_path)

    if logger:
        logger.info("stage_complete", model=model_name, n_cached=len(cache), output_path=output_path)


# ---------------------------------------------------------------------------
# Cache validation (called at start of LCRO training)
# ---------------------------------------------------------------------------

def validate_ref_cache(
    cache_path: str,
    pairs_path: str,
    model_name: str,
    n_samples: int = 50,
    max_mae: float = 0.01,
    max_length: int = 1024,
    logger=None,
) -> None:
    """
    Validate the cached log-probs against the live reference model
    on n_samples randomly sampled pairs.

    Raises RuntimeError if MAE > max_mae or correlation < 0.999.
    This is a hard stop — do not silently train on a corrupt cache.
    """
    import random
    import numpy as np

    cached_data = torch.load(cache_path, map_location="cpu")
    cache = cached_data["cache"]

    pairs = _load_pairs(pairs_path)
    sample = random.sample(pairs, min(n_samples, len(pairs)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = "left"

    ref_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    ref_model.eval()

    live_vals, cached_vals = [], []

    for pair in sample:
        pid = pair["pair_id"]
        if pid not in cache:
            continue
        for side in ("chosen", "rejected"):
            text = pair[f"{side}_text"]
            enc  = tokenizer(text, max_length=max_length, truncation=True,
                             padding="max_length", return_tensors="pt")
            enc  = {k: v.to(device) for k, v in enc.items()}
            with torch.no_grad():
                out = ref_model(**enc)
            lp = float(compute_sequence_logprob(out.logits, enc["input_ids"], enc["attention_mask"]).item())
            live_vals.append(lp)
            cached_vals.append(cache[pid][f"{side}_logp"])

    live   = np.array(live_vals)
    cached = np.array(cached_vals)
    mae    = float(np.abs(live - cached).mean())
    corr   = float(np.corrcoef(live, cached)[0, 1]) if len(live) > 1 else 1.0

    if logger:
        logger.info("cache_validation", mae=round(mae, 6), correlation=round(corr, 6), n_samples=len(live_vals))

    if mae > max_mae:
        raise RuntimeError(
            f"Ref log-prob cache validation FAILED.\n"
            f"  MAE={mae:.6f} > threshold={max_mae}\n"
            f"  Re-run scripts/run_ref_logprobs.py to rebuild the cache.\n"
            f"  Cache path: {cache_path}"
        )
    if corr < 0.999:
        raise RuntimeError(
            f"Ref log-prob cache correlation too low: {corr:.6f} < 0.999.\n"
            f"  Cache may be stale or built with a different tokenization.\n"
            f"  Cache path: {cache_path}"
        )

    if logger:
        logger.info("cache_validation_passed", mae=round(mae, 6), corr=round(corr, 6))


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _load_pairs(path: str) -> List[Dict]:
    pairs = []
    with gzip.open(path, "rt") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    return pairs


def load_ref_cache(cache_path: str) -> Dict[str, Dict[str, float]]:
    """Load the cache dict from a .pt file. Used by LCROTrainer at init."""
    data = torch.load(cache_path, map_location="cpu")
    return data["cache"]
