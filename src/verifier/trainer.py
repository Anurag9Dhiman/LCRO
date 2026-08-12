"""
V_phi training loop for LCRO.

Trains StepConsistencyVerifier (DeBERTa-v3-large cross-encoder) to score
logical consistency between consecutive reasoning steps.

Training data:
  - Positive pairs (score ~1.0): consecutive steps from gold solutions
  - Negative pairs (score ~0.0): shuffled steps, cross-problem contamination,
                                  generated contradictions

Loss: MSE with soft labels in {0.0, 0.25, 0.5, 0.75, 1.0}
Compatible with: transformers==4.45.0, peft==0.10.0, torch==2.0.1+cu117
"""

import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from src.checkpoint_utils import CheckpointManager, WalltimeGuard
from src.logging_utils import JSONLLogger
from src.verifier.model import StepConsistencyVerifier


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class StepPairDataset(Dataset):
    """
    Dataset of (step_prev, step_curr, label) triples.
    Labels are soft floats in [0, 1].
    """

    def __init__(
        self,
        pairs: List[Dict[str, Any]],
        tokenizer,
        max_length: int = 512,
    ) -> None:
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.pairs[idx]
        enc = self.tokenizer(
            item["step_prev"],
            item["step_curr"],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(item["label"], dtype=torch.float32),
        }


# ---------------------------------------------------------------------------
# Negative pair generators
# ---------------------------------------------------------------------------

def build_positive_pairs(
    trajectories: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Consecutive gold steps → label 1.0"""
    pairs = []
    for traj in trajectories:
        steps = traj.get("gold_steps", [])
        for i in range(1, len(steps)):
            pairs.append({
                "step_prev": steps[i - 1],
                "step_curr": steps[i],
                "label":     1.0,
                "source":    "gold_consecutive",
            })
    return pairs


def build_negative_pairs(
    trajectories: List[Dict[str, Any]],
    rng: random.Random,
    hard_negative_ratio: float = 0.4,
) -> List[Dict[str, Any]]:
    """
    Three negative strategies:
    1. Shuffled steps from the same problem (label 0.0)
    2. Cross-problem step contamination (label 0.0)
    3. Reversed pairs (step_i paired with step_{i-2}) (label 0.25)
    """
    pairs = []
    all_steps = [s for t in trajectories for s in t.get("gold_steps", [])]

    for traj in trajectories:
        steps = traj.get("gold_steps", [])
        if len(steps) < 2:
            continue

        # 1. Shuffled
        shuffled = steps.copy()
        rng.shuffle(shuffled)
        for i in range(1, len(shuffled)):
            pairs.append({
                "step_prev": shuffled[i - 1],
                "step_curr": shuffled[i],
                "label":     0.0,
                "source":    "shuffled",
            })

        # 2. Cross-problem contamination
        n_cross = max(1, int(len(steps) * hard_negative_ratio))
        for _ in range(n_cross):
            foreign = rng.choice(all_steps)
            anchor  = rng.choice(steps)
            if foreign.strip() != anchor.strip():
                pairs.append({
                    "step_prev": anchor,
                    "step_curr": foreign,
                    "label":     0.0,
                    "source":    "cross_problem",
                })

        # 3. Reversed / skip pairs (partial inconsistency)
        for i in range(2, len(steps)):
            pairs.append({
                "step_prev": steps[i],
                "step_curr": steps[i - 2],
                "label":     0.25,
                "source":    "reversed",
            })

    return pairs


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def compute_calibration(
    model: StepConsistencyVerifier,
    val_loader: DataLoader,
    device: torch.device,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """
    Compute Expected Calibration Error (ECE) and bin statistics.
    Returns a dict suitable for logging.
    """
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in val_loader:
            ids  = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            preds = model(input_ids=ids, attention_mask=mask).cpu().float().numpy()
            labels = batch["label"].float().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

    preds  = np.array(all_preds)
    labels = np.array(all_labels)
    bins   = np.linspace(0, 1, n_bins + 1)

    frac_pos, mean_pred, ece = [], [], 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (preds >= lo) & (preds < hi)
        if mask.sum() == 0:
            frac_pos.append(0.0)
            mean_pred.append(float((lo + hi) / 2))
            continue
        fp = float(labels[mask].mean())
        mp = float(preds[mask].mean())
        frac_pos.append(fp)
        mean_pred.append(mp)
        ece += abs(fp - mp) * mask.sum() / len(preds)

    return {
        "ece":                    round(float(ece), 6),
        "fraction_of_positives":  [round(x, 4) for x in frac_pos],
        "mean_predicted":         [round(x, 4) for x in mean_pred],
        "n_bins":                 n_bins,
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_verifier(
    model_name: str,
    trajectories: List[Dict[str, Any]],
    output_dir: str,
    config: Dict[str, Any],
    logger: JSONLLogger,
    walltime: str = "48:00:00",
    resume: bool = True,
) -> str:
    """
    Full training loop for V_phi.

    Args:
        model_name:    HF model id (e.g. "microsoft/deberta-v3-large")
        trajectories:  list of trajectory dicts with 'gold_steps' field
        output_dir:    checkpoint directory
        config:        verifier_config.json contents
        logger:        JSONLLogger instance
        walltime:      HPC walltime string HH:MM:SS
        resume:        whether to resume from latest checkpoint

    Returns:
        path to best model checkpoint
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype  = torch.bfloat16  # V100-safe, no fp16 NaN

    guard  = WalltimeGuard(walltime, buffer_minutes=30)
    ckpt_mgr = CheckpointManager(
        output_dir, stage="verifier",
        metric_name="val_auc", metric_mode="max",
        keep_last=config.get("keep_last_checkpoints", 3),
    )

    # ----- Build data -----
    rng = random.Random(42)
    pos_pairs = build_positive_pairs(trajectories)
    neg_pairs = build_negative_pairs(
        trajectories, rng,
        hard_negative_ratio=config.get("hard_negative_ratio", 0.4),
    )
    all_pairs = pos_pairs + neg_pairs
    rng.shuffle(all_pairs)

    val_n    = max(1, int(len(all_pairs) * config.get("val_split", 0.1)))
    val_data = all_pairs[:val_n]
    trn_data = all_pairs[val_n:]

    logger.info(
        "train_start",
        model=model_name,
        n_train_pairs=len(trn_data),
        n_val_pairs=len(val_data),
        n_pos=len(pos_pairs),
        n_neg=len(neg_pairs),
        dtype="bfloat16",
    )

    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup  # noqa: PLC0415
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    max_len   = config.get("max_length", 512)
    batch_sz  = config.get("batch_size", 32)

    trn_ds  = StepPairDataset(trn_data, tokenizer, max_len)
    val_ds  = StepPairDataset(val_data,  tokenizer, max_len)
    trn_loader = DataLoader(trn_ds, batch_size=batch_sz, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_sz, shuffle=False, num_workers=2, pin_memory=True)

    # ----- Model -----
    model = StepConsistencyVerifier(model_name=model_name).to(dtype=dtype, device=device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    # ----- Optimizer -----
    lr      = config.get("learning_rate", 2e-5)
    epochs  = config.get("num_epochs", 5)
    warmup  = config.get("warmup_ratio", 0.1)
    total_steps = len(trn_loader) * epochs

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=config.get("weight_decay", 0.01))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * warmup),
        num_training_steps=total_steps,
    )
    criterion = nn.MSELoss()

    start_step = 0
    # ----- Resume -----
    if resume:
        ckpt = ckpt_mgr.load_latest(map_location=str(device))
        if ckpt:
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            if "scheduler" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler"])
            if "rng" in ckpt:
                torch.set_rng_state(ckpt["rng"]["torch_cpu"])
                if torch.cuda.is_available() and ckpt["rng"]["torch_cuda"]:
                    torch.cuda.set_rng_state_all(ckpt["rng"]["torch_cuda"])
            start_step = ckpt["meta"].get("step", 0)
            logger.info("resumed", from_step=start_step)

    # ----- Training -----
    save_every = config.get("save_every_n_steps", 500)
    global_step = start_step

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for batch_idx, batch in enumerate(trn_loader):
            if guard.should_save_and_exit():
                ckpt_mgr.save(
                    global_step,
                    model.state_dict() if not isinstance(model, nn.DataParallel) else model.module.state_dict(),
                    optimizer.state_dict(),
                    meta={"step": global_step, "epoch": epoch, "reason": "walltime"},
                    scheduler_state=scheduler.state_dict(),
                )
                logger.info("walltime_exit", step=global_step)
                import sys; sys.exit(0)

            ids   = batch["input_ids"].to(device)
            mask  = batch["attention_mask"].to(device)
            labels = batch["label"].to(device=device, dtype=dtype)

            optimizer.zero_grad()
            preds = model(input_ids=ids, attention_mask=mask)
            loss  = criterion(preds.float(), labels.float())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            global_step  += 1

            if global_step % 100 == 0:
                logger.info(
                    "step",
                    epoch=epoch + 1,
                    step=global_step,
                    train_loss=round(running_loss / 100, 6),
                    lr=round(scheduler.get_last_lr()[0], 8),
                )
                running_loss = 0.0

            if global_step % save_every == 0:
                val_metrics = _eval_epoch(model, val_loader, criterion, device, dtype)
                cal = compute_calibration(model, val_loader, device)
                logger.info("calibration", step=global_step, **cal)
                logger.info("checkpoint_saved", step=global_step, **val_metrics)
                raw_model = model.module if isinstance(model, nn.DataParallel) else model
                ckpt_mgr.save(
                    global_step,
                    raw_model.state_dict(),
                    optimizer.state_dict(),
                    meta={**val_metrics, "step": global_step, "epoch": epoch},
                    scheduler_state=scheduler.state_dict(),
                )

        # End-of-epoch validation
        val_metrics = _eval_epoch(model, val_loader, criterion, device, dtype)
        logger.info("epoch_end", epoch=epoch + 1, **val_metrics)

    logger.info("stage_complete", best_val_auc=ckpt_mgr.manifest.get("best_metric_value"))
    return os.path.join(output_dir, "best", "model.pt")


def _eval_epoch(model, loader, criterion, device, dtype) -> Dict[str, float]:
    """Quick validation: loss, accuracy, AUC approximation."""
    from sklearn.metrics import roc_auc_score, f1_score

    model.eval()
    all_preds, all_labels, total_loss = [], [], 0.0

    with torch.no_grad():
        for batch in loader:
            ids    = batch["input_ids"].to(device)
            mask   = batch["attention_mask"].to(device)
            labels = batch["label"].to(device=device, dtype=dtype)
            preds  = model(input_ids=ids, attention_mask=mask)
            total_loss += criterion(preds.float(), labels.float()).item()
            all_preds.extend(preds.cpu().float().tolist())
            all_labels.extend(batch["label"].tolist())

    np_preds   = np.array(all_preds)
    np_labels  = np.array(all_labels)
    binary_labels = (np_labels >= 0.5).astype(int)
    binary_preds  = (np_preds >= 0.5).astype(int)

    auc = float(roc_auc_score(binary_labels, np_preds)) if len(set(binary_labels)) > 1 else 0.5
    acc = float((binary_preds == binary_labels).mean())
    f1  = float(f1_score(binary_labels, binary_preds, zero_division=0))

    return {
        "val_loss":     round(total_loss / len(loader), 6),
        "val_auc":      round(auc, 6),
        "val_accuracy": round(acc, 6),
        "val_f1":       round(f1, 6),
    }
