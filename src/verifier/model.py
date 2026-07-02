"""
V_phi — Learned step-consistency verifier for LCRO.

Architecture: DeBERTa-v3-large cross-encoder with regression head.
Input:  [CLS] {step_i-1} [SEP] {step_i} [SEP]
Output: scalar in [0, 1], where 1 = logically consistent pair.

Compatible with:
  - transformers==4.45.0
  - torch==2.0.1 + CUDA 11.7
  - bfloat16 weights (no bitsandbytes)
"""

import os
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizer


class StepConsistencyVerifier(nn.Module):
    """
    Cross-encoder that scores the logical consistency of consecutive
    reasoning steps (a_{i-1}, a_i).

    Outputs a scalar in [0, 1]:
      ~1.0  → step a_i logically follows from a_{i-1}
      ~0.0  → contradiction or non-sequitur
    """

    def __init__(self, model_name: str = "microsoft/deberta-v3-large") -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size

        self.score_head = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            input_ids:      (B, L)
            attention_mask: (B, L)
            token_type_ids: (B, L) — optional, some DeBERTa variants use it
        Returns:
            scores: (B,) in [0, 1]
        """
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids

        outputs = self.encoder(**kwargs)
        cls_emb = outputs.last_hidden_state[:, 0, :]   # [CLS] token
        return self.score_head(cls_emb).squeeze(-1)

    @torch.no_grad()
    def score_pair(
        self,
        step_prev: str,
        step_curr: str,
        tokenizer: PreTrainedTokenizer,
        device: torch.device,
        max_length: int = 512,
    ) -> float:
        """Score a single (a_{i-1}, a_i) pair. Returns a Python float."""
        enc = tokenizer(
            step_prev,
            step_curr,
            max_length=max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        score = self.forward(**enc)
        return float(score.item())

    @torch.no_grad()
    def score_batch(
        self,
        pairs: List[Tuple[str, str]],
        tokenizer: PreTrainedTokenizer,
        device: torch.device,
        batch_size: int = 64,
        max_length: int = 512,
    ) -> List[float]:
        """Score a list of (step_prev, step_curr) pairs in batches."""
        scores: List[float] = []
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            prevs = [p[0] for p in chunk]
            currs = [p[1] for p in chunk]
            enc = tokenizer(
                prevs,
                currs,
                max_length=max_length,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            batch_scores = self.forward(**enc)
            scores.extend(batch_scores.cpu().tolist())
        return scores


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def load_verifier(
    model_name: str,
    checkpoint_path: Optional[str] = None,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple["StepConsistencyVerifier", PreTrainedTokenizer]:
    """
    Instantiate and optionally restore a verifier from a checkpoint.

    Args:
        model_name:       HuggingFace model ID (loaded from offline cache)
        checkpoint_path:  path to model.pt saved by CheckpointManager
        device:           target device (default: cuda if available)
        dtype:            bfloat16 recommended on V100 (no fp16 NaN)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = StepConsistencyVerifier(model_name=model_name)
    model = model.to(dtype=dtype, device=device)

    if checkpoint_path is not None:
        state = torch.load(checkpoint_path, map_location=device)
        # Handle both raw state_dict and CheckpointManager format
        if "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        model.load_state_dict(state)

    model.eval()
    return model, tokenizer


def build_calibrated_verifier(
    model_name: str,
    checkpoint_path: str,
    temperature: float = 1.0,
    device: Optional[torch.device] = None,
) -> Tuple["CalibratedVerifier", PreTrainedTokenizer]:
    """Wrap verifier with temperature scaling for calibrated probabilities."""
    verifier, tokenizer = load_verifier(model_name, checkpoint_path, device)
    return CalibratedVerifier(verifier, temperature), tokenizer


class CalibratedVerifier(nn.Module):
    """Wraps V_phi with a learned temperature scalar for calibration."""

    def __init__(self, verifier: StepConsistencyVerifier, temperature: float = 1.0) -> None:
        super().__init__()
        self.verifier = verifier
        self.temperature = nn.Parameter(torch.tensor([temperature]))

    def forward(self, **kwargs) -> torch.Tensor:
        raw = self.verifier(**kwargs)
        # Logit-scale then re-sigmoid
        logit = torch.logit(raw.clamp(1e-6, 1 - 1e-6))
        return torch.sigmoid(logit / self.temperature)

    @torch.no_grad()
    def score_batch(self, *args, **kwargs) -> List[float]:
        return self.verifier.score_batch(*args, **kwargs)
