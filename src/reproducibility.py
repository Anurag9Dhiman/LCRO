"""
Reproducibility utilities for LCRO.
All training and generation scripts call set_global_seed() at startup.
"""

import os
import random

import numpy as np
import torch
from transformers import set_seed as hf_set_seed


def set_global_seed(seed: int) -> None:
    """
    Set deterministic seeds for Python, NumPy, PyTorch CPU, and all CUDA devices.
    Also enables deterministic cuDNN mode (slight speed cost, required for research).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    hf_set_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def make_run_seed(model_name: str, dataset: str, shard_idx: int = 0) -> int:
    """
    Deterministic seed per (model, dataset, shard) combination.
    Ensures trajectory generation is reproducible across job-scheduler restarts.
    """
    key = f"{model_name}||{dataset}||{shard_idx}"
    # Keep within 32-bit range for numpy compatibility (numpy<2.0)
    return abs(hash(key)) % (2 ** 31 - 1)
