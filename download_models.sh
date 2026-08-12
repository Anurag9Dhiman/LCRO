#!/bin/bash
# Download and cache all model weights needed for LCRO.
#
# Run this once before starting training. On HPC clusters, run on the
# login node (which has internet access) and set HF_HOME to a directory
# visible to compute nodes.
#
# Usage:
#   bash download_models.sh
#
# Models downloaded (~30 GB total):
#   microsoft/deberta-v3-large         (~900 MB)  — step-consistency verifier
#   mistralai/Mistral-7B-Instruct-v0.2 (~14 GB)   — policy model (optional)
#   Qwen/Qwen2-7B-Instruct             (~15 GB)   — policy model (optional)

set -euo pipefail
cd "$(dirname "$0")"

eval "$(conda shell.bash hook)" 2>/dev/null || source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lcro

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false

echo "============================================================"
echo " LCRO model download — $(date)"
echo " HF_HOME: $HF_HOME"
echo "============================================================"

python - <<'EOF'
import os
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

models = [
    ("microsoft/deberta-v3-large",          "verifier"),
    ("mistralai/Mistral-7B-Instruct-v0.2",  "policy"),
    ("Qwen/Qwen2-7B-Instruct",              "policy"),
]

for hf_name, role in models:
    print(f"\n[{role}] Downloading {hf_name} ...", flush=True)
    try:
        AutoTokenizer.from_pretrained(hf_name)
        if role == "verifier":
            AutoModel.from_pretrained(hf_name)
        else:
            AutoModelForCausalLM.from_pretrained(hf_name)
        print(f"  Done: {hf_name}", flush=True)
    except Exception as e:
        print(f"  FAILED: {e}", flush=True)
        raise

print("\nAll models cached.")
EOF
