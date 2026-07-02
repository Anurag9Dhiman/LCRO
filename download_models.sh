#!/bin/bash
# Download and cache all models needed for LCRO.
# Run ONCE on the login node (has internet). Compute nodes use TRANSFORMERS_OFFLINE=1.
#
# Usage: bash download_models.sh
#
# Models downloaded (~60 GB total):
#   microsoft/deberta-v3-large  (~900 MB) — step-consistency verifier
#   mistralai/Mistral-7B-Instruct-v0.2 (~14 GB) — policy model
#   Qwen/Qwen2-7B-Instruct      (~15 GB) — policy model

set -euo pipefail
cd "$(dirname "$0")"

source /home/apps/MLDL/DL-CondaPy3/etc/profile.d/conda.sh
conda activate /home/ma25m004/lcro_env

export HF_HOME=/scratch/ma25m004/huggingface_cache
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
        print(f"  ✓ {hf_name} cached.", flush=True)
    except Exception as e:
        print(f"  ✗ FAILED: {e}", flush=True)
        raise

print("\nAll models cached. Ready to submit PBS jobs.")
EOF
