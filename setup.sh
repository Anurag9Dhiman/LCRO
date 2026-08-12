#!/bin/bash
# =============================================================================
# LCRO — One-time setup script (local machine or HPC login node)
#
# Usage:
#   bash setup.sh
#
# What it does:
#   1. Creates the required directory tree
#   2. Builds the conda environment from environment.yml
#   3. Downloads / caches datasets
#   4. (Optional) Downloads model weights via download_models.sh
#   5. Runs the test suite to verify the installation
# =============================================================================

set -euo pipefail
cd "$(dirname "$0")"

echo "============================================================"
echo " LCRO setup — $(date)"
echo " Working directory: $(pwd)"
echo "============================================================"

# ---------------------------------------------------------------------------
# 1 — Directory tree
# ---------------------------------------------------------------------------
echo ""
echo "[1/5] Creating directory structure..."

mkdir -p logs/slurm logs/app
mkdir -p data/raw data/processed
mkdir -p checkpoints/verifier results/figures

for MODEL in mistral qwen; do
    for DATASET in gsm8k math bbh; do
        mkdir -p "data/trajectories/$MODEL/$DATASET"
        mkdir -p "data/scored/$MODEL/$DATASET"
        mkdir -p "data/pairs/$MODEL/$DATASET"
        mkdir -p "data/ref_logprobs/$MODEL/$DATASET"
        mkdir -p "checkpoints/dpo/lcro/$MODEL/$DATASET"
        mkdir -p "checkpoints/dpo/vanilla_dpo/$MODEL/$DATASET"
        mkdir -p "checkpoints/dpo/sft/$MODEL/$DATASET"
    done
done

echo "    Directory tree created."

# ---------------------------------------------------------------------------
# 2 — Conda environment
# ---------------------------------------------------------------------------
echo ""
echo "[2/5] Setting up conda environment..."

eval "$(conda shell.bash hook)" 2>/dev/null || source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | grep -qE "^lcro\s"; then
    echo "    Environment 'lcro' already exists — skipping."
    echo "    To rebuild: conda env remove -n lcro && bash setup.sh"
else
    echo "    Creating 'lcro' from environment.yml (~5-10 min)..."
    conda env create -f environment.yml
    echo "    Environment created."
fi

# ---------------------------------------------------------------------------
# 3 — Dataset download
# ---------------------------------------------------------------------------
echo ""
echo "[3/5] Downloading and caching datasets..."

conda run -n lcro python -c "
import sys
print(f'    Python: {sys.version.split()[0]}')
from datasets import load_dataset

print('    Downloading gsm8k ...', flush=True)
load_dataset('gsm8k', 'main', split='train')
load_dataset('gsm8k', 'main', split='test')

print('    Downloading MATH ...', flush=True)
subsets = ['algebra','counting_and_probability','geometry',
           'intermediate_algebra','number_theory','prealgebra','precalculus']
for s in subsets:
    load_dataset('EleutherAI/hendrycks_math', s, split='train')
    load_dataset('EleutherAI/hendrycks_math', s, split='test')

print('    Downloading BIG-Bench Hard ...', flush=True)
load_dataset('lukaemon/bbh', split='test')

print('    All datasets cached.')
"

# ---------------------------------------------------------------------------
# 4 — Model weights
# ---------------------------------------------------------------------------
echo ""
echo "[4/5] Model weights..."
echo ""
echo "    Run the following to download all required model weights:"
echo ""
echo "      bash download_models.sh"
echo ""
echo "    This downloads ~30 GB (DeBERTa verifier + Qwen2-7B + Mistral-7B)."
echo "    Skip this step if weights are already in your HuggingFace cache."
echo ""
echo "    On HPC clusters: set HF_HOME to a shared scratch directory so"
echo "    compute nodes can load weights without re-downloading:"
echo "      export HF_HOME=/path/to/shared/cache && bash download_models.sh"

# ---------------------------------------------------------------------------
# 5 — Test suite
# ---------------------------------------------------------------------------
echo ""
echo "[5/5] Running test suite..."
conda run -n lcro python test_suite.py

# ---------------------------------------------------------------------------
echo ""
echo "============================================================"
echo " Setup complete."
echo ""
echo " Next steps:"
echo "   1.  bash download_models.sh      # download model weights"
echo "   2.  conda activate lcro"
echo "   3a. Local run:"
echo "         python scripts/run_preprocess.py --config configs/lcro_config.json"
echo "         python scripts/run_train_verifier.py --config configs/lcro_config.json"
echo "         python scripts/run_generate_trajectories.py --model qwen --dataset gsm8k ..."
echo "         python scripts/run_score_trajectories.py  --model qwen --dataset gsm8k ..."
echo "         python scripts/run_build_pairs.py         --model qwen --dataset gsm8k ..."
echo "         python scripts/run_ref_logprobs.py        --model qwen --dataset gsm8k ..."
echo "         python scripts/run_dpo_training.py        --model qwen --dataset gsm8k ..."
echo "         python scripts/run_evaluation.py          --model qwen --dataset gsm8k ..."
echo "   3b. SLURM cluster (edit #SBATCH -A in scripts/slurm/ first):"
echo "         bash submit_pipeline.sh"
echo "============================================================"
