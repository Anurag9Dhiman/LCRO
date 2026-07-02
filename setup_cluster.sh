#!/bin/bash
# =============================================================================
# LCRO — One-time cluster setup script
# Run this ONCE on the PARAM-Rudra (IITM HPCE) login node before submitting jobs.
#
# Usage:
#   bash setup_cluster.sh
#
# What it does:
#   1. Creates all required directories
#   2. Builds the conda environment from environment.yml
#   3. Downloads / caches datasets (requires internet on login node)
#   4. Guides you through model weight setup
#   5. Runs the test suite to verify the environment
# =============================================================================

set -euo pipefail
cd "$(dirname "$0")"          # always run from the lcro/ root

echo "============================================================"
echo " LCRO cluster setup — $(date)"
echo " Working directory: $(pwd)"
echo " Cluster: PARAM-Rudra (IITM HPCE)"
echo "============================================================"


# -----------------------------------------------------------------------------
# Step 1 — Directory structure
# -----------------------------------------------------------------------------
echo ""
echo "[1/5] Creating directory structure..."

# logs/slurm MUST exist before sbatch (SLURM writes --output/-e files at job start)
mkdir -p logs/slurm
mkdir -p logs/app

# Data pipeline directories
mkdir -p data/raw
mkdir -p data/processed

# Per model × dataset subdirectories
for MODEL in mistral qwen; do
    for DATASET in gsm8k math bbh; do
        mkdir -p "data/trajectories/$MODEL/$DATASET"
        mkdir -p "data/scored/$MODEL/$DATASET"
        mkdir -p "data/pairs/$MODEL/$DATASET"
        mkdir -p "data/ref_logprobs/$MODEL/$DATASET"
        mkdir -p "checkpoints/dpo/$MODEL/$DATASET"
    done
done

mkdir -p checkpoints/verifier
mkdir -p results/figures

echo "    Directory tree created."
echo ""
echo "    data/"
echo "      raw/  processed/"
echo "      trajectories|scored|pairs|ref_logprobs/"
echo "        llama|mistral|qwen / gsm8k|math|bbh/"
echo "    checkpoints/"
echo "      verifier/   dpo/llama|mistral|qwen/gsm8k|math|bbh/"
echo "    results/figures/"
echo "    logs/slurm/   logs/app/"


# -----------------------------------------------------------------------------
# Step 2 — Conda environment
# -----------------------------------------------------------------------------
echo ""
echo "[2/5] Setting up conda environment..."

# Initialize conda for this shell
eval "$(conda shell.bash hook)" 2>/dev/null || {
    # Fallback: source from module if conda hook is not in PATH
    module load anaconda3 2>/dev/null || true
    eval "$(conda shell.bash hook)"
}

if conda env list | grep -q "^lcro "; then
    echo "    Environment 'lcro' already exists — skipping create."
    echo "    To rebuild: conda env remove -n lcro && bash setup_cluster.sh"
else
    echo "    Creating 'lcro' from environment.yml (this takes ~10 min)..."
    conda env create -f environment.yml
    echo "    Environment created."
fi


# -----------------------------------------------------------------------------
# Step 3 — Dataset download / cache
# TRANSFORMERS_OFFLINE=1 is set on compute nodes, so datasets must be
# cached here on the login node (which has internet access).
# -----------------------------------------------------------------------------
echo ""
echo "[3/5] Downloading and caching datasets..."

conda run -n lcro python -c "
import sys
print(f'    Python: {sys.version.split()[0]}')

from datasets import load_dataset
print('    Downloading gsm8k...', flush=True)
load_dataset('gsm8k', 'main', split='train')
load_dataset('gsm8k', 'main', split='test')

print('    Downloading MATH (EleutherAI/hendrycks_math)...', flush=True)
subsets = ['algebra','counting_and_probability','geometry',
           'intermediate_algebra','number_theory','prealgebra','precalculus']
for s in subsets:
    load_dataset('EleutherAI/hendrycks_math', s, split='train')
    load_dataset('EleutherAI/hendrycks_math', s, split='test')

print('    Downloading BIG-Bench Hard...', flush=True)
load_dataset('lukaemon/bbh', split='test')

print('    All datasets cached.')
"


# -----------------------------------------------------------------------------
# Step 4 — Model weights
# TRANSFORMERS_OFFLINE=1 on compute nodes means model weights must either:
#   (a) Be in the HuggingFace cache (~/.cache/huggingface/hub/), or
#   (b) Be in a local directory set via local_path in the config.
#
# On PARAM-Rudra, prefer /scratch/<username>/ for large model files.
# Files in /scratch not accessed in 3 months are permanently deleted.
# -----------------------------------------------------------------------------
echo ""
echo "[4/5] Model weights setup..."
echo ""
echo "    Choose how models are available on this cluster:"
echo ""
echo "    Option A — Download to HF cache (login node must have internet + ~50 GB free):"
echo "      Uncomment the block below in this script and re-run, OR run manually:"
echo ""
echo "        conda run -n lcro python -c \\"
echo "          \"from transformers import AutoModelForCausalLM, AutoTokenizer"
echo "          for m in ['meta-llama/Meta-Llama-3-8B-Instruct',"
echo "                    'mistralai/Mistral-7B-Instruct-v0.2',"
echo "                    'Qwen/Qwen2-7B-Instruct',"
echo "                    'microsoft/deberta-v3-large']:"
echo "              print(f'Downloading {m}...')"
echo "              AutoModelForCausalLM.from_pretrained(m)"
echo "              AutoTokenizer.from_pretrained(m)\""
echo ""
echo "    Option B — Models already on cluster at a shared path (recommended on PARAM-Rudra):"
echo "      Edit configs/lcro_config.json and add local_path for each model:"
echo ""
echo "        {\"slug\": \"llama\", \"hf_name\": \"...\", \"local_path\": \"/scratch/\$USER/models/llama3-8b\"}"
echo ""
echo "    NOTE: microsoft/deberta-v3-large (verifier) always needs to be cached:"
echo "        conda run -n lcro python -c \\"
echo "          \"from transformers import AutoModel, AutoTokenizer; \\"
echo "           AutoModel.from_pretrained('microsoft/deberta-v3-large'); \\"
echo "           AutoTokenizer.from_pretrained('microsoft/deberta-v3-large')\""

# ---- Uncomment to auto-download all models ----
# echo "    Downloading all model weights (this takes ~30 min and ~50 GB)..."
# conda run -n lcro python -c "
# from transformers import AutoModelForCausalLM, AutoTokenizer
# models = [
#     'meta-llama/Meta-Llama-3-8B-Instruct',
#     'mistralai/Mistral-7B-Instruct-v0.2',
#     'Qwen/Qwen2-7B-Instruct',
#     'microsoft/deberta-v3-large',
# ]
# for m in models:
#     print(f'  Downloading {m}...', flush=True)
#     AutoModelForCausalLM.from_pretrained(m)
#     AutoTokenizer.from_pretrained(m)
# print('  All models cached.')
# "


# -----------------------------------------------------------------------------
# Step 5 — Test suite
# Runs all 10 checks without GPU to verify the environment.
# -----------------------------------------------------------------------------
echo ""
echo "[5/5] Running test suite..."
conda run -n lcro python test_suite.py


# -----------------------------------------------------------------------------
# Done
# -----------------------------------------------------------------------------
echo ""
echo "============================================================"
echo " Setup complete."
echo ""
echo " IMPORTANT: Replace ACCOUNT in all scripts/slurm/*.slurm files"
echo " with your actual PARAM-Rudra account name before submitting."
echo " Check your account with: sacctmgr show user \$USER"
echo ""
echo " Also verify the CUDA module name with: module avail cuda"
echo " Current placeholder in scripts: 'cuda/12.4'"
echo ""
echo " Next steps:"
echo "   1. Complete model weights setup (Step 4 above) if not done"
echo "   2. Submit the pipeline in order:"
echo ""
echo "      sbatch scripts/slurm/01_preprocess.slurm"
echo "      sbatch scripts/slurm/02_train_verifier.slurm"
echo ""
echo "      # Steps 3-7: one SLURM job per model × dataset (9 jobs each)"
echo "      for MODEL in mistral qwen; do"
echo "        for DATASET in gsm8k math bbh; do"
echo "          sbatch --export=MODEL=\$MODEL,DATASET=\$DATASET scripts/slurm/03_generate_trajectories.slurm"
echo "          sbatch --export=MODEL=\$MODEL,DATASET=\$DATASET scripts/slurm/04_score_trajectories.slurm"
echo "          sbatch --export=MODEL=\$MODEL,DATASET=\$DATASET scripts/slurm/05_build_pairs.slurm"
echo "          sbatch --export=MODEL=\$MODEL,DATASET=\$DATASET scripts/slurm/06_ref_logprobs.slurm"
echo "          sbatch --export=MODEL=\$MODEL,DATASET=\$DATASET scripts/slurm/07_dpo_training.slurm"
echo "        done"
echo "      done"
echo ""
echo "      sbatch scripts/slurm/08_evaluation.slurm"
echo "      sbatch scripts/slurm/09_ablations.slurm"
echo "      python scripts/run_visualize.py   # run on login node"
echo ""
echo "   3. Monitor jobs:  squeue -u \$USER"
echo "   4. Cancel a job:  scancel <JOBID>"
echo "   5. Node status:   sinfo -p gpu"
echo "   6. Check logs:    tail -f logs/app/dpo_llama.jsonl"
echo "============================================================"
