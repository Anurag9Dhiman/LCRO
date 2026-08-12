#!/bin/bash
#SBATCH --job-name=lcro_latent
#SBATCH --partition=gpu
#SBATCH -A YOUR_HPC_ACCOUNT   # set to your cluster account (sbatch --account=... or edit here)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm/09_latent_%x_%j.out
#SBATCH --error=logs/slurm/09_latent_%x_%j.err

# ── LCRO Step 8: Latent Space Analysis ────────────────────────────────────────
# Loads base, vanilla_dpo, and lcro checkpoints sequentially (one at a time
# to stay within 80G GPU memory). Extracts hidden states from 200 test problems
# and produces three figures for the paper analysis section:
#
#   1. step_coherence.pdf          — cosine sim between consecutive step reps
#   2. tsne_correct_vs_incorrect.pdf — t-SNE of final hidden states
#   3. representation_drift.pdf    — distance from base model reps
#
# Run AFTER step 07 (DPO training) completes.
#
# Submit:
#   sbatch --dependency=afterok:<all_dpo_job_ids> \
#          --export=MODEL=qwen,DATASET=gsm8k \
#          scripts/slurm/09_latent_analysis.slurm

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

MODEL="${MODEL:-qwen}"        # default: qwen (performed better in initial runs)
DATASET="${DATASET:-gsm8k}"   # default: gsm8k (most established benchmark)

module purge
# Load CUDA module for your cluster — adjust name as needed (run: module avail cuda)
module load cuda/12.4

eval "$(conda shell.bash hook)" 2>/dev/null || source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lcro

export TRANSFORMERS_OFFLINE=1
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p logs/slurm logs/app results/latent_analysis

echo "[SLURM] Job ID: $SLURM_JOB_ID  Node: $(hostname)"
echo "[SLURM] Model: $MODEL  Dataset: $DATASET"
echo "[SLURM] Start: $(date)"
nvidia-smi

# Install dependencies if not present
python -c "import sklearn" 2>/dev/null || pip install scikit-learn --quiet
python -c "import matplotlib" 2>/dev/null || pip install matplotlib --quiet

python scripts/run_latent_analysis.py \
    --config         configs/lcro_config.json \
    --model          "$MODEL" \
    --dataset        "$DATASET" \
    --checkpoint_dir checkpoints/dpo \
    --data_dir       data/processed \
    --output_dir     results/latent_analysis \
    --n_problems     200 \
    --device         cuda

echo "[SLURM] Latent analysis done ($MODEL/$DATASET): $(date)"
echo "[SLURM] Figures saved to: results/latent_analysis/$MODEL/$DATASET/"
