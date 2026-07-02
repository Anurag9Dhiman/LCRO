#!/bin/bash
#SBATCH --job-name=lcro_verifier
#SBATCH --partition=gpu
#SBATCH -A iitm                   # <-- replace with your PARAM-Rudra account name
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm/02_train_verifier_%j.out
#SBATCH --error=logs/slurm/02_train_verifier_%j.err

# ── LCRO Step 1: Train V_phi step-consistency verifier ────────────────────────
# DeBERTa-v3-large cross-encoder, ~3 epochs on gold step pairs.
# Runtime: ~4–6h on 1×A100/V100.
#
# Submit: sbatch scripts/slurm/02_train_verifier.slurm

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module purge
module load nvhpc-24.5/nvhpc-hpcx-cuda12/24.5

source /home/apps/MLDL/DL-CondaPy3/etc/profile.d/conda.sh
conda activate /home/ma25m004/lcro_env

export TRANSFORMERS_OFFLINE=1
export HF_HOME=/scratch/$USER/huggingface_cache
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p logs/slurm logs/app checkpoints/verifier

echo "[SLURM] Job ID: $SLURM_JOB_ID  Node: $(hostname)  Start: $(date)"
nvidia-smi

RESUME_FLAG=""
[ -f "checkpoints/verifier/latest.pt" ] && RESUME_FLAG="--resume"

python scripts/run_train_verifier.py \
    --config     configs/lcro_config.json \
    --data_dir   data/processed \
    --output_dir checkpoints/verifier \
    --log_dir    logs/app \
    $RESUME_FLAG

echo "[SLURM] Verifier training done: $(date)"
