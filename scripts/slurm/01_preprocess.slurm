#!/bin/bash
#SBATCH --job-name=lcro_preprocess
#SBATCH --partition=gpu
#SBATCH -A iitm                   # <-- replace with your PARAM-Rudra account name
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/01_preprocess_%j.out
#SBATCH --error=logs/slurm/01_preprocess_%j.err

# ── LCRO Step 0: Preprocess all datasets ──────────────────────────────────────
# Runtime: ~30 min (downloads + tokenization)
# Runs on CPU — no GPU needed.
#
# Submit: sbatch scripts/slurm/01_preprocess.slurm

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module purge
module load nvhpc-24.5/nvhpc-hpcx-cuda12/24.5                # adjust to available module: `module avail cuda`

source /home/apps/MLDL/DL-CondaPy3/etc/profile.d/conda.sh
conda activate /home/ma25m004/lcro_env

export TRANSFORMERS_OFFLINE=1
export HF_HOME=/scratch/$USER/huggingface_cache
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p logs/slurm logs/app data/processed

echo "[SLURM] Job ID: $SLURM_JOB_ID  Node: $(hostname)  Start: $(date)"

python scripts/run_preprocess.py \
    --config     configs/lcro_config.json \
    --output_dir data/processed \
    --log_dir    logs/app

echo "[SLURM] Preprocess done: $(date)"
