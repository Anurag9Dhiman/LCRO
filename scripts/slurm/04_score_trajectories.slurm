#!/bin/bash
#SBATCH --job-name=lcro_score
#SBATCH --partition=gpu
#SBATCH -A YOUR_HPC_ACCOUNT   # set to your cluster account (sbatch --account=... or edit here)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm/04_score_%x_%j.out
#SBATCH --error=logs/slurm/04_score_%x_%j.err

# ── LCRO Step 3: Score trajectories with V_phi ────────────────────────────────
# Run after 02 (verifier) and 03 (generate) complete.
# One SLURM job per (model, dataset) — 9 jobs total.
#
# Submit:
#   sbatch --export=MODEL=llama,DATASET=gsm8k scripts/slurm/04_score_trajectories.slurm

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

MODEL="${MODEL:?Set MODEL via --export: llama|mistral|qwen}"
DATASET="${DATASET:?Set DATASET via --export: gsm8k|math|bbh}"

module purge
# Load CUDA module for your cluster — adjust name as needed (run: module avail cuda)
module load cuda/12.4

eval "$(conda shell.bash hook)" 2>/dev/null || source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lcro

export TRANSFORMERS_OFFLINE=1
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p logs/slurm logs/app "data/scored/$MODEL/$DATASET"

echo "[SLURM] Job ID: $SLURM_JOB_ID  Node: $(hostname)  Model: $MODEL  Dataset: $DATASET"
echo "[SLURM] Start: $(date)"
nvidia-smi

python scripts/run_score_trajectories.py \
    --model         "$MODEL" \
    --dataset       "$DATASET" \
    --config        configs/lcro_config.json \
    --traj_dir      data/trajectories \
    --output_dir    data/scored \
    --verifier_ckpt checkpoints/verifier/best_model.pt \
    --log_dir       logs/app \
    --batch_size    64 \
    --device        cuda

echo "[SLURM] Score done ($MODEL/$DATASET): $(date)"
