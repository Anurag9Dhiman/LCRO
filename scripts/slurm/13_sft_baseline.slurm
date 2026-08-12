#!/bin/bash
#SBATCH --job-name=lcro_sft
#SBATCH --partition=gpu
#SBATCH -A YOUR_HPC_ACCOUNT   # set to your cluster account (sbatch --account=... or edit here)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --gres=gpu:2
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/13_sft_%x_%j.out
#SBATCH --error=logs/slurm/13_sft_%x_%j.err

# ── LCRO Step 13: SFT baseline ────────────────────────────────────────────────
# Trains on chosen trajectories only (no DPO objective).
# Used as a baseline to show LCRO > SFT on coherence metrics.
#
# Submit:
#   sbatch --export=MODEL=qwen,DATASET=gsm8k   scripts/slurm/13_sft_baseline.slurm
#   sbatch --export=MODEL=mistral,DATASET=math  scripts/slurm/13_sft_baseline.slurm

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

MODEL="${MODEL:?Set MODEL via --export}"
DATASET="${DATASET:?Set DATASET via --export: gsm8k|math|bbh}"

module purge
# Load CUDA module for your cluster — adjust name as needed (run: module avail cuda)
module load cuda/12.4

eval "$(conda shell.bash hook)" 2>/dev/null || source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lcro

export TRANSFORMERS_OFFLINE=1
export HF_HOME=/scratch/ma25m004/huggingface_cache
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p logs/slurm logs/app "checkpoints/dpo/sft/$MODEL/$DATASET"

echo "[SLURM] Job ID: $SLURM_JOB_ID  Node: $(hostname)"
echo "[SLURM] Model: $MODEL  Dataset: $DATASET"
echo "[SLURM] Start: $(date)"
nvidia-smi

MODEL_PATH=$(python -c "
import json
cfg = json.load(open('configs/lcro_config.json'))
m = next((x for x in cfg['models'] if x['slug']=='$MODEL'), {})
print(m.get('local_path', m.get('hf_name', '')))
")

python scripts/run_sft_training.py \
    --model          "$MODEL" \
    --dataset        "$DATASET" \
    --config         configs/lcro_config.json \
    --pairs_dir      data/pairs \
    --data_dir       data/processed \
    --output_dir     checkpoints/dpo \
    --model_path     "$MODEL_PATH" \
    --log_dir        logs/app \
    --walltime_hours 11.5 \
    --device         cuda

echo "[SLURM] SFT done ($MODEL/$DATASET): $(date)"
