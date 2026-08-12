#!/bin/bash
#SBATCH --job-name=lcro_eval_new
#SBATCH --partition=gpu
#SBATCH -A YOUR_HPC_ACCOUNT   # set to your cluster account (sbatch --account=... or edit here)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --output=logs/slurm/12_eval_new_%x_%j.out
#SBATCH --error=logs/slurm/12_eval_new_%x_%j.err

# ── LCRO Step 12: Evaluation for new models ──────────────────────────────────
# Checkpoints read from /scratch/ma25m004/lcro_new/checkpoints/dpo/
# Results written to /scratch/ma25m004/lcro_new/results/
#
# Submit examples:
#   sbatch --export=MODEL=falcon3,DATASET=gsm8k scripts/slurm/12_new_models_eval.slurm
#   sbatch --export=MODEL=falcon3,DATASET=gsm8k,VARIANT=vanilla_dpo scripts/slurm/12_new_models_eval.slurm

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

MODEL="${MODEL:?Set MODEL via --export}"
DATASET="${DATASET:?Set DATASET via --export: gsm8k|math|bbh}"
VARIANT="${VARIANT:-lcro}"

SCRATCH_DIR="/scratch/ma25m004/lcro_new"
CKPT_DIR="$SCRATCH_DIR/checkpoints/dpo/$VARIANT"
RESULTS_DIR="$SCRATCH_DIR/results/$VARIANT/$MODEL/$DATASET"

module purge
# Load CUDA module for your cluster — adjust name as needed (run: module avail cuda)
module load cuda/12.4

eval "$(conda shell.bash hook)" 2>/dev/null || source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lcro

export TRANSFORMERS_OFFLINE=1
export HF_HOME=/scratch/ma25m004/huggingface_cache
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

LOG_DIR="$SCRATCH_DIR/logs/app"
mkdir -p logs/slurm "$LOG_DIR" "$RESULTS_DIR"

echo "[SLURM] Job ID: $SLURM_JOB_ID  Node: $(hostname)"
echo "[SLURM] Model: $MODEL  Dataset: $DATASET  Variant: $VARIANT"
echo "[SLURM] Checkpoint dir: $CKPT_DIR"
echo "[SLURM] Start: $(date)"
nvidia-smi

MODEL_PATH=$(python -c "
import json
cfg = json.load(open('configs/lcro_config.json'))
m = next((x for x in cfg['models'] if x['slug']=='$MODEL'), {})
print(m.get('local_path', m.get('hf_name', '')))
")

python scripts/run_evaluation.py \
    --config          configs/lcro_config.json \
    --model           "$MODEL" \
    --dataset         "$DATASET" \
    --checkpoint_dir  "$CKPT_DIR" \
    --data_dir        data/processed \
    --verifier_ckpt   checkpoints/verifier/best_model.pt \
    --log_dir         "$LOG_DIR" \
    --n_seeds         1 \
    --model_path      "$MODEL_PATH" \
    --device          cuda

echo "[SLURM] Evaluation done for $VARIANT/$MODEL/$DATASET: $(date)"
