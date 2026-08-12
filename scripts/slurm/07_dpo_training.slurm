#!/bin/bash
#SBATCH --job-name=lcro_dpo
#SBATCH --partition=gpu
#SBATCH -A YOUR_HPC_ACCOUNT   # set to your cluster account (sbatch --account=... or edit here)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --gres=gpu:2
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/07_dpo_%x_%j.out
#SBATCH --error=logs/slurm/07_dpo_%x_%j.err

# ── LCRO Step 6: DPO training ──────────────────────────────────────────────────
# Handles LCRO full, Vanilla DPO, and ablations via VARIANT env var.
# Each variant saves to checkpoints/dpo/<VARIANT>/<MODEL>/<DATASET>/
#
# Submit examples:
#   # Full LCRO (default):
#   sbatch --export=MODEL=mistral,DATASET=gsm8k scripts/slurm/07_dpo_training.slurm
#
#   # Vanilla DPO baseline:
#   sbatch --export=MODEL=mistral,DATASET=gsm8k,VARIANT=vanilla_dpo scripts/slurm/07_dpo_training.slurm
#
#   # Ablation — no consistency term:
#   sbatch --export=MODEL=qwen,DATASET=gsm8k,VARIANT=no_consistency scripts/slurm/07_dpo_training.slurm

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

MODEL="${MODEL:?Set MODEL via --export: mistral|qwen}"
DATASET="${DATASET:?Set DATASET via --export: gsm8k|math|bbh}"
VARIANT="${VARIANT:-lcro}"   # default: full LCRO

module purge
# Load CUDA module for your cluster — adjust name as needed (run: module avail cuda)
module load cuda/12.4

eval "$(conda shell.bash hook)" 2>/dev/null || source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lcro

export TRANSFORMERS_OFFLINE=1
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p logs/slurm logs/app "checkpoints/dpo/$VARIANT/$MODEL/$DATASET"

echo "[SLURM] Job ID: $SLURM_JOB_ID  Node: $(hostname)"
echo "[SLURM] Model: $MODEL  Dataset: $DATASET  Variant: $VARIANT"
echo "[SLURM] Start: $(date)"
nvidia-smi

MODEL_PATH=$(python -c "
import json
cfg = json.load(open('configs/lcro_config.json'))
m = next((x for x in cfg['models'] if x['slug']=='$MODEL'), {})
print(m.get('local_path', m.get('hf_name', '')))
")

# Map VARIANT to lambda overrides
LAMBDA_ARGS=""
case "$VARIANT" in
  vanilla_dpo)
    LAMBDA_ARGS="--lambda_c 0.0 --lambda_u 0.0 --sft_alpha 0.0"
    ;;
  no_consistency)
    LAMBDA_ARGS="--lambda_c 0.0"
    ;;
  no_uncertainty)
    LAMBDA_ARGS="--lambda_u 0.0"
    ;;
  no_sft)
    LAMBDA_ARGS="--sft_alpha 0.0"
    ;;
  lcro)
    LAMBDA_ARGS=""   # use config defaults
    ;;
esac

RESUME_FLAG=""
[ -f "checkpoints/dpo/$VARIANT/$MODEL/$DATASET/latest/meta.json" ] && RESUME_FLAG="--resume"

python scripts/run_dpo_training.py \
    --model           "$MODEL" \
    --dataset         "$DATASET" \
    --variant         "$VARIANT" \
    --config          configs/lcro_config.json \
    --pairs_dir       data/pairs \
    --ref_cache_dir   data/ref_logprobs \
    --verifier_ckpt   checkpoints/verifier/best_model.pt \
    --output_dir      checkpoints/dpo \
    --model_path      "$MODEL_PATH" \
    --log_dir         logs/app \
    --walltime_hours  11.5 \
    --device          cuda \
    $LAMBDA_ARGS \
    $RESUME_FLAG

echo "[SLURM] DPO training done ($VARIANT/$MODEL/$DATASET): $(date)"
