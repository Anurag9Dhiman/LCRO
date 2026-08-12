#!/bin/bash
#SBATCH --job-name=lcro_dpo_new
#SBATCH --partition=gpu
#SBATCH -A YOUR_HPC_ACCOUNT   # set to your cluster account (sbatch --account=... or edit here)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --gres=gpu:2
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/11_dpo_new_%x_%j.out
#SBATCH --error=logs/slurm/11_dpo_new_%x_%j.err

# ── LCRO Step 11: DPO training for new models ────────────────────────────────
# Pairs read from /scratch/ma25m004/lcro_new/pairs/
# Checkpoints written to /scratch/ma25m004/lcro_new/checkpoints/dpo/
#
# Submit examples:
#   sbatch --export=MODEL=falcon3,DATASET=gsm8k scripts/slurm/11_new_models_dpo.slurm
#   sbatch --export=MODEL=falcon3,DATASET=gsm8k,VARIANT=vanilla_dpo scripts/slurm/11_new_models_dpo.slurm

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

MODEL="${MODEL:?Set MODEL via --export}"
DATASET="${DATASET:?Set DATASET via --export: gsm8k|math|bbh}"
VARIANT="${VARIANT:-lcro}"

SCRATCH_DIR="/scratch/ma25m004/lcro_new"
PAIRS_PARENT="$SCRATCH_DIR/pairs"
REF_CACHE_PARENT="$SCRATCH_DIR/ref_logprobs"
CKPT_DIR="$SCRATCH_DIR/checkpoints/dpo"

module purge
# Load CUDA module for your cluster — adjust name as needed (run: module avail cuda)
module load cuda/12.4

eval "$(conda shell.bash hook)" 2>/dev/null || source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lcro

export TRANSFORMERS_OFFLINE=1
export HF_HOME=/scratch/ma25m004/huggingface_cache
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p logs/slurm logs/app "$CKPT_DIR/$VARIANT/$MODEL/$DATASET"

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
    LAMBDA_ARGS=""
    ;;
esac

RESUME_FLAG=""
[ -f "$CKPT_DIR/$VARIANT/$MODEL/$DATASET/latest/meta.json" ] && RESUME_FLAG="--resume"

python scripts/run_dpo_training.py \
    --model           "$MODEL" \
    --dataset         "$DATASET" \
    --variant         "$VARIANT" \
    --config          configs/lcro_config.json \
    --pairs_dir       "$PAIRS_PARENT" \
    --ref_cache_dir   "$REF_CACHE_PARENT" \
    --verifier_ckpt   checkpoints/verifier/best_model.pt \
    --output_dir      "$CKPT_DIR" \
    --model_path      "$MODEL_PATH" \
    --log_dir         logs/app \
    --walltime_hours  11.5 \
    --device          cuda \
    $LAMBDA_ARGS \
    $RESUME_FLAG

echo "[SLURM] DPO training done ($VARIANT/$MODEL/$DATASET): $(date)"
