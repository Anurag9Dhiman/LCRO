#!/bin/bash
#SBATCH --job-name=lcro_reflogp_new
#SBATCH --partition=gpu
#SBATCH -A YOUR_HPC_ACCOUNT   # set to your cluster account (sbatch --account=... or edit here)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm/10b_reflogp_new_%x_%j.out
#SBATCH --error=logs/slurm/10b_reflogp_new_%x_%j.err

# ── LCRO Step 10b: Pre-compute reference log-probs for new models ─────────────
# Pairs read from /scratch/ma25m004/lcro_new/pairs/
# Cache written to /scratch/ma25m004/lcro_new/ref_logprobs/
# Must run before step 11 (DPO training).
#
# Submit:
#   sbatch --export=MODEL=falcon3,DATASET=gsm8k scripts/slurm/10b_new_models_ref_logprobs.slurm

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

MODEL="${MODEL:?Set MODEL via --export}"
DATASET="${DATASET:?Set DATASET via --export: gsm8k|math|bbh}"

SCRATCH_DIR="/scratch/ma25m004/lcro_new"
PAIRS_PARENT="$SCRATCH_DIR/pairs"
REF_OUT_PARENT="$SCRATCH_DIR/ref_logprobs"

module purge
# Load CUDA module for your cluster — adjust name as needed (run: module avail cuda)
module load cuda/12.4

eval "$(conda shell.bash hook)" 2>/dev/null || source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lcro

export TRANSFORMERS_OFFLINE=1
export HF_HOME=/scratch/ma25m004/huggingface_cache
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p logs/slurm logs/app "$REF_OUT_PARENT/$MODEL/$DATASET"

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

python scripts/run_ref_logprobs.py \
    --model        "$MODEL" \
    --dataset      "$DATASET" \
    --config       configs/lcro_config.json \
    --pairs_dir    "$PAIRS_PARENT" \
    --output_dir   "$REF_OUT_PARENT" \
    --model_path   "$MODEL_PATH" \
    --log_dir      logs/app \
    --batch_size   4 \
    --device       cuda \
    --skip_validate

echo "[SLURM] Ref log-probs done ($MODEL/$DATASET): $(date)"
