#!/bin/bash
#SBATCH --job-name=lcro_reflogp
#SBATCH --partition=gpu
#SBATCH -A YOUR_HPC_ACCOUNT   # set to your cluster account (sbatch --account=... or edit here)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm/06_reflogp_%x_%j.out
#SBATCH --error=logs/slurm/06_reflogp_%x_%j.err

# ── LCRO Step 5: Pre-compute reference log-probabilities ──────────────────────
# Run after step 05 (build_pairs).
# Loads base model and caches log-probs so DPO doesn't need a live ref model.
# One SLURM job per (model, dataset) — 9 jobs total.
#
# Submit:
#   sbatch --export=MODEL=llama,DATASET=gsm8k scripts/slurm/06_ref_logprobs.slurm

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

mkdir -p logs/slurm logs/app "data/ref_logprobs/$MODEL/$DATASET"

echo "[SLURM] Job ID: $SLURM_JOB_ID  Node: $(hostname)  Model: $MODEL  Dataset: $DATASET"
echo "[SLURM] Start: $(date)"
nvidia-smi

MODEL_PATH=$(python -c "
import json
cfg = json.load(open('configs/lcro_config.json'))
m = next((x for x in cfg['models'] if x['slug']=='$MODEL'), {})
print(m.get('local_path', m.get('hf_name', '')))
")

python scripts/run_ref_logprobs.py \
    --model       "$MODEL" \
    --dataset     "$DATASET" \
    --config      configs/lcro_config.json \
    --pairs_dir   data/pairs \
    --output_dir  data/ref_logprobs \
    --model_path  "$MODEL_PATH" \
    --log_dir       logs/app \
    --batch_size    4 \
    --device        cuda \
    --skip_validate

echo "[SLURM] Ref log-probs done ($MODEL/$DATASET): $(date)"
