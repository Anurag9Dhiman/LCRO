#!/bin/bash
#SBATCH --job-name=lcro_pairs
#SBATCH --partition=gpu
#SBATCH -A YOUR_HPC_ACCOUNT   # set to your cluster account (sbatch --account=... or edit here)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm/05_pairs_%x_%j.out
#SBATCH --error=logs/slurm/05_pairs_%x_%j.err

# ── LCRO Step 4: Build DPO preference pairs ───────────────────────────────────
# Run after step 04 (score_trajectories).
# Pre-tokenizes pairs using the target model's tokenizer.
# One SLURM job per (model, dataset) — 9 jobs total.
#
# Submit:
#   sbatch --export=MODEL=llama,DATASET=gsm8k scripts/slurm/05_build_pairs.slurm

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

mkdir -p logs/slurm logs/app "data/pairs/$MODEL/$DATASET"

echo "[SLURM] Job ID: $SLURM_JOB_ID  Node: $(hostname)  Model: $MODEL  Dataset: $DATASET"
echo "[SLURM] Start: $(date)"

MODEL_PATH=$(python -c "
import json
cfg = json.load(open('configs/lcro_config.json'))
m = next((x for x in cfg['models'] if x['slug']=='$MODEL'), {})
print(m.get('local_path', m.get('hf_name', '')))
")

python scripts/run_build_pairs.py \
    --model       "$MODEL" \
    --dataset     "$DATASET" \
    --config      configs/lcro_config.json \
    --scored_dir  data/scored \
    --output_dir  data/pairs \
    --model_path  "$MODEL_PATH" \
    --log_dir     logs/app \
    --strategy    margin \
    --max_length  1024

echo "[SLURM] Build pairs done ($MODEL/$DATASET): $(date)"
