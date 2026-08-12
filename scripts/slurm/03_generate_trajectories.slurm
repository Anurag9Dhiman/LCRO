#!/bin/bash
#SBATCH --job-name=lcro_gen
#SBATCH --partition=gpu
#SBATCH -A YOUR_HPC_ACCOUNT   # set to your cluster account (sbatch --account=... or edit here)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:2
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/03_gen_%x_%j.out
#SBATCH --error=logs/slurm/03_gen_%x_%j.err

# ── LCRO Step 2: Generate K=8 trajectories per problem ────────────────────────
# One SLURM job per (model, dataset) — 9 jobs total.
#
# Submit:
#   sbatch --export=MODEL=llama,DATASET=gsm8k  scripts/slurm/03_generate_trajectories.slurm
#   sbatch --export=MODEL=llama,DATASET=math   scripts/slurm/03_generate_trajectories.slurm
#   sbatch --export=MODEL=mistral,DATASET=bbh  scripts/slurm/03_generate_trajectories.slurm
#   ... (9 combinations total)
#
# Runtime per job:
#   GSM8K  (~7.5K train): ~6h  on 2×GPU
#   MATH   (~7.5K train): ~10h on 2×GPU
#   BBH    (~5.4K train): ~5h  on 2×GPU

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

mkdir -p logs/slurm logs/app "data/trajectories/$MODEL/$DATASET"

echo "[SLURM] Job ID: $SLURM_JOB_ID  Node: $(hostname)  Model: $MODEL  Dataset: $DATASET"
echo "[SLURM] Start: $(date)"
nvidia-smi

MODEL_PATH=$(python -c "
import json
cfg = json.load(open('configs/lcro_config.json'))
m = next((x for x in cfg['models'] if x['slug']=='$MODEL'), {})
print(m.get('local_path', m.get('hf_name', '')))
")

if [ -z "$MODEL_PATH" ]; then
    echo "ERROR: Could not resolve model path for $MODEL" >&2
    exit 1
fi

RESUME_FLAG=""
[ -d "data/trajectories/$MODEL/$DATASET" ] && RESUME_FLAG="--resume"

python scripts/run_generate_trajectories.py \
    --model      "$MODEL" \
    --dataset    "$DATASET" \
    --config     configs/lcro_config.json \
    --data_dir   data/processed \
    --output_dir data/trajectories \
    --model_path "$MODEL_PATH" \
    --log_dir    logs/app \
    --shard_size 500 \
    --device     cuda \
    $RESUME_FLAG

echo "[SLURM] Generate done ($MODEL/$DATASET): $(date)"
