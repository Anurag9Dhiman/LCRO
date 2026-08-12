#!/bin/bash
#SBATCH --job-name=lcro_eval
#SBATCH --partition=gpu
#SBATCH -A YOUR_HPC_ACCOUNT   # set to your cluster account (sbatch --account=... or edit here)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/08_eval_%x_%j.out
#SBATCH --error=logs/slurm/08_eval_%x_%j.err

# ── LCRO Step 7: Evaluate one (model, dataset, variant) ───────────────────────
# With batched generation (batch_size=8) + max_eval_problems=500,
# each dataset takes ~20-30 min → all 3 datasets fit in 2h.
#
# VARIANT controls which checkpoint is loaded:
#   lcro          → checkpoints/dpo/lcro/<MODEL>/<DATASET>/final_adapter
#   vanilla_dpo   → checkpoints/dpo/vanilla_dpo/<MODEL>/<DATASET>/final_adapter
#   no_consistency → checkpoints/dpo/no_consistency/<MODEL>/<DATASET>/final_adapter
#   (omit VARIANT to default to lcro)
#
# Submit:
#   sbatch --export=MODEL=mistral,DATASET=gsm8k                         scripts/slurm/08_evaluation.slurm
#   sbatch --export=MODEL=mistral,DATASET=gsm8k,VARIANT=vanilla_dpo     scripts/slurm/08_evaluation.slurm
#   sbatch --export=MODEL=qwen,DATASET=gsm8k,VARIANT=no_consistency      scripts/slurm/08_evaluation.slurm

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

MODEL="${MODEL:?Set MODEL via --export: mistral|qwen}"
DATASET="${DATASET:?Set DATASET via --export: gsm8k|math|bbh}"
VARIANT="${VARIANT:-lcro}"

module purge
# Load CUDA module for your cluster — adjust name as needed (run: module avail cuda)
module load cuda/12.4

eval "$(conda shell.bash hook)" 2>/dev/null || source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lcro

export TRANSFORMERS_OFFLINE=1
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p logs/slurm logs/app "results/$VARIANT/$MODEL/$DATASET"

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

python scripts/run_evaluation.py \
    --config          configs/lcro_config.json \
    --model           "$MODEL" \
    --dataset         "$DATASET" \
    --checkpoint_dir  "checkpoints/dpo/$VARIANT" \
    --data_dir        data/processed \
    --verifier_ckpt   checkpoints/verifier/best_model.pt \
    --log_dir         logs/app \
    --n_seeds         1 \
    --model_path      "$MODEL_PATH" \
    --device          cuda

echo "[SLURM] Evaluation done for $VARIANT/$MODEL/$DATASET: $(date)"
