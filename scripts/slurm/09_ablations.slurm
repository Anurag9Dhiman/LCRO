#!/bin/bash
#SBATCH --job-name=lcro_ablations
#SBATCH --partition=gpu
#SBATCH -A iitm                   # <-- replace with your PARAM-Rudra account name
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --gres=gpu:2
#SBATCH --time=4-00:00:00
#SBATCH --output=logs/slurm/09_ablations_%j.out
#SBATCH --error=logs/slurm/09_ablations_%j.err

# ── LCRO Step 8: Ablation study ───────────────────────────────────────────────
# Run after step 08 (evaluation) completes.
# 6 ablations × 3 models × 3 datasets = 54 training+eval runs.
# GPU partition max walltime on PARAM-Rudra: 6-00:00:00.
#
# Submit: sbatch scripts/slurm/09_ablations.slurm
#
# Run a subset:
#   sbatch --export=ABLATION_FILTER="no_consistency no_uncertainty" scripts/slurm/09_ablations.slurm

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module purge
module load nvhpc-24.5/nvhpc-hpcx-cuda12/24.5

source /home/apps/MLDL/DL-CondaPy3/etc/profile.d/conda.sh
conda activate /home/ma25m004/lcro_env

export TRANSFORMERS_OFFLINE=1
export HF_HOME=/scratch/$USER/huggingface_cache
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

ABLATIONS="${ABLATION_FILTER:-no_consistency no_contradiction no_uncertainty random_verifier task_only_pairs k4_trajectories}"

mkdir -p logs/slurm logs/app checkpoints/ablations results

echo "[SLURM] Job ID: $SLURM_JOB_ID  Node: $(hostname)"
echo "[SLURM] Ablations: $ABLATIONS"
echo "[SLURM] Start: $(date)"
nvidia-smi

python scripts/run_ablations.py \
    --config         configs/lcro_config.json \
    --ablations      $ABLATIONS \
    --pairs_dir      data/pairs \
    --ref_cache_dir  data/ref_logprobs \
    --verifier_ckpt  checkpoints/verifier/best_model.pt \
    --baseline_log   logs/app/evaluate.jsonl \
    --output_dir     checkpoints/ablations \
    --results_dir    results \
    --log_dir        logs/app \
    --device         cuda

echo "[SLURM] Ablations done: $(date)"
