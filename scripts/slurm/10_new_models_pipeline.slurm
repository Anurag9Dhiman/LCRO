#!/bin/bash
#SBATCH --job-name=lcro_new_model
#SBATCH --partition=gpu
#SBATCH -A YOUR_HPC_ACCOUNT   # set to your cluster account (sbatch --account=... or edit here)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/10_new_model_%x_%j.out
#SBATCH --error=logs/slurm/10_new_model_%x_%j.err

# ── LCRO Step 10: Full pipeline for new models ────────────────────────────────
# Runs trajectory generation + scoring + pair building in one job.
# All outputs written to /scratch to avoid 50GB home quota.
#
# Submit per (model, dataset):
#   sbatch --export=MODEL=falcon3,DATASET=gsm8k  scripts/slurm/10_new_models_pipeline.slurm
#   sbatch --export=MODEL=deepseek,DATASET=gsm8k scripts/slurm/10_new_models_pipeline.slurm
#   sbatch --export=MODEL=openelm,DATASET=gsm8k  scripts/slurm/10_new_models_pipeline.slurm
#   sbatch --export=MODEL=glm,DATASET=gsm8k      scripts/slurm/10_new_models_pipeline.slurm
#   sbatch --export=MODEL=gemma,DATASET=gsm8k    scripts/slurm/10_new_models_pipeline.slurm
#   sbatch --export=MODEL=phi2,DATASET=gsm8k     scripts/slurm/10_new_models_pipeline.slurm
#   sbatch --export=MODEL=llama3b,DATASET=gsm8k  scripts/slurm/10_new_models_pipeline.slurm

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

MODEL="${MODEL:-falcon3}"
DATASET="${DATASET:-gsm8k}"

# All outputs go to scratch — keeps home quota safe
# Note: run_* scripts append /$MODEL/$DATASET internally, so pass parent dirs
SCRATCH_DIR="/scratch/ma25m004/lcro_new"
TRAJ_PARENT="$SCRATCH_DIR/trajectories"
SCORED_PARENT="$SCRATCH_DIR/scored"
PAIRS_PARENT="$SCRATCH_DIR/pairs"

module purge
# Load CUDA module for your cluster — adjust name as needed (run: module avail cuda)
module load cuda/12.4

eval "$(conda shell.bash hook)" 2>/dev/null || source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lcro

export TRANSFORMERS_OFFLINE=1
export HF_HOME=/scratch/ma25m004/huggingface_cache
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p logs/slurm logs/app "$TRAJ_PARENT" "$SCORED_PARENT" "$PAIRS_PARENT"

echo "[SLURM] Job: $SLURM_JOB_ID  Node: $(hostname)"
echo "[SLURM] Model: $MODEL  Dataset: $DATASET"
echo "[SLURM] Scratch: $SCRATCH_DIR"
echo "[SLURM] Start: $(date)"
nvidia-smi

# ── Step 1: Generate trajectories ─────────────────────────────────────────────
echo "[Step 1/3] Generating trajectories..."
python scripts/run_generate_trajectories.py \
    --config   configs/lcro_config.json \
    --model    "$MODEL" \
    --dataset  "$DATASET" \
    --data_dir data/processed \
    --output_dir "$TRAJ_PARENT" \
    --resume

echo "[Step 1/3] Done: $(date)"

# ── Step 2: Score trajectories ─────────────────────────────────────────────────
echo "[Step 2/3] Scoring trajectories..."
python scripts/run_score_trajectories.py \
    --config      configs/lcro_config.json \
    --model       "$MODEL" \
    --dataset     "$DATASET" \
    --traj_dir    "$TRAJ_PARENT" \
    --output_dir  "$SCORED_PARENT"

echo "[Step 2/3] Done: $(date)"

# ── Step 3: Build preference pairs ────────────────────────────────────────────
echo "[Step 3/3] Building preference pairs..."
python scripts/run_build_pairs.py \
    --config      configs/lcro_config.json \
    --model       "$MODEL" \
    --dataset     "$DATASET" \
    --scored_dir  "$SCORED_PARENT" \
    --output_dir  "$PAIRS_PARENT"

echo "[Step 3/3] Done: $(date)"
echo "[SLURM] Pipeline complete for $MODEL/$DATASET"
echo "[SLURM] Pairs at: $PAIRS_DIR"
