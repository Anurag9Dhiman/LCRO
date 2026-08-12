#!/bin/bash
# Submit the full LCRO pipeline with SLURM job dependencies.
# Each stage waits for the previous stage to complete (afterok).
#
# Prerequisites:
#   1. Set your HPC account in every scripts/slurm/*.slurm file (#SBATCH -A YOUR_HPC_ACCOUNT)
#   2. Run: bash setup.sh && bash download_models.sh
#   3. Run: sbatch scripts/slurm/01_preprocess.slurm  (once, before this script)
#
# Usage (from the lcro/ directory):
#   bash submit_pipeline.sh
#
# Models: mistral, qwen  |  Datasets: gsm8k, math, bbh

set -euo pipefail
cd "$(dirname "$0")"

MODELS=(mistral qwen)
DATASETS=(gsm8k math bbh)

echo "============================================================"
echo " LCRO pipeline submission — $(date)"
echo "============================================================"

mkdir -p logs/slurm logs/app

# ── Stage 02: Train verifier ──────────────────────────────────────────────────
echo ""
echo "[02] Submitting verifier training..."
JID_VERIFIER=$(sbatch --parsable scripts/slurm/02_train_verifier.slurm)
echo "     Job: $JID_VERIFIER"

# ── Stages 03–07: per (model, dataset) ───────────────────────────────────────
declare -A JID_GEN JID_SCORE JID_PAIRS JID_REF JID_DPO

for MODEL in "${MODELS[@]}"; do
    for DATASET in "${DATASETS[@]}"; do
        KEY="${MODEL}_${DATASET}"

        echo ""
        echo "[03] $KEY — generate (depends on verifier $JID_VERIFIER)"
        JID_GEN[$KEY]=$(sbatch --parsable \
            --dependency=afterok:$JID_VERIFIER \
            --export=MODEL=$MODEL,DATASET=$DATASET \
            scripts/slurm/03_generate_trajectories.slurm)
        echo "     Job: ${JID_GEN[$KEY]}"

        echo "[04] $KEY — score (depends on ${JID_GEN[$KEY]})"
        JID_SCORE[$KEY]=$(sbatch --parsable \
            --dependency=afterok:${JID_GEN[$KEY]} \
            --export=MODEL=$MODEL,DATASET=$DATASET \
            scripts/slurm/04_score_trajectories.slurm)
        echo "     Job: ${JID_SCORE[$KEY]}"

        echo "[05] $KEY — build pairs (depends on ${JID_SCORE[$KEY]})"
        JID_PAIRS[$KEY]=$(sbatch --parsable \
            --dependency=afterok:${JID_SCORE[$KEY]} \
            --export=MODEL=$MODEL,DATASET=$DATASET \
            scripts/slurm/05_build_pairs.slurm)
        echo "     Job: ${JID_PAIRS[$KEY]}"

        echo "[06] $KEY — ref log-probs (depends on ${JID_PAIRS[$KEY]})"
        JID_REF[$KEY]=$(sbatch --parsable \
            --dependency=afterok:${JID_PAIRS[$KEY]} \
            --export=MODEL=$MODEL,DATASET=$DATASET \
            scripts/slurm/06_ref_logprobs.slurm)
        echo "     Job: ${JID_REF[$KEY]}"

        echo "[07] $KEY — DPO training (depends on ${JID_REF[$KEY]})"
        JID_DPO[$KEY]=$(sbatch --parsable \
            --dependency=afterok:${JID_REF[$KEY]} \
            --export=MODEL=$MODEL,DATASET=$DATASET \
            scripts/slurm/07_dpo_training.slurm)
        echo "     Job: ${JID_DPO[$KEY]}"
    done
done

# ── Stage 08: Evaluation (depends on ALL DPO jobs) ───────────────────────────
ALL_DPO=$(printf ":%s" "${JID_DPO[@]}"); ALL_DPO=${ALL_DPO:1}

echo ""
echo "[08] Submitting evaluation (depends on all DPO jobs)..."
JID_EVAL=$(sbatch --parsable \
    --dependency=afterok:${ALL_DPO} \
    scripts/slurm/08_evaluation.slurm)
echo "     Job: $JID_EVAL"

# ── Stage 09: Ablations ───────────────────────────────────────────────────────
echo ""
echo "[09] Submitting ablations (each depends on $JID_EVAL)..."
ABLATIONS=(no_consistency no_contradiction no_uncertainty random_verifier task_only_pairs k4_trajectories)
for ABL in "${ABLATIONS[@]}"; do
    JID=$(sbatch --parsable \
        --dependency=afterok:$JID_EVAL \
        --job-name="lcro_abl_${ABL}" \
        --export=ABLATION_FILTER="$ABL" \
        scripts/slurm/09_ablations.slurm)
    echo "     $ABL → Job: $JID"
done

echo ""
echo "============================================================"
echo " Pipeline submitted. Useful commands:"
echo "   squeue -u \$USER          # list your jobs"
echo "   tail -f logs/app/*.jsonl  # watch training logs"
echo "   scancel -u \$USER         # cancel all your jobs"
echo "============================================================"
