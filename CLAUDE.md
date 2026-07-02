# LCRO — Logical Consistency Regularized Optimization

This project trains LLMs with step-level consistency regularization via DPO.
Cluster: IITM Param-Rudra (PBS scheduler, A100 GPUs).

## Scope
This workspace covers ONLY `/home/ma25m004/lcro/`.
Do NOT read, modify, or reference anything in `/home/ma25m004/LLM_stack/` or any other sibling directory — those are separate, unrelated projects.

## Key paths
- `src/`                  — all Python source modules
- `scripts/pbs/`          — PBS job scripts (submit with qsub)
- `configs/lcro_config.json` — single source of truth for all hyperparameters
- `data/processed/`       — preprocessed JSONL (already done, do not regenerate)
- `checkpoints/verifier/` — V_phi (DeBERTa) checkpoints
- `checkpoints/dpo/`      — per-(model,dataset) LoRA DPO checkpoints
- `logs/app/`             — JSONL training logs

## Environment
- Conda env: `/home/ma25m004/lcro_env`  (Python 3.10)
- Activate:  `source /home/apps/MLDL/DL-CondaPy3/etc/profile.d/conda.sh && conda activate /home/ma25m004/lcro_env`
- CUDA module: `nvhpc-24.5/nvhpc-hpcx-cuda12/24.5`
- HF cache: `export HF_HOME=/home/ma25m004/.cache/huggingface`
