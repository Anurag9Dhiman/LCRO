# LCRO — Logical Consistency Regularized Optimization

**LCRO** augments Direct Preference Optimization (DPO) with a step-level logical consistency reward, reducing contradiction rates in LLM reasoning chains without sacrificing task accuracy.

> **Paper:** *LCRO: Logical Consistency Regularized Optimization for Coherent Multi-Step Reasoning in Large Language Models*
> Anurag Dhiman · IIT Madras · 2025

---

## Table of Contents

- [Key Idea](#key-idea)
- [Results Summary](#results-summary)
- [Repository Structure](#repository-structure)
- [Pipeline Overview](#pipeline-overview)
- [Quick Start](#quick-start)
- [Running the Pipeline (step by step)](#running-the-pipeline-step-by-step)
- [Batch Submission (SLURM)](#batch-submission-slurm)
- [Vanilla DPO, SFT & Ablations](#vanilla-dpo-sft--ablations)
- [Analysis & Figures](#analysis--figures)
- [Configuration](#configuration)
- [Model Zoo](#model-zoo)
- [Datasets](#datasets)
- [Environment](#environment)
- [Verification](#verification)
- [Citation](#citation)

---

## Key Idea

Standard DPO labels preference pairs using only final-answer correctness. This ignores whether the reasoning chain is internally coherent — and in practice, DPO training can inflate the rate of logical contradictions between steps. LCRO fixes this by enriching the reward:

```
r_logic(τ) = r_task(τ) + β_logic · (C_τ − λ · V_τ)
```

- **r_task** — binary correctness reward (1 if answer is correct, 0 otherwise)
- **C_τ** — causal consistency score: how much each reasoning step causally drives the correct answer
- **V_τ** — verifier contradiction score: DeBERTa-v3 NLI classifier detecting contradictions between adjacent steps
- **β_logic = 0.5**, **λ = 0.3** (set in `configs/lcro_config.json`)

Preference pairs are labeled with this richer reward; the DPO loss is unchanged. LCRO is a drop-in replacement for the pair-labeling step in any DPO pipeline.

---

## Results Summary

| Model | Dataset | Vanilla DPO CR | LCRO CR | Δ CR |
|---|---|---|---|---|
| Qwen2-7B | GSM8K | 0.0316 | **0.0285** | −9.8% |
| Qwen2-7B | MATH | 0.0334 | 0.0348 | — |
| Mistral-7B | GSM8K | 0.0429 | **0.0413** | −3.7% |
| Mistral-7B | MATH | 0.0462 | **0.0388** | −16.1% |
| Falcon3-3B | BBH | 0.0137 | **0.0121** | −11.7% |

CR = Contradiction Rate (lower is better). See the paper for full accuracy results and ablation tables.

---

## Repository Structure

```
lcro/
├── configs/
│   ├── lcro_config.json           # single source of truth for all hyperparameters
│   ├── verifier_config.json       # DeBERTa verifier training config
│   └── eval_config.json           # evaluation datasets, baselines, metrics
├── scripts/
│   ├── run_preprocess.py             # Step 1: preprocess datasets
│   ├── run_train_verifier.py         # Step 2: train DeBERTa verifier
│   ├── run_generate_trajectories.py  # Step 3: sample K trajectories per problem
│   ├── run_score_trajectories.py     # Step 4: compute C_τ, V_τ, r_logic
│   ├── run_build_pairs.py            # Step 5: construct preference pairs
│   ├── run_ref_logprobs.py           # Step 6: cache reference log-probs
│   ├── run_dpo_training.py           # Step 7: DPO fine-tuning (LCRO / vanilla / ablations)
│   ├── run_sft_training.py           # Step 7b: SFT baseline
│   ├── run_evaluation.py             # Step 8: evaluate on test sets
│   ├── run_ablations.py              # Step 9: ablation sweeps
│   ├── run_latent_analysis.py        # latent-space / hidden-state geometry analysis
│   ├── run_visualize.py              # generate all figures + interactive dashboard
│   ├── generate_paper_figures.py     # publication-ready figures
│   ├── patch_r_task.py               # utility: recompute/repair r_task labels
│   └── slurm/                        # SLURM job scripts (01–13, see below)
├── src/
│   ├── dpo/
│   │   ├── lcro_trainer.py    # LCROTrainer (subclasses TRL DPOTrainer)
│   │   └── ref_logprobs.py    # reference log-prob caching
│   ├── verifier/
│   │   ├── model.py           # DeBERTa NLI classifier
│   │   ├── scorer.py          # C_τ, V_τ, r_logic computation
│   │   └── trainer.py         # verifier fine-tuning loop
│   ├── trajectory/
│   │   ├── generator.py       # trajectory sampling + answer extraction
│   │   └── deduplicator.py    # remove duplicate trajectories
│   ├── dataset/
│   │   ├── preprocessor.py        # dataset loading + normalization
│   │   └── preference_builder.py  # preference-pair construction
│   ├── evaluation/
│   │   ├── evaluator.py       # accuracy, CR, causal delta
│   │   └── ablation.py        # ablation runner + variant definitions
│   ├── visualization/         # plotting utilities (training/result/ablation plots, dashboard, log reader)
│   ├── checkpoint_utils.py    # CheckpointManager + TimeoutGuard
│   ├── logging_utils.py       # JSONL structured logger
│   └── reproducibility.py     # seed management
├── setup.sh                   # one-time setup (dirs + conda env + datasets + tests)
├── download_models.sh         # download model weights from HuggingFace
├── submit_pipeline.sh         # submit the full pipeline to SLURM with dependencies
├── test_suite.py              # 10-check verification suite (no GPU required)
└── environment.yml            # conda environment spec
```

> **Not tracked in git** (see `.gitignore`): `checkpoints/`, generated `data/` subdirs (trajectories, scored, pairs, ref_logprobs, raw), `logs/`, and most of `results/`. Only `data/processed/` is kept. On the authoring cluster, `checkpoints/` and `data/` are symlinks into scratch storage.

---

## Pipeline Overview

```
preprocess ─► train verifier ─┐
                              ├─► generate ─► score ─► build pairs ─► ref logprobs ─► DPO train ─► evaluate ─► ablations
          (per model×dataset) ┘
```

| Step | Script | Output |
|---|---|---|
| 1 | `run_preprocess.py` | `data/processed/` |
| 2 | `run_train_verifier.py` | `checkpoints/verifier/best_model.pt` |
| 3 | `run_generate_trajectories.py` | `data/trajectories/<model>/<dataset>/` |
| 4 | `run_score_trajectories.py` | `data/scored/<model>/<dataset>/` |
| 5 | `run_build_pairs.py` | `data/pairs/<model>/<dataset>/` |
| 6 | `run_ref_logprobs.py` | `data/ref_logprobs/<model>/<dataset>/` |
| 7 | `run_dpo_training.py` | `checkpoints/dpo/<variant>/<model>/<dataset>/` |
| 8 | `run_evaluation.py` | `logs/app/*.jsonl`, `results/<variant>/<model>/<dataset>/` |
| 9 | `run_ablations.py` | `results/<ablation>/…` |

---

## Quick Start

### 1. Clone and set up

```bash
git clone <repo-url> && cd lcro
bash setup.sh            # creates conda env 'lcro', downloads datasets, runs tests
bash download_models.sh  # downloads ~30 GB of model weights
```

### 2. Activate the environment

```bash
conda activate lcro
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
```

---

## Running the Pipeline (step by step)

```bash
# Step 1 — preprocess datasets
python scripts/run_preprocess.py \
    --config configs/lcro_config.json \
    --output_dir data/processed

# Step 2 — train DeBERTa verifier
python scripts/run_train_verifier.py \
    --config configs/lcro_config.json \
    --data_dir data/processed \
    --output_dir checkpoints/verifier

# Steps 3–8: per model × dataset
MODEL=qwen
DATASET=gsm8k

python scripts/run_generate_trajectories.py \
    --model $MODEL --dataset $DATASET \
    --config configs/lcro_config.json \
    --data_dir data/processed --output_dir data/trajectories

python scripts/run_score_trajectories.py \
    --model $MODEL --dataset $DATASET \
    --config configs/lcro_config.json \
    --traj_dir data/trajectories \
    --verifier_ckpt checkpoints/verifier/best_model.pt \
    --output_dir data/scored

python scripts/run_build_pairs.py \
    --model $MODEL --dataset $DATASET \
    --config configs/lcro_config.json \
    --scored_dir data/scored --output_dir data/pairs

python scripts/run_ref_logprobs.py \
    --model $MODEL --dataset $DATASET \
    --config configs/lcro_config.json \
    --pairs_dir data/pairs --output_dir data/ref_logprobs

# Step 7 — LCRO DPO training
python scripts/run_dpo_training.py \
    --model $MODEL --dataset $DATASET \
    --config configs/lcro_config.json \
    --pairs_dir data/pairs \
    --ref_cache_dir data/ref_logprobs \
    --verifier_ckpt checkpoints/verifier/best_model.pt \
    --output_dir checkpoints/dpo

# Step 8 — Evaluate
python scripts/run_evaluation.py \
    --model $MODEL --dataset $DATASET \
    --config configs/lcro_config.json \
    --checkpoint_dir checkpoints/dpo/lcro \
    --verifier_ckpt checkpoints/verifier/best_model.pt \
    --data_dir data/processed --log_dir logs/app
```

---

## Batch Submission (SLURM)

`submit_pipeline.sh` submits every stage with `afterok` dependencies so each stage waits for the previous one. The numbered scripts live in `scripts/slurm/`:

| Script | Stage |
|---|---|
| `01_preprocess.slurm` | preprocess |
| `02_train_verifier.slurm` | verifier training |
| `03_generate_trajectories.slurm` | trajectory generation |
| `04_score_trajectories.slurm` | scoring |
| `05_build_pairs.slurm` | preference pairs |
| `06_ref_logprobs.slurm` | reference log-probs |
| `07_dpo_training.slurm` | LCRO DPO training |
| `08_evaluation.slurm` / `08b_eval_baseline.slurm` | evaluation |
| `09_ablations.slurm` / `09_latent_analysis.slurm` | ablations / latent analysis |
| `10–12_new_models_*.slurm` | extended model-zoo pipeline + DPO + eval |
| `13_sft_baseline.slurm` | SFT baseline |

```bash
# 1. Set your account in each scripts/slurm/*.slurm (#SBATCH -A YOUR_ACCOUNT)
# 2. bash setup.sh && bash download_models.sh
# 3. sbatch scripts/slurm/01_preprocess.slurm        # run once
# 4. bash submit_pipeline.sh                          # submits stages 02–09

# Useful:
squeue -u $USER            # list jobs
tail -f logs/app/*.jsonl   # watch training logs
scancel -u $USER           # cancel all jobs
```

---

## Vanilla DPO, SFT & Ablations

Pass `--variant` to `run_dpo_training.py`:

```bash
# Vanilla DPO (correctness reward only)
python scripts/run_dpo_training.py --model qwen --dataset gsm8k --variant vanilla_dpo ...

# SFT baseline
python scripts/run_sft_training.py --model qwen --dataset gsm8k --config configs/lcro_config.json
```

Ablation variants (run via `run_ablations.py --ablations <names…>`, or `all`):

| Variant | Effect |
|---|---|
| `no_consistency` | `lambda_c = 0` — removes consistency regularization term |
| `no_contradiction` | `lambda_u = 0` — removes uncertainty/contradiction penalty |
| `no_uncertainty` | `beta_logic = 0` — removes all logical signal from reward |
| `random_verifier` | V_φ replaced with uniform `[0,1]` random scores |
| `task_only_pairs` | pairs built on `r_task` only, ignoring C_τ / V_τ |
| `k4_trajectories` | K=4 instead of K=8 during generation |

---

## Analysis & Figures

```bash
# Latent-space analysis: step coherence, correct/incorrect t-SNE separation, drift from base
python scripts/run_latent_analysis.py --model qwen --dataset gsm8k

# All figures + interactive tabbed dashboard → results/figures/
python scripts/run_visualize.py --log_dir logs/app --output_dir results/figures

# Publication-ready figures
python scripts/generate_paper_figures.py
```

`run_visualize.py` produces training curves, main-results bars, ablation heatmaps, a Pareto scatter (accuracy vs CR), margin distributions, a calibration curve, per-dataset breakdowns, and `lcro_dashboard.html`.

**Results layout** (`results/`): one subdir per variant/model (`lcro/`, `vanilla_dpo/`, `baseline/`, `sft/`, `no_sft/`, `no_consistency/`, plus per-model dirs `qwen/`, `mistral/`, `falcon3/`, `deepseek/`, `gemma/`, `phi2/`, `llama3b/`), each split by dataset, alongside `figures/`, `tables/`, and `latent_analysis/`.

---

## Configuration

All hyperparameters live in `configs/lcro_config.json`. Key values:

| Parameter | Default | Description |
|---|---|---|
| `reward.beta_logic` | 0.5 | Weight of the logic regularizer |
| `reward.lambda_contradiction` | 0.3 | Down-weight of contradiction penalty vs consistency score |
| `reward.margin_threshold` | 0.01 | Minimum reward gap for a valid pair |
| `reward.hard_pair_min_margin` | 0.1 | Margin defining a "hard" preference pair |
| `training.beta` | 0.1 | DPO KL penalty |
| `training.learning_rate` | 5e-7 | Learning rate |
| `training.num_epochs` | 2 | Epochs |
| `training.lambda_c` / `lambda_u` | 0.5 / 0.1 | Consistency / uncertainty loss weights |
| `training.sft_alpha` | 0.1 | Auxiliary SFT loss weight |
| `generation.K` | 4 | Trajectories sampled per problem |
| `generation.temperature` / `top_p` | 0.7 / 0.9 | Sampling |
| `generation.max_train_problems` | 2000 | Training problems per (model, dataset) |
| `lora.r` / `alpha` / `dropout` | 16 / 32 / 0.05 | LoRA config |
| `evaluation.max_eval_problems` | 500 | Test problems per eval |
| `evaluation.bootstrap_n` | 1000 | Bootstrap resamples for CIs |

Separate configs: **`configs/verifier_config.json`** (DeBERTa-v3-large, lr 2e-5, 5 epochs, hard-negative ratio 0.4) and **`configs/eval_config.json`** (datasets, baselines `sft/rlhf/vanilla_dpo`, 5 seeds, metrics `task_accuracy/contradiction_rate/uncertainty`).

To use a locally cached model, add a `local_path` key to any entry in the `models` array:

```json
{"slug": "qwen", "hf_name": "Qwen/Qwen2-7B-Instruct", "local_path": "/path/to/local/model"}
```

---

## Model Zoo

Policy models defined in `configs/lcro_config.json`. The headline experiments use **mistral** and **qwen**; the rest are an extended sweep (SLURM stages 10–12).

| Slug | HuggingFace name | Instruct | Notes |
|---|---|---|---|
| `mistral` | mistralai/Mistral-7B-Instruct-v0.2 | ✓ | primary |
| `qwen` | Qwen/Qwen2-7B-Instruct | ✓ | primary |
| `falcon3` | tiiuae/Falcon3-3B-Instruct | ✓ | |
| `deepseek` | deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B | ✓ | has `<think>` tags |
| `openelm` | apple/OpenELM-3B-Instruct | ✓ | trust_remote_code |
| `glm` | THUDM/glm-edge-4b-chat | ✓ | trust_remote_code |
| `gemma` | google/gemma-2-2b | — | base |
| `phi2` | microsoft/phi-2 | — | base |
| `llama3b` | meta-llama/Llama-3.2-3B | — | base |

Verifier: **microsoft/deberta-v3-large** (NLI head for step-pair contradiction detection).

---

## Datasets

| Slug | Source | Answer type |
|---|---|---|
| `gsm8k` | gsm8k (main) | integer |
| `math` | hendrycks/competition_math (EleutherAI mirror for setup) | LaTeX |
| `bbh` | BIG-Bench Hard | string |

`setup.sh` downloads and caches all three. Preprocessed JSONL is kept under `data/processed/` (tracked in git).

---

## Environment

```
Python 3.10
torch 2.0.1 + CUDA 11.8
transformers 4.45.0
peft 0.10.0
trl 0.8.6
datasets 2.18.0
```

Full spec: `environment.yml`. For CPU-only testing:

```bash
pip install torch==2.0.1  # CPU only
```

---

## Verification

Run the test suite (no GPU required) after installation:

```bash
conda activate lcro
python test_suite.py
```

All 10 checks should pass. The suite covers reproducibility, logging, checkpoint management, reward computation, answer extraction, and evaluation metrics.

---

## Citation

```bibtex
@article{dhiman2025lcro,
  title   = {LCRO: Logical Consistency Regularized Optimization for
             Coherent Multi-Step Reasoning in Large Language Models},
  author  = {Dhiman, Anurag},
  year    = {2025},
  note    = {Preprint}
}
```
