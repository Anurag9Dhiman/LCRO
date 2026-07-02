"""
Latent Space Analysis for LCRO.

Compares hidden-state geometry across three model variants:
  - Base model (no training)
  - Vanilla DPO (λ_c=0, λ_u=0, sft_alpha=0)
  - LCRO full (ours)

Three analyses (paper Section 5):

  1. Step-level representation coherence
     Cosine similarity between consecutive step hidden states.
     Higher = model maintains more coherent reasoning chain internally.

  2. Correct vs incorrect trajectory separation (t-SNE)
     Final hidden state before answer token, colored by correctness.
     Better separation = model has learned an internal "am I reasoning well?" signal.

  3. Representation drift from base model
     Mean cosine distance between base and fine-tuned hidden states.
     Validates that SFT mixing (sft_alpha=0.1) reduces forgetting vs vanilla DPO.

Usage:
    python scripts/run_latent_analysis.py
        [--config         configs/lcro_config.json]
        [--model          mistral|qwen]
        [--dataset        gsm8k|math|bbh]
        [--checkpoint_dir checkpoints/dpo]
        [--data_dir       data/processed]
        [--output_dir     results/latent_analysis]
        [--n_problems     200]
        [--device         cuda]
"""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")   # headless — no display on cluster
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset.preprocessor import load_processed
from src.trajectory.generator import extract_answer, format_prompt, is_correct
from src.dataset.preprocessor import parse_steps
from src.logging_utils import JSONLLogger


VARIANTS = ["base", "vanilla_dpo", "lcro"]
VARIANT_LABELS = {
    "base":        "Base Model",
    "vanilla_dpo": "Vanilla DPO",
    "lcro":        "LCRO (ours)",
}
COLORS = {
    "base":        "#888888",
    "vanilla_dpo": "#2196F3",
    "lcro":        "#E91E63",
}


# ---------------------------------------------------------------------------
# Model loading helpers
# ---------------------------------------------------------------------------

def load_model_for_analysis(model_name, checkpoint_dir, variant, device,
                            model_slug=None, dataset=None):
    """Load a model variant. Returns (model, tokenizer)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map={"": device},
        attn_implementation="sdpa",
    )

    if variant != "base" and model_slug and dataset:
        adapter_path = os.path.join(
            checkpoint_dir, variant, model_slug, dataset, "final_adapter"
        )
        if os.path.isdir(adapter_path):
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_path)
            model = model.merge_and_unload()
        else:
            print(f"[warn] adapter not found: {adapter_path}, using base model")

    model.eval()
    return model, tokenizer


def unload_model(model):
    """Free GPU memory after processing one variant."""
    del model
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Representation extraction
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Per-problem analysis
# ---------------------------------------------------------------------------

def analyze_variant(
    model,
    tokenizer,
    problems,
    dataset_name,
    device,
    max_new_tokens,
    logger,
):
    """
    For each problem, generate a greedy trajectory and collect:
      - step_reps:    list of per-step hidden states
      - final_rep:    hidden state of the last token
      - is_correct:   bool
      - coherence:    mean cosine-sim between consecutive step reps
    """
    results = []
    model.eval()

    for idx, problem in enumerate(problems):
        prompt = format_prompt(problem["problem"])
        enc = tokenizer(
            prompt, return_tensors="pt", truncation=True,
            max_length=256, padding=False,
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out[0][enc["input_ids"].shape[1]:]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)

        steps = parse_steps(text)
        pred  = extract_answer(text, dataset_name)
        corr  = bool(is_correct(pred, problem["answer"], dataset_name))

        # Single forward pass for both step reps and final rep
        full_text = tokenizer.decode(out[0], skip_special_tokens=True)
        full_enc = tokenizer(
            full_text, return_tensors="pt", truncation=True,
            max_length=768, padding=False,
        )
        with torch.no_grad():
            fwd = model(
                input_ids=full_enc["input_ids"].to(device),
                output_hidden_states=True,
            )
        last_hidden = fwd.hidden_states[-1][0].float().cpu()  # (seq_len, hidden_dim)
        del fwd  # free GPU memory immediately

        # Final rep: last token of full sequence
        final_rep = last_hidden[-1]

        # Step reps: last token position of each step prefix
        step_reps = []
        if len(steps) >= 2:
            cumulative = ""
            for step in steps:
                cumulative = cumulative + ("\n" if cumulative else "") + step
                cum_enc = tokenizer(
                    cumulative, return_tensors="pt",
                    truncation=True, max_length=768,
                )
                pos = min(cum_enc["input_ids"].shape[1] - 1, last_hidden.shape[0] - 1)
                step_reps.append(last_hidden[pos])

        # Step-level coherence
        coherence = 0.0
        if len(step_reps) >= 2:
            sims = [
                float(F.cosine_similarity(step_reps[i].unsqueeze(0),
                                           step_reps[i + 1].unsqueeze(0)).item())
                for i in range(len(step_reps) - 1)
            ]
            coherence = float(np.mean(sims))

        results.append({
            "problem_id": problem["problem_id"],
            "is_correct": corr,
            "coherence":  coherence,
            "final_rep":  final_rep.numpy(),
            "n_steps":    len(steps),
        })

        if (idx + 1) % 20 == 0:
            logger.info("progress", done=idx + 1, total=len(problems))

    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_coherence(variant_results, output_dir):
    """Bar chart: mean step coherence per variant."""
    fig, ax = plt.subplots(figsize=(6, 4))
    variants = list(variant_results.keys())
    means = [np.mean([r["coherence"] for r in variant_results[v] if r["n_steps"] >= 2])
             for v in variants]
    stds  = [np.std([r["coherence"]  for r in variant_results[v] if r["n_steps"] >= 2])
             for v in variants]

    bars = ax.bar(
        [VARIANT_LABELS[v] for v in variants],
        means, yerr=stds, capsize=5,
        color=[COLORS[v] for v in variants],
        alpha=0.85, edgecolor="black", linewidth=0.8,
    )
    ax.set_ylabel("Mean Cosine Similarity\n(consecutive reasoning steps)", fontsize=11)
    ax.set_title("Step-Level Representation Coherence", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{mean:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(output_dir, "step_coherence.pdf")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def plot_tsne(variant_results, output_dir):
    """t-SNE scatter: correct vs incorrect final representations per variant."""
    from sklearn.manifold import TSNE

    fig, axes = plt.subplots(1, len(variant_results), figsize=(5 * len(variant_results), 4))
    if len(variant_results) == 1:
        axes = [axes]

    all_reps = np.vstack([
        np.stack([r["final_rep"] for r in results])
        for results in variant_results.values()
    ])
    # Fit t-SNE on all variants together for comparable embeddings
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
    all_embedded = tsne.fit_transform(all_reps)

    offset = 0
    for ax, (variant, results) in zip(axes, variant_results.items()):
        n = len(results)
        embedded = all_embedded[offset: offset + n]
        offset += n

        correct   = np.array([r["is_correct"] for r in results])
        c_coords  = embedded[correct]
        w_coords  = embedded[~correct]

        ax.scatter(w_coords[:, 0], w_coords[:, 1], c="#FF6B6B", alpha=0.6,
                   s=20, label="Incorrect", edgecolors="none")
        ax.scatter(c_coords[:, 0], c_coords[:, 1], c="#4CAF50", alpha=0.6,
                   s=20, label="Correct", edgecolors="none")
        ax.set_title(VARIANT_LABELS[variant], fontsize=11, fontweight="bold",
                     color=COLORS[variant])
        ax.set_xticks([]); ax.set_yticks([])
        if ax == axes[0]:
            ax.legend(fontsize=9, markerscale=1.5)

    fig.suptitle("t-SNE of Final Hidden States (Correct vs Incorrect Reasoning)",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(output_dir, "tsne_correct_vs_incorrect.pdf")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def plot_drift(variant_results, output_dir):
    """Bar chart: mean cosine distance of each variant's reps from base model."""
    if "base" not in variant_results:
        return None

    base_reps = np.stack([r["final_rep"] for r in variant_results["base"]])
    fig, ax = plt.subplots(figsize=(5, 4))

    variants_no_base = [v for v in variant_results if v != "base"]
    drifts = []
    for v in variants_no_base:
        v_reps = np.stack([r["final_rep"] for r in variant_results[v]])
        n = min(len(base_reps), len(v_reps))
        cos_sim = F.cosine_similarity(
            torch.tensor(base_reps[:n]), torch.tensor(v_reps[:n])
        ).numpy()
        drifts.append(float(np.mean(1.0 - cos_sim)))   # distance = 1 - similarity

    bars = ax.bar(
        [VARIANT_LABELS[v] for v in variants_no_base],
        drifts,
        color=[COLORS[v] for v in variants_no_base],
        alpha=0.85, edgecolor="black", linewidth=0.8,
    )
    ax.set_ylabel("Mean Cosine Distance from Base Model", fontsize=11)
    ax.set_title("Representation Drift After Fine-tuning\n(lower = less forgetting)",
                 fontsize=11, fontweight="bold")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    for bar, d in zip(bars, drifts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                f"{d:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(output_dir, "representation_drift.pdf")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config",         default="configs/lcro_config.json")
    p.add_argument("--model",          default="qwen", choices=["mistral", "qwen"])
    p.add_argument("--dataset",        default="gsm8k", choices=["gsm8k", "math", "bbh"])
    p.add_argument("--checkpoint_dir", default="checkpoints/dpo")
    p.add_argument("--data_dir",       default="data/processed")
    p.add_argument("--output_dir",     default="results/latent_analysis")
    p.add_argument("--n_problems",     type=int, default=200)
    p.add_argument("--device",         default="cuda")
    return p.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    os.makedirs(args.output_dir, exist_ok=True)
    logger = JSONLLogger(
        log_path=os.path.join("logs/app", "latent_analysis.jsonl"),
        stage="latent_analysis",
        run_id=cfg.get("run_id", "lcro"),
    )

    model_cfgs = {m["slug"]: m for m in cfg.get("models", [])}
    model_info = model_cfgs.get(args.model, {})
    model_name = model_info.get("local_path", model_info.get("hf_name", ""))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    eval_cfg = cfg.get("evaluation", {})
    max_new_tokens = eval_cfg.get(f"max_new_tokens_{args.dataset}", 256)

    # Load test problems
    problems = load_processed(
        args.data_dir, args.dataset, "test",
        max_problems=args.n_problems,
    )
    logger.info("problems_loaded", n=len(problems), dataset=args.dataset)

    variant_results = {}

    for variant in VARIANTS:
        logger.info("variant_start", variant=variant)

        model, tokenizer = load_model_for_analysis(
            model_name, args.checkpoint_dir, variant, device,
            model_slug=args.model, dataset=args.dataset,
        )

        results = analyze_variant(
            model, tokenizer, problems,
            args.dataset, device, max_new_tokens, logger,
        )
        variant_results[variant] = results

        mean_coherence = np.mean([r["coherence"] for r in results if r["n_steps"] >= 2])
        mean_correct   = np.mean([r["is_correct"] for r in results])
        logger.info(
            "variant_done",
            variant=variant,
            mean_coherence=round(float(mean_coherence), 4),
            task_accuracy=round(float(mean_correct), 4),
            n_problems=len(results),
        )

        unload_model(model)

    # Save numeric summary
    summary = {}
    for variant, results in variant_results.items():
        coh_vals = [r["coherence"] for r in results if r["n_steps"] >= 2]
        summary[variant] = {
            "mean_coherence": round(float(np.mean(coh_vals)), 4),
            "std_coherence":  round(float(np.std(coh_vals)), 4),
            "task_accuracy":  round(float(np.mean([r["is_correct"] for r in results])), 4),
            "n_problems":     len(results),
        }

    summary_path = os.path.join(args.output_dir, f"{args.model}_{args.dataset}_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== Latent Analysis Summary ({args.model}/{args.dataset}) ===")
    for v, s in summary.items():
        print(f"  {VARIANT_LABELS[v]:20s}  coherence={s['mean_coherence']:.4f}  acc={s['task_accuracy']:.4f}")

    # Generate plots
    out_subdir = os.path.join(args.output_dir, args.model, args.dataset)
    os.makedirs(out_subdir, exist_ok=True)

    p1 = plot_coherence(variant_results, out_subdir)
    print(f"  Saved: {p1}")

    try:
        p2 = plot_tsne(variant_results, out_subdir)
        print(f"  Saved: {p2}")
    except Exception as e:
        logger.warning("tsne_failed", error=str(e))
        print(f"  t-SNE skipped: {e}")

    p3 = plot_drift(variant_results, out_subdir)
    if p3:
        print(f"  Saved: {p3}")

    logger.info("done", output_dir=out_subdir)


if __name__ == "__main__":
    main()
