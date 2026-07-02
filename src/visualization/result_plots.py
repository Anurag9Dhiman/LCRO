"""
Main result plots for LCRO paper.

Figures produced:
  fig2 — Grouped bar chart: task accuracy vs baselines (with 95% CI error bars)
  fig4 — Pareto scatter: accuracy vs contradiction rate tradeoff
  fig5 — Violin: r_logic margin distribution per model
  fig6 — Calibration curve: V_phi ECE
  fig7 — Faceted bar: all 3 metrics × 3 datasets × 3 models
  fig8 — Scatter: KL divergence vs accuracy tradeoff

All figures: self-contained HTML, works offline.
Requires: plotly==5.18.0, pandas==2.1.4
"""

import os
from typing import Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.visualization.log_reader import (
    get_calibration,
    get_eval_results,
    get_training_steps,
    load_jsonl,
)

# ── shared constants ───────────────────────────────────────────────────────

METHOD_COLORS = {
    "SFT":              "#ADB5BD",
    "RLHF":             "#74C69D",
    "Vanilla DPO":      "#4895EF",
    "LCRO (ours)":      "#E63946",
}

MODEL_COLORS = {
    "llama":   "#E63946",
    "mistral": "#457B9D",
    "qwen":    "#2A9D8F",
}

MODEL_DISPLAY = {
    "llama":   "Llama-3-8B",
    "mistral": "Mistral-7B",
    "qwen":    "Qwen2-7B",
}

DATASETS = ["gsm8k", "math", "bbh"]
DATASET_DISPLAY = {"gsm8k": "GSM8K", "math": "MATH", "bbh": "BIG-Bench Hard"}
DATASET_SYMBOLS = {"gsm8k": "circle", "math": "square", "bbh": "diamond"}

_SIGNIFICANCE_STARS = {True: "★", False: ""}


def _save(fig: go.Figure, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.write_html(path, include_plotlyjs="inline", full_html=True)
    return path


# ── Figure 2: Grouped bar — accuracy vs baselines ─────────────────────────

def plot_main_results_bar(
    eval_df: pd.DataFrame,
    output_path: str = "results/figures/fig2_main_results_bar.html",
) -> str:
    """
    eval_df must have columns:
      model_display, dataset, task_accuracy_mean,
      task_accuracy_ci_lower, task_accuracy_ci_upper
    One row per (method, dataset) combination including baselines.
    """
    methods  = list(METHOD_COLORS.keys())
    datasets = DATASETS

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=[DATASET_DISPLAY[d] for d in datasets],
        shared_yaxes=True,
    )

    for col_idx, dataset in enumerate(datasets):
        col = col_idx + 1
        for method in methods:
            row_mask = (
                (eval_df.get("dataset", pd.Series()) == dataset) &
                (eval_df.get("model_display", pd.Series()) == method)
            )
            if not row_mask.any():
                continue
            row      = eval_df[row_mask].iloc[0]
            mean_acc = row.get("task_accuracy_mean", 0.0)
            ci_lo    = row.get("task_accuracy_ci_lower", mean_acc)
            ci_hi    = row.get("task_accuracy_ci_upper", mean_acc)
            sig      = row.get("significant_at_0.05", False)
            label    = f"{method} {_SIGNIFICANCE_STARS[sig]}" if method == "LCRO (ours)" else method

            fig.add_trace(
                go.Bar(
                    name=label,
                    x=[method],
                    y=[mean_acc],
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=[ci_hi - mean_acc],
                        arrayminus=[mean_acc - ci_lo],
                        visible=True,
                        color="#333333",
                        thickness=1.5,
                        width=4,
                    ),
                    marker_color=METHOD_COLORS[method],
                    legendgroup=method,
                    showlegend=(col_idx == 0),
                    hovertemplate=(
                        f"<b>{method}</b><br>dataset={dataset}<br>"
                        f"accuracy=%{{y:.4f}}<extra></extra>"
                    ),
                ),
                row=1, col=col,
            )

    fig.update_yaxes(title_text="Task Accuracy", range=[0, 1.05], row=1, col=1)
    fig.update_layout(
        title=dict(text="LCRO — Task Accuracy vs Baselines (95% CI)", font=dict(size=16)),
        height=500, width=1100,
        template="plotly_white",
        barmode="group",
        legend=dict(x=1.02, y=1.0, xanchor="left"),
        font=dict(family="Arial, sans-serif", size=12),
        margin=dict(l=60, r=180, t=80, b=60),
        annotations=[
            dict(text="★ p < 0.05 vs Vanilla DPO (Wilcoxon)",
                 xref="paper", yref="paper",
                 x=0, y=-0.12, showarrow=False, font=dict(size=10, color="#666666"))
        ],
    )
    return _save(fig, output_path)


# ── Figure 4: Pareto scatter — accuracy vs contradiction rate ──────────────

def plot_pareto_scatter(
    eval_df: pd.DataFrame,
    output_path: str = "results/figures/fig4_pareto_scatter.html",
) -> str:
    """
    X: contradiction_rate_mean (lower = better → left)
    Y: task_accuracy_mean (higher = better → up)
    Shape: dataset, Color: method
    LCRO points should dominate (upper-left quadrant).
    """
    fig = go.Figure()
    methods  = list(METHOD_COLORS.keys())
    datasets = DATASETS

    for method in methods:
        for dataset in datasets:
            mask = (
                (eval_df.get("model_display", pd.Series()) == method) &
                (eval_df.get("dataset", pd.Series()) == dataset)
            )
            if not mask.any():
                continue
            row = eval_df[mask].iloc[0]
            fig.add_trace(go.Scatter(
                x=[row.get("contradiction_rate_mean", 0.0)],
                y=[row.get("task_accuracy_mean", 0.0)],
                mode="markers",
                name=method,
                legendgroup=method,
                showlegend=(dataset == "gsm8k"),
                marker=dict(
                    color=METHOD_COLORS[method],
                    size=14,
                    symbol=DATASET_SYMBOLS[dataset],
                    line=dict(color="white", width=1.5),
                ),
                hovertemplate=(
                    f"<b>{method}</b><br>dataset={DATASET_DISPLAY[dataset]}<br>"
                    f"contradiction=%{{x:.4f}}<br>accuracy=%{{y:.4f}}<extra></extra>"
                ),
            ))

    # Dataset legend (shapes)
    for dataset, symbol in DATASET_SYMBOLS.items():
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers",
            name=DATASET_DISPLAY[dataset],
            marker=dict(color="gray", size=10, symbol=symbol),
            showlegend=True,
        ))

    fig.update_layout(
        title=dict(text="LCRO — Accuracy vs Contradiction Rate (Pareto)", font=dict(size=16)),
        xaxis=dict(title="Contradiction Rate V(τ) ↓ (lower is better)", autorange="reversed"),
        yaxis=dict(title="Task Accuracy ↑ (higher is better)"),
        height=550, width=850,
        template="plotly_white",
        font=dict(family="Arial, sans-serif", size=12),
        legend=dict(x=1.02, y=1.0, xanchor="left"),
        margin=dict(l=70, r=200, t=80, b=70),
    )
    return _save(fig, output_path)


# ── Figure 5: Violin — r_logic margin distribution ────────────────────────

def plot_margin_distribution(
    pairs_stats_df: pd.DataFrame,
    output_path: str = "results/figures/fig5_margin_distribution.html",
) -> str:
    """
    pairs_stats_df: DataFrame from pair_build events with fields:
      model, dataset, margin
    One violin per (model, dataset) showing the distribution of
    r_logic(chosen) - r_logic(rejected) margins.
    """
    fig = go.Figure()

    for model_slug in ["llama", "mistral", "qwen"]:
        for dataset in DATASETS:
            mask = (
                (pairs_stats_df.get("model", pd.Series()) == model_slug) &
                (pairs_stats_df.get("dataset", pd.Series()) == dataset)
            )
            if not mask.any():
                continue
            margins = pairs_stats_df[mask]["margin"].dropna().tolist()
            if not margins:
                continue
            label = f"{MODEL_DISPLAY[model_slug]}<br>{DATASET_DISPLAY[dataset]}"
            fig.add_trace(go.Violin(
                y=margins,
                name=label,
                box_visible=True,
                meanline_visible=True,
                line_color=MODEL_COLORS[model_slug],
                fillcolor=MODEL_COLORS[model_slug],
                opacity=0.6,
                points="outliers",
                hovertemplate=f"<b>{label}</b><br>margin=%{{y:.4f}}<extra></extra>",
            ))

    fig.update_layout(
        title=dict(text="LCRO — Preference Pair Margin Distribution", font=dict(size=16)),
        yaxis=dict(title="r_logic(τ⁺) − r_logic(τ⁻) margin"),
        height=550, width=1100,
        template="plotly_white",
        font=dict(family="Arial, sans-serif", size=11),
        violinmode="group",
        margin=dict(l=70, r=40, t=80, b=80),
    )
    return _save(fig, output_path)


# ── Figure 6: Calibration curve ───────────────────────────────────────────

def plot_calibration_curve(
    log_dir: str,
    output_path: str = "results/figures/fig6_calibration_curve.html",
) -> str:
    """
    Reliability diagram for V_phi.
    X: mean predicted probability per bin
    Y: fraction of positive (consistent) pairs per bin
    Perfect calibration = diagonal.
    """
    cal_df = get_calibration(log_dir)
    fig    = go.Figure()

    # Perfect calibration diagonal
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        name="Perfect calibration",
        line=dict(color="#AAAAAA", width=1.5, dash="dot"),
    ))

    if not cal_df.empty:
        # Use the last (best) calibration record
        best = cal_df.iloc[-1]
        mean_pred  = best.get("mean_predicted",        [])
        frac_pos   = best.get("fraction_of_positives", [])
        ece        = best.get("ece", 0.0)

        if isinstance(mean_pred, str):
            import json as _json
            mean_pred = _json.loads(mean_pred)
            frac_pos  = _json.loads(frac_pos)

        fig.add_trace(go.Scatter(
            x=mean_pred,
            y=frac_pos,
            mode="lines+markers",
            name=f"V_φ (ECE={ece:.4f})",
            line=dict(color="#E63946", width=2.5),
            marker=dict(size=9, color="#E63946"),
            hovertemplate="mean_pred=%{x:.3f}<br>frac_pos=%{y:.3f}<extra></extra>",
        ))

        # Shaded deviation from diagonal
        fig.add_trace(go.Scatter(
            x=mean_pred + mean_pred[::-1],
            y=frac_pos  + mean_pred[::-1],
            fill="toself",
            fillcolor="rgba(230, 57, 70, 0.10)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Calibration gap",
            showlegend=True,
            hoverinfo="skip",
        ))

        fig.add_annotation(
            x=0.75, y=0.10,
            text=f"ECE = {ece:.4f}",
            showarrow=False,
            font=dict(size=13, color="#E63946"),
            bgcolor="rgba(255,255,255,0.8)",
        )

    fig.update_layout(
        title=dict(text="V_φ Calibration Curve", font=dict(size=16)),
        xaxis=dict(title="Mean Predicted Score", range=[0, 1]),
        yaxis=dict(title="Fraction of Positive Pairs", range=[0, 1]),
        height=500, width=600,
        template="plotly_white",
        font=dict(family="Arial, sans-serif", size=12),
        legend=dict(x=0.02, y=0.98, xanchor="left", yanchor="top"),
        margin=dict(l=70, r=40, t=80, b=70),
    )
    return _save(fig, output_path)


# ── Figure 7: Faceted bar — all 3 metrics ────────────────────────────────

def plot_all_metrics_bar(
    eval_df: pd.DataFrame,
    output_path: str = "results/figures/fig7_per_dataset_breakdown.html",
) -> str:
    """
    3×3 grid: rows = metrics, cols = datasets.
    Each cell: grouped bars per model (LCRO only, not baselines).
    Shows how all three metrics behave across models and datasets.
    """
    metrics = [
        ("task_accuracy_mean",      "Task Accuracy ↑",       False),
        ("contradiction_rate_mean", "Contradiction Rate ↓",  True),
        ("uncertainty_mean",        "Uncertainty ↓",         True),
    ]
    datasets = DATASETS

    fig = make_subplots(
        rows=3, cols=3,
        subplot_titles=[
            f"{m_label} — {DATASET_DISPLAY[d]}"
            for m_label, _, _ in [(m[1], None, None) for m in metrics]
            for d in datasets
        ],
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
    )

    lcro_mask = eval_df.get("model_display", pd.Series()).str.contains("LCRO", na=False) \
        if "model_display" in eval_df.columns else pd.Series(dtype=bool)
    lcro_df   = eval_df[lcro_mask] if lcro_mask.any() else eval_df

    for r_idx, (field, label, lower_better) in enumerate(metrics):
        for c_idx, dataset in enumerate(datasets):
            row = r_idx + 1
            col = c_idx + 1

            for model_slug in ["llama", "mistral", "qwen"]:
                mask = (
                    (lcro_df.get("model", pd.Series()) == model_slug) &
                    (lcro_df.get("dataset", pd.Series()) == dataset)
                )
                if not mask.any():
                    continue
                val = lcro_df[mask].iloc[0].get(field, 0.0)
                fig.add_trace(
                    go.Bar(
                        name=MODEL_DISPLAY[model_slug],
                        x=[MODEL_DISPLAY[model_slug]],
                        y=[val],
                        marker_color=MODEL_COLORS[model_slug],
                        legendgroup=model_slug,
                        showlegend=(r_idx == 0 and c_idx == 0),
                        hovertemplate=f"<b>{MODEL_DISPLAY[model_slug]}</b><br>{field}=%{{y:.4f}}<extra></extra>",
                    ),
                    row=row, col=col,
                )

            fig.update_yaxes(title_text=label.split("—")[0].strip(), row=row, col=1)

    fig.update_layout(
        title=dict(text="LCRO — All Metrics by Model and Dataset", font=dict(size=16)),
        height=850, width=1200,
        template="plotly_white",
        barmode="group",
        font=dict(family="Arial, sans-serif", size=11),
        legend=dict(x=1.02, y=1.0, xanchor="left"),
        margin=dict(l=70, r=150, t=80, b=60),
    )
    return _save(fig, output_path)
