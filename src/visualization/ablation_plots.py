"""
Ablation study plots for LCRO (Figure 3 in paper).

Figures produced:
  fig3a — Heatmap: delta_accuracy per ablation × model
  fig3b — Heatmap: delta_contradiction_rate per ablation × model
  fig3c — Grouped bar: all delta metrics for each ablation (aggregated over models/datasets)

All figures: self-contained HTML, works offline.
Requires: plotly==5.18.0, pandas==2.1.4
"""

import os
from typing import Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.visualization.log_reader import get_ablation_results

# ── constants ─────────────────────────────────────────────────────────────────

ABLATION_DISPLAY = {
    "no_consistency":   "No Consistency (λ_c=0)",
    "no_contradiction": "No Contradiction (λ_u=0)",
    "no_uncertainty":   "No Uncertainty (β=0)",
    "random_verifier":  "Random Verifier",
    "task_only_pairs":  "Task-Only Pairs",
    "k4_trajectories":  "K=4 Trajectories",
}

MODEL_DISPLAY = {
    "llama":   "Llama-3-8B",
    "mistral": "Mistral-7B",
    "qwen":    "Qwen2-7B",
}

ABLATION_ORDER = [
    "no_consistency",
    "no_contradiction",
    "no_uncertainty",
    "random_verifier",
    "task_only_pairs",
    "k4_trajectories",
]

MODEL_ORDER = ["llama", "mistral", "qwen"]

DELTA_FIELDS = [
    ("delta_task_accuracy",      "ΔAccuracy",      "RdYlGn",   True),   # positive = better
    ("delta_contradiction_rate", "ΔContradiction", "RdYlGn_r", True),   # negative = better (lower rate)
    ("delta_uncertainty",        "ΔUncertainty",   "RdYlGn_r", True),   # negative = better
]


def _save(fig: go.Figure, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.write_html(path, include_plotlyjs="inline", full_html=True)
    return path


# ── Figure 3: Ablation heatmaps + grouped bar ─────────────────────────────────

def plot_ablation_heatmaps(
    log_dir: str,
    output_path: str = "results/figures/fig3_ablation_heatmaps.html",
    abl_df: Optional[pd.DataFrame] = None,
) -> str:
    """
    3-panel figure (vertical stack):
      Panel 1: ΔAccuracy heatmap (ablation × model, averaged over datasets)
      Panel 2: ΔContradiction Rate heatmap
      Panel 3: ΔUncertainty heatmap

    abl_df: optional pre-loaded DataFrame (from get_ablation_results).
            Must have columns: ablation_name, model, dataset,
            delta_task_accuracy, delta_contradiction_rate, delta_uncertainty
    """
    if abl_df is None:
        abl_df = get_ablation_results(log_dir)

    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=[label for _, label, _, _ in DELTA_FIELDS],
        vertical_spacing=0.10,
    )

    for r_idx, (field, label, colorscale, _) in enumerate(DELTA_FIELDS):
        row = r_idx + 1

        # Build (ablation × model) matrix averaged over datasets
        z_matrix: List[List[float]] = []
        hover_matrix: List[List[str]] = []

        for abl in ABLATION_ORDER:
            z_row = []
            h_row = []
            for model in MODEL_ORDER:
                mask = (
                    (abl_df.get("ablation_name", pd.Series()) == abl) &
                    (abl_df.get("model", pd.Series()) == model)
                )
                if mask.any():
                    val = abl_df[mask][field].mean() if field in abl_df.columns else 0.0
                    z_row.append(round(float(val), 4))
                    h_row.append(
                        f"<b>{ABLATION_DISPLAY.get(abl, abl)}</b><br>"
                        f"Model: {MODEL_DISPLAY.get(model, model)}<br>"
                        f"{label}: {val:+.4f}"
                    )
                else:
                    z_row.append(None)
                    h_row.append("No data")
            z_matrix.append(z_row)
            hover_matrix.append(h_row)

        abl_labels = [ABLATION_DISPLAY.get(a, a) for a in ABLATION_ORDER]
        model_labels = [MODEL_DISPLAY.get(m, m) for m in MODEL_ORDER]

        fig.add_trace(
            go.Heatmap(
                z=z_matrix,
                x=model_labels,
                y=abl_labels,
                colorscale=colorscale,
                zmid=0.0,
                text=[[f"{v:+.3f}" if v is not None else "—" for v in row] for row in z_matrix],
                texttemplate="%{text}",
                textfont=dict(size=11),
                hovertext=hover_matrix,
                hovertemplate="%{hovertext}<extra></extra>",
                colorbar=dict(
                    title=label,
                    len=0.28,
                    y=1.0 - r_idx * 0.36,
                    yanchor="top",
                    thickness=14,
                ),
                showscale=True,
                name=label,
            ),
            row=row, col=1,
        )

    fig.update_layout(
        title=dict(
            text="LCRO — Ablation Study: Delta Metrics vs Full Model",
            font=dict(size=16),
        ),
        height=950, width=750,
        template="plotly_white",
        font=dict(family="Arial, sans-serif", size=11),
        margin=dict(l=200, r=120, t=90, b=60),
    )

    # Rotate y-axis labels for readability
    for r in range(1, 4):
        fig.update_yaxes(tickfont=dict(size=10), row=r, col=1)
        fig.update_xaxes(tickfont=dict(size=11), row=r, col=1)

    return _save(fig, output_path)


def plot_ablation_bar(
    log_dir: str,
    output_path: str = "results/figures/fig3b_ablation_bar.html",
    abl_df: Optional[pd.DataFrame] = None,
) -> str:
    """
    Grouped bar chart: one group per ablation, three bars per group (one per delta metric).
    Values averaged over models and datasets.
    Negative ΔAccuracy or positive ΔContradiction/ΔUncertainty = ablation hurts performance.
    """
    if abl_df is None:
        abl_df = get_ablation_results(log_dir)

    fig = go.Figure()

    bar_colors = {
        "delta_task_accuracy":      "#2A9D8F",
        "delta_contradiction_rate": "#E76F51",
        "delta_uncertainty":        "#457B9D",
    }
    bar_labels = {
        "delta_task_accuracy":      "ΔAccuracy",
        "delta_contradiction_rate": "ΔContradiction Rate",
        "delta_uncertainty":        "ΔUncertainty",
    }

    abl_labels = [ABLATION_DISPLAY.get(a, a) for a in ABLATION_ORDER]

    for field in ["delta_task_accuracy", "delta_contradiction_rate", "delta_uncertainty"]:
        values = []
        errors = []
        for abl in ABLATION_ORDER:
            mask = abl_df.get("ablation_name", pd.Series()) == abl
            if mask.any() and field in abl_df.columns:
                vals = abl_df[mask][field].dropna()
                values.append(float(vals.mean()))
                errors.append(float(vals.std()) if len(vals) > 1 else 0.0)
            else:
                values.append(0.0)
                errors.append(0.0)

        fig.add_trace(go.Bar(
            name=bar_labels[field],
            x=abl_labels,
            y=values,
            error_y=dict(
                type="data",
                array=errors,
                visible=True,
                color="#333333",
                thickness=1.5,
                width=4,
            ),
            marker_color=bar_colors[field],
            hovertemplate=(
                "<b>%{x}</b><br>"
                f"{bar_labels[field]}: %{{y:+.4f}}<extra></extra>"
            ),
        ))

    # Zero line
    fig.add_hline(y=0, line=dict(color="#333333", width=1.0, dash="dot"))

    fig.update_layout(
        title=dict(
            text="LCRO — Ablation Delta Metrics (averaged over models & datasets)",
            font=dict(size=16),
        ),
        yaxis=dict(title="Delta vs Full LCRO"),
        height=500, width=1000,
        template="plotly_white",
        barmode="group",
        font=dict(family="Arial, sans-serif", size=11),
        legend=dict(x=1.02, y=1.0, xanchor="left"),
        margin=dict(l=70, r=160, t=80, b=120),
        xaxis=dict(tickangle=-30),
        annotations=[
            dict(
                text="Negative ΔAccuracy = ablation hurts accuracy  |  "
                     "Positive ΔContradiction/ΔUncertainty = ablation hurts consistency",
                xref="paper", yref="paper",
                x=0, y=-0.22, showarrow=False,
                font=dict(size=9, color="#666666"),
            )
        ],
    )
    return _save(fig, output_path)
