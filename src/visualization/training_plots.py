"""
Training curve plots for LCRO (Figure 1 in paper).

Generates a 2×3 subplot figure:
  Row 1: Total Loss | DPO Loss | Consistency Loss
  Row 2: Reward Margin | Chosen vs Rejected Rewards | KL Divergence

One coloured line per model. EMA-smoothed + raw background.
Exports self-contained HTML (no server, works offline on cluster).

Requires: plotly==5.18.0, pandas==2.1.4
"""

from typing import Dict, Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.visualization.log_reader import get_training_steps

MODEL_COLORS: Dict[str, str] = {
    "llama":   "#E63946",
    "mistral": "#457B9D",
    "qwen":    "#2A9D8F",
}

MODEL_DISPLAY: Dict[str, str] = {
    "llama":   "Llama-3-8B",
    "mistral": "Mistral-7B",
    "qwen":    "Qwen2-7B",
}

SUBPLOT_FIELDS = [
    # (field_name, row, col, y_axis_label)
    # field names match the keys logged by LCROTrainer.compute_loss()
    ("loss_total",       1, 1, "Loss"),
    ("base_dpo_margin",  1, 2, "Margin"),   # β·(log_ratio_chosen − log_ratio_rejected)
    ("logic_margin",     1, 3, "Margin"),   # v_chosen − v_rejected (consistency signal)
    ("reward_margin",    2, 1, "Reward"),
    ("chosen_reward",    2, 2, "Reward"),
    ("kl_div",           2, 3, "KL Div"),
]

SUBPLOT_TITLES = [
    "Total Loss", "Base DPO Margin", "Logic Margin (Consistency)",
    "Reward Margin", "Chosen / Rejected Rewards", "KL Divergence",
]


def _ema(series: pd.Series, alpha: float = 0.3) -> pd.Series:
    """Exponential moving average smoothing."""
    return series.ewm(alpha=alpha, adjust=False).mean()


def plot_training_curves(
    log_dir: str,
    model_slugs: Optional[list] = None,
    output_path: str = "results/figures/fig1_training_curves.html",
    ema_alpha: float = 0.3,
) -> str:
    """
    Generate training curve figure from JSONL logs.

    Args:
        log_dir:     path to logs/app/
        model_slugs: list of model slugs to include (default: all three)
        output_path: where to save the HTML file
        ema_alpha:   smoothing factor for EMA

    Returns:
        output_path
    """
    if model_slugs is None:
        model_slugs = ["llama", "mistral", "qwen"]

    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=SUBPLOT_TITLES,
        shared_xaxes=True,
        vertical_spacing=0.14,
        horizontal_spacing=0.08,
    )

    for model_slug in model_slugs:
        df = get_training_steps(log_dir, model_slug)
        if df.empty or "step" not in df.columns:
            continue
        df = df.sort_values("step").reset_index(drop=True)

        color   = MODEL_COLORS.get(model_slug, "#888888")
        display = MODEL_DISPLAY.get(model_slug, model_slug)

        for idx, (field, row, col, _) in enumerate(SUBPLOT_FIELDS):
            if field not in df.columns:
                continue

            smoothed = _ema(df[field], alpha=ema_alpha)
            show_legend = (idx == 0)

            # Smoothed line
            fig.add_trace(
                go.Scatter(
                    x=df["step"],
                    y=smoothed,
                    name=display,
                    legendgroup=model_slug,
                    showlegend=show_legend,
                    line=dict(color=color, width=2.5),
                    hovertemplate=(
                        f"<b>{display}</b><br>"
                        f"step=%{{x}}<br>{field}=%{{y:.5f}}<extra></extra>"
                    ),
                ),
                row=row, col=col,
            )

            # Raw values as faint background
            fig.add_trace(
                go.Scatter(
                    x=df["step"],
                    y=df[field],
                    name=f"{display} (raw)",
                    legendgroup=model_slug,
                    showlegend=False,
                    line=dict(color=color, width=0.6),
                    opacity=0.25,
                    hoverinfo="skip",
                ),
                row=row, col=col,
            )

            # Chosen + rejected on same subplot (row 2, col 2)
            if field == "chosen_reward" and "rejected_reward" in df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df["step"],
                        y=_ema(df["rejected_reward"], ema_alpha),
                        name=f"{display} (rejected)",
                        legendgroup=model_slug,
                        showlegend=False,
                        line=dict(color=color, width=1.5, dash="dash"),
                        hovertemplate=(
                            f"<b>{display} rejected</b><br>"
                            f"step=%{{x}}<br>rejected_reward=%{{y:.5f}}<extra></extra>"
                        ),
                    ),
                    row=2, col=2,
                )

    # Axis labels
    for row, col, label in [
        (1, 1, "Loss"), (1, 2, "Loss"), (1, 3, "Loss"),
        (2, 1, "Reward"), (2, 2, "Reward"), (2, 3, "KL"),
    ]:
        fig.update_yaxes(title_text=label, row=row, col=col)
    for col in range(1, 4):
        fig.update_xaxes(title_text="Training Step", row=2, col=col)

    fig.update_layout(
        title=dict(text="LCRO — Training Curves", font=dict(size=18)),
        height=650,
        width=1300,
        template="plotly_white",
        font=dict(family="Arial, sans-serif", size=12),
        legend=dict(x=1.02, y=1.0, xanchor="left", bgcolor="rgba(255,255,255,0.8)"),
        margin=dict(l=60, r=180, t=80, b=60),
    )

    import os
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.write_html(output_path, include_plotlyjs="inline", full_html=True)
    return output_path
