"""
LCRO Results Dashboard — single self-contained HTML with all figures as tabs.

Produces: results/figures/lcro_dashboard.html
  Tab 1: Training Curves (fig1)
  Tab 2: Main Results Bar (fig2)
  Tab 3: Ablation Heatmaps (fig3)
  Tab 4: Pareto Scatter (fig4)
  Tab 5: Margin Distribution (fig5)
  Tab 6: Calibration Curve (fig6)
  Tab 7: All Metrics Breakdown (fig7)

Each tab embeds a standalone Plotly figure. The outer shell is pure HTML/CSS/JS
with no external dependencies — works offline on the cluster and in any browser.

Requires: plotly==5.18.0, pandas==2.1.4
"""

import os
from typing import Optional

import pandas as pd
import plotly.graph_objects as go

from src.visualization.log_reader import get_ablation_results, get_eval_results
from src.visualization.training_plots import plot_training_curves
from src.visualization.result_plots import (
    plot_main_results_bar,
    plot_pareto_scatter,
    plot_margin_distribution,
    plot_calibration_curve,
    plot_all_metrics_bar,
)
from src.visualization.ablation_plots import plot_ablation_heatmaps, plot_ablation_bar


# ── helpers ───────────────────────────────────────────────────────────────────

def _fig_to_div(fig: go.Figure, div_id: str) -> str:
    """Return the Plotly figure as a self-contained <div> string (no <script> tags)."""
    html = fig.to_html(
        full_html=False,
        include_plotlyjs=False,   # plotly.js injected once in the outer shell
        div_id=div_id,
        config={"responsive": True, "displayModeBar": True},
    )
    return html


_TAB_STYLE = """
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: Arial, sans-serif; background: #F8F9FA; color: #212529; }
  header { background: #1B2431; color: white; padding: 18px 32px; }
  header h1 { font-size: 1.4rem; font-weight: 600; letter-spacing: 0.5px; }
  header p  { font-size: 0.85rem; color: #ADB5BD; margin-top: 4px; }

  .tab-bar {
    display: flex; flex-wrap: wrap; gap: 4px;
    background: #E9ECEF; padding: 8px 24px 0;
    border-bottom: 2px solid #DEE2E6;
  }
  .tab-btn {
    padding: 8px 16px; cursor: pointer;
    border: 1px solid transparent; border-radius: 4px 4px 0 0;
    font-size: 0.82rem; background: transparent; color: #495057;
    transition: background 0.15s;
  }
  .tab-btn:hover   { background: #FFFFFF; }
  .tab-btn.active  { background: #FFFFFF; border-color: #DEE2E6 #DEE2E6 #FFFFFF;
                     color: #E63946; font-weight: 600; margin-bottom: -2px; }

  .tab-content { display: none; padding: 24px; }
  .tab-content.active { display: block; }

  .fig-wrap { background: white; border-radius: 6px; box-shadow: 0 1px 4px rgba(0,0,0,.08);
              padding: 16px; overflow-x: auto; }
  footer { text-align: center; font-size: 0.78rem; color: #ADB5BD;
           padding: 16px; margin-top: 24px; }
</style>
"""

_TAB_SCRIPT = """
<script>
  function openTab(evt, tabId) {
    document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
    document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
    document.getElementById(tabId).classList.add('active');
    evt.currentTarget.classList.add('active');
  }
  // Open first tab on load
  document.addEventListener('DOMContentLoaded', function() {
    const first = document.querySelector('.tab-btn');
    if (first) first.click();
  });
</script>
"""


def _tab_button(tab_id: str, label: str) -> str:
    return f'<button class="tab-btn" onclick="openTab(event, \'{tab_id}\')">{label}</button>'


def _tab_panel(tab_id: str, div_html: str) -> str:
    return (
        f'<div id="{tab_id}" class="tab-content">'
        f'<div class="fig-wrap">{div_html}</div>'
        f'</div>'
    )


# ── main builder ──────────────────────────────────────────────────────────────

def build_dashboard(
    log_dir: str,
    eval_df: Optional[pd.DataFrame] = None,
    pairs_stats_df: Optional[pd.DataFrame] = None,
    output_path: str = "results/figures/lcro_dashboard.html",
) -> str:
    """
    Build a single tabbed HTML dashboard containing all LCRO figures.

    Args:
        log_dir:        path to logs/app/  (for training curves, calibration, ablations)
        eval_df:        evaluation results DataFrame (from get_eval_results or caller)
        pairs_stats_df: preference pair margins DataFrame for violin plot
        output_path:    where to save the final HTML

    Returns:
        output_path
    """
    if eval_df is None:
        eval_df = get_eval_results(log_dir)

    abl_df = get_ablation_results(log_dir)

    # ── build each figure ──
    tabs = []  # list of (tab_id, button_label, div_html)

    # Tab 1 — Training Curves
    try:
        fig1 = _build_training_fig(log_dir)
        tabs.append(("tab_train", "① Training Curves", _fig_to_div(fig1, "fig_train")))
    except Exception as exc:
        tabs.append(("tab_train", "① Training Curves", f"<p>Not available: {exc}</p>"))

    # Tab 2 — Main Results Bar
    try:
        fig2 = _build_main_results_fig(eval_df)
        tabs.append(("tab_main", "② Main Results", _fig_to_div(fig2, "fig_main")))
    except Exception as exc:
        tabs.append(("tab_main", "② Main Results", f"<p>Not available: {exc}</p>"))

    # Tab 3 — Ablation Heatmaps
    try:
        fig3 = _build_ablation_fig(abl_df)
        tabs.append(("tab_abl", "③ Ablations", _fig_to_div(fig3, "fig_abl")))
    except Exception as exc:
        tabs.append(("tab_abl", "③ Ablations", f"<p>Not available: {exc}</p>"))

    # Tab 4 — Pareto Scatter
    try:
        fig4 = _build_pareto_fig(eval_df)
        tabs.append(("tab_pareto", "④ Pareto", _fig_to_div(fig4, "fig_pareto")))
    except Exception as exc:
        tabs.append(("tab_pareto", "④ Pareto", f"<p>Not available: {exc}</p>"))

    # Tab 5 — Margin Violin
    try:
        if pairs_stats_df is not None and not pairs_stats_df.empty:
            fig5 = _build_violin_fig(pairs_stats_df)
            tabs.append(("tab_violin", "⑤ Margin Dist.", _fig_to_div(fig5, "fig_violin")))
        else:
            tabs.append(("tab_violin", "⑤ Margin Dist.", "<p>pairs_stats_df not provided.</p>"))
    except Exception as exc:
        tabs.append(("tab_violin", "⑤ Margin Dist.", f"<p>Not available: {exc}</p>"))

    # Tab 6 — Calibration
    try:
        fig6 = _build_calibration_fig(log_dir)
        tabs.append(("tab_cal", "⑥ Calibration", _fig_to_div(fig6, "fig_cal")))
    except Exception as exc:
        tabs.append(("tab_cal", "⑥ Calibration", f"<p>Not available: {exc}</p>"))

    # Tab 7 — All Metrics Breakdown
    try:
        fig7 = _build_all_metrics_fig(eval_df)
        tabs.append(("tab_all", "⑦ All Metrics", _fig_to_div(fig7, "fig_all")))
    except Exception as exc:
        tabs.append(("tab_all", "⑦ All Metrics", f"<p>Not available: {exc}</p>"))

    # ── assemble HTML ──
    import plotly.io as pio
    plotlyjs = pio.to_html(go.Figure(), include_plotlyjs=True, full_html=False)
    # extract just the <script src=...> or inline block
    import re
    js_match = re.search(r'<script[^>]*>.*?</script>', plotlyjs, re.DOTALL)
    plotlyjs_block = js_match.group(0) if js_match else ""

    tab_buttons = "\n".join(_tab_button(tid, lbl) for tid, lbl, _ in tabs)
    tab_panels  = "\n".join(_tab_panel(tid, html) for tid, _, html in tabs)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>LCRO Results Dashboard</title>
  {_TAB_STYLE}
  {plotlyjs_block}
</head>
<body>
  <header>
    <h1>LCRO — Logical Consistency Regularized Optimization</h1>
    <p>Results Dashboard · Generated automatically from experiment logs</p>
  </header>

  <div class="tab-bar">
    {tab_buttons}
  </div>

  {tab_panels}

  <footer>LCRO · IIT Madras · auto-generated · all figures interactive</footer>

  {_TAB_SCRIPT}
</body>
</html>
"""

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    return output_path


# ── figure builders (return go.Figure objects) ────────────────────────────────

def _build_training_fig(log_dir: str) -> go.Figure:
    from src.visualization.log_reader import get_training_steps
    from src.visualization.training_plots import (
        MODEL_COLORS, MODEL_DISPLAY, SUBPLOT_FIELDS, SUBPLOT_TITLES, _ema,
    )

    fig = __import__("plotly.subplots", fromlist=["make_subplots"]).make_subplots(
        rows=2, cols=3,
        subplot_titles=SUBPLOT_TITLES,
        shared_xaxes=True,
        vertical_spacing=0.14,
        horizontal_spacing=0.08,
    )
    for model_slug in ["llama", "mistral", "qwen"]:
        df = get_training_steps(log_dir, model_slug)
        if df.empty or "step" not in df.columns:
            continue
        df = df.sort_values("step").reset_index(drop=True)
        color   = MODEL_COLORS.get(model_slug, "#888888")
        display = MODEL_DISPLAY.get(model_slug, model_slug)
        for idx, (field, row, col, _) in enumerate(SUBPLOT_FIELDS):
            if field not in df.columns:
                continue
            smoothed = _ema(df[field])
            fig.add_trace(go.Scatter(
                x=df["step"], y=smoothed,
                name=display, legendgroup=model_slug,
                showlegend=(idx == 0),
                line=dict(color=color, width=2.5),
                hovertemplate=f"<b>{display}</b><br>step=%{{x}}<br>{field}=%{{y:.5f}}<extra></extra>",
            ), row=row, col=col)
            fig.add_trace(go.Scatter(
                x=df["step"], y=df[field],
                name=f"{display} (raw)", legendgroup=model_slug,
                showlegend=False,
                line=dict(color=color, width=0.6), opacity=0.25,
                hoverinfo="skip",
            ), row=row, col=col)
    fig.update_layout(
        title=dict(text="LCRO — Training Curves", font=dict(size=16)),
        height=650, width=1300, template="plotly_white",
        font=dict(family="Arial, sans-serif", size=12),
        legend=dict(x=1.02, y=1.0, xanchor="left"),
        margin=dict(l=60, r=180, t=80, b=60),
    )
    return fig


def _build_main_results_fig(eval_df: pd.DataFrame) -> go.Figure:
    from src.visualization.result_plots import (
        METHOD_COLORS, DATASETS, DATASET_DISPLAY, _SIGNIFICANCE_STARS,
    )
    from plotly.subplots import make_subplots
    methods = list(METHOD_COLORS.keys())
    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=[DATASET_DISPLAY[d] for d in DATASETS],
                        shared_yaxes=True)
    for col_idx, dataset in enumerate(DATASETS):
        col = col_idx + 1
        for method in methods:
            mask = (
                (eval_df.get("dataset", pd.Series()) == dataset) &
                (eval_df.get("model_display", pd.Series()) == method)
            )
            if not mask.any():
                continue
            row      = eval_df[mask].iloc[0]
            mean_acc = row.get("task_accuracy_mean", 0.0)
            ci_lo    = row.get("task_accuracy_ci_lower", mean_acc)
            ci_hi    = row.get("task_accuracy_ci_upper", mean_acc)
            sig      = row.get("significant_at_0.05", False)
            label    = f"{method} {_SIGNIFICANCE_STARS[sig]}" if method == "LCRO (ours)" else method
            fig.add_trace(go.Bar(
                name=label, x=[method], y=[mean_acc],
                error_y=dict(type="data", symmetric=False,
                             array=[ci_hi - mean_acc], arrayminus=[mean_acc - ci_lo],
                             visible=True, color="#333333", thickness=1.5, width=4),
                marker_color=METHOD_COLORS[method],
                legendgroup=method, showlegend=(col_idx == 0),
                hovertemplate=f"<b>{method}</b><br>accuracy=%{{y:.4f}}<extra></extra>",
            ), row=1, col=col)
    fig.update_yaxes(title_text="Task Accuracy", range=[0, 1.05], row=1, col=1)
    fig.update_layout(
        title=dict(text="LCRO — Task Accuracy vs Baselines (95% CI)", font=dict(size=16)),
        height=500, width=1100, template="plotly_white",
        barmode="group",
        legend=dict(x=1.02, y=1.0, xanchor="left"),
        font=dict(family="Arial, sans-serif", size=12),
        margin=dict(l=60, r=180, t=80, b=60),
    )
    return fig


def _build_ablation_fig(abl_df: pd.DataFrame) -> go.Figure:
    from src.visualization.ablation_plots import (
        ABLATION_ORDER, ABLATION_DISPLAY, MODEL_ORDER, MODEL_DISPLAY,
        DELTA_FIELDS,
    )
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=3, cols=1,
                        subplot_titles=[label for _, label, _, _ in DELTA_FIELDS],
                        vertical_spacing=0.10)
    for r_idx, (field, label, colorscale, _) in enumerate(DELTA_FIELDS):
        z_matrix = []
        hover_matrix = []
        for abl in ABLATION_ORDER:
            z_row, h_row = [], []
            for model in MODEL_ORDER:
                mask = (
                    (abl_df.get("ablation_name", pd.Series()) == abl) &
                    (abl_df.get("model", pd.Series()) == model)
                )
                if mask.any() and field in abl_df.columns:
                    val = float(abl_df[mask][field].mean())
                    z_row.append(round(val, 4))
                    h_row.append(f"<b>{ABLATION_DISPLAY.get(abl, abl)}</b><br>{label}: {val:+.4f}")
                else:
                    z_row.append(None)
                    h_row.append("No data")
            z_matrix.append(z_row)
            hover_matrix.append(h_row)
        fig.add_trace(go.Heatmap(
            z=z_matrix,
            x=[MODEL_DISPLAY.get(m, m) for m in MODEL_ORDER],
            y=[ABLATION_DISPLAY.get(a, a) for a in ABLATION_ORDER],
            colorscale=colorscale, zmid=0.0,
            text=[[f"{v:+.3f}" if v is not None else "—" for v in row] for row in z_matrix],
            texttemplate="%{text}", textfont=dict(size=11),
            hovertext=hover_matrix,
            hovertemplate="%{hovertext}<extra></extra>",
            colorbar=dict(title=label, len=0.28, y=1.0 - r_idx * 0.36,
                          yanchor="top", thickness=14),
        ), row=r_idx + 1, col=1)
    fig.update_layout(
        title=dict(text="LCRO — Ablation Study: Delta Metrics", font=dict(size=16)),
        height=950, width=750, template="plotly_white",
        font=dict(family="Arial, sans-serif", size=11),
        margin=dict(l=200, r=120, t=90, b=60),
    )
    return fig


def _build_pareto_fig(eval_df: pd.DataFrame) -> go.Figure:
    from src.visualization.result_plots import (
        METHOD_COLORS, DATASETS, DATASET_DISPLAY, DATASET_SYMBOLS,
    )
    fig = go.Figure()
    for method in list(METHOD_COLORS.keys()):
        for dataset in DATASETS:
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
                mode="markers", name=method,
                legendgroup=method, showlegend=(dataset == "gsm8k"),
                marker=dict(color=METHOD_COLORS[method], size=14,
                            symbol=DATASET_SYMBOLS[dataset],
                            line=dict(color="white", width=1.5)),
                hovertemplate=(
                    f"<b>{method}</b><br>dataset={DATASET_DISPLAY[dataset]}<br>"
                    f"contradiction=%{{x:.4f}}<br>accuracy=%{{y:.4f}}<extra></extra>"
                ),
            ))
    for dataset, symbol in DATASET_SYMBOLS.items():
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers",
            name=DATASET_DISPLAY[dataset],
            marker=dict(color="gray", size=10, symbol=symbol),
        ))
    fig.update_layout(
        title=dict(text="LCRO — Accuracy vs Contradiction Rate (Pareto)", font=dict(size=16)),
        xaxis=dict(title="Contradiction Rate V(τ) ↓", autorange="reversed"),
        yaxis=dict(title="Task Accuracy ↑"),
        height=550, width=850, template="plotly_white",
        font=dict(family="Arial, sans-serif", size=12),
        legend=dict(x=1.02, y=1.0, xanchor="left"),
        margin=dict(l=70, r=200, t=80, b=70),
    )
    return fig


def _build_violin_fig(pairs_stats_df: pd.DataFrame) -> go.Figure:
    from src.visualization.result_plots import MODEL_COLORS, MODEL_DISPLAY, DATASETS, DATASET_DISPLAY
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
                y=margins, name=label,
                box_visible=True, meanline_visible=True,
                line_color=MODEL_COLORS[model_slug],
                fillcolor=MODEL_COLORS[model_slug],
                opacity=0.6, points="outliers",
            ))
    fig.update_layout(
        title=dict(text="LCRO — Preference Pair Margin Distribution", font=dict(size=16)),
        yaxis=dict(title="r_logic(τ⁺) − r_logic(τ⁻)"),
        height=550, width=1100, template="plotly_white",
        violinmode="group",
        font=dict(family="Arial, sans-serif", size=11),
        margin=dict(l=70, r=40, t=80, b=80),
    )
    return fig


def _build_calibration_fig(log_dir: str) -> go.Figure:
    from src.visualization.log_reader import get_calibration
    cal_df = get_calibration(log_dir)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        name="Perfect calibration",
        line=dict(color="#AAAAAA", width=1.5, dash="dot"),
    ))
    if not cal_df.empty:
        best = cal_df.iloc[-1]
        mean_pred = best.get("mean_predicted", [])
        frac_pos  = best.get("fraction_of_positives", [])
        ece       = best.get("ece", 0.0)
        if isinstance(mean_pred, str):
            import json as _json
            mean_pred = _json.loads(mean_pred)
            frac_pos  = _json.loads(frac_pos)
        fig.add_trace(go.Scatter(
            x=mean_pred, y=frac_pos,
            mode="lines+markers",
            name=f"V_φ (ECE={ece:.4f})",
            line=dict(color="#E63946", width=2.5),
            marker=dict(size=9, color="#E63946"),
        ))
        fig.add_annotation(x=0.75, y=0.10,
                           text=f"ECE = {ece:.4f}",
                           showarrow=False,
                           font=dict(size=13, color="#E63946"),
                           bgcolor="rgba(255,255,255,0.8)")
    fig.update_layout(
        title=dict(text="V_φ Calibration Curve", font=dict(size=16)),
        xaxis=dict(title="Mean Predicted Score", range=[0, 1]),
        yaxis=dict(title="Fraction of Positive Pairs", range=[0, 1]),
        height=500, width=600, template="plotly_white",
        font=dict(family="Arial, sans-serif", size=12),
        legend=dict(x=0.02, y=0.98, xanchor="left", yanchor="top"),
        margin=dict(l=70, r=40, t=80, b=70),
    )
    return fig


def _build_all_metrics_fig(eval_df: pd.DataFrame) -> go.Figure:
    from src.visualization.result_plots import (
        MODEL_COLORS, MODEL_DISPLAY, DATASETS, DATASET_DISPLAY,
    )
    from plotly.subplots import make_subplots
    metrics = [
        ("task_accuracy_mean",      "Task Accuracy ↑",      False),
        ("contradiction_rate_mean", "Contradiction Rate ↓",  True),
        ("uncertainty_mean",        "Uncertainty ↓",         True),
    ]
    fig = make_subplots(
        rows=3, cols=3,
        subplot_titles=[
            f"{m_label} — {DATASET_DISPLAY[d]}"
            for m_label in [m[1] for m in metrics]
            for d in DATASETS
        ],
        vertical_spacing=0.12, horizontal_spacing=0.08,
    )
    lcro_mask = eval_df.get("model_display", pd.Series()).str.contains("LCRO", na=False) \
        if "model_display" in eval_df.columns else pd.Series(dtype=bool)
    lcro_df = eval_df[lcro_mask] if lcro_mask.any() else eval_df
    for r_idx, (field, label, _) in enumerate(metrics):
        for c_idx, dataset in enumerate(DATASETS):
            for model_slug in ["llama", "mistral", "qwen"]:
                mask = (
                    (lcro_df.get("model", pd.Series()) == model_slug) &
                    (lcro_df.get("dataset", pd.Series()) == dataset)
                )
                if not mask.any():
                    continue
                val = lcro_df[mask].iloc[0].get(field, 0.0)
                fig.add_trace(go.Bar(
                    name=MODEL_DISPLAY[model_slug],
                    x=[MODEL_DISPLAY[model_slug]], y=[val],
                    marker_color=MODEL_COLORS[model_slug],
                    legendgroup=model_slug,
                    showlegend=(r_idx == 0 and c_idx == 0),
                    hovertemplate=f"<b>{MODEL_DISPLAY[model_slug]}</b><br>{field}=%{{y:.4f}}<extra></extra>",
                ), row=r_idx + 1, col=c_idx + 1)
            fig.update_yaxes(title_text=label.split("—")[0].strip(), row=r_idx + 1, col=1)
    fig.update_layout(
        title=dict(text="LCRO — All Metrics by Model and Dataset", font=dict(size=16)),
        height=850, width=1200, template="plotly_white",
        barmode="group",
        font=dict(family="Arial, sans-serif", size=11),
        legend=dict(x=1.02, y=1.0, xanchor="left"),
        margin=dict(l=70, r=150, t=80, b=60),
    )
    return fig
