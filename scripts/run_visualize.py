"""
Step 9: Generate all result figures and the interactive dashboard.

Reads evaluation logs and produces:
  results/figures/fig1_training_curves.html
  results/figures/fig2_main_results_bar.html
  results/figures/fig3_ablation_heatmaps.html
  results/figures/fig3b_ablation_bar.html
  results/figures/fig4_pareto_scatter.html
  results/figures/fig5_margin_distribution.html
  results/figures/fig6_calibration_curve.html
  results/figures/fig7_per_dataset_breakdown.html
  results/figures/lcro_dashboard.html      ← tabbed dashboard (all figures)

Usage:
    python scripts/run_visualize.py
        [--log_dir      logs/app]
        [--output_dir   results/figures]
        [--scored_dir   data/scored]
        [--skip_train]        # skip fig1 if training logs not ready
        [--skip_ablation]     # skip fig3 if ablation logs not ready
        [--skip_violin]       # skip fig5 if scored dir not ready
        [--dashboard_only]    # only regenerate the dashboard HTML
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate LCRO result figures")
    p.add_argument("--log_dir",       default="logs/app")
    p.add_argument("--output_dir",    default="results/figures")
    p.add_argument("--scored_dir",    default="data/scored")
    p.add_argument("--skip_train",    action="store_true")
    p.add_argument("--skip_ablation", action="store_true")
    p.add_argument("--skip_violin",   action="store_true")
    p.add_argument("--dashboard_only", action="store_true",
                   help="Skip individual figures, only regenerate the dashboard")
    return p.parse_args()


def _load_pairs_stats(scored_dir: str):
    """Load margin data from scored trajectories for violin plot."""
    import gzip, json
    import pandas as pd
    rows = []
    if not os.path.isdir(scored_dir):
        return pd.DataFrame()
    for model_slug in ["llama", "mistral", "qwen"]:
        for dataset in ["gsm8k", "math", "bbh"]:
            d = os.path.join(scored_dir, model_slug, dataset)
            if not os.path.isdir(d):
                continue
            for fname in sorted(os.listdir(d)):
                if not fname.endswith(".jsonl.gz"):
                    continue
                path = os.path.join(d, fname)
                with gzip.open(path, "rt") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        # Extract margin if available
                        chosen_r  = rec.get("chosen_r_logic")
                        rejected_r = rec.get("rejected_r_logic")
                        if chosen_r is not None and rejected_r is not None:
                            rows.append({
                                "model":   model_slug,
                                "dataset": dataset,
                                "margin":  chosen_r - rejected_r,
                            })
    return pd.DataFrame(rows) if rows else __import__("pandas").DataFrame()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    from src.visualization.log_reader import get_eval_results
    from src.visualization.training_plots import plot_training_curves
    from src.visualization.result_plots import (
        plot_main_results_bar,
        plot_pareto_scatter,
        plot_margin_distribution,
        plot_calibration_curve,
        plot_all_metrics_bar,
    )
    from src.visualization.ablation_plots import plot_ablation_heatmaps, plot_ablation_bar
    from src.visualization.dashboard import build_dashboard

    def p(name: str) -> str:
        return os.path.join(args.output_dir, name)

    eval_df = get_eval_results(args.log_dir)
    generated = []

    if not args.dashboard_only:
        # Figure 1 — Training Curves
        if not args.skip_train:
            try:
                out = plot_training_curves(args.log_dir, output_path=p("fig1_training_curves.html"))
                print(f"  fig1 → {out}")
                generated.append(out)
            except Exception as e:
                print(f"  [WARN] fig1 skipped: {e}")

        # Figure 2 — Main Results Bar
        try:
            out = plot_main_results_bar(eval_df, output_path=p("fig2_main_results_bar.html"))
            print(f"  fig2 → {out}")
            generated.append(out)
        except Exception as e:
            print(f"  [WARN] fig2 skipped: {e}")

        # Figure 3 — Ablation Heatmaps
        if not args.skip_ablation:
            try:
                out = plot_ablation_heatmaps(args.log_dir, output_path=p("fig3_ablation_heatmaps.html"))
                print(f"  fig3a → {out}")
                generated.append(out)
                out = plot_ablation_bar(args.log_dir, output_path=p("fig3b_ablation_bar.html"))
                print(f"  fig3b → {out}")
                generated.append(out)
            except Exception as e:
                print(f"  [WARN] fig3 skipped: {e}")

        # Figure 4 — Pareto Scatter
        try:
            out = plot_pareto_scatter(eval_df, output_path=p("fig4_pareto_scatter.html"))
            print(f"  fig4 → {out}")
            generated.append(out)
        except Exception as e:
            print(f"  [WARN] fig4 skipped: {e}")

        # Figure 5 — Margin Violin
        if not args.skip_violin:
            try:
                pairs_stats_df = _load_pairs_stats(args.scored_dir)
                out = plot_margin_distribution(
                    pairs_stats_df, output_path=p("fig5_margin_distribution.html")
                )
                print(f"  fig5 → {out}")
                generated.append(out)
            except Exception as e:
                print(f"  [WARN] fig5 skipped: {e}")

        # Figure 6 — Calibration
        try:
            out = plot_calibration_curve(args.log_dir, output_path=p("fig6_calibration_curve.html"))
            print(f"  fig6 → {out}")
            generated.append(out)
        except Exception as e:
            print(f"  [WARN] fig6 skipped: {e}")

        # Figure 7 — All Metrics Breakdown
        try:
            out = plot_all_metrics_bar(eval_df, output_path=p("fig7_per_dataset_breakdown.html"))
            print(f"  fig7 → {out}")
            generated.append(out)
        except Exception as e:
            print(f"  [WARN] fig7 skipped: {e}")

    # Dashboard
    try:
        pairs_stats_df = _load_pairs_stats(args.scored_dir) if not args.skip_violin else None
        out = build_dashboard(
            log_dir=args.log_dir,
            eval_df=eval_df,
            pairs_stats_df=pairs_stats_df,
            output_path=p("lcro_dashboard.html"),
        )
        print(f"  dashboard → {out}")
        generated.append(out)
    except Exception as e:
        print(f"  [WARN] dashboard skipped: {e}")

    print(f"\n[visualize] Done. {len(generated)} file(s) in {args.output_dir}/")


if __name__ == "__main__":
    main()
