"""
plot_results.py
---------------
Generates static Matplotlib evaluation plots from saved CSV results
and saves them to results/plots/ for the README and portfolio.

Plots created:
  1. results/plots/f1_and_mae_comparison.png
  2. results/plots/feature_importances.png
  3. results/plots/window_size_sensitivity.png
  4. results/plots/predicted_vs_actual_sample.png

Usage:
    python src/plot_results.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from src.data_prep import APPLIANCES, load_typical_watts
from src.evaluate import RESULTS_DIR

PLOTS_DIR = RESULTS_DIR / "plots"


def plot_f1_and_mae(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Plot grouped bar charts of F1-score and MAE across all models."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    f1_pivot = metrics_df.pivot(index="appliance", columns="model", values="f1")
    mae_pivot = metrics_df.pivot(index="appliance", columns="model", values="mae")

    f1_pivot.plot.bar(ax=axes[0], rot=15)
    axes[0].set_title("ON/OFF Detection F1-Score by Model")
    axes[0].set_ylabel("F1-Score (higher is better)")
    axes[0].set_ylim(0, 1.25)
    axes[0].legend(title="Model", loc="upper left", ncol=3, fontsize=8)

    mae_pivot.plot.bar(ax=axes[1], rot=15)
    axes[1].set_title("Power Prediction MAE (W) by Model")
    axes[1].set_ylabel("MAE in Watts (lower is better)")
    axes[1].legend(title="Model", loc="upper center")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importances(imp_df: pd.DataFrame, out_path: Path) -> None:
    """Plot horizontal bar charts of Random Forest feature importances."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, app in zip(axes.flatten(), APPLIANCES):
        sub = imp_df[imp_df["appliance"] == app].sort_values("importance")
        ax.barh(sub["feature"], sub["importance"], color="steelblue")
        ax.set_title(f"{app.replace('_', ' ').title()} — Feature Importances")
        ax.set_xlabel("Importance")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_window_sensitivity(win_df: pd.DataFrame, out_path: Path) -> None:
    """Plot F1-score vs rolling window size for RF and XGBoost."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, model_name in zip(axes, ["Random Forest", "XGBoost"]):
        sub = win_df[win_df["model"] == model_name]
        for app in APPLIANCES:
            app_df = sub[sub["appliance"] == app].sort_values("window_min")
            ax.plot(
                app_df["window_min"],
                app_df["f1"],
                marker="o",
                label=app.replace("_", " ").title(),
            )
        ax.set_title(f"{model_name} — F1 vs Window Size")
        ax.set_xlabel("Rolling Window Size (minutes)")
        ax.set_ylabel("F1-Score")
        ax.set_xticks(sorted(win_df["window_min"].unique()))
        ax.set_ylim(0.95, 1.005)
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_predicted_vs_actual(
    pred_df: pd.DataFrame, typical_watts: dict, out_path: Path
) -> None:
    """Plot a 24-hour test slice comparing actual vs XGBoost predicted power."""
    sample = pred_df.iloc[: 24 * 60]
    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)

    for ax, app in zip(axes, APPLIANCES):
        actual_col = f"{app}_actual"
        pred_col = f"{app}_XGBoost"
        on_w = typical_watts.get(app, 100)

        ax.plot(sample.index, sample[actual_col], label="Actual", lw=1.6, color="#1f77b4")
        ax.plot(
            sample.index,
            sample[pred_col].fillna(0) * on_w,
            label="XGBoost Predicted",
            lw=1.3,
            ls="--",
            color="#ff7f0e",
        )
        ax.set_ylabel(f"{app.replace('_', ' ').title()} (W)")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.25)

    axes[0].set_title("24-Hour Test Sample — Actual vs XGBoost Predicted Power")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M"))
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_all_plots() -> list[Path]:
    """Load saved CSVs and generate all evaluation figures."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    generated = []

    metrics_df = pd.read_csv(RESULTS_DIR / "metrics.csv")
    p1 = PLOTS_DIR / "f1_and_mae_comparison.png"
    plot_f1_and_mae(metrics_df, p1)
    generated.append(p1)

    imp_path = RESULTS_DIR / "feature_importances.csv"
    if imp_path.exists():
        imp_df = pd.read_csv(imp_path)
        p2 = PLOTS_DIR / "feature_importances.png"
        plot_feature_importances(imp_df, p2)
        generated.append(p2)

    win_path = RESULTS_DIR / "window_size_results.csv"
    if win_path.exists():
        win_df = pd.read_csv(win_path)
        p3 = PLOTS_DIR / "window_size_sensitivity.png"
        plot_window_sensitivity(win_df, p3)
        generated.append(p3)

    pred_path = RESULTS_DIR / "predictions.csv"
    if pred_path.exists():
        pred_df = pd.read_csv(
            pred_path, parse_dates=["timestamp"], index_col="timestamp"
        )
        typical_watts = load_typical_watts()
        p4 = PLOTS_DIR / "predicted_vs_actual_sample.png"
        plot_predicted_vs_actual(pred_df, typical_watts, p4)
        generated.append(p4)

    return generated


if __name__ == "__main__":
    paths = generate_all_plots()
    print("Generated plots:")
    for p in paths:
        print(f"  {p}  ({p.stat().st_size / 1024:.1f} KB)")
