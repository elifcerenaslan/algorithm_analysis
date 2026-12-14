"""
Visualization script for CSE303 Algorithm Analysis Project.
Reads results/summary_results.csv and generates 300 DPI IEEE-ready figures:
  - Fig. 1: Training & Inference Time Scaling Curves (with ±1 Std error bars)
  - Fig. 2: Peak RAM (MB) & Energy Consumption (J) Scaling Curves
  - Fig. 3: F1-Score vs. Inference Energy Trade-off (100% training size)
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
SUMMARY_CSV = BASE_DIR / "results" / "summary_results.csv"
FIGURES_DIR = BASE_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# IEEE-friendly styling
plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "lines.linewidth": 1.6,
    "lines.markersize": 5,
    "figure.dpi": 300,
})

MODEL_STYLES = {
    "Logistic Regression": {"color": "#1f77b4", "marker": "o"},
    "Decision Tree": {"color": "#ff7f0e", "marker": "s"},
    "Random Forest": {"color": "#2ca02c", "marker": "^"},
    "KNN (k=5)": {"color": "#d62728", "marker": "D"},
}


def get_style(model_name: str):
    return MODEL_STYLES.get(model_name, {"color": None, "marker": "o"})


def plot_fig1_time_scaling(df: pd.DataFrame):
    """Fig. 1: Training and Inference Time Scaling Curves (±1 Std)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharex=True)

    for model_name, group in df.groupby("Model", sort=False):
        group = group.sort_values("Train_Size_Pct")
        style = get_style(model_name)

        # Training Time (s)
        axes[0].errorbar(
            group["Train_Size_Pct"],
            group["Train_Time_s_Mean"],
            yerr=group["Train_Time_s_Std"],
            label=model_name,
            capsize=3,
            **style,
        )

        # Inference Time (ms for better readability)
        axes[1].errorbar(
            group["Train_Size_Pct"],
            group["Infer_Time_s_Mean"] * 1000.0,
            yerr=group["Infer_Time_s_Std"] * 1000.0,
            label=model_name,
            capsize=3,
            **style,
        )

    axes[0].set_title("(a) Training Time Scaling")
    axes[0].set_xlabel("Training Set Size (%)")
    axes[0].set_ylabel("Training Time (s)")
    axes[0].set_xticks([20, 40, 60, 80, 100])
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].set_title("(b) Inference Latency Scaling")
    axes[1].set_xlabel("Training Set Size (%)")
    axes[1].set_ylabel("Inference Time (ms)")
    axes[1].set_xticks([20, 40, 60, 80, 100])
    axes[1].grid(True, linestyle="--", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    out_path = FIGURES_DIR / "fig1_time_scaling.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SUCCESS] Saved {out_path}")


def plot_fig2_ram_and_energy(df: pd.DataFrame):
    """Fig. 2: Peak RAM (MB) and Total Energy Consumption (J) Scaling Curves."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharex=True)

    for model_name, group in df.groupby("Model", sort=False):
        group = group.sort_values("Train_Size_Pct")
        style = get_style(model_name)

        # Peak Training RAM (MB)
        axes[0].errorbar(
            group["Train_Size_Pct"],
            group["Train_Peak_RAM_MB_Mean"],
            yerr=group["Train_Peak_RAM_MB_Std"],
            label=model_name,
            capsize=3,
            **style,
        )

        # Total Energy Consumption (Joules)
        axes[1].errorbar(
            group["Train_Size_Pct"],
            group["Total_Energy_J_Mean"],
            yerr=group["Total_Energy_J_Std"],
            label=model_name,
            capsize=3,
            **style,
        )

    axes[0].set_title("(a) Peak Memory Footprint")
    axes[0].set_xlabel("Training Set Size (%)")
    axes[0].set_ylabel("Peak RAM (MB)")
    axes[0].set_xticks([20, 40, 60, 80, 100])
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].set_title("(b) Total Energy Consumption")
    axes[1].set_xlabel("Training Set Size (%)")
    axes[1].set_ylabel("Energy (Joules)")
    axes[1].set_xticks([20, 40, 60, 80, 100])
    axes[1].grid(True, linestyle="--", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    out_path = FIGURES_DIR / "fig2_ram_energy_scaling.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SUCCESS] Saved {out_path}")


def plot_fig3_tradeoff(df: pd.DataFrame):
    """Fig. 3: F1-Score vs. Inference Energy Trade-Off (at 100% training data)."""
    df_full = df[df["Train_Size_Pct"] == 100].copy()
    fig, ax = plt.subplots(figsize=(4.5, 3.2))

    for _, row in df_full.iterrows():
        model_name = row["Model"]
        style = get_style(model_name)
        x_val = row["Infer_Energy_J_Mean"]
        y_val = row["F1_Score_Mean"]

        ax.errorbar(
            x_val,
            y_val,
            xerr=row["Infer_Energy_J_Std"],
            yerr=row["F1_Score_Std"],
            label=model_name,
            capsize=3,
            fmt=style["marker"],
            color=style["color"],
            markersize=7,
        )
        ax.annotate(
            model_name,
            (x_val, y_val),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )

    ax.set_title("F1-Score vs. Inference Energy Trade-Off (100% Data)")
    ax.set_xlabel("Inference Energy Consumption (Joules)")
    ax.set_ylabel("Weighted F1-Score")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()

    out_path = FIGURES_DIR / "fig3_f1_energy_tradeoff.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SUCCESS] Saved {out_path}")


def main():
    if not SUMMARY_CSV.exists():
        print(f"[ERROR] {SUMMARY_CSV} not found. Run benchmark_runner.py first.")
        return

    df = pd.read_csv(SUMMARY_CSV)
    print(f"[INFO] Loaded {len(df)} summary rows from {SUMMARY_CSV}")

    plot_fig1_time_scaling(df)
    plot_fig2_ram_and_energy(df)
    plot_fig3_tradeoff(df)
    print("[DONE] All IEEE 300 DPI figures generated successfully.")


if __name__ == "__main__":
    main()
