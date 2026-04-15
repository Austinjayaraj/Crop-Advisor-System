"""
eda.py
======
EDA functions — all plots use a dark professional colour palette.
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.style as mplstyle
import seaborn as sns

PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── Dark palette constants ────────────────────────────────────────────────────
BG        = "#080d14"
SURFACE   = "#0d1520"
SURFACE2  = "#111e2e"
BORDER    = "#1a2a3a"
ACCENT    = "#00e676"
TEXT      = "#e2eaf4"
MUTED     = "#607d8b"
GRID      = "#152030"

# Seaborn "husl"-based palette remapped to neon greens/teals for dark mode
DARK_PALETTE = [
    "#00e676", "#29b6f6", "#ffca28", "#ef5350",
    "#ab47bc", "#26c6da", "#d4e157", "#ff7043",
    "#5c6bc0", "#26a69a", "#ec407a", "#8d6e63",
    "#78909c", "#66bb6a", "#ffa726", "#42a5f5",
    "#7e57c2", "#26c6da", "#d4e157", "#ff8a65",
    "#a1887f", "#81d4fa",
]


def _apply_dark_fig(fig, ax_list):
    """Apply dark background styling to a figure and its axes."""
    fig.patch.set_facecolor(BG)
    for ax in (ax_list if isinstance(ax_list, (list, tuple)) else [ax_list]):
        ax.set_facecolor(SURFACE)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.title.set_color(TEXT)
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)
        ax.grid(color=GRID, linewidth=0.5, alpha=0.7)


def plot_correlation_heatmap(df: pd.DataFrame, save: bool = True) -> str:
    numeric_df = df.select_dtypes(include="number")
    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(9, 7), facecolor=BG)
    ax.set_facecolor(SURFACE)

    cmap = sns.diverging_palette(145, 300, s=85, l=25, as_cmap=True)
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="YlGn",
        linewidths=0.4, linecolor=BORDER,
        annot_kws={"size": 9, "color": TEXT},
        cbar_kws={"shrink": 0.82},
        ax=ax,
    )

    ax.set_title("Feature Correlation Heatmap", fontsize=13, fontweight="bold",
                 color=TEXT, pad=14)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)

    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED, labelsize=7)
    cbar.outline.set_edgecolor(BORDER)
    cbar.ax.set_facecolor(SURFACE)

    fig.patch.set_facecolor(BG)
    plt.tight_layout()

    path = ""
    if save:
        path = os.path.join(PLOTS_DIR, "correlation_heatmap.png")
        fig.savefig(path, dpi=150, facecolor=BG)
        print(f"[EDA] Heatmap saved → {path}")
    plt.close(fig)
    return path


def plot_feature_distributions(df: pd.DataFrame, save: bool = True) -> str:
    feature_cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    n_cols = 4
    n_rows = -(-len(feature_cols) // n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows * 4), facecolor=BG)
    axes = axes.flatten()

    for i, col in enumerate(feature_cols):
        ax = axes[i]
        ax.set_facecolor(SURFACE)
        sns.histplot(df[col], kde=True, ax=ax,
                     color=DARK_PALETTE[i % len(DARK_PALETTE)],
                     alpha=0.75, edgecolor=BORDER, linewidth=0.4,
                     line_kws={"linewidth": 2})
        ax.set_title(f"Distribution — {col}", fontsize=10, fontweight="bold", color=TEXT, pad=8)
        ax.set_xlabel(col, color=MUTED, fontsize=8)
        ax.set_ylabel("Count", color=MUTED, fontsize=8)
        ax.tick_params(colors=MUTED, labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)
        ax.grid(color=GRID, linewidth=0.5, alpha=0.7)
        ax.set_facecolor(SURFACE)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distributions", fontsize=15, fontweight="bold",
                 color=TEXT, y=1.01)
    plt.tight_layout()

    path = ""
    if save:
        path = os.path.join(PLOTS_DIR, "feature_distributions.png")
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
        print(f"[EDA] Feature distributions saved → {path}")
    plt.close(fig)
    return path


def plot_pairplot(df: pd.DataFrame, save: bool = True) -> str:
    sample = df.sample(n=min(200, len(df)), random_state=42)
    pair_df = sample[["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"]]

    unique_crops = pair_df["label"].unique()
    palette = {c: DARK_PALETTE[i % len(DARK_PALETTE)] for i, c in enumerate(unique_crops)}

    with plt.rc_context({"axes.facecolor": SURFACE, "figure.facecolor": BG,
                         "axes.edgecolor": BORDER, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.labelcolor": MUTED,
                         "text.color": TEXT, "grid.color": GRID}):
        g = sns.pairplot(pair_df, hue="label", diag_kind="kde",
                         plot_kws={"alpha": 0.45, "s": 18, "linewidth": 0},
                         diag_kws={"linewidth": 1.5},
                         palette=palette, height=1.8)

    g.fig.set_facecolor(BG)
    for ax in g.axes.flatten():
        if ax:
            ax.set_facecolor(SURFACE)
            for spine in ax.spines.values():
                spine.set_edgecolor(BORDER)

    g.fig.suptitle("Pairplot of Features by Crop",
                   y=1.01, fontsize=13, fontweight="bold", color=TEXT)

    path = ""
    if save:
        path = os.path.join(PLOTS_DIR, "pairplot.png")
        g.fig.savefig(path, dpi=100, bbox_inches="tight", facecolor=BG)
        print(f"[EDA] Pairplot saved → {path}")
    plt.close(g.fig)
    return path


def plot_crop_distribution(df: pd.DataFrame, save: bool = True) -> str:
    counts = df["label"].value_counts().sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 7), facecolor=BG)
    ax.set_facecolor(SURFACE)

    colors = [DARK_PALETTE[i % len(DARK_PALETTE)] for i in range(len(counts))]
    bars = ax.barh(counts.index, counts.values, color=colors,
                   edgecolor=BORDER, linewidth=0.4, height=0.65)

    ax.set_title("Records per Crop Class", fontsize=13, fontweight="bold",
                 color=TEXT, pad=12)
    ax.set_xlabel("Count", color=MUTED, fontsize=9)
    ax.set_ylabel("")
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)
    ax.grid(axis="x", color=GRID, linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)

    for i, v in enumerate(counts.values):
        ax.text(v + 0.4, i, str(v), va="center", fontsize=7.5, color=MUTED)

    plt.tight_layout()

    path = ""
    if save:
        path = os.path.join(PLOTS_DIR, "crop_distribution.png")
        fig.savefig(path, dpi=150, facecolor=BG)
        print(f"[EDA] Crop distribution saved → {path}")
    plt.close(fig)
    return path


def run_full_eda(df: pd.DataFrame) -> dict:
    print("\n[EDA] Running full EDA (dark theme)...")
    paths = {
        "heatmap":       plot_correlation_heatmap(df),
        "distributions": plot_feature_distributions(df),
        "pairplot":      plot_pairplot(df),
        "crop_dist":     plot_crop_distribution(df),
    }
    print("[EDA] All plots generated.\n")
    return paths
