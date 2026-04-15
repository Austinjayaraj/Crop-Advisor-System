"""
eda.py
======
Exploratory Data Analysis (EDA) functions for the Crop Recommendation dataset.
Generates heatmaps, distribution plots, and pairplots.
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend for file saving
import matplotlib.pyplot as plt
import seaborn as sns

# Output folder for all saved plots
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


def plot_correlation_heatmap(df: pd.DataFrame, save: bool = True) -> str:
    """
    Plot a Pearson correlation heatmap for all numeric features.

    Parameters
    ----------
    df : pd.DataFrame
    save : bool
        If True, save the figure to the plots directory.

    Returns
    -------
    str
        File path of the saved figure (or empty string if not saved).
    """
    numeric_df = df.select_dtypes(include="number")
    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout()

    path = ""
    if save:
        path = os.path.join(PLOTS_DIR, "correlation_heatmap.png")
        fig.savefig(path, dpi=150)
        print(f"[EDA] Heatmap saved → {path}")

    plt.close(fig)
    return path


def plot_feature_distributions(df: pd.DataFrame, save: bool = True) -> str:
    """
    Plot the distribution (histogram + KDE) of each numeric feature.

    Parameters
    ----------
    df : pd.DataFrame
    save : bool

    Returns
    -------
    str
        File path of the saved figure.
    """
    feature_cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    n_cols = 4
    n_rows = -(-len(feature_cols) // n_cols)   # ceiling division

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows * 4))
    axes = axes.flatten()

    colors = sns.color_palette("husl", len(feature_cols))
    for i, col in enumerate(feature_cols):
        sns.histplot(df[col], kde=True, ax=axes[i], color=colors[i], alpha=0.7)
        axes[i].set_title(f"Distribution of {col}", fontweight="bold")
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Count")

    # Hide any unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distributions", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()

    path = ""
    if save:
        path = os.path.join(PLOTS_DIR, "feature_distributions.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[EDA] Feature distributions saved → {path}")

    plt.close(fig)
    return path


def plot_pairplot(df: pd.DataFrame, save: bool = True) -> str:
    """
    Plot a pairplot of features coloured by crop label.
    Note: Uses a random sample (200 rows) to keep render time manageable.

    Parameters
    ----------
    df : pd.DataFrame
    save : bool

    Returns
    -------
    str
        File path of the saved figure.
    """
    sample = df.sample(n=min(200, len(df)), random_state=42)
    pair_df = sample[["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"]]

    g = sns.pairplot(pair_df, hue="label", diag_kind="kde",
                     plot_kws={"alpha": 0.5, "s": 20},
                     height=1.8)
    g.fig.suptitle("Pairplot of Features by Crop", y=1.01, fontsize=14, fontweight="bold")

    path = ""
    if save:
        path = os.path.join(PLOTS_DIR, "pairplot.png")
        g.fig.savefig(path, dpi=100, bbox_inches="tight")
        print(f"[EDA] Pairplot saved → {path}")

    plt.close(g.fig)
    return path


def plot_crop_distribution(df: pd.DataFrame, save: bool = True) -> str:
    """
    Bar chart of number of records per crop.

    Parameters
    ----------
    df : pd.DataFrame
    save : bool

    Returns
    -------
    str
        File path of the saved figure.
    """
    counts = df["label"].value_counts().sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = sns.color_palette("viridis", len(counts))
    counts.plot(kind="barh", ax=ax, color=colors)
    ax.set_title("Number of Records per Crop", fontsize=14, fontweight="bold")
    ax.set_xlabel("Count")
    ax.set_ylabel("Crop")
    for i, v in enumerate(counts):
        ax.text(v + 0.5, i, str(v), va="center", fontsize=8)
    plt.tight_layout()

    path = ""
    if save:
        path = os.path.join(PLOTS_DIR, "crop_distribution.png")
        fig.savefig(path, dpi=150)
        print(f"[EDA] Crop distribution saved → {path}")

    plt.close(fig)
    return path


def run_full_eda(df: pd.DataFrame) -> dict[str, str]:
    """
    Run all EDA visualisations and return a dict of {plot_name: file_path}.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    dict[str, str]
    """
    print("\n[EDA] Running full exploratory data analysis...")
    paths = {
        "heatmap":       plot_correlation_heatmap(df),
        "distributions": plot_feature_distributions(df),
        "pairplot":      plot_pairplot(df),
        "crop_dist":     plot_crop_distribution(df),
    }
    print("[EDA] All plots generated.\n")
    return paths
