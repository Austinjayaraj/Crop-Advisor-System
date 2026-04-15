"""
model.py
========
Random Forest training, evaluation, and persistence — dark-themed plots.
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.preprocessing import LabelEncoder

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
PLOTS_DIR  = os.path.join(os.path.dirname(__file__), "plots")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

MODEL_PATH   = os.path.join(MODELS_DIR, "random_forest_model.pkl")
ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")
SCALER_PATH  = os.path.join(MODELS_DIR, "scaler.pkl")

FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# ── Dark palette ──────────────────────────────────────────────────────────────
BG      = "#080d14"
SURFACE = "#0d1520"
BORDER  = "#1a2a3a"
ACCENT  = "#00e676"
ACCENT3 = "#69f0ae"
TEXT    = "#e2eaf4"
MUTED   = "#607d8b"
GRID    = "#152030"


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Train and return a Random Forest Classifier."""
    print(f"[MODEL] Training Random Forest (n_estimators={n_estimators})...")
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
    )
    clf.fit(X_train, y_train)
    print("[MODEL] Training complete.")
    return clf


def evaluate_model(
    clf: RandomForestClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    label_encoder: LabelEncoder,
) -> dict:
    """Evaluate the model and print a full report."""
    y_pred   = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report   = classification_report(
        y_test, y_pred,
        target_names=label_encoder.classes_,
        digits=4,
    )
    cm = confusion_matrix(y_test, y_pred)

    print("\n" + "=" * 60)
    print("MODEL EVALUATION RESULTS")
    print("=" * 60)
    print(f"Test Accuracy : {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(report)
    print("=" * 60 + "\n")

    return {"accuracy": accuracy, "report": report, "confusion_matrix": cm}


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list,
    save: bool = True,
) -> str:
    """Plot a dark-themed confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(14, 12), facecolor=BG)
    ax.set_facecolor(SURFACE)

    # Custom green colormap for dark background
    from matplotlib.colors import LinearSegmentedColormap
    dark_cmap = LinearSegmentedColormap.from_list(
        "dark_green", [SURFACE, "#003822", "#00c853", ACCENT], N=256
    )

    sns.heatmap(
        cm, annot=True, fmt="d",
        cmap=dark_cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.3,
        linecolor=BORDER,
        annot_kws={"size": 7, "color": TEXT},
        cbar_kws={"shrink": 0.75},
        ax=ax,
    )

    ax.set_xlabel("Predicted Label", fontsize=11, color=MUTED, labelpad=10)
    ax.set_ylabel("True Label", fontsize=11, color=MUTED, labelpad=10)
    ax.set_title("Confusion Matrix — Random Forest", fontsize=13,
                 fontweight="bold", color=TEXT, pad=14)
    ax.tick_params(colors=MUTED, labelsize=7.5)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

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
        path = os.path.join(PLOTS_DIR, "confusion_matrix.png")
        fig.savefig(path, dpi=150, facecolor=BG)
        print(f"[MODEL] Confusion matrix saved → {path}")
    plt.close(fig)
    return path


def plot_feature_importance(
    clf: RandomForestClassifier,
    feature_names: list,
    save: bool = True,
) -> str:
    """Plot a dark-themed horizontal bar chart of feature importances."""
    importances  = clf.feature_importances_
    indices      = np.argsort(importances)
    sorted_names = [feature_names[i] for i in indices]
    sorted_vals  = importances[indices]

    # Colour gradient: low importance = muted, high importance = accent
    norm_vals = sorted_vals / sorted_vals.max()
    colors    = [plt.cm.ScalarMappable(
                     cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
                         "gi", [MUTED, ACCENT3, ACCENT]
                     )
                 ).to_rgba(v) for v in norm_vals]

    fig, ax = plt.subplots(figsize=(9, 6), facecolor=BG)
    ax.set_facecolor(SURFACE)

    bars = ax.barh(sorted_names, sorted_vals, color=colors,
                   edgecolor=BORDER, linewidth=0.4, height=0.6)

    ax.set_xlabel("Feature Importance (Gini)", color=MUTED, fontsize=9, labelpad=8)
    ax.set_title("Feature Importance — Random Forest", fontsize=13,
                 fontweight="bold", color=TEXT, pad=12)
    ax.tick_params(colors=MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)
    ax.grid(axis="x", color=GRID, linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)

    for i, v in enumerate(sorted_vals):
        ax.text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=8, color=MUTED)

    plt.tight_layout()

    path = ""
    if save:
        path = os.path.join(PLOTS_DIR, "feature_importance.png")
        fig.savefig(path, dpi=150, facecolor=BG)
        print(f"[MODEL] Feature importance saved → {path}")
    plt.close(fig)
    return path


# ── Model Persistence ──────────────────────────────────────────────────────────

def save_model(clf, label_encoder, scaler) -> None:
    """Persist model, encoder, and scaler to disk via pickle."""
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)
    with open(ENCODER_PATH, "wb") as f:
        pickle.dump(label_encoder, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    print(f"[MODEL] Saved → {MODEL_PATH}")


def load_model() -> tuple:
    """Load pickled model, encoder, and scaler."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"No saved model at '{MODEL_PATH}'. Run main.py first."
        )
    with open(MODEL_PATH, "rb") as f:
        clf = pickle.load(f)
    with open(ENCODER_PATH, "rb") as f:
        label_encoder = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    print("[MODEL] Loaded from disk.")
    return clf, label_encoder, scaler


def predict_crop(clf, label_encoder, scaler, input_values: list) -> tuple:
    """Predict best crop and return (crop_name, probabilities_dict)."""
    arr          = np.array(input_values, dtype=float).reshape(1, -1)
    arr_scaled   = scaler.transform(arr)
    encoded_pred = clf.predict(arr_scaled)[0]
    crop_name    = label_encoder.inverse_transform([encoded_pred])[0]
    probs        = clf.predict_proba(arr_scaled)[0]
    prob_dict    = {label_encoder.classes_[i]: float(probs[i]) for i in range(len(label_encoder.classes_))}
    return crop_name, prob_dict
