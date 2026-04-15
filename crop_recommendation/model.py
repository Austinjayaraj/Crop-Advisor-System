"""
model.py
========
Random Forest Classifier training, evaluation, and persistence for the
Crop Recommendation System.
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

# Folders
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
PLOTS_DIR  = os.path.join(os.path.dirname(__file__), "plots")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

MODEL_PATH   = os.path.join(MODELS_DIR, "random_forest_model.pkl")
ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")
SCALER_PATH  = os.path.join(MODELS_DIR, "scaler.pkl")

# Feature columns used during training
FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
    random_state: int = 42,
) -> RandomForestClassifier:
    """
    Train a Random Forest Classifier on the provided training data.

    Parameters
    ----------
    X_train : np.ndarray  — scaled feature matrix
    y_train : np.ndarray  — encoded target labels
    n_estimators : int    — number of trees (default 100)
    random_state : int    — reproducibility seed

    Returns
    -------
    RandomForestClassifier
        Fitted classifier.
    """
    print(f"[MODEL] Training Random Forest (n_estimators={n_estimators})...")
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,            # Use all available CPU cores
        max_depth=None,       # Grow trees fully (pruned by leaf-size rules)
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
    """
    Evaluate the trained model on the test set and print a full report.

    Parameters
    ----------
    clf            : fitted RandomForestClassifier
    X_test         : scaled test feature matrix
    y_test         : encoded test labels
    label_encoder  : fitted LabelEncoder for decoding predictions

    Returns
    -------
    dict
        Contains 'accuracy', 'report', and 'confusion_matrix'.
    """
    y_pred   = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report   = classification_report(
        y_test, y_pred,
        target_names=label_encoder.classes_,
        digits=4,
    )
    cm = confusion_matrix(y_test, y_pred)

    print("\n" + "=" * 60)
    print(f"MODEL EVALUATION RESULTS")
    print("=" * 60)
    print(f"Test Accuracy : {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(report)
    print("=" * 60 + "\n")

    return {"accuracy": accuracy, "report": report, "confusion_matrix": cm}


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    save: bool = True,
) -> str:
    """
    Plot and optionally save a colour-coded confusion matrix heatmap.

    Parameters
    ----------
    cm           : confusion matrix array from sklearn
    class_names  : list of crop name strings
    save         : save to disk if True

    Returns
    -------
    str  — path to saved PNG (or empty string)
    """
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.4,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Confusion Matrix — Random Forest", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    path = ""
    if save:
        path = os.path.join(PLOTS_DIR, "confusion_matrix.png")
        fig.savefig(path, dpi=150)
        print(f"[MODEL] Confusion matrix saved → {path}")

    plt.close(fig)
    return path


def plot_feature_importance(
    clf: RandomForestClassifier,
    feature_names: list[str],
    save: bool = True,
) -> str:
    """
    Plot a horizontal bar chart of Random Forest feature importances.

    Parameters
    ----------
    clf           : fitted RandomForestClassifier
    feature_names : list of feature name strings
    save          : save to disk if True

    Returns
    -------
    str  — path to saved PNG (or empty string)
    """
    importances = clf.feature_importances_
    indices     = np.argsort(importances)[::-1]
    sorted_names  = [feature_names[i] for i in indices]
    sorted_values = importances[indices]

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = sns.color_palette("RdYlGn", len(sorted_names))[::-1]
    ax.barh(sorted_names[::-1], sorted_values[::-1], color=colors[::-1], edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Feature Importance (Gini)", fontsize=12)
    ax.set_title("Feature Importance — Random Forest", fontsize=14, fontweight="bold")

    # Annotate bars with exact values
    for i, v in enumerate(sorted_values[::-1]):
        ax.text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=9)

    plt.tight_layout()

    path = ""
    if save:
        path = os.path.join(PLOTS_DIR, "feature_importance.png")
        fig.savefig(path, dpi=150)
        print(f"[MODEL] Feature importance plot saved → {path}")

    plt.close(fig)
    return path


# ─── Model Persistence ──────────────────────────────────────────────────────

def save_model(
    clf: RandomForestClassifier,
    label_encoder: LabelEncoder,
    scaler,
) -> None:
    """
    Persist the trained model, label encoder, and scaler to disk using pickle.

    Parameters
    ----------
    clf           : trained RandomForestClassifier
    label_encoder : fitted LabelEncoder
    scaler        : fitted MinMaxScaler
    """
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)
    with open(ENCODER_PATH, "wb") as f:
        pickle.dump(label_encoder, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    print(f"[MODEL] Model saved → {MODEL_PATH}")
    print(f"[MODEL] Encoder saved → {ENCODER_PATH}")
    print(f"[MODEL] Scaler saved → {SCALER_PATH}")


def load_model() -> tuple:
    """
    Load the pickled model, encoder, and scaler from disk.

    Returns
    -------
    tuple  (RandomForestClassifier, LabelEncoder, MinMaxScaler)

    Raises
    ------
    FileNotFoundError  — if the model files do not exist yet.
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"No saved model found at '{MODEL_PATH}'. "
            "Run main.py first to train and save the model."
        )
    with open(MODEL_PATH, "rb") as f:
        clf = pickle.load(f)
    with open(ENCODER_PATH, "rb") as f:
        label_encoder = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    print("[MODEL] Model, encoder and scaler loaded from disk.")
    return clf, label_encoder, scaler


def predict_crop(
    clf: RandomForestClassifier,
    label_encoder: LabelEncoder,
    scaler,
    input_values: list[float],
) -> tuple[str, dict[str, float]]:
    """
    Predict the best crop for a given set of soil/climate inputs.

    Parameters
    ----------
    clf            : trained RandomForestClassifier
    label_encoder  : fitted LabelEncoder
    scaler         : fitted MinMaxScaler
    input_values   : [N, P, K, temperature, humidity, ph, rainfall]

    Returns
    -------
    tuple[str, dict[str, float]]
        Predicted crop name and a dict of all crop probabilities.
    """
    arr            = np.array(input_values, dtype=float).reshape(1, -1)
    arr_scaled     = scaler.transform(arr)
    encoded_pred   = clf.predict(arr_scaled)[0]
    crop_name      = label_encoder.inverse_transform([encoded_pred])[0]
    probabilities  = clf.predict_proba(arr_scaled)[0]
    prob_dict      = {
        label_encoder.classes_[i]: float(probabilities[i])
        for i in range(len(label_encoder.classes_))
    }
    return crop_name, prob_dict
