"""
main.py
=======
Entry point for the Crop Recommendation System (command-line mode).

Usage:
    python crop_recommendation/main.py

What this script does:
  1. Generates (or loads) the crop dataset
  2. Runs data inspection & preprocessing
  3. Performs Exploratory Data Analysis (EDA) → saves plots to plots/
  4. Trains a Random Forest Classifier
  5. Evaluates model accuracy, prints classification report & confusion matrix
  6. Plots feature importance
  7. Saves trained model, encoder and scaler to models/
  8. Accepts user input to predict the recommended crop
"""

import os
import sys

# Ensure the project root is on sys.path so relative imports work regardless
# of where the script is invoked from.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crop_recommendation.data_loader import (
    load_dataset,
    inspect_dataset,
    handle_missing_values,
    encode_labels,
    split_features_target,
    normalize_features,
)
from crop_recommendation.eda import run_full_eda
from crop_recommendation.model import (
    FEATURE_COLS,
    train_model,
    evaluate_model,
    plot_confusion_matrix,
    plot_feature_importance,
    save_model,
    predict_crop,
)
from sklearn.model_selection import train_test_split


# ─── Configuration ──────────────────────────────────────────────────────────

DATASET_PATH  = os.path.join(os.path.dirname(__file__), "data", "Crop_recommendation.csv")
TEST_SIZE     = 0.2       # 80 % train / 20 % test
RANDOM_STATE  = 42
N_ESTIMATORS  = 100       # Number of trees in the forest


def main() -> None:

    print("\n" + "=" * 60)
    print("  CROP RECOMMENDATION SYSTEM — Random Forest Classifier")
    print("=" * 60 + "\n")

    # ── 1. Generate dataset if it doesn't exist ──────────────────────────────
    if not os.path.exists(DATASET_PATH):
        print("[SETUP] Dataset not found — generating synthetic dataset...")
        import subprocess, sys as _sys
        subprocess.run(
            [_sys.executable,
             os.path.join(os.path.dirname(__file__), "data", "generate_dataset.py")],
            check=True,
        )

    # ── 2. Load & inspect data ───────────────────────────────────────────────
    df = load_dataset(DATASET_PATH)
    inspect_dataset(df)

    # ── 3. Preprocessing ─────────────────────────────────────────────────────
    df = handle_missing_values(df)
    df, label_encoder = encode_labels(df)

    # ── 4. EDA ───────────────────────────────────────────────────────────────
    run_full_eda(df)

    # ── 5. Feature / target split ────────────────────────────────────────────
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"[SPLIT] Train: {X_train.shape}, Test: {X_test.shape}")

    # ── 6. Normalise features ────────────────────────────────────────────────
    X_train_sc, X_test_sc, scaler = normalize_features(X_train, X_test)

    # ── 7. Train model ───────────────────────────────────────────────────────
    clf = train_model(X_train_sc, y_train, n_estimators=N_ESTIMATORS)

    # ── 8. Evaluate ──────────────────────────────────────────────────────────
    results = evaluate_model(clf, X_test_sc, y_test, label_encoder)
    plot_confusion_matrix(results["confusion_matrix"], list(label_encoder.classes_))
    plot_feature_importance(clf, FEATURE_COLS)

    # ── 9. Save model ────────────────────────────────────────────────────────
    save_model(clf, label_encoder, scaler)

    # ── 10. Interactive prediction ───────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  CROP PREDICTION — Enter Soil & Climate Values")
    print("=" * 60)
    print("(Press Ctrl+C to exit at any time)\n")

    try:
        while True:
            print("Enter the following values for your field:\n")
            try:
                N          = float(input("  Nitrogen (N)          [kg/ha]: "))
                P          = float(input("  Phosphorus (P)        [kg/ha]: "))
                K          = float(input("  Potassium (K)         [kg/ha]: "))
                temperature= float(input("  Temperature           [°C]:   "))
                humidity   = float(input("  Relative Humidity     [%]:    "))
                ph         = float(input("  Soil pH               [0-14]: "))
                rainfall   = float(input("  Rainfall              [mm]:   "))
            except ValueError:
                print("\n[ERROR] Please enter valid numeric values.\n")
                continue

            crop, probabilities = predict_crop(
                clf, label_encoder, scaler,
                [N, P, K, temperature, humidity, ph, rainfall]
            )

            print(f"\n{'─' * 40}")
            print(f"  Recommended Crop  :  ** {crop.upper()} **")
            print(f"{'─' * 40}")

            # Show top-5 crop probabilities
            top5 = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)[:5]
            print("\n  Top-5 crop probabilities:")
            for rank, (c, p) in enumerate(top5, 1):
                bar = "█" * int(p * 30)
                print(f"    {rank}. {c:<15} {p * 100:6.2f}%  {bar}")

            print()
            again = input("Predict another crop? (y/n): ").strip().lower()
            if again != "y":
                break
    except KeyboardInterrupt:
        pass

    print("\n[DONE] Thank you for using the Crop Recommendation System!")


if __name__ == "__main__":
    main()
