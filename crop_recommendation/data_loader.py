"""
data_loader.py
==============
Functions for loading and preprocessing the Crop Recommendation dataset.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


def load_dataset(filepath: str) -> pd.DataFrame:
    """
    Load the crop recommendation CSV file into a DataFrame.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Raw dataframe with all columns.
    """
    df = pd.read_csv(filepath)
    print(f"[INFO] Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def inspect_dataset(df: pd.DataFrame) -> None:
    """
    Print basic information about the dataset: shape, dtypes, missing values,
    class distribution and descriptive statistics.

    Parameters
    ----------
    df : pd.DataFrame
    """
    print("\n" + "=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"Shape          : {df.shape}")
    print(f"\nColumn dtypes:\n{df.dtypes}")

    missing = df.isnull().sum()
    print(f"\nMissing values:\n{missing[missing > 0] if missing.any() else 'None — dataset is complete.'}")

    print(f"\nClass distribution (crop counts):\n{df['label'].value_counts().to_string()}")
    print(f"\nDescriptive statistics:\n{df.describe().to_string()}")
    print("=" * 60 + "\n")


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values:
      - Numeric columns → fill with median
      - Categorical columns → fill with mode

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame with no missing values.
    """
    before = df.isnull().sum().sum()
    if before == 0:
        print("[INFO] No missing values detected.")
        return df

    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)

    for col in df.select_dtypes(include=["object"]).columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].mode()[0], inplace=True)

    after = df.isnull().sum().sum()
    print(f"[INFO] Missing values handled: {before} → {after}")
    return df


def encode_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder]:
    """
    Encode the target column ('label') with a LabelEncoder.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    tuple[pd.DataFrame, LabelEncoder]
        DataFrame with encoded 'label_encoded' column and the fitted encoder.
    """
    le = LabelEncoder()
    df = df.copy()
    df["label_encoded"] = le.fit_transform(df["label"])
    print(f"[INFO] Labels encoded. Classes: {list(le.classes_)}")
    return df, le


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Split DataFrame into features (X) and target (y).

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        X (feature matrix) and y (encoded target).
    """
    feature_cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    X = df[feature_cols]
    y = df["label_encoded"]
    return X, y


def normalize_features(X_train: pd.DataFrame,
                        X_test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, MinMaxScaler]:
    """
    Apply MinMax normalization fitted on the training set only.

    Parameters
    ----------
    X_train, X_test : pd.DataFrame

    Returns
    -------
    tuple[np.ndarray, np.ndarray, MinMaxScaler]
        Scaled train array, scaled test array, and the fitted scaler.
    """
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    print("[INFO] Features normalized using MinMaxScaler.")
    return X_train_scaled, X_test_scaled, scaler
