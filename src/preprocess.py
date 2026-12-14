"""
Data preprocessing pipeline for CSE303 Algorithm Analysis Project.
Dataset: Adult Census Income (OpenML ID: 1590)
Output: data/processed_splits.npz (X_train, X_test, y_train, y_test)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = DATA_DIR / "processed_splits.npz"

RANDOM_STATE = 42
TEST_SIZE = 0.20


def preprocess_adult_dataset():
    """Fetches, cleans, splits, and transforms the Adult Census Income dataset."""
    print("[INFO] Fetching Adult Census Income dataset (OpenML ID: 1590)...")
    dataset = fetch_openml(data_id=1590, as_frame=True)
    X = dataset.data.copy()
    y = dataset.target.copy()

    initial_rows, initial_features = X.shape
    print(f"[INFO] Raw dataset shape: {initial_rows} rows, {initial_features} features")

    # 1. Clean missing values (replace '?' with NaN and drop incomplete rows)
    X = X.replace("?", np.nan)
    valid_mask = X.notna().all(axis=1) & y.notna()
    X = X.loc[valid_mask].reset_index(drop=True)
    y = y.loc[valid_mask].reset_index(drop=True)

    cleaned_rows = len(X)
    dropped_rows = initial_rows - cleaned_rows
    print(f"[INFO] Dropped {dropped_rows} rows with missing values. Remaining: {cleaned_rows} rows")

    # 2. Encode binary target variable (>50K -> 1, <=50K -> 0)
    y_binary = (y.astype(str).str.strip() == ">50K").astype(np.int64)
    class_counts = y_binary.value_counts().to_dict()
    print(f"[INFO] Target class distribution (0: <=50K, 1: >50K): {class_counts}")

    # 3. Deterministic stratified 80/20 train-test split BEFORE scaling/encoding
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y_binary,
        test_size=TEST_SIZE,
        stratify=y_binary,
        random_state=RANDOM_STATE,
    )

    # 4. Identify numerical and categorical columns
    num_cols = X_train_raw.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X_train_raw.select_dtypes(exclude=["number"]).columns.tolist()
    print(f"[INFO] Numerical features ({len(num_cols)}): {num_cols}")
    print(f"[INFO] Categorical features ({len(cat_cols)}): {cat_cols}")

    # 5. Fit transformers ONLY on training data to prevent data leakage
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), cat_cols),
        ]
    )

    X_train = preprocessor.fit_transform(X_train_raw).astype(np.float64)
    X_test = preprocessor.transform(X_test_raw).astype(np.float64)

    print(f"[INFO] Final processed shapes -> X_train: {X_train.shape}, X_test: {X_test.shape}")

    # 6. Save processed splits to disk
    np.savez_compressed(
        OUTPUT_PATH,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train.to_numpy(),
        y_test=y_test.to_numpy(),
    )
    print(f"[SUCCESS] Preprocessed splits saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    preprocess_adult_dataset()
