"""
preprocess.py — Clean, encode, and split the Telco Churn dataset.

Pipeline
--------
1. Fix *TotalCharges* (stored as string with blanks → float, impute zeros).
2. Encode the binary target *Churn* to 0 / 1.
3. One‑hot‑encode multi‑level categoricals; binary‑encode binary columns.
4. Train / validation / test split with stratification on the target.

Design decisions
----------------
* We deliberately keep *TotalCharges* rather than dropping it; although it
  correlates with tenure × MonthlyCharges it still carries signal because the
  product isn't exact (promotions, price changes).
* We do NOT scale numeric features here—tree models don't need it, and the
  logistic‑regression trainer will apply a StandardScaler inside its own
  pipeline.  This avoids data‑leakage from scaling before splitting.
"""

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    BINARY_FEATURES,
    DROP_COLS,
    MULTI_CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_SEED,
    TARGET_COL,
    TEST_SIZE,
    VALID_SIZE,
    ID_COL,
)


# ──────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy — fix types, impute blanks, encode target.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe straight from :func:`load_raw_data`.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe. *TotalCharges* is float; *Churn* is int 0/1.
    """
    df = df.copy()

    # --- TotalCharges: blank strings → NaN → 0 (tenure‑0 customers) ---
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_blanks = df["TotalCharges"].isna().sum()
    if n_blanks > 0:
        print(f"[preprocess] Imputing {n_blanks} blank TotalCharges → 0.0 (new customers with tenure=0)")
        df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # --- Target encoding ---
    df[TARGET_COL] = df[TARGET_COL].map({"Yes": 1, "No": 0}).astype(int)

    # --- SeniorCitizen is already 0/1 int, ensure that ---
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)

    print(f"[preprocess] Cleaning complete — shape {df.shape}")
    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """One‑hot / binary‑encode all categorical features.

    Binary features (Yes/No, Male/Female) → single 0/1 column.
    Multi‑level categoricals → one‑hot with ``drop_first=False`` so that
    SHAP explanations remain interpretable (each dummy has a clear meaning).

    Returns a new dataframe with *customerID* preserved for downstream
    joining but NOT included as a feature.
    """
    df = df.copy()

    # --- Binary features ---
    binary_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
    for col in BINARY_FEATURES:
        if col == "SeniorCitizen":
            continue  # already 0/1
        df[col] = df[col].map(binary_map)

    # --- Multi-categorical → one-hot ---
    df = pd.get_dummies(df, columns=MULTI_CATEGORICAL_FEATURES, drop_first=False)

    # Ensure all encoded columns are numeric
    feature_cols = [c for c in df.columns if c not in [ID_COL, TARGET_COL]]
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(float)

    print(f"[preprocess] Encoding complete — {len(feature_cols)} features")
    return df


def split_data(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Stratified train / validation / test split.

    Returns
    -------
    X_train, X_valid, X_test : pd.DataFrame
        Feature matrices (no ID, no target).
    y_train, y_valid, y_test : pd.Series
        Binary labels.
    ids_test : pd.Series
        Customer IDs for the test set (needed for the retention output).
    """
    feature_cols = [c for c in df.columns if c not in DROP_COLS + [TARGET_COL]]

    X = df[feature_cols]
    y = df[TARGET_COL]
    ids = df[ID_COL]

    # First split: train+valid vs test
    X_temp, X_test, y_temp, y_test, ids_temp, ids_test = train_test_split(
        X, y, ids,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_SEED,
    )

    # Second split: train vs valid (from the remaining portion)
    valid_frac = VALID_SIZE / (1.0 - TEST_SIZE)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_temp, y_temp,
        test_size=valid_frac,
        stratify=y_temp,
        random_state=RANDOM_SEED,
    )

    print(
        f"[preprocess] Split → train={len(X_train)}, "
        f"valid={len(X_valid)}, test={len(X_test)}  "
        f"(churn rate: train={y_train.mean():.3f}, valid={y_valid.mean():.3f}, test={y_test.mean():.3f})"
    )
    return X_train, X_valid, X_test, y_train, y_valid, y_test, ids_test
