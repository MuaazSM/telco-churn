"""
shap_utils.py — SHAP‑based model explainability.

Provides both *global* explanations (which features matter most across all
customers) and *local* explanations (why did the model predict *this*
specific customer as high‑risk).

We use ``shap.TreeExplainer`` for the XGBoost model because it's exact
and fast for tree ensembles.
"""

from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import PLOT_DIR


def compute_shap_values(
    model,
    X: pd.DataFrame,
) -> Tuple[shap.Explanation, shap.TreeExplainer]:
    """Compute SHAP values for a tree‑based model.

    Parameters
    ----------
    model : xgb.XGBClassifier or similar tree model
        Must be a tree‑based estimator (not a Pipeline with a scaler).
    X : pd.DataFrame
        Feature matrix to explain.

    Returns
    -------
    shap_values : shap.Explanation
    explainer : shap.TreeExplainer
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)

    print(f"[shap] Computed SHAP values for {X.shape[0]} samples × {X.shape[1]} features")
    return shap_values, explainer


def plot_shap_summary(
    shap_values: shap.Explanation,
    X: pd.DataFrame,
    name: str = "shap_summary",
    max_display: int = 20,
) -> Path:
    """Create and save a SHAP beeswarm summary plot."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOT_DIR / f"{name}.png"

    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(shap_values, X, max_display=max_display, show=False)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"[shap] Summary plot saved → {path}")
    return path


def plot_shap_bar(
    shap_values: shap.Explanation,
    name: str = "shap_bar",
    max_display: int = 20,
) -> Path:
    """Create and save a SHAP bar plot (mean |SHAP|)."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOT_DIR / f"{name}.png"

    fig, ax = plt.subplots(figsize=(10, 8))
    shap.plots.bar(shap_values, max_display=max_display, show=False)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"[shap] Bar plot saved → {path}")
    return path


def get_top_shap_features_for_customer(
    shap_values: shap.Explanation,
    X: pd.DataFrame,
    customer_idx: int,
    top_n: int = 5,
) -> pd.DataFrame:
    """Return the top‑N features driving a single customer's prediction.

    Parameters
    ----------
    shap_values : shap.Explanation
    X : pd.DataFrame
    customer_idx : int
        Row index within X / shap_values.
    top_n : int
        Number of features to return.

    Returns
    -------
    pd.DataFrame
        Columns: feature, feature_value, shap_value.
    """
    vals = shap_values.values[customer_idx]
    features = X.columns.tolist()
    feature_vals = X.iloc[customer_idx].values

    order = np.argsort(np.abs(vals))[::-1][:top_n]
    return pd.DataFrame({
        "feature": [features[i] for i in order],
        "feature_value": [feature_vals[i] for i in order],
        "shap_value": [vals[i] for i in order],
    })


def plot_local_explanation(
    shap_values: shap.Explanation,
    customer_idx: int,
    name: str = "shap_local",
) -> Path:
    """Waterfall plot for a single customer."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOT_DIR / f"{name}.png"

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.plots.waterfall(shap_values[customer_idx], show=False)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"[shap] Local explanation plot saved → {path}")
    return path
