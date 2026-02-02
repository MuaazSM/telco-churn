"""
train_tree.py — Train a Random Forest classifier.

Random Forest is the "middle ground" model: more expressive than logistic
regression, but less prone to overfitting than a single deep tree.  We use
``class_weight="balanced"`` to handle the ~27% churn imbalance rather than
resampling, since this approach is simpler and generally performs just as
well on moderately imbalanced datasets.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.config import RF_PARAMS


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> RandomForestClassifier:
    """Fit a Random Forest and return the trained estimator.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Binary target.

    Returns
    -------
    RandomForestClassifier
    """
    model = RandomForestClassifier(**RF_PARAMS)
    model.fit(X_train, y_train)

    print(f"[rf] Fitted — {model.n_estimators} trees, max_depth={model.max_depth}")
    return model


def get_rf_feature_importance(
    model: RandomForestClassifier,
    feature_names: list,
) -> pd.DataFrame:
    """Extract Gini‑based feature importances."""
    imp = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return imp
