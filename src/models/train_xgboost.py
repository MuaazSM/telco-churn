"""
train_xgboost.py — Train an XGBoost classifier (final model).

XGBoost is our production model.  Key choices:
* ``scale_pos_weight`` is computed from the training-set class ratio to
  handle imbalance.
* Early stopping on the validation set prevents overfitting while still
  letting us request a high ``n_estimators`` ceiling.
"""

import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import XGB_PARAMS, RANDOM_SEED


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
) -> xgb.XGBClassifier:
    """Fit an XGBoost classifier with early stopping.

    Parameters
    ----------
    X_train, X_valid : pd.DataFrame
        Feature matrices.
    y_train, y_valid : pd.Series
        Binary targets.

    Returns
    -------
    xgb.XGBClassifier
    """
    # Compute class-weight ratio for imbalance handling
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos = n_neg / n_pos

    params = {**XGB_PARAMS, "scale_pos_weight": scale_pos}

    params.pop("use_label_encoder", None)

    model = xgb.XGBClassifier(**params, early_stopping_rounds=30)
    model.fit(
        X_train, y_train,
        eval_set=[(X_valid, y_valid)],
        verbose=False,
    )

    best_iter = model.best_iteration if hasattr(model, "best_iteration") else params["n_estimators"]
    print(f"[xgb] Fitted — best iteration: {best_iter}, scale_pos_weight: {scale_pos:.2f}")
    return model


def get_xgb_feature_importance(
    model: xgb.XGBClassifier,
    feature_names: list,
) -> pd.DataFrame:
    """Extract XGBoost feature importances (gain‑based)."""
    imp = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return imp
