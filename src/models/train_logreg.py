"""
train_logreg.py — Train a Logistic Regression baseline.

Logistic Regression serves as our interpretability baseline.  It uses a
scikit‑learn Pipeline that applies StandardScaler before fitting, so that
regularisation (L2 by default) operates on comparable feature scales.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import LOGREG_PARAMS


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:
    """Fit a scaled Logistic Regression and return the pipeline.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features (already one‑hot encoded).
    y_train : pd.Series
        Binary target.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Steps: StandardScaler → LogisticRegression.
    """
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(**LOGREG_PARAMS)),
    ])
    pipe.fit(X_train, y_train)

    # Report non‑zero coefficients
    coefs = pipe.named_steps["logreg"].coef_[0]
    n_nonzero = np.sum(np.abs(coefs) > 1e-6)
    print(f"[logreg] Fitted — {n_nonzero}/{len(coefs)} non‑zero coefficients")
    return pipe


def get_logreg_feature_importance(
    pipe: Pipeline, feature_names: list
) -> pd.DataFrame:
    """Extract absolute coefficient magnitudes as 'importance'.

    Coefficients are from the *scaled* space, so their magnitude reflects
    relative importance only when features have been standardised (which
    they have, via the pipeline's StandardScaler).
    """
    coefs = pipe.named_steps["logreg"].coef_[0]
    imp = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefs,
        "abs_importance": np.abs(coefs),
    }).sort_values("abs_importance", ascending=False).reset_index(drop=True)
    return imp
