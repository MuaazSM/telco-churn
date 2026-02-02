"""
calibration.py — Probability calibration for the final churn model.

Why calibrate?
--------------
Raw model outputs (``predict_proba``) are not always well‑calibrated — a
predicted 0.30 doesn't necessarily mean a 30% true chance of churn.  For a
*business decision engine* that maps probability → action, calibration is
critical: we need the number itself to be trustworthy, not just the ranking.

Methods available
-----------------
* **Platt scaling** (``method="sigmoid"``): fits a logistic curve to the
  raw probabilities.  Works well when the miscalibration is monotone (most
  tree boosting models).
* **Isotonic regression** (``method="isotonic"``): non‑parametric, more
  flexible, but needs more data to avoid overfitting.

We use **Platt scaling** as the default because XGBoost's miscalibration
is typically monotone and our validation set (~900 rows) is on the small
side for isotonic regression.
"""

from typing import Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

from src.config import RANDOM_SEED


class CalibratedModel:
    """Wrapper for a calibrated classifier.
    
    Mimics the scikit-learn CalibratedClassifierCV interface but works
    with pre-fitted models in modern sklearn versions.
    """
    
    def __init__(self, base_model, calibrator, method='sigmoid'):
        self.base_model = base_model
        self.calibrator = calibrator
        self.method = method
        
    def predict_proba(self, X):
        """Return calibrated probabilities."""
        # Get base model predictions
        base_probs = self.base_model.predict_proba(X)[:, 1].reshape(-1, 1)
        
        # Apply calibration
        if self.method == 'sigmoid':
            calibrated_probs = self.calibrator.predict_proba(base_probs)[:, 1]
        else:  # isotonic
            calibrated_probs = self.calibrator.predict(base_probs.ravel())
            
        # Return in sklearn format (both classes)
        return np.column_stack([1 - calibrated_probs, calibrated_probs])
    
    def predict(self, X):
        """Return binary predictions."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def calibrate_model(
    base_model,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    method: str = "sigmoid",
) -> CalibratedModel:
    """Calibrate *base_model* on the validation set.

    Parameters
    ----------
    base_model : estimator
        Already‑fitted classifier with ``predict_proba``.
    X_valid : array‑like
        Validation features (must NOT overlap with training data).
    y_valid : array‑like
        Validation labels.
    method : {"sigmoid", "isotonic"}
        Calibration method.

    Returns
    -------
    CalibratedModel
        A wrapper that, when called with ``predict_proba``, returns
        calibrated probabilities.
    """
    # Get predictions from the base model on validation set
    base_probs = base_model.predict_proba(X_valid)[:, 1].reshape(-1, 1)
    
    # Fit the calibrator on the predictions
    if method == "sigmoid":
        # Platt scaling: fit logistic regression on the predictions
        calibrator = LogisticRegression(random_state=RANDOM_SEED, max_iter=1000)
        calibrator.fit(base_probs, y_valid)
    elif method == "isotonic":
        # Isotonic regression
        calibrator = IsotonicRegression(out_of_bounds='clip')
        calibrator.fit(base_probs.ravel(), y_valid)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'sigmoid' or 'isotonic'.")
    
    print(f"[calibration] Calibrated with method='{method}' on {len(y_valid)} samples")
    
    return CalibratedModel(base_model, calibrator, method=method)


def compare_calibration(
    y_true: np.ndarray,
    probs_uncalibrated: np.ndarray,
    probs_calibrated: np.ndarray,
) -> Tuple[float, float]:
    """Compare Brier scores before and after calibration.

    Returns
    -------
    brier_before, brier_after : float
    """
    brier_before = brier_score_loss(y_true, probs_uncalibrated)
    brier_after = brier_score_loss(y_true, probs_calibrated)

    print(f"[calibration] Brier score BEFORE calibration: {brier_before:.5f}")
    print(f"[calibration] Brier score AFTER  calibration: {brier_after:.5f}")
    improvement = (brier_before - brier_after) / brier_before * 100
    print(f"[calibration] Improvement: {improvement:+.2f}%")
    return brier_before, brier_after
