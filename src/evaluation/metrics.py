"""
metrics.py — Compute and report classification metrics for churn models.

Metrics reported
----------------
* **ROC‑AUC** — overall discrimination (threshold‑independent).
* **PR‑AUC (Average Precision)** — more informative than ROC‑AUC under
  class imbalance because it penalises false positives harder.
* **Brier score** — measures calibration quality (lower = better).
* **F1 / Precision / Recall** — at a given threshold.
* **Confusion matrix counts**.
"""

from typing import Any, Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    label: str = "model",
) -> Dict[str, Any]:
    """Compute a comprehensive dictionary of classification metrics.

    Parameters
    ----------
    y_true : array‑like of {0, 1}
        Ground‑truth labels.
    y_prob : array‑like of float
        Predicted probability of positive class (churn = 1).
    threshold : float
        Decision threshold to convert probabilities to labels.
    label : str
        Identifier string included in printed output.

    Returns
    -------
    dict
        Keys: roc_auc, pr_auc, brier, accuracy, precision, recall, f1,
        confusion_matrix, threshold.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    m: Dict[str, Any] = {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": threshold,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

    print(f"\n{'=' * 50}")
    print(f"  Metrics for: {label}  (threshold={threshold:.3f})")
    print(f"{'=' * 50}")
    print(f"  ROC‑AUC        : {m['roc_auc']:.4f}")
    print(f"  PR‑AUC (AP)    : {m['pr_auc']:.4f}")
    print(f"  Brier score    : {m['brier_score']:.4f}")
    print(f"  Accuracy       : {m['accuracy']:.4f}")
    print(f"  Precision      : {m['precision']:.4f}")
    print(f"  Recall         : {m['recall']:.4f}")
    print(f"  F1             : {m['f1']:.4f}")
    cm = m["confusion_matrix"]
    print(f"  Confusion matrix:")
    print(f"    TN={cm[0][0]}  FP={cm[0][1]}")
    print(f"    FN={cm[1][0]}  TP={cm[1][1]}")
    print(f"{'=' * 50}\n")
    return m


def print_classification_report(
    y_true: np.ndarray, y_pred: np.ndarray, label: str = "model"
) -> str:
    """Print and return sklearn's classification_report."""
    report = classification_report(
        y_true, y_pred, target_names=["No Churn", "Churn"]
    )
    print(f"\nClassification Report — {label}:\n{report}")
    return report
