"""
plots.py — Matplotlib‑only plotting utilities for the Churn project.

Every function writes a PNG to ``outputs/plots/`` and returns the path.
Plots are rendered with ``Agg`` backend so they work in headless servers.
"""

import matplotlib
matplotlib.use("Agg")

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    roc_curve,
    precision_recall_curve,
)

from src.config import PLOT_DIR

# Global style
plt.rcParams.update({
    "figure.figsize": (8, 5),
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
})


def _save(fig: plt.Figure, name: str) -> Path:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOT_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plots] Saved → {path}")
    return path


# ──────────────────────────────────────────────
# 1. ROC curve
# ──────────────────────────────────────────────

def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label: str = "Model",
    name: str = "roc_curve",
) -> Path:
    """Plot and save a ROC curve."""
    fig, ax = plt.subplots()
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    ax.plot(fpr, tpr, lw=2, label=label)
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {label}")
    ax.legend(loc="lower right")
    return _save(fig, name)


def plot_roc_comparison(
    results: Dict[str, Tuple[np.ndarray, np.ndarray]],
    name: str = "roc_comparison",
) -> Path:
    """Overlay ROC curves for multiple models.

    Parameters
    ----------
    results : dict
        ``{model_name: (y_true, y_prob)}``.
    """
    fig, ax = plt.subplots()
    for model_name, (y_true, y_prob) in results.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ax.plot(fpr, tpr, lw=2, label=model_name)
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend(loc="lower right")
    return _save(fig, name)


# ──────────────────────────────────────────────
# 2. Precision‑Recall curve
# ──────────────────────────────────────────────

def plot_precision_recall(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label: str = "Model",
    name: str = "pr_curve",
) -> Path:
    """Plot and save a Precision‑Recall curve."""
    fig, ax = plt.subplots()
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    ax.plot(rec, prec, lw=2, label=label)
    baseline = y_true.mean()
    ax.axhline(baseline, color="gray", ls="--", lw=1, label=f"Baseline ({baseline:.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision‑Recall Curve — {label}")
    ax.legend()
    return _save(fig, name)


# ──────────────────────────────────────────────
# 3. Confusion matrix
# ──────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label: str = "Model",
    name: str = "confusion_matrix",
) -> Path:
    """Plot and save a confusion matrix heatmap."""
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["No Churn", "Churn"],
        cmap="Blues", ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {label}")
    return _save(fig, name)


# ──────────────────────────────────────────────
# 4. Calibration / reliability diagram
# ──────────────────────────────────────────────

def plot_calibration_curve(
    y_true: np.ndarray,
    y_prob_uncalibrated: np.ndarray,
    y_prob_calibrated: np.ndarray,
    name: str = "calibration_curve",
) -> Path:
    """Plot reliability diagrams for uncalibrated vs calibrated model."""
    fig, ax = plt.subplots()

    for label, probs, color in [
        ("Uncalibrated", y_prob_uncalibrated, "#d62728"),
        ("Calibrated", y_prob_calibrated, "#1f77b4"),
    ]:
        frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=10, strategy="uniform")
        ax.plot(mean_pred, frac_pos, "s-", lw=2, color=color, label=label)

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration (Reliability) Diagram")
    ax.legend(loc="lower right")
    return _save(fig, name)


# ──────────────────────────────────────────────
# 5. Cost curve for threshold selection
# ──────────────────────────────────────────────

def plot_cost_curve(
    thresholds: np.ndarray,
    costs: np.ndarray,
    optimal_idx: int,
    name: str = "cost_curve",
) -> Path:
    """Plot expected business cost as a function of decision threshold."""
    fig, ax = plt.subplots()
    ax.plot(thresholds, costs, lw=2, color="#1f77b4")
    ax.axvline(
        thresholds[optimal_idx], color="#d62728", ls="--", lw=1.5,
        label=f"Optimal threshold = {thresholds[optimal_idx]:.3f}",
    )
    ax.scatter(
        [thresholds[optimal_idx]], [costs[optimal_idx]],
        color="#d62728", zorder=5, s=80,
    )
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Expected Cost per Customer ($)")
    ax.set_title("Business‑Cost Curve for Threshold Selection")
    ax.legend()
    return _save(fig, name)


# ──────────────────────────────────────────────
# 6. Feature importance (bar chart)
# ──────────────────────────────────────────────

def plot_feature_importance(
    importances: np.ndarray,
    feature_names: List[str],
    top_n: int = 20,
    label: str = "Model",
    name: str = "feature_importance",
) -> Path:
    """Horizontal bar chart of top‑N feature importances."""
    idx = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(8, max(4, top_n * 0.35)))
    ax.barh(range(len(idx)), importances[idx], color="#1f77b4")
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([feature_names[i] for i in idx])
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} Feature Importances — {label}")
    return _save(fig, name)


# ──────────────────────────────────────────────
# 7. EDA helper plots
# ──────────────────────────────────────────────

def plot_churn_distribution(y: np.ndarray, name: str = "churn_distribution") -> Path:
    """Simple bar chart showing class balance."""
    fig, ax = plt.subplots(figsize=(5, 4))
    labels, counts = np.unique(y, return_counts=True)
    colors = ["#2ca02c", "#d62728"]
    bars = ax.bar(["No Churn", "Churn"], counts, color=colors)
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
                f"{cnt}\n({cnt / len(y) * 100:.1f}%)", ha="center", fontsize=10)
    ax.set_ylabel("Count")
    ax.set_title("Target Distribution")
    return _save(fig, name)


def plot_numeric_distributions(
    df, columns: List[str], target_col: str = "Churn", name: str = "numeric_distributions",
) -> Path:
    """Overlapping histograms for numeric columns split by churn."""
    n = len(columns)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, col in zip(axes, columns):
        for val, color, lab in [(0, "#2ca02c", "No Churn"), (1, "#d62728", "Churn")]:
            subset = df.loc[df[target_col] == val, col].dropna()
            ax.hist(subset, bins=30, alpha=0.5, color=color, label=lab, density=True)
        ax.set_title(col)
        ax.set_xlabel(col)
        ax.legend(fontsize=8)
    fig.suptitle("Numeric Feature Distributions by Churn", y=1.02)
    fig.tight_layout()
    return _save(fig, name)


def plot_categorical_churn_rate(
    df, columns: List[str], target_col: str = "Churn", name: str = "categorical_churn_rate",
) -> Path:
    """Bar chart of churn rate per category for multiple columns."""
    n = len(columns)
    cols_per_row = 3
    nrows = (n + cols_per_row - 1) // cols_per_row
    fig, axes = plt.subplots(nrows, cols_per_row, figsize=(5 * cols_per_row, 4 * nrows))
    axes = np.array(axes).flatten()
    for i, col in enumerate(columns):
        rates = df.groupby(col)[target_col].mean().sort_values(ascending=True)
        axes[i].barh(range(len(rates)), rates.values, color="#1f77b4")
        axes[i].set_yticks(range(len(rates)))
        axes[i].set_yticklabels(rates.index, fontsize=8)
        axes[i].set_xlabel("Churn Rate")
        axes[i].set_title(col, fontsize=10)
        axes[i].set_xlim(0, 1)
    # hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Churn Rate by Categorical Feature", y=1.01)
    fig.tight_layout()
    return _save(fig, name)
