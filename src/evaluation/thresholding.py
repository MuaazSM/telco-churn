"""
thresholding.py — Cost‑sensitive threshold selection.

The core idea: instead of using the default 0.5 threshold, we sweep
thresholds from 0.05 to 0.95 and compute the *expected business cost*
at each one, then pick the threshold that minimises total cost.

Cost model
----------
For each customer prediction at threshold *t*:
* **True Positive (TP)**: We correctly identify a churner and intervene.
  Net impact = –retention_cost + retention_success_rate × saved_revenue.
* **False Positive (FP)**: We intervene on a non‑churner → wasted spend.
  Cost = retention_cost.
* **True Negative (TN)**: Correct non‑churn prediction → $0.
* **False Negative (FN)**: We miss a churner → lose their future revenue.
  Cost = lost_customer_value.

We compute the *average cost per customer* so the metric is comparable
across different‑sized datasets.
"""

from typing import Dict, Tuple

import numpy as np

from src.config import (
    COST_OF_CHURN,
    COST_OF_RETENTION,
    FN_COST,
    FP_COST,
    RETENTION_SUCCESS_RATE,
    THRESHOLD_MAX,
    THRESHOLD_MIN,
    THRESHOLD_STEPS,
)


def compute_cost_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fn_cost: float = FN_COST,
    fp_cost: float = FP_COST,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute expected cost at each candidate threshold.

    Parameters
    ----------
    y_true : array of {0, 1}
    y_prob : array of float
    fn_cost : float
        Dollar cost of missing a churner.
    fp_cost : float
        Dollar cost of a false alarm (unnecessary retention action).

    Returns
    -------
    thresholds : ndarray of shape (T,)
    costs : ndarray of shape (T,)
        Mean cost per customer at each threshold.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)
    thresholds = np.linspace(THRESHOLD_MIN, THRESHOLD_MAX, THRESHOLD_STEPS)
    costs = np.empty_like(thresholds)

    for i, t in enumerate(thresholds):
        y_pred = (y_prob >= t).astype(int)
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        total_cost = fp * fp_cost + fn * fn_cost
        costs[i] = total_cost / n  # average per customer

    return thresholds, costs


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fn_cost: float = FN_COST,
    fp_cost: float = FP_COST,
) -> Dict:
    """Find the threshold that minimises expected business cost.

    Returns
    -------
    dict
        Keys: optimal_threshold, min_cost, thresholds_array, costs_array,
        optimal_index.
    """
    thresholds, costs = compute_cost_curve(y_true, y_prob, fn_cost, fp_cost)
    opt_idx = int(np.argmin(costs))
    opt_t = float(thresholds[opt_idx])
    min_c = float(costs[opt_idx])

    print(f"[threshold] Optimal threshold = {opt_t:.4f}  |  min avg cost = ${min_c:.2f}/customer")
    print(f"[threshold] Cost assumptions: FN=${fn_cost:.0f}, FP=${fp_cost:.0f}")

    return {
        "optimal_threshold": opt_t,
        "min_cost_per_customer": min_c,
        "thresholds_array": thresholds,
        "costs_array": costs,
        "optimal_index": opt_idx,
    }


def sensitivity_analysis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, Dict]:
    """Run threshold optimisation under three cost scenarios.

    Scenarios
    ---------
    1. **Base case** — default FN/FP costs from config.
    2. **High recall** — FN cost 3× higher (strongly penalise missed churners).
    3. **High precision** — FP cost 3× higher (minimise wasted spend).
    """
    scenarios = {
        "base": {"fn_cost": FN_COST, "fp_cost": FP_COST},
        "high_recall": {"fn_cost": FN_COST * 3, "fp_cost": FP_COST},
        "high_precision": {"fn_cost": FN_COST, "fp_cost": FP_COST * 3},
    }
    results = {}
    for label, costs in scenarios.items():
        res = find_optimal_threshold(y_true, y_prob, **costs)
        results[label] = {
            "fn_cost": costs["fn_cost"],
            "fp_cost": costs["fp_cost"],
            "optimal_threshold": res["optimal_threshold"],
            "min_cost_per_customer": res["min_cost_per_customer"],
        }
        print(f"  Scenario '{label}': threshold={res['optimal_threshold']:.3f}")
    return results
