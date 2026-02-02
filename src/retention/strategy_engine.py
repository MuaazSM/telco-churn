"""
strategy_engine.py — Map churn predictions → actionable retention strategies.

The engine takes calibrated churn probabilities, SHAP‑based top reasons,
and a threshold decision, then recommends one of 6 concrete retention
actions based on which *driver* is most responsible for the risk.

Risk tiers
----------
* **Critical** (prob ≥ 0.75): highest urgency — use the most impactful
  (and costliest) retention action.
* **High** (threshold ≤ prob < 0.75): likely to churn — targeted action.
* **Medium** (0.3 ≤ prob < threshold): worth monitoring.
* **Low** (prob < 0.3): no immediate action.

Action selection
----------------
For each customer flagged by the threshold, we look at the top SHAP driver
and match it to the most relevant retention action using the
``target_drivers`` mapping in :pydata:`config.RETENTION_ACTIONS`.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    COST_OF_CHURN,
    COST_OF_RETENTION,
    RETENTION_ACTIONS,
    RETENTION_SUCCESS_RATE,
)


def assign_risk_tier(prob: float, threshold: float) -> str:
    """Map a churn probability to a human‑readable risk tier."""
    if prob >= 0.75:
        return "Critical"
    elif prob >= threshold:
        return "High"
    elif prob >= 0.30:
        return "Medium"
    else:
        return "Low"


def recommend_action(
    top_features: List[str],
    risk_tier: str,
) -> Tuple[str, str]:
    """Choose a retention action based on the customer's top SHAP drivers.

    Parameters
    ----------
    top_features : list of str
        Feature names ordered by absolute SHAP contribution (descending).
    risk_tier : str
        One of "Critical", "High", "Medium", "Low".

    Returns
    -------
    action_key, action_description : str, str
    """
    if risk_tier == "Low":
        return "none", "No action — low churn risk"

    # Score each action by how many of its target_drivers appear in top_features
    best_action = None
    best_score = -1
    for key, action in RETENTION_ACTIONS.items():
        drivers = action["target_drivers"]
        score = sum(
            1 for d in drivers
            if any(d.lower() in f.lower() for f in top_features)
        )
        if score > best_score:
            best_score = score
            best_action = key

    # Fallback: if no driver matches, use a general action based on tier
    if best_score == 0 or best_action is None:
        if risk_tier == "Critical":
            best_action = "loyalty_discount"
        elif risk_tier == "High":
            best_action = "contract_upgrade"
        else:
            best_action = "personal_account_review"

    return best_action, RETENTION_ACTIONS[best_action]["description"]


def build_retention_table(
    customer_ids: pd.Series,
    churn_probs: np.ndarray,
    threshold: float,
    shap_top_features: List[List[str]],
) -> pd.DataFrame:
    """Produce the final retention strategy table.

    Parameters
    ----------
    customer_ids : pd.Series
        Customer identifiers aligned with predictions.
    churn_probs : ndarray
        Calibrated churn probabilities.
    threshold : float
        Business‑optimal decision threshold.
    shap_top_features : list of lists
        For each customer, a list of top‑5 feature names by |SHAP|.

    Returns
    -------
    pd.DataFrame
        Columns: customer_id, churn_probability, risk_tier,
        threshold_decision, top_reasons, recommended_action,
        action_description.
    """
    records = []
    for i in range(len(customer_ids)):
        prob = float(churn_probs[i])
        tier = assign_risk_tier(prob, threshold)
        decision = "Intervene" if prob >= threshold else "Monitor"
        top_feats = shap_top_features[i] if i < len(shap_top_features) else []
        action_key, action_desc = recommend_action(top_feats, tier)
        records.append({
            "customer_id": customer_ids.iloc[i],
            "churn_probability": round(prob, 4),
            "risk_tier": tier,
            "threshold_decision": decision,
            "top_reasons": ", ".join(top_feats[:3]),
            "recommended_action": action_key,
            "action_description": action_desc,
        })

    df = pd.DataFrame(records)
    n_intervene = (df["threshold_decision"] == "Intervene").sum()
    print(f"[strategy] Built retention table: {len(df)} customers, {n_intervene} flagged for intervention")
    return df


def estimate_business_impact(
    retention_table: pd.DataFrame,
    cost_of_churn: float = COST_OF_CHURN,
    cost_of_retention: float = COST_OF_RETENTION,
    retention_success_rate: float = RETENTION_SUCCESS_RATE,
) -> Dict:
    """Simulate the ROI of the retention strategy.

    Assumptions
    -----------
    * Only customers with ``threshold_decision == "Intervene"`` receive action.
    * Among those, ``retention_success_rate`` fraction are actually saved.
    * Each saved customer preserves ``cost_of_churn`` in future revenue.
    * Each intervention costs ``cost_of_retention``.

    Returns
    -------
    dict
        Keys: n_intervened, n_expected_saved, total_retention_cost,
        total_saved_revenue, net_benefit, roi_percent.
    """
    intervened = retention_table[retention_table["threshold_decision"] == "Intervene"]
    n_intervened = len(intervened)

    # Estimate how many of the intervened are actual churners
    # (use the churn probability as an estimate)
    expected_true_churners = intervened["churn_probability"].sum()

    # Of those, we save some fraction
    n_expected_saved = expected_true_churners * retention_success_rate

    total_retention_cost = n_intervened * cost_of_retention
    total_saved_revenue = n_expected_saved * cost_of_churn
    net_benefit = total_saved_revenue - total_retention_cost
    roi = (net_benefit / total_retention_cost * 100) if total_retention_cost > 0 else 0

    impact = {
        "n_customers_total": len(retention_table),
        "n_intervened": n_intervened,
        "expected_true_churners_in_intervened": round(float(expected_true_churners), 1),
        "n_expected_saved": round(float(n_expected_saved), 1),
        "total_retention_cost": round(total_retention_cost, 2),
        "total_saved_revenue": round(float(total_saved_revenue), 2),
        "net_benefit": round(float(net_benefit), 2),
        "roi_percent": round(float(roi), 1),
    }

    print(f"\n{'=' * 55}")
    print(f"  BUSINESS IMPACT ESTIMATE")
    print(f"{'=' * 55}")
    print(f"  Customers analysed       : {impact['n_customers_total']}")
    print(f"  Flagged for intervention : {impact['n_intervened']}")
    print(f"  Expected true churners   : {impact['expected_true_churners_in_intervened']}")
    print(f"  Expected saves           : {impact['n_expected_saved']}")
    print(f"  Total retention cost     : ${impact['total_retention_cost']:,.2f}")
    print(f"  Saved revenue            : ${impact['total_saved_revenue']:,.2f}")
    print(f"  Net benefit              : ${impact['net_benefit']:,.2f}")
    print(f"  ROI                      : {impact['roi_percent']:.1f}%")
    print(f"{'=' * 55}\n")
    return impact
