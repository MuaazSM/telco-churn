"""
feature_engineering.py — Derive new features from the cleaned Telco dataset.

Every engineered feature has a clear business rationale documented in its
docstring section below.  The module is intentionally conservative: we only
add features that are *not* leaky and that help models capture non‑linear
relationships that raw columns miss.

Engineered features
-------------------
* **tenure_group** — bins tenure into lifecycle stages (new → loyal).
* **avg_monthly_charge** — TotalCharges / tenure; captures price‑per‑month
  independent of how long the customer has stayed.
* **charge_tenure_ratio** — MonthlyCharges / (tenure+1); high values flag
  customers paying a lot relative to how new they are.
* **num_services** — count of add‑on services subscribed; a proxy for
  "stickiness".
* **has_internet_addon** — whether the customer has at least one internet
  add‑on (security, backup, device protection, tech support).
* **is_new_customer** — tenure ≤ 6 months (high‑risk lifecycle phase).
* **auto_payment** — whether payment method is automatic (bank / credit card).
"""

import pandas as pd
import numpy as np


# Internet add‑on source columns (before encoding)
_INTERNET_ADDONS_RAW = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
]

# Streaming columns
_STREAMING_RAW = ["StreamingTV", "StreamingMovies"]

# All service columns whose value "Yes" counts toward the stickiness score
_SERVICE_COLS_RAW = _INTERNET_ADDONS_RAW + _STREAMING_RAW + ["PhoneService", "MultipleLines"]


def engineer_features_pre_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features *before* one‑hot encoding.

    This function expects the **cleaned** dataframe (TotalCharges is float,
    Churn is 0/1) but with categorical columns still in their original
    string form.

    Parameters
    ----------
    df : pd.DataFrame
        Output of :func:`preprocess.clean_dataframe`.

    Returns
    -------
    pd.DataFrame
        Same dataframe with additional columns appended.
    """
    df = df.copy()

    # 1. tenure_group (ordinal bucket)
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6m", "7-12m", "13-24m", "25-48m", "49-72m"],
    ).astype(str)

    # 2. Average monthly charge (guards against tenure = 0)
    df["avg_monthly_charge"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / df["tenure"],
        df["MonthlyCharges"],
    )

    # 3. Charge‑to‑tenure ratio (how expensive relative to how new)
    df["charge_tenure_ratio"] = df["MonthlyCharges"] / (df["tenure"] + 1)

    # 4. Number of services subscribed
    df["num_services"] = _count_services(df)

    # 5. Has any internet add‑on
    df["has_internet_addon"] = (
        df[_INTERNET_ADDONS_RAW].isin(["Yes"]).any(axis=1).astype(int)
    )

    # 6. Is new customer (tenure ≤ 6 months)
    df["is_new_customer"] = (df["tenure"] <= 6).astype(int)

    # 7. Automatic payment method
    df["auto_payment"] = df["PaymentMethod"].apply(
        lambda x: 1 if "automatic" in str(x).lower() else 0
    )

    print(f"[feature_eng] Added 7 engineered features → shape {df.shape}")
    return df


def _count_services(df: pd.DataFrame) -> pd.Series:
    """Count how many services a customer subscribes to."""
    count = pd.Series(0, index=df.index)
    for col in _SERVICE_COLS_RAW:
        if col in df.columns:
            count += (df[col] == "Yes").astype(int)
    return count
