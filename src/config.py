"""
config.py — Central configuration for the Churn Prediction & Retention Engine.

All paths, constants, cost assumptions, and hyperparameters live here so that
every other module imports from a single source of truth.
"""

from pathlib import Path
from typing import Dict, List

# ──────────────────────────────────────────────
# 1. PATHS
# ──────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
OUTPUT_DIR: Path = PROJECT_ROOT / "outputs"
MODEL_DIR: Path = OUTPUT_DIR / "models"
PLOT_DIR: Path = OUTPUT_DIR / "plots"
METRICS_DIR: Path = OUTPUT_DIR / "metrics"

RAW_DATA_FILENAME: str = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

# ──────────────────────────────────────────────
# 2. RANDOM SEED & SPLITS
# ──────────────────────────────────────────────
RANDOM_SEED: int = 42
TEST_SIZE: float = 0.15          # fraction held out as final test
VALID_SIZE: float = 0.15         # fraction of remaining used as validation
# Effective split: ~72.25% train / 12.75% valid / 15% test

# ──────────────────────────────────────────────
# 3. EXPECTED SCHEMA
# ──────────────────────────────────────────────
EXPECTED_COLUMNS: List[str] = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]

TARGET_COL: str = "Churn"
ID_COL: str = "customerID"

# Columns to drop before modelling (identifiers / raw target)
DROP_COLS: List[str] = [ID_COL]

# ──────────────────────────────────────────────
# 4. FEATURE GROUPS
# ──────────────────────────────────────────────
NUMERIC_FEATURES: List[str] = [
    "tenure", "MonthlyCharges", "TotalCharges",
]

BINARY_FEATURES: List[str] = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "PhoneService", "PaperlessBilling",
]

MULTI_CATEGORICAL_FEATURES: List[str] = [
    "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaymentMethod",
]

# ──────────────────────────────────────────────
# 5. BUSINESS COST ASSUMPTIONS  (USD)
# ──────────────────────────────────────────────
# Average monthly revenue per customer (approximate from data)
AVG_MONTHLY_REVENUE: float = 65.0

# Average customer lifetime (months) once they decide to stay
AVG_REMAINING_LIFETIME_MONTHS: float = 30.0

# Cost of losing a churning customer (lost future revenue)
COST_OF_CHURN: float = AVG_MONTHLY_REVENUE * AVG_REMAINING_LIFETIME_MONTHS  # $1,950

# Cost of a retention intervention (discount, call, offer)
COST_OF_RETENTION: float = 100.0

# Probability that a retention action actually prevents churn
RETENTION_SUCCESS_RATE: float = 0.25

# False‑negative cost: we miss a churner → lose future revenue
FN_COST: float = COST_OF_CHURN

# False‑positive cost: we intervene on a non‑churner → wasted retention spend
FP_COST: float = COST_OF_RETENTION

# True‑positive benefit: we catch a churner and retain them
TP_BENEFIT: float = COST_OF_CHURN * RETENTION_SUCCESS_RATE - COST_OF_RETENTION  # net benefit

# ──────────────────────────────────────────────
# 6. THRESHOLD SEARCH RANGE
# ──────────────────────────────────────────────
THRESHOLD_MIN: float = 0.05
THRESHOLD_MAX: float = 0.95
THRESHOLD_STEPS: int = 200

# ──────────────────────────────────────────────
# 7. MODEL HYPERPARAMETERS
# ──────────────────────────────────────────────
LOGREG_PARAMS: Dict = dict(
    C=1.0,
    max_iter=1000,
    solver="lbfgs",
    random_state=RANDOM_SEED,
)

RF_PARAMS: Dict = dict(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=20,
    class_weight="balanced",
    random_state=RANDOM_SEED,
    n_jobs=-1,
)

XGB_PARAMS: Dict = dict(
    n_estimators=500,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    eval_metric="logloss",
    use_label_encoder=False,
    random_state=RANDOM_SEED,
    n_jobs=-1,
)

# ──────────────────────────────────────────────
# 8. RETENTION STRATEGY DEFINITIONS
# ──────────────────────────────────────────────
RETENTION_ACTIONS: Dict[str, Dict] = {
    "loyalty_discount": {
        "description": "Offer 15–20% discount for 6-month lock-in",
        "cost": 120.0,
        "target_drivers": ["MonthlyCharges", "Contract_Month-to-month"],
    },
    "contract_upgrade": {
        "description": "Offer free upgrade to annual/two-year contract with perks",
        "cost": 80.0,
        "target_drivers": ["Contract_Month-to-month", "tenure"],
    },
    "tech_support_call": {
        "description": "Proactive tech support outreach and service check",
        "cost": 30.0,
        "target_drivers": ["TechSupport_No", "DeviceProtection_No", "OnlineSecurity_No"],
    },
    "service_bundle": {
        "description": "Bundle internet add-ons (security, backup) at reduced rate",
        "cost": 60.0,
        "target_drivers": ["OnlineSecurity_No", "OnlineBackup_No", "DeviceProtection_No"],
    },
    "payment_method_assist": {
        "description": "Help switch to automatic payment with one-time credit",
        "cost": 25.0,
        "target_drivers": ["PaymentMethod_Electronic check"],
    },
    "personal_account_review": {
        "description": "Senior-level personal account review and tailored plan",
        "cost": 50.0,
        "target_drivers": ["SeniorCitizen", "tenure"],
    },
}
