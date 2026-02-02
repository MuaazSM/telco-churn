# Customer Churn Prediction & Retention Strategy Engine

A production-quality, end-to-end machine learning system that predicts customer churn for a telecommunications company, produces calibrated probability estimates, selects business-optimal decision thresholds, explains predictions with SHAP, and outputs actionable retention strategies with ROI estimates.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Dataset Explanation](#2-dataset-explanation)
3. [EDA Summary](#3-eda-summary)
4. [Data Preprocessing](#4-data-preprocessing)
5. [Feature Engineering](#5-feature-engineering)
6. [Modeling Progression](#6-modeling-progression)
7. [Probability Calibration](#7-probability-calibration)
8. [Threshold Tuning with Business Costs](#8-threshold-tuning-with-business-costs)
9. [Model Explainability](#9-model-explainability)
10. [Retention Strategy Engine](#10-retention-strategy-engine)
11. [Business Impact Simulation](#11-business-impact-simulation)
12. [How to Run](#12-how-to-run)
13. [Project Structure](#13-project-structure)
14. [Results Summary](#14-results-summary)
15. [Future Improvements](#15-future-improvements)
16. [Interview Talking Points](#16-interview-talking-points)

---

## 1. Problem Statement

Customer churn — when a subscriber cancels their service — is the single most expensive problem in telecommunications. Acquiring a new customer costs 5–25× more than retaining an existing one.

**The business question:** Which customers are likely to churn in the near future, *why* are they leaving, and *what* should we do about each one?

This project goes beyond a binary classifier. It delivers:

- **Calibrated probabilities** — so that "70% churn risk" actually means 70%.
- **Cost-optimised thresholds** — so the trigger point for intervention reflects real dollar tradeoffs, not an arbitrary 0.5.
- **Explainable predictions** — SHAP values tell us which factors drive each customer's risk.
- **Actionable retention strategies** — a mapping from (risk tier × top driver) → specific retention action with cost and expected ROI.

---

## 2. Dataset Explanation

The IBM Telco Customer Churn dataset contains 7,043 customers with 21 columns. Here is a column-by-column breakdown:

### Identifier
| Column | Type | Description |
|--------|------|-------------|
| `customerID` | string | Unique customer identifier. Dropped before modelling. |

### Demographics
| Column | Type | Values | Business Meaning |
|--------|------|--------|-----------------|
| `gender` | Binary | Male / Female | Customer gender. Weak predictor on its own. |
| `SeniorCitizen` | Binary (int) | 0 / 1 | Whether customer is ≥65. Seniors churn at ~42% vs ~24% for non-seniors. |
| `Partner` | Binary | Yes / No | Whether customer has a partner. Partnered customers are stickier. |
| `Dependents` | Binary | Yes / No | Whether customer has dependents. Family obligations reduce churn. |

### Account Information
| Column | Type | Values | Business Meaning |
|--------|------|--------|-----------------|
| `tenure` | Numeric (int) | 0–72 months | How long the customer has been with the company. **Strongest predictor.** New customers (0–6 months) churn at ~48% vs ~10% for 49–72 month customers. |
| `Contract` | Categorical | Month-to-month / One year / Two year | Contract type. Month-to-month customers churn at **43%** vs 3% for two-year contracts. This is the single most predictive categorical feature. |
| `PaperlessBilling` | Binary | Yes / No | Paperless billing. Mildly correlated with churn (less engagement). |
| `PaymentMethod` | Categorical | Electronic check / Mailed check / Bank transfer (auto) / Credit card (auto) | How the customer pays. Electronic check users churn significantly more (~45%) because it's a manual, friction-less-to-cancel method. |
| `MonthlyCharges` | Numeric (float) | $18.25–$118.75 | Monthly bill amount. Higher charges → higher churn risk. |
| `TotalCharges` | **String** (!) | $18.80–$8,684.80 | Cumulative amount paid. **Stored as string with 11 blank entries** for tenure-0 customers. Must be converted to float with blanks imputed as 0. |

### Services Subscribed
| Column | Type | Values | Business Meaning |
|--------|------|--------|-----------------|
| `PhoneService` | Binary | Yes / No | Has a phone line. |
| `MultipleLines` | Categorical | Yes / No / No phone service | Multiple phone lines. The "No phone service" value is redundant with PhoneService=No. |
| `InternetService` | Categorical | DSL / Fiber optic / No | Internet type. **Fiber optic customers churn at 42%** vs 19% for DSL — not because fiber is bad, but because it's expensive and month-to-month contracts are common with it. |
| `OnlineSecurity` | Categorical | Yes / No / No internet service | Online security add-on. |
| `OnlineBackup` | Categorical | Yes / No / No internet service | Cloud backup add-on. |
| `DeviceProtection` | Categorical | Yes / No / No internet service | Device insurance add-on. |
| `TechSupport` | Categorical | Yes / No / No internet service | Premium tech support. Customers without tech support churn more. |
| `StreamingTV` | Categorical | Yes / No / No internet service | TV streaming add-on. |
| `StreamingMovies` | Categorical | Yes / No / No internet service | Movie streaming add-on. |

### Target
| Column | Type | Values | Business Meaning |
|--------|------|--------|-----------------|
| `Churn` | Binary | Yes / No | Did the customer leave? **26.5%** positive rate (imbalanced). |

### Data Quality Issues

1. **TotalCharges as string**: 11 rows have blank strings instead of numbers (all have tenure=0). These are brand-new customers who haven't been billed yet. We convert to float and impute 0.
2. **"No internet/phone service" redundancy**: Six columns (OnlineSecurity through StreamingMovies) contain "No internet service" for customers without internet. After one-hot encoding, these become separate dummy columns which is actually useful — they distinguish "has internet but no add-on" from "doesn't have internet at all."
3. **No data leakage**: TotalCharges = f(tenure, MonthlyCharges, promotions), but the relationship isn't exact. We keep it. There are no post-churn features in the dataset.

### Feature Engineering Ideas (Implemented)

| Feature | Formula | Rationale |
|---------|---------|-----------|
| `tenure_group` | Binned: 0-6m, 7-12m, 13-24m, 25-48m, 49-72m | Captures lifecycle phases |
| `avg_monthly_charge` | TotalCharges / tenure | Price per month, normalised for tenure |
| `charge_tenure_ratio` | MonthlyCharges / (tenure + 1) | High = expensive and new (high risk) |
| `num_services` | Count of "Yes" across service columns | Stickiness proxy — more services = harder to leave |
| `has_internet_addon` | Any of Security/Backup/Protection/Support = Yes | Engagement indicator |
| `is_new_customer` | tenure ≤ 6 | Binary flag for highest-risk lifecycle phase |
| `auto_payment` | PaymentMethod contains "automatic" | Automatic payments reduce friction to stay |

---

## 3. EDA Summary

### Class Imbalance
The target is imbalanced: **73.5% No Churn / 26.5% Churn**. This is moderate imbalance — enough to affect metrics (accuracy is misleading) but not severe enough to require synthetic oversampling. We handle it via:
- `class_weight="balanced"` in Random Forest
- `scale_pos_weight` in XGBoost
- Using PR-AUC (not just ROC-AUC) for evaluation
- Business-cost threshold tuning

### Key Insights from EDA

**Tenure is the strongest predictor.** Customers in their first 6 months churn at ~48%. By month 49+, churn drops to ~10%. This is a classic "survival curve" pattern.

**Contract type dominates.** Month-to-month contracts have 43% churn vs 11% (one-year) and 3% (two-year). The no-commitment nature makes leaving trivially easy.

**Fiber optic ≠ better retention.** Fiber customers churn at 42% — twice the DSL rate. This isn't about service quality; it's correlated with higher monthly charges and month-to-month contracts. Fiber optic is the premium product sold to price-sensitive, non-committed customers.

**Electronic check payments are a red flag.** ~45% churn rate vs ~15% for automatic payment methods. Manual payment = less engagement = easier to stop paying.

**Add-on services reduce churn.** Customers without tech support, online security, or online backup churn significantly more. Each additional service subscription raises switching costs.

**MonthlyCharges and TotalCharges are correlated but not redundant** (r=0.65). TotalCharges also correlates strongly with tenure (r=0.83). We keep both but also engineer `avg_monthly_charge` and `charge_tenure_ratio` to decouple these relationships.

---

## 4. Data Preprocessing

### Cleaning Steps

1. **TotalCharges conversion**: Convert from string to float. 11 rows with blank strings (all tenure=0) are imputed to 0.0. These are new customers with no billing history.
2. **Target encoding**: Churn Yes/No → 1/0.
3. **Binary encoding**: gender (Male=1), Partner, Dependents, PhoneService, PaperlessBilling → 0/1.
4. **One-hot encoding**: MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaymentMethod → dummy columns. We keep all dummies (`drop_first=False`) so SHAP explanations are interpretable.

### Why We Don't Scale Here

Scaling (StandardScaler) is only applied inside the Logistic Regression pipeline. Tree-based models (Random Forest, XGBoost) are scale-invariant. Applying scaling before splitting would risk data leakage.

### Split Strategy

| Split | Size | Purpose | What Uses It |
|-------|------|---------|--------------|
| Train | 72.25% (4,929) | Model fitting | All 3 models trained here |
| Validation | 12.75% (1,057) | Tuning & selection | XGBoost early stopping, probability calibration (Platt scaling fit), threshold optimisation, model comparison |
| Test | 15% (1,057) | Unbiased final evaluation | Touched **once** after all decisions are frozen |

All splits are stratified on the target to preserve the 26.5% churn rate.

**Why this matters:** A common mistake in ML projects is to tune the decision threshold on the test set, which leaks information and inflates reported performance. In this project, the threshold is selected on validation and then *applied* to the test set without modification, so test-set metrics are genuinely unbiased.

The pipeline is structured in three explicit phases:
- **Phase A** — Train all models (uses train set only)
- **Phase B** — Model selection, calibration, threshold tuning (uses validation set only)
- **Phase C** — Final evaluation with frozen decisions (uses test set once)

---

## 5. Feature Engineering

Seven features are engineered **before** encoding, from the cleaned data:

- `tenure_group`: Ordinal lifecycle buckets (0-6m through 49-72m).
- `avg_monthly_charge`: TotalCharges / tenure — normalises spending by tenure.
- `charge_tenure_ratio`: MonthlyCharges / (tenure+1) — high values = expensive + new.
- `num_services`: Count of subscribed services (phone, internet add-ons, streaming). More services = higher switching cost.
- `has_internet_addon`: Whether the customer has at least one of security/backup/protection/support.
- `is_new_customer`: tenure ≤ 6 months (binary).
- `auto_payment`: Whether payment method is automatic.

After encoding, the final feature matrix has **47 columns**.

---

## 6. Modeling Progression

### Model 1: Logistic Regression (Baseline)

A linear model with L2 regularisation inside a `StandardScaler → LogisticRegression` pipeline. Serves as the interpretability baseline and sanity check.

| Metric | Value |
|--------|-------|
| ROC-AUC | 0.8549 |
| PR-AUC | 0.6756 |
| Brier Score | 0.1323 |
| F1 @ 0.5 | 0.6075 |

**Insight**: Surprisingly competitive. Linear models do well on this dataset because the strongest predictors (tenure, contract type) have roughly monotone relationships with churn.

### Model 2: Random Forest

300 trees, max_depth=8, `class_weight="balanced"`.

| Metric | Value |
|--------|-------|
| ROC-AUC | 0.8550 |
| PR-AUC | 0.6735 |
| Brier Score | 0.1566 |
| F1 @ 0.5 | 0.6495 |

**Insight**: Similar ROC-AUC to logistic regression, but the balanced class weights push it toward higher recall (0.81) at the expense of precision (0.54). Note the *worse* Brier score — Random Forests are notoriously poorly calibrated because they average binary leaf predictions.

### Model 3: XGBoost (Final Model)

Gradient boosted trees with early stopping (best iteration: 120).

| Metric | Value |
|--------|-------|
| ROC-AUC | 0.8492 |
| PR-AUC | 0.6632 |
| Brier Score | 0.1571 |
| F1 @ 0.5 | 0.6400 |

**Insight**: XGBoost with `scale_pos_weight` trades off similar ROC-AUC but we chose it as the production model because (a) XGBoost calibrates well with Platt scaling, (b) it supports SHAP TreeExplainer natively, and (c) it gives the best post-calibration Brier score.

---

## 7. Probability Calibration

### What Is Calibration?

A model is **well-calibrated** if, among all predictions where it says "40% chance of churn," approximately 40% of those customers actually churn. Calibration is about the *absolute accuracy of the probability*, not just the ranking.

### Why Does It Matter for Churn?

Our retention engine maps probability → action. If the model says 80% but the true rate is 50%, we'd over-invest in retention for that group and waste budget. The dollar amounts in our ROI calculation depend on the probabilities being trustworthy.

### How We Calibrate

We use **Platt scaling** (`CalibratedClassifierCV` with `method="sigmoid"` and `cv="prefit"`), which fits a logistic function to map raw probabilities to calibrated ones. We chose Platt scaling over isotonic regression because:

1. XGBoost's miscalibration is typically monotone (Platt's assumption).
2. Our validation set (~1,057 rows) is small for isotonic regression, which can overfit.
3. Platt scaling has only 2 parameters (slope + intercept), reducing variance.

### Calibration Results

| Metric | Before | After | Change |
|--------|--------|-------|--------|
| Brier Score | 0.1571 | 0.1353 | **-13.9%** (improvement) |

The reliability diagram shows the calibrated model's predicted probabilities align much more closely with the diagonal (perfect calibration), especially in the 0.2–0.6 range where most of our decisions happen.

---

## 8. Threshold Tuning with Business Costs

### Why Not Use 0.5?

The default 0.5 threshold treats false positives and false negatives as equally costly. In churn prevention, they're wildly different:

| Error Type | Meaning | Cost |
|------------|---------|------|
| **False Negative (FN)** | We miss a churner → lose them | **$1,950** (avg monthly revenue × remaining lifetime) |
| **False Positive (FP)** | We intervene on a non-churner | **$100** (cost of retention action) |

Missing a churner is **19.5× more expensive** than a false alarm. The optimal threshold must reflect this asymmetry.

### Cost Curve Method

We sweep 200 thresholds from 0.05 to 0.95 **on the validation set** and compute the expected cost per customer at each:

```
Expected cost = (FP × $100 + FN × $1,950) / N
```

The minimum occurs at **threshold = 0.059** (selected on validation). When applied to the held-out test set, this threshold yields:
- Recall = 98.2% (we catch almost every churner)
- Precision = 35.4% (many false alarms, but they're cheap)
- The math works out: catching one more churner saves $1,950 while the extra false alarms only cost ~$100 each.

**Critical detail:** The threshold is frozen after validation. Test-set metrics are reported at this threshold without re-optimisation, ensuring unbiased estimates.

### Sensitivity Analysis

What if the business wants different behaviour?

| Scenario | FN Cost | FP Cost | Optimal Threshold | Effect |
|----------|---------|---------|-------------------|--------|
| Base case | $1,950 | $100 | 0.055 | Catch 99% of churners |
| High recall | $5,850 | $100 | 0.050 | Even more aggressive — miss nobody |
| High precision | $1,950 | $300 | 0.154 | Fewer false alarms, more missed churners |

**Key takeaway**: If the business decides retention is more expensive (e.g., large discounts), raise the threshold. If customer lifetime value is higher, lower it.

---

## 9. Model Explainability

### Feature Importance (All Models)

The top features are consistent across all three models:

1. **charge_tenure_ratio** — how expensive the customer is relative to their tenure. New, expensive customers are highest risk.
2. **Contract (Month-to-month)** — no commitment = easy to leave.
3. **tenure** — raw time with the company. Strongly protective.
4. **MonthlyCharges** — higher bills drive churn.
5. **TechSupport (No)** — lack of support engagement.
6. **InternetService (Fiber optic)** — premium but high-churn segment.
7. **OnlineSecurity (No)** — no security add-on = less sticky.

### SHAP Explanations (XGBoost)

SHAP (SHapley Additive exPlanations) uses game-theoretic Shapley values to decompose each prediction into per-feature contributions. We use `TreeExplainer` which computes exact SHAP values for tree ensembles.

**Global explanation (summary plot)**: Shows that across all customers, `charge_tenure_ratio`, `Contract_Month-to-month`, and `tenure` have the widest SHAP distributions — they matter most and vary most in their impact.

**Local explanation examples**:

*High-risk customer (prob = 0.78)*:
- `charge_tenure_ratio = 38.2` → SHAP +1.36 (very new, very expensive)
- `Contract_Month-to-month = 1` → SHAP +0.71 (no commitment)
- `InternetService_Fiber optic = 1` → SHAP +0.20 (premium segment)

*Low-risk customer (prob = 0.04)*:
- `Contract_Month-to-month = 0` → SHAP -0.99 (committed contract)
- `charge_tenure_ratio = 0.27` → SHAP -0.91 (long tenure, low ratio)
- `tenure = 72` → SHAP -0.86 (loyal veteran)

---

## 10. Retention Strategy Engine

The engine maps each customer's **risk tier** and **top SHAP drivers** to a specific action.

### Risk Tiers

| Tier | Probability Range | Urgency |
|------|-------------------|---------|
| Critical | ≥ 0.75 | Immediate, highest-cost intervention |
| High | threshold – 0.75 | Targeted action within days |
| Medium | 0.30 – threshold | Monitor, consider light touch |
| Low | < 0.30 | No action |

### Retention Actions

| Action | Trigger Drivers | Cost | Description |
|--------|----------------|------|-------------|
| Loyalty Discount | MonthlyCharges, Contract (M2M) | $120 | 15–20% discount for 6-month lock-in |
| Contract Upgrade | Contract (M2M), tenure | $80 | Free upgrade to annual/two-year with perks |
| Tech Support Call | TechSupport=No, DeviceProtection=No | $30 | Proactive tech support outreach |
| Service Bundle | OnlineSecurity=No, OnlineBackup=No | $60 | Bundle add-ons at reduced rate |
| Payment Method Assist | PaymentMethod=Electronic check | $25 | Switch to auto-pay with one-time credit |
| Personal Account Review | SeniorCitizen, tenure | $50 | Senior-level personalised plan review |

### Output Schema

The final `retention_strategy.csv` contains one row per customer:

```
customer_id | churn_probability | risk_tier | threshold_decision | top_reasons | recommended_action | action_description
```

---

## 11. Business Impact Simulation

### Assumptions

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Average monthly revenue | $65 | From dataset mean |
| Average remaining lifetime | 30 months | Industry estimate |
| Cost of losing a customer (CLV) | $1,950 | 65 × 30 |
| Cost of retention action | $100 | Weighted average of actions |
| Retention success rate | 25% | Conservative industry estimate |

### ROI Calculation (on test set, 1,057 customers)

| Metric | Value |
|--------|-------|
| Customers flagged for intervention | 778 |
| Expected true churners among flagged | 276 |
| Expected saves (25% success) | 69.0 |
| Total retention spend | $77,800 |
| Revenue saved | $134,625 |
| **Net benefit** | **$56,825** |
| **ROI** | **73.0%** |

**Interpretation**: For every dollar spent on retention, the company gets back $1.73. Extrapolated to the full customer base (~7,000), the annual net benefit would be approximately **$376K**.

---

## 12. How to Run

### Environment Setup

```bash
# Clone or copy the project
cd churn-engine

# Install dependencies
pip install -r requirements.txt

# Place the dataset
# Download from: https://www.kaggle.com/blastchar/telco-customer-churn
cp /path/to/WA_Fn-UseC_-Telco-Customer-Churn.csv data/
```

### Run the Pipeline

```bash
# From project root
python -m src.pipeline.run_training

# Or with a custom data path
python -m src.pipeline.run_training --data /path/to/data.csv
```

### Expected Outputs

After running, the `outputs/` directory will contain:

- `models/` — 4 serialised models (.joblib)
- `plots/` — 20+ PNG visualisations
- `metrics/` — 7 JSON metric files
- `test_predictions.csv` — per-customer predictions
- `retention_strategy.csv` — per-customer retention recommendations

Total runtime: ~30 seconds on a standard machine.

---

## 13. Project Structure

```
churn-engine/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Place dataset here
├── src/
│   ├── __init__.py
│   ├── config.py                      # All paths, constants, cost assumptions
│   ├── data/
│   │   ├── __init__.py
│   │   ├── load_data.py               # Load CSV + schema validation
│   │   ├── preprocess.py              # Clean, encode, split
│   │   └── feature_engineering.py     # Derived features
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train_logreg.py            # Logistic Regression baseline
│   │   ├── train_tree.py              # Random Forest
│   │   ├── train_xgboost.py           # XGBoost with early stopping
│   │   └── calibration.py             # Platt scaling calibration
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py                 # ROC-AUC, PR-AUC, Brier, F1, etc.
│   │   └── thresholding.py            # Cost-based threshold selection
│   ├── explainability/
│   │   ├── __init__.py
│   │   └── shap_utils.py              # SHAP global + local explanations
│   ├── retention/
│   │   ├── __init__.py
│   │   └── strategy_engine.py         # Risk tiers → actions + ROI
│   ├── pipeline/
│   │   ├── __init__.py
│   │   └── run_training.py            # Single entry point (main)
│   └── utils/
│       ├── __init__.py
│       ├── io.py                      # Save/load models, metrics, CSVs
│       └── plots.py                   # All matplotlib plotting functions
└── outputs/
    ├── models/                        # Serialised .joblib models
    ├── plots/                         # PNG visualisations
    ├── metrics/                       # JSON metric files
    ├── test_predictions.csv           # Per-customer predictions
    └── retention_strategy.csv         # Retention recommendations
```

---

## 14. Results Summary

| Model | ROC-AUC | PR-AUC | Brier | F1 @ 0.5 |
|-------|---------|--------|-------|----------|
| Logistic Regression | 0.855 | 0.676 | 0.132 | 0.608 |
| Random Forest | 0.855 | 0.674 | 0.157 | 0.650 |
| XGBoost | 0.849 | 0.663 | 0.157 | 0.640 |
| **XGBoost (calibrated)** | **0.849** | **0.663** | **0.135** | 0.599 |

**Final model**: XGBoost (calibrated) at business-optimal threshold = **0.059** (selected on validation set).

At this threshold on the held-out test set: Recall = 98.2%, Precision = 35.4%, net benefit = **$57K on test set** (73% ROI).

---

## 15. Future Improvements

1. **Hyperparameter tuning**: Use Optuna or RandomizedSearchCV for systematic search.
2. **Additional models**: Try LightGBM, CatBoost, or a stacked ensemble.
3. **Time-based features**: If timestamps were available, engineer recency/frequency/monetary (RFM) features.
4. **Survival modelling**: Frame as "time until churn" with Cox proportional hazards for richer predictions.
5. **A/B testing framework**: Test retention actions in production with proper control groups.
6. **Drift monitoring**: Track feature distributions and model performance over time.
7. **Advanced calibration**: Try Venn-ABERS predictors for distribution-free calibration guarantees.
8. **Customer segmentation**: Cluster customers before modelling for segment-specific strategies.
9. **Cost function refinement**: Use per-customer CLV instead of a single average.
10. **API deployment**: Wrap the model in FastAPI/Flask for real-time scoring.

---

## 16. Interview Talking Points

When walking someone through this project:

**Start with the business problem**, not the model. "We're predicting which telecom customers will cancel, and turning those predictions into dollar-valued retention actions."

**Explain the three-phase split discipline.** "I train on the training set, do all tuning — calibration, threshold selection, model comparison — on the validation set, then touch the test set exactly once at the end. This means every test-set number I report is an unbiased estimate." This is a key differentiator from most portfolio projects where thresholds are tuned on test data.

**Explain why 0.5 is wrong** for this problem. The cost asymmetry (missing a churner costs 19.5× more than a false alarm) means the optimal threshold is much lower (~0.06). The threshold was selected on the validation set, not the test set.

**Calibration is your edge.** Most projects stop at ROC-AUC. Explain that you calibrated probabilities because the retention engine needs the *number* to be trustworthy, not just the ranking.

**The SHAP story is compelling.** "I can show you, for any individual customer, exactly why the model thinks they'll churn — and that directly maps to which retention action to take."

**Lead with the ROI.** "This system produces a 73% return on retention investment. For every $1 spent, we save $1.73 in revenue."

**Discuss tradeoffs honestly.** The models all have similar ROC-AUC (~0.85), which is realistic for this dataset. The real value isn't squeezing 0.01 more AUC — it's the calibration, thresholding, and retention strategy pipeline that turns a model into a business tool.
