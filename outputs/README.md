# Outputs Directory

This directory is populated automatically when the pipeline runs. Contents:

## models/
Serialised trained models (`.joblib` format):
- `logistic_regression.joblib` — Baseline (StandardScaler + LogisticRegression pipeline)
- `random_forest.joblib` — Random Forest classifier
- `xgboost.joblib` — XGBoost classifier (uncalibrated)
- `xgboost_calibrated.joblib` — Final production model (Platt-scaled XGBoost)

## plots/
PNG visualisations (all generated with matplotlib):
- EDA: `churn_distribution.png`, `numeric_distributions.png`, `categorical_churn_rate.png`
- ROC curves: `roc_logreg.png`, `roc_rf.png`, `roc_xgb.png`, `roc_comparison.png`
- PR curves: `pr_logreg.png`, `pr_rf.png`, `pr_xgb.png`
- Feature importance: `feat_imp_logreg.png`, `feat_imp_rf.png`, `feat_imp_xgb.png`
- Calibration: `calibration_curve.png`
- Threshold: `cost_curve.png`, `confusion_final.png`
- SHAP: `shap_summary.png`, `shap_bar.png`, `shap_local_high_risk.png`, `shap_local_low_risk.png`

## metrics/
JSON files with evaluation metrics:
- `logreg_test_metrics.json`, `rf_test_metrics.json`, `xgb_test_metrics.json`
- `xgb_calibrated_test_metrics.json`
- `final_model_metrics.json` — Metrics at the business-optimal threshold
- `threshold_sensitivity.json` — Results under different cost scenarios
- `business_impact.json` — ROI and savings estimates

## CSV Files
- `test_predictions.csv` — Per-customer: churn_probability, predicted label, actual label
- `retention_strategy.csv` — Per-customer: risk tier, top reasons, recommended action
