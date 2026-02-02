"""
run_training.py — End‑to‑end pipeline for the Customer Churn Prediction
& Retention Strategy Engine.

Run from the project root:

    python -m src.pipeline.run_training

Or:

    python src/pipeline/run_training.py --data path/to/data.csv

Steps
-----
1.  Load & validate raw data
2.  EDA plots
3.  Clean data
4.  Engineer features
5.  Encode categoricals
6.  Train/valid/test split
7.  Train Logistic Regression baseline
8.  Train Random Forest
9.  Train XGBoost (with early stopping)
10. Calibrate XGBoost
11. Evaluate all models
12. Business‑cost threshold selection
13. SHAP explanations (global + local)
14. Retention strategy table
15. Business impact estimate
16. Save everything to outputs/
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# ── make project root importable ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DATA_DIR,
    MODEL_DIR,
    METRICS_DIR,
    OUTPUT_DIR,
    PLOT_DIR,
    RAW_DATA_FILENAME,
    RANDOM_SEED,
    TARGET_COL,
    NUMERIC_FEATURES,
    MULTI_CATEGORICAL_FEATURES,
    BINARY_FEATURES,
)
from src.data.load_data import load_raw_data
from src.data.preprocess import clean_dataframe, encode_features, split_data
from src.data.feature_engineering import engineer_features_pre_encoding
from src.models.train_logreg import train_logistic_regression, get_logreg_feature_importance
from src.models.train_tree import train_random_forest, get_rf_feature_importance
from src.models.train_xgboost import train_xgboost, get_xgb_feature_importance
from src.models.calibration import calibrate_model, compare_calibration
from src.evaluation.metrics import compute_metrics
from src.evaluation.thresholding import find_optimal_threshold, sensitivity_analysis
from src.explainability.shap_utils import (
    compute_shap_values,
    get_top_shap_features_for_customer,
    plot_shap_summary,
    plot_shap_bar,
    plot_local_explanation,
)
from src.retention.strategy_engine import (
    build_retention_table,
    estimate_business_impact,
)
from src.utils.io import save_model, save_metrics, save_dataframe
from src.utils.plots import (
    plot_roc_curve,
    plot_roc_comparison,
    plot_precision_recall,
    plot_confusion_matrix,
    plot_calibration_curve,
    plot_cost_curve,
    plot_feature_importance,
    plot_churn_distribution,
    plot_numeric_distributions,
    plot_categorical_churn_rate,
)


warnings.filterwarnings("ignore", category=FutureWarning)
np.random.seed(RANDOM_SEED)


def main(data_path: Path) -> None:
    """Run the complete churn prediction pipeline."""

    print("\n" + "=" * 70)
    print("  CUSTOMER CHURN PREDICTION & RETENTION STRATEGY ENGINE")
    print("=" * 70)

    # Ensure output directories exist
    for d in [OUTPUT_DIR, MODEL_DIR, PLOT_DIR, METRICS_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # ──────────────────────────────────────────
    # STEP 1: Load data
    # ──────────────────────────────────────────
    print("\n▸ STEP 1: Loading data...")
    df_raw = load_raw_data(data_path)

    # ──────────────────────────────────────────
    # STEP 2: EDA plots (on raw data)
    # ──────────────────────────────────────────
    print("\n▸ STEP 2: Generating EDA plots...")
    # We need Churn as 0/1 for some EDA — make a temp copy
    df_eda = df_raw.copy()
    df_eda["Churn_binary"] = df_eda[TARGET_COL].map({"Yes": 1, "No": 0})
    plot_churn_distribution(df_eda["Churn_binary"].values)
    plot_numeric_distributions(
        df_eda.assign(TotalCharges=pd.to_numeric(df_eda["TotalCharges"], errors="coerce")),
        columns=NUMERIC_FEATURES,
        target_col="Churn_binary",
    )
    categorical_for_eda = [c for c in MULTI_CATEGORICAL_FEATURES + BINARY_FEATURES
                           if c in df_eda.columns and c != "SeniorCitizen"]
    plot_categorical_churn_rate(
        df_eda, columns=categorical_for_eda, target_col="Churn_binary",
    )

    # ──────────────────────────────────────────
    # STEP 3: Clean data
    # ──────────────────────────────────────────
    print("\n▸ STEP 3: Cleaning data...")
    df_clean = clean_dataframe(df_raw)

    # ──────────────────────────────────────────
    # STEP 4: Feature engineering
    # ──────────────────────────────────────────
    print("\n▸ STEP 4: Engineering features...")
    df_feat = engineer_features_pre_encoding(df_clean)

    # ──────────────────────────────────────────
    # STEP 5: Encode categoricals
    # ──────────────────────────────────────────
    print("\n▸ STEP 5: Encoding features...")
    df_encoded = encode_features(df_feat)

    # ──────────────────────────────────────────
    # STEP 6: Split data
    # ──────────────────────────────────────────
    print("\n▸ STEP 6: Splitting data...")
    X_train, X_valid, X_test, y_train, y_valid, y_test, ids_test = split_data(df_encoded)
    feature_names = X_train.columns.tolist()

    # ══════════════════════════════════════════
    # PHASE A: TRAIN all models (use X_train / y_train only)
    # ══════════════════════════════════════════

    # ──────────────────────────────────────────
    # STEP 7: Train Logistic Regression
    # ──────────────────────────────────────────
    print("\n▸ STEP 7: Training Logistic Regression baseline...")
    logreg_pipe = train_logistic_regression(X_train, y_train)
    save_model(logreg_pipe, "logistic_regression")

    logreg_imp = get_logreg_feature_importance(logreg_pipe, feature_names)
    plot_feature_importance(
        logreg_imp["abs_importance"].values, logreg_imp["feature"].tolist(),
        label="Logistic Regression", name="feat_imp_logreg",
    )

    # ──────────────────────────────────────────
    # STEP 8: Train Random Forest
    # ──────────────────────────────────────────
    print("\n▸ STEP 8: Training Random Forest...")
    rf_model = train_random_forest(X_train, y_train)
    save_model(rf_model, "random_forest")

    rf_imp = get_rf_feature_importance(rf_model, feature_names)
    plot_feature_importance(
        rf_imp["importance"].values, rf_imp["feature"].tolist(),
        label="Random Forest", name="feat_imp_rf",
    )

    # ──────────────────────────────────────────
    # STEP 9: Train XGBoost (early stopping on validation)
    # ──────────────────────────────────────────
    print("\n▸ STEP 9: Training XGBoost (early stopping on validation set)...")
    xgb_model = train_xgboost(X_train, y_train, X_valid, y_valid)
    save_model(xgb_model, "xgboost")

    xgb_imp = get_xgb_feature_importance(xgb_model, feature_names)
    plot_feature_importance(
        xgb_imp["importance"].values, xgb_imp["feature"].tolist(),
        label="XGBoost", name="feat_imp_xgb",
    )

    # ══════════════════════════════════════════
    # PHASE B: MODEL SELECTION on VALIDATION set
    #
    # Everything here — calibration, threshold tuning, model
    # comparison — uses X_valid / y_valid so that the test set
    # remains completely untouched for final reporting.
    # ══════════════════════════════════════════

    print("\n" + "─" * 60)
    print("  PHASE B: Model selection & tuning (on VALIDATION set)")
    print("─" * 60)

    # ── Validation-set predictions for all models ──
    logreg_probs_val = logreg_pipe.predict_proba(X_valid)[:, 1]
    rf_probs_val = rf_model.predict_proba(X_valid)[:, 1]
    xgb_probs_val = xgb_model.predict_proba(X_valid)[:, 1]

    print("\n▸ STEP 10: Comparing models on validation set...")
    logreg_val_metrics = compute_metrics(y_valid, logreg_probs_val, label="Logistic Regression (valid)")
    save_metrics(logreg_val_metrics, "logreg_valid_metrics")

    rf_val_metrics = compute_metrics(y_valid, rf_probs_val, label="Random Forest (valid)")
    save_metrics(rf_val_metrics, "rf_valid_metrics")

    xgb_val_metrics = compute_metrics(y_valid, xgb_probs_val, label="XGBoost (valid)")
    save_metrics(xgb_val_metrics, "xgb_valid_metrics")

    # Validation-set ROC comparison (for model selection visibility)
    plot_roc_comparison({
        "Logistic Regression": (y_valid, logreg_probs_val),
        "Random Forest": (y_valid, rf_probs_val),
        "XGBoost": (y_valid, xgb_probs_val),
    }, name="roc_comparison_valid")

    # ── STEP 11: Calibrate XGBoost on validation set ──
    # NOTE: CalibratedClassifierCV(cv="prefit") fits the calibration
    # mapping on the validation set.  This means validation Brier
    # scores are in-sample for calibration — we report them for
    # comparison purposes but the unbiased Brier comes from the
    # test set later.
    print("\n▸ STEP 11: Calibrating XGBoost probabilities (fit on validation)...")
    calibrated_model = calibrate_model(xgb_model, X_valid, y_valid, method="sigmoid")
    save_model(calibrated_model, "xgboost_calibrated")

    cal_probs_val = calibrated_model.predict_proba(X_valid)[:, 1]
    brier_before_val, brier_after_val = compare_calibration(
        y_valid, xgb_probs_val, cal_probs_val,
    )
    plot_calibration_curve(
        y_valid, xgb_probs_val, cal_probs_val,
        name="calibration_curve_valid",
    )

    # ── STEP 12: Threshold selection on VALIDATION set ──
    print("\n▸ STEP 12: Finding optimal business threshold (on validation set)...")
    threshold_result = find_optimal_threshold(y_valid, cal_probs_val)
    optimal_threshold = threshold_result["optimal_threshold"]
    plot_cost_curve(
        threshold_result["thresholds_array"],
        threshold_result["costs_array"],
        threshold_result["optimal_index"],
        name="cost_curve_valid",
    )

    # Sensitivity analysis on validation
    print("\n  Sensitivity analysis across cost scenarios (validation):")
    scenario_results = sensitivity_analysis(y_valid, cal_probs_val)
    save_metrics(scenario_results, "threshold_sensitivity")

    # ══════════════════════════════════════════
    # PHASE C: FINAL EVALUATION on held-out TEST set
    #
    # The threshold and calibration are now frozen.  We evaluate
    # once on test to get unbiased performance estimates.
    # ══════════════════════════════════════════

    print("\n" + "─" * 60)
    print("  PHASE C: Final evaluation (on held-out TEST set)")
    print("─" * 60)

    # ── Test-set predictions ──
    logreg_probs_test = logreg_pipe.predict_proba(X_test)[:, 1]
    rf_probs_test = rf_model.predict_proba(X_test)[:, 1]
    xgb_probs_test = xgb_model.predict_proba(X_test)[:, 1]
    cal_probs_test = calibrated_model.predict_proba(X_test)[:, 1]

    # Report per-model test metrics at default threshold for comparison
    print("\n▸ STEP 13: Test-set evaluation (all models @ threshold=0.5)...")
    logreg_test_metrics = compute_metrics(y_test, logreg_probs_test, label="Logistic Regression (TEST)")
    save_metrics(logreg_test_metrics, "logreg_test_metrics")

    rf_test_metrics = compute_metrics(y_test, rf_probs_test, label="Random Forest (TEST)")
    save_metrics(rf_test_metrics, "rf_test_metrics")

    xgb_test_metrics = compute_metrics(y_test, xgb_probs_test, label="XGBoost uncalibrated (TEST)")
    save_metrics(xgb_test_metrics, "xgb_test_metrics")

    cal_test_metrics = compute_metrics(y_test, cal_probs_test, label="XGBoost calibrated (TEST)")
    save_metrics(cal_test_metrics, "xgb_calibrated_test_metrics")

    # Test-set calibration evaluation (unbiased — calibration was fit on valid)
    brier_before_test, brier_after_test = compare_calibration(
        y_test, xgb_probs_test, cal_probs_test,
    )
    cal_test_metrics["brier_before_calibration"] = brier_before_test
    cal_test_metrics["brier_after_calibration"] = brier_after_test
    save_metrics(cal_test_metrics, "xgb_calibrated_test_metrics")
    plot_calibration_curve(y_test, xgb_probs_test, cal_probs_test, name="calibration_curve_test")

    # Test-set ROC / PR curves
    plot_roc_curve(y_test, logreg_probs_test, label="Logistic Regression", name="roc_logreg")
    plot_precision_recall(y_test, logreg_probs_test, label="Logistic Regression", name="pr_logreg")
    plot_roc_curve(y_test, rf_probs_test, label="Random Forest", name="roc_rf")
    plot_precision_recall(y_test, rf_probs_test, label="Random Forest", name="pr_rf")
    plot_roc_curve(y_test, xgb_probs_test, label="XGBoost", name="roc_xgb")
    plot_precision_recall(y_test, xgb_probs_test, label="XGBoost", name="pr_xgb")
    plot_roc_comparison({
        "Logistic Regression": (y_test, logreg_probs_test),
        "Random Forest": (y_test, rf_probs_test),
        "XGBoost (calibrated)": (y_test, cal_probs_test),
    }, name="roc_comparison_test")

    # ── Apply frozen threshold to test set ──
    print(f"\n▸ STEP 14: Final metrics @ business threshold={optimal_threshold:.4f} (TEST)...")
    final_metrics = compute_metrics(
        y_test, cal_probs_test,
        threshold=optimal_threshold,
        label=f"FINAL — XGBoost Calibrated @ t={optimal_threshold:.3f} (TEST)",
    )
    save_metrics(final_metrics, "final_model_metrics")
    plot_confusion_matrix(
        y_test, (cal_probs_test >= optimal_threshold).astype(int),
        label="Final Model (test)", name="confusion_final",
    )

    # ──────────────────────────────────────────
    # STEP 15: SHAP explanations (on test set)
    # ──────────────────────────────────────────
    print("\n▸ STEP 15: Computing SHAP explanations...")
    shap_values, explainer = compute_shap_values(xgb_model, X_test)
    plot_shap_summary(shap_values, X_test)
    plot_shap_bar(shap_values)

    # Local explanations for a high-risk and low-risk customer
    high_risk_idx = int(np.argmax(cal_probs_test))
    low_risk_idx = int(np.argmin(cal_probs_test))
    plot_local_explanation(shap_values, high_risk_idx, name="shap_local_high_risk")
    plot_local_explanation(shap_values, low_risk_idx, name="shap_local_low_risk")

    print(f"\n  Example: High-risk customer (idx={high_risk_idx}, prob={cal_probs_test[high_risk_idx]:.3f}):")
    top_feats_high = get_top_shap_features_for_customer(shap_values, X_test, high_risk_idx)
    print(top_feats_high.to_string(index=False))

    print(f"\n  Example: Low-risk customer (idx={low_risk_idx}, prob={cal_probs_test[low_risk_idx]:.3f}):")
    top_feats_low = get_top_shap_features_for_customer(shap_values, X_test, low_risk_idx)
    print(top_feats_low.to_string(index=False))

    # ──────────────────────────────────────────
    # STEP 16: Build retention strategy table
    # ──────────────────────────────────────────
    print("\n▸ STEP 16: Building retention strategy table...")
    all_top_features = []
    for i in range(len(X_test)):
        top_df = get_top_shap_features_for_customer(shap_values, X_test, i, top_n=5)
        all_top_features.append(top_df["feature"].tolist())

    retention_table = build_retention_table(
        customer_ids=ids_test.reset_index(drop=True),
        churn_probs=cal_probs_test,
        threshold=optimal_threshold,
        shap_top_features=all_top_features,
    )
    save_dataframe(retention_table, "retention_strategy")

    # ──────────────────────────────────────────
    # STEP 17: Business impact estimation
    # ──────────────────────────────────────────
    print("\n▸ STEP 17: Estimating business impact...")
    impact = estimate_business_impact(retention_table)
    save_metrics(impact, "business_impact")

    # ──────────────────────────────────────────
    # STEP 18: Final predictions CSV
    # ──────────────────────────────────────────
    print("\n▸ STEP 18: Saving final predictions...")
    predictions_df = pd.DataFrame({
        "customer_id": ids_test.reset_index(drop=True),
        "churn_probability": cal_probs_test,
        "predicted_churn": (cal_probs_test >= optimal_threshold).astype(int),
        "actual_churn": y_test.reset_index(drop=True),
    })
    save_dataframe(predictions_df, "test_predictions")

    # ──────────────────────────────────────────
    # Summary
    # ──────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE")
    print("=" * 70)
    print(f"\n  Split discipline:")
    print(f"    Train  ({len(X_train):,}) → fit models")
    print(f"    Valid  ({len(X_valid):,}) → early stopping, calibration, threshold")
    print(f"    Test   ({len(X_test):,}) → final unbiased evaluation")
    print(f"\n  Models saved to     : {MODEL_DIR}/")
    print(f"  Plots saved to      : {PLOT_DIR}/")
    print(f"  Metrics saved to    : {METRICS_DIR}/")
    print(f"  Predictions saved to: {OUTPUT_DIR}/test_predictions.csv")
    print(f"  Retention table     : {OUTPUT_DIR}/retention_strategy.csv")
    print(f"\n  Final model         : XGBoost (calibrated)")
    print(f"  Threshold (from val): {optimal_threshold:.4f}")
    print(f"  Test ROC-AUC        : {cal_test_metrics['roc_auc']:.4f}")
    print(f"  Test PR-AUC         : {cal_test_metrics['pr_auc']:.4f}")
    print(f"  Test Brier (calib.) : {cal_test_metrics['brier_score']:.4f}")
    print(f"  Net benefit (est.)  : ${impact['net_benefit']:,.2f}")
    print(f"  ROI (est.)          : {impact['roi_percent']:.1f}%\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Churn Prediction Pipeline")
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to the raw CSV file. Defaults to data/<RAW_DATA_FILENAME>.",
    )
    args = parser.parse_args()

    if args.data:
        data_path = Path(args.data)
    else:
        data_path = DATA_DIR / RAW_DATA_FILENAME

    main(data_path)
