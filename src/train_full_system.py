"""
src/train_full_system.py
End-to-end training and artifact generation pipeline for the publication-grade system:
1. Data loading + Strict Prediction-Time Leakage Audit (drops post-crash outcome columns)
2. Stratified 60/20/20 Train / Calibration / Test Split
3. Ordinal Random Forest (Frank & Hall 2001) training with balanced class weighting
4. Post-Hoc Calibration (Platt scaling) fitted on Calibration Split
5. Split Conformal Prediction (~90% overall marginal target; evaluates per-class coverage)
6. TreeSHAP attribution across both ordinal threshold classifiers + additivity verification
7. Interactive Folium Geospatial Risk Mapping (OpenStreetMap tiles)
8. Artifact serialization for production web application deployment
"""

import json
import sys
import time
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

# Ensure project root in sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing.clean import load_clean_data
from src.preprocessing.encode import preprocess_features, get_three_way_split
from src.preprocessing.imbalance import get_ordinal_cost_matrix, predict_minimum_expected_cost
from src.models.ordinal.ordinal_rf import OrdinalRandomForest
from src.calibration.calibration_curves import PostHocCalibrator, plot_multiclass_reliability_diagram
from src.calibration.conformal_prediction import ConformalSeverityPredictor
from src.explainability.shap_analysis import run_shap_analysis
from src.explainability.feature_attribution_report import generate_policy_attribution_report
from src.geospatial.hotspot_clustering import generate_spatial_hotspot_map
from src.evaluation.ordinal_metrics import evaluate_all_ordinal_metrics
from src.utils.seed import set_global_seed
from src.utils.logger import log_experiment

MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "results" / "figures"
METRICS_DIR = ROOT / "results" / "metrics"

def run_pipeline(sample_n: int = 50000, seed: int = 42):
    set_global_seed(seed)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*80)
    print("STEP 1: INGESTION & DATA PREPROCESSING (WITH LEAKAGE AUDIT)")
    print("="*80)
    raw_df = load_clean_data(sample_n=sample_n)
    X, y = preprocess_features(raw_df)
    
    print("\n" + "="*80)
    print("STEP 2: STRICT 60/20/20 STRATIFIED TRAIN / CALIBRATION / TEST SPLIT")
    print("="*80)
    X_train, X_cal, X_test, y_train, y_cal, y_test, scaler = get_three_way_split(X, y, seed=seed)
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
    
    print("\n" + "="*80)
    print("STEP 3: ORDINAL RANDOM FOREST TRAINING (FRANK & HALL 2001)")
    print("="*80)
    ord_rf = OrdinalRandomForest(
        n_estimators=100,
        max_depth=15,
        class_weight="balanced",
        random_state=seed
    )
    ord_rf.fit(X_train, y_train)
    joblib.dump(ord_rf, MODELS_DIR / "ordinal_rf_model.pkl")
    print(f"[SAVED] Ordinal RF model -> {MODELS_DIR / 'ordinal_rf_model.pkl'}")
    
    print("\n" + "="*80)
    print("STEP 4: POST-HOC CALIBRATION (PLATT SCALING ON CALIBRATION SPLIT)")
    print("="*80)
    calibrator = PostHocCalibrator(method="sigmoid").fit(ord_rf, X_cal, y_cal)
    joblib.dump(calibrator, MODELS_DIR / "calibrated_ordinal_model.pkl")
    print(f"[SAVED] Calibrated model -> {MODELS_DIR / 'calibrated_ordinal_model.pkl'}")
    
    # Evaluate uncalibrated vs calibrated probabilities on held-out test split
    prob_uncal = ord_rf.predict_proba(X_test)
    prob_cal = calibrator.predict_proba(X_test)
    plot_multiclass_reliability_diagram(y_test, prob_uncal, prob_cal)
    
    print("\n" + "="*80)
    print("STEP 5: SPLIT CONFORMAL PREDICTION (90% MARGINAL TARGET, OVERALL & PER-CLASS AUDIT)")
    print("="*80)
    conformal = ConformalSeverityPredictor(base_model=calibrator, alpha=0.10)
    conformal.calibrate(X_cal, y_cal)
    conf_eval = conformal.evaluate_coverage(X_test, y_test)
    with open(METRICS_DIR / "conformal_coverage_summary.json", "w") as f:
        json.dump(conf_eval, f, indent=2)
    joblib.dump(conformal, MODELS_DIR / "conformal_predictor.pkl")
    print(f"[SAVED] Conformal predictor -> {MODELS_DIR / 'conformal_predictor.pkl'}")

    # Compute Bayes-optimal Minimum Expected Cost predictions
    cost_matrix = get_ordinal_cost_matrix(power=2.0, fatal_penalty_multiplier=5.0)
    y_pred_mec = predict_minimum_expected_cost(prob_cal, cost_matrix=cost_matrix)
    pred_sets = conformal.predict_sets(X_test)

    final_metrics = evaluate_all_ordinal_metrics(
        y_true=y_test,
        y_pred=y_pred_mec,
        y_prob=prob_cal,
        prediction_sets=pred_sets
    )
    print("\n[FINAL TEST METRICS ON UNTOUCHED 20% TEST SET (SINGLE 60/20/20 SPLIT, n=40,000, NO LEAKAGE)]")
    for k, v in final_metrics.items():
        print(f"  {k:<28}: {v:.4f}")

    log_experiment(
        model_name="Full Ordinal System (RF + Cost Matrix + Platt + Conformal)",
        imbalance_method="Ordinal Cost Matrix (p=2, m=5) + balanced class_weight",
        metrics=final_metrics,
        notes=f"Single 60/20/20 split (sample_n={sample_n}, strict_dispatch_only=True)"
    )

    print("\n" + "="*80)
    print("STEP 6: EXPLAINABILITY & TREESHAP ANALYSIS (BOTH ORDINAL THRESHOLDS)")
    print("="*80)
    shap_sample = X_test.iloc[:200]
    shap_res = run_shap_analysis(calibrator, shap_sample, feature_names=list(X.columns))
    generate_policy_attribution_report(
        feature_names=shap_res["feature_names"],
        mean_abs_shap_fatal=shap_res["mean_abs_shap_fatal"],
        mean_abs_shap_severe=shap_res["mean_abs_shap_severe"],
        additivity_max_err_fatal=shap_res["additivity_max_err_fatal"],
        additivity_max_err_severe=shap_res["additivity_max_err_severe"],
    )
    
    print("\n" + "="*80)
    print("STEP 7: GEOSPATIAL RISK HOTSPOT MAPPING")
    print("="*80)
    generate_spatial_hotspot_map(raw_df)
    
    print("\n[SUCCESS] End-to-end pipeline execution complete!")

if __name__ == "__main__":
    run_pipeline(sample_n=40000)
