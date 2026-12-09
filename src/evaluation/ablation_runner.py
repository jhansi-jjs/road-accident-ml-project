"""
src/evaluation/ablation_runner.py
Executes the 4-tier systematic ablation study to demonstrate component synergy:
  Tier 1: Multiclass baseline (no ordinal, no imbalance handling)
  Tier 2: + Ordinal modeling only (Ordinal RF via Frank & Hall 2001)
  Tier 3: + Ordinal modeling + Imbalance handling (Ordinal RF + Ordinal Cost Matrix)
  Tier 4: + Ordinal modeling + Imbalance handling + Calibration & Conformal Prediction
Reports: QWK, Ordinal MAE, Macro-F1, Fatal Recall, and ECE in results/metrics/ablation_study.csv.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.preprocessing.clean import load_clean_data
from src.preprocessing.encode import preprocess_features, get_three_way_split
from src.preprocessing.imbalance import get_ordinal_cost_matrix, predict_minimum_expected_cost
from src.models.ordinal.ordinal_rf import OrdinalRandomForest
from src.calibration.calibration_curves import PostHocCalibrator, plot_multiclass_reliability_diagram
from src.calibration.conformal_prediction import ConformalSeverityPredictor
from src.evaluation.ordinal_metrics import evaluate_all_ordinal_metrics
from src.utils.seed import set_global_seed
from src.utils.logger import log_experiment

ROOT = Path(__file__).resolve().parent.parent.parent
METRICS_DIR = ROOT / "results" / "metrics"

def run_ablation_study(sample_n: int = 30000, seed: int = 42) -> pd.DataFrame:
    """
    Executes systematic 4-tier ablation experiment on strict 60/20/20 train/cal/test splits.
    """
    set_global_seed(seed)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Load data and create strict 60/20/20 split
    df = load_clean_data(sample_n=sample_n)
    X, y = preprocess_features(df)
    X_train, X_cal, X_test, y_train, y_cal, y_test, _ = get_three_way_split(X, y, seed=seed)
    
    ablation_records = []
    
    # --- Tier 1: Multiclass Baseline (Standard RF, unweighted, standard argmax) ---
    print("\n[ABLATION TIER 1] Training Multiclass Baseline (no ordinal, no imbalance handling)...")
    m_baseline = RandomForestClassifier(n_estimators=100, max_depth=15, class_weight=None, random_state=seed, n_jobs=-1)
    m_baseline.fit(X_train, y_train)
    p_baseline = m_baseline.predict(X_test)
    prob_baseline = m_baseline.predict_proba(X_test)
    metrics_t1 = evaluate_all_ordinal_metrics(y_test, p_baseline, y_prob=prob_baseline)
    ablation_records.append({
        "Ablation Tier": "1. Multiclass Baseline (Standard RF)",
        "Ordinal Modeling": "No",
        "Imbalance Handling": "None (Unweighted)",
        "Calibrated Uncertainty": "No",
        "Accuracy (%)": round(metrics_t1["accuracy"] * 100, 2),
        "Macro-F1": round(metrics_t1["macro_f1"], 4),
        "QWK": round(metrics_t1["qwk"], 4),
        "Ordinal MAE": round(metrics_t1["ordinal_mae"], 4),
        "Fatal Recall (%)": round(metrics_t1["fatal_recall"] * 100, 2),
        "ECE": round(metrics_t1["ece"], 4),
        "Conformal Coverage Overall (%)": "N/A",
        "Conformal Coverage Fatal (%)": "N/A",
        "Conformal Avg Set Size": "N/A"
    })
    
    # --- Tier 2: + Ordinal Modeling Only (Ordinal RF, unweighted) ---
    print("\n[ABLATION TIER 2] Training Ordinal RF (Frank & Hall 2001, unweighted)...")
    m_ordinal = OrdinalRandomForest(n_estimators=100, max_depth=15, class_weight=None, random_state=seed)
    m_ordinal.fit(X_train, y_train)
    p_ordinal = m_ordinal.predict(X_test)
    prob_ordinal = m_ordinal.predict_proba(X_test)
    metrics_t2 = evaluate_all_ordinal_metrics(y_test, p_ordinal, y_prob=prob_ordinal)
    ablation_records.append({
        "Ablation Tier": "2. + Ordinal Modeling (Frank & Hall 2001)",
        "Ordinal Modeling": "Yes (Binary Decomposition)",
        "Imbalance Handling": "None (Unweighted)",
        "Calibrated Uncertainty": "No",
        "Accuracy (%)": round(metrics_t2["accuracy"] * 100, 2),
        "Macro-F1": round(metrics_t2["macro_f1"], 4),
        "QWK": round(metrics_t2["qwk"], 4),
        "Ordinal MAE": round(metrics_t2["ordinal_mae"], 4),
        "Fatal Recall (%)": round(metrics_t2["fatal_recall"] * 100, 2),
        "ECE": round(metrics_t2["ece"], 4),
        "Conformal Coverage Overall (%)": "N/A",
        "Conformal Coverage Fatal (%)": "N/A",
        "Conformal Avg Set Size": "N/A"
    })
    
    # --- Tier 3: + Ordinal Modeling + Imbalance Handling (Ordinal RF + Cost Matrix) ---
    print("\n[ABLATION TIER 3] Training Ordinal RF + Ordinal Cost Matrix Decision Rule...")
    m_ord_imb = OrdinalRandomForest(n_estimators=100, max_depth=15, class_weight="balanced", random_state=seed)
    m_ord_imb.fit(X_train, y_train)
    prob_ord_imb = m_ord_imb.predict_proba(X_test)
    cost_mat = get_ordinal_cost_matrix(power=2.0, fatal_penalty_multiplier=5.0)
    p_ord_imb = predict_minimum_expected_cost(prob_ord_imb, cost_matrix=cost_mat)
    metrics_t3 = evaluate_all_ordinal_metrics(y_test, p_ord_imb, y_prob=prob_ord_imb)
    ablation_records.append({
        "Ablation Tier": "3. + Ordinal + Imbalance Cost-Matrix",
        "Ordinal Modeling": "Yes (Binary Decomposition)",
        "Imbalance Handling": "Yes (Asymmetric Ordinal Cost Matrix)",
        "Calibrated Uncertainty": "No",
        "Accuracy (%)": round(metrics_t3["accuracy"] * 100, 2),
        "Macro-F1": round(metrics_t3["macro_f1"], 4),
        "QWK": round(metrics_t3["qwk"], 4),
        "Ordinal MAE": round(metrics_t3["ordinal_mae"], 4),
        "Fatal Recall (%)": round(metrics_t3["fatal_recall"] * 100, 2),
        "ECE": round(metrics_t3["ece"], 4),
        "Conformal Coverage Overall (%)": "N/A",
        "Conformal Coverage Fatal (%)": "N/A",
        "Conformal Avg Set Size": "N/A"
    })
    
    # --- Tier 4: Full Proposed System (+ Calibration & Conformal Prediction) ---
    print("\n[ABLATION TIER 4] Adding Post-Hoc Calibration & Split Conformal Prediction...")
    # Calibrate on disjoint X_cal, y_cal
    calibrator = PostHocCalibrator(method="sigmoid").fit(m_ord_imb, X_cal, y_cal)
    prob_calibrated = calibrator.predict_proba(X_test)
    
    # Plot calibration curve on held-out test
    plot_multiclass_reliability_diagram(y_test, prob_ord_imb, prob_calibrated)
    
    # Fit conformal predictor on X_cal, y_cal
    conformal = ConformalSeverityPredictor(base_model=calibrator, alpha=0.10)
    conformal.calibrate(X_cal, y_cal)
    pred_sets = conformal.predict_sets(X_test)
    
    p_final = predict_minimum_expected_cost(prob_calibrated, cost_matrix=cost_mat)
    metrics_t4 = evaluate_all_ordinal_metrics(y_test, p_final, y_prob=prob_calibrated, prediction_sets=pred_sets)
    ablation_records.append({
        "Ablation Tier": "4. Full Pipeline (+ Calibration & Conformal)",
        "Ordinal Modeling": "Yes (Binary Decomposition)",
        "Imbalance Handling": "Yes (Asymmetric Ordinal Cost Matrix)",
        "Calibrated Uncertainty": "Yes (Platt Scaled + Conformal Sets)",
        "Accuracy (%)": round(metrics_t4["accuracy"] * 100, 2),
        "Macro-F1": round(metrics_t4["macro_f1"], 4),
        "QWK": round(metrics_t4["qwk"], 4),
        "Ordinal MAE": round(metrics_t4["ordinal_mae"], 4),
        "Fatal Recall (%)": round(metrics_t4["fatal_recall"] * 100, 2),
        "ECE": round(metrics_t4["ece"], 4),
        "Conformal Coverage Overall (%)": round(metrics_t4["conformal_coverage"] * 100, 2),
        "Conformal Coverage Fatal (%)": round(metrics_t4["conformal_fatal_coverage"] * 100, 2),
        "Conformal Avg Set Size": round(metrics_t4["conformal_avg_set_size"], 3)
    })
    
    df_ablation = pd.DataFrame(ablation_records)
    out_csv = METRICS_DIR / "ablation_study.csv"
    df_ablation.to_csv(out_csv, index=False)
    print(f"\n[ABLATION COMPLETE] Saved ablation table -> {out_csv}")
    print("\n" + df_ablation.to_string(index=False))
    return df_ablation

if __name__ == "__main__":
    run_ablation_study(sample_n=25000)
