"""
src/evaluation/investigate_baseline_collapse.py
Empirical Investigation of the Baseline Collapse Hypothesis.
Proves that standard multiclass models reporting ~85% accuracy on this dataset are
statistically collapsing toward the majority class (Class 3 = 85.11%), achieving near-zero
fatal recall. Tests this formally using the Stuart-Maxwell and Paired Bootstrap tests.
Outputs results/metrics/baseline_collapse_proof.csv and significance results.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from src.preprocessing.clean import load_clean_data
from src.preprocessing.encode import preprocess_features, get_three_way_split
from src.models.baselines.majority_baseline import MajorityClassBaseline
from src.models.baselines.random_baseline import StratifiedRandomBaseline
from src.models.ordinal.ordinal_rf import OrdinalRandomForest
from src.preprocessing.imbalance import get_ordinal_cost_matrix, predict_minimum_expected_cost
from src.evaluation.ordinal_metrics import evaluate_all_ordinal_metrics
from src.evaluation.significance_testing import stuart_maxwell_test, paired_bootstrap_test
from src.utils.seed import set_global_seed

ROOT = Path(__file__).resolve().parent.parent.parent
METRICS_DIR = ROOT / "results" / "metrics"

def investigate_baseline_collapse(sample_n: int = 30000, seed: int = 42):
    set_global_seed(seed)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Load data & split
    df = load_clean_data(sample_n=sample_n)
    X, y = preprocess_features(df)
    X_train, X_cal, X_test, y_train, y_cal, y_test, _ = get_three_way_split(X, y, seed=seed)
    
    # 2. Fit models
    print("\n[INVESTIGATION] Training Majority Predictor, Random Predictor, Unweighted LR, and Ordinal Proposed...")
    
    # Baseline 1: Dummy Majority
    maj_clf = MajorityClassBaseline().fit(X_train, y_train)
    p_maj = maj_clf.predict(X_test)
    m_maj = evaluate_all_ordinal_metrics(y_test, p_maj)
    
    # Baseline 2: Stratified Random
    rnd_clf = StratifiedRandomBaseline(seed=seed).fit(X_train, y_train)
    p_rnd = rnd_clf.predict(X_test)
    m_rnd = evaluate_all_ordinal_metrics(y_test, p_rnd)
    
    # Baseline 3: Standard Multiclass Logistic Regression (representing prior repo state)
    lr_clf = LogisticRegression(solver="saga", max_iter=500, random_state=seed)
    lr_clf.fit(X_train, y_train)
    p_lr = lr_clf.predict(X_test)
    m_lr = evaluate_all_ordinal_metrics(y_test, p_lr)
    
    # Proposed: Ordinal RF with Ordinal Cost Matrix
    ord_clf = OrdinalRandomForest(n_estimators=100, max_depth=15, class_weight="balanced", random_state=seed)
    ord_clf.fit(X_train, y_train)
    prob_ord = ord_clf.predict_proba(X_test)
    cost_mat = get_ordinal_cost_matrix(power=2.0, fatal_penalty_multiplier=5.0)
    p_ord = predict_minimum_expected_cost(prob_ord, cost_matrix=cost_mat)
    m_ord = evaluate_all_ordinal_metrics(y_test, p_ord)
    
    # 3. Significance Testing: Logistic Regression vs Majority Baseline
    sm_test_lr_vs_maj = stuart_maxwell_test(p_lr, p_maj)
    boot_test_lr_vs_maj = paired_bootstrap_test(y_test, p_lr, p_maj, n_bootstraps=500, seed=seed)
    
    # Significance Testing: Proposed Ordinal vs Logistic Regression
    sm_test_ord_vs_lr = stuart_maxwell_test(p_ord, p_lr)
    boot_test_ord_vs_lr = paired_bootstrap_test(y_test, p_ord, p_lr, n_bootstraps=500, seed=seed)
    
    comparison_table = [
        {
            "Model": "Majority Class Predictor (Dummy)",
            "Accuracy (%)": round(m_maj["accuracy"] * 100, 2),
            "Macro-F1": round(m_maj["macro_f1"], 4),
            "QWK": round(m_maj["qwk"], 4),
            "Ordinal MAE": round(m_maj["ordinal_mae"], 4),
            "Fatal Recall (Class 1) (%)": round(m_maj["fatal_recall"] * 100, 2),
            "Serious Recall (Class 2) (%)": round(m_maj["serious_recall"] * 100, 2),
            "Slight Recall (Class 3) (%)": round(m_maj["slight_recall"] * 100, 2),
            "Total Misclassification Cost": round(m_maj["total_ordinal_cost"], 1)
        },
        {
            "Model": "Stratified Random Baseline",
            "Accuracy (%)": round(m_rnd["accuracy"] * 100, 2),
            "Macro-F1": round(m_rnd["macro_f1"], 4),
            "QWK": round(m_rnd["qwk"], 4),
            "Ordinal MAE": round(m_rnd["ordinal_mae"], 4),
            "Fatal Recall (Class 1) (%)": round(m_rnd["fatal_recall"] * 100, 2),
            "Serious Recall (Class 2) (%)": round(m_rnd["serious_recall"] * 100, 2),
            "Slight Recall (Class 3) (%)": round(m_rnd["slight_recall"] * 100, 2),
            "Total Misclassification Cost": round(m_rnd["total_ordinal_cost"], 1)
        },
        {
            "Model": "Standard Multiclass Logistic Regression",
            "Accuracy (%)": round(m_lr["accuracy"] * 100, 2),
            "Macro-F1": round(m_lr["macro_f1"], 4),
            "QWK": round(m_lr["qwk"], 4),
            "Ordinal MAE": round(m_lr["ordinal_mae"], 4),
            "Fatal Recall (Class 1) (%)": round(m_lr["fatal_recall"] * 100, 2),
            "Serious Recall (Class 2) (%)": round(m_lr["serious_recall"] * 100, 2),
            "Slight Recall (Class 3) (%)": round(m_lr["slight_recall"] * 100, 2),
            "Total Misclassification Cost": round(m_lr["total_ordinal_cost"], 1)
        },
        {
            "Model": "Proposed: Ordinal RF + Ordinal Cost Matrix",
            "Accuracy (%)": round(m_ord["accuracy"] * 100, 2),
            "Macro-F1": round(m_ord["macro_f1"], 4),
            "QWK": round(m_ord["qwk"], 4),
            "Ordinal MAE": round(m_ord["ordinal_mae"], 4),
            "Fatal Recall (Class 1) (%)": round(m_ord["fatal_recall"] * 100, 2),
            "Serious Recall (Class 2) (%)": round(m_ord["serious_recall"] * 100, 2),
            "Slight Recall (Class 3) (%)": round(m_ord["slight_recall"] * 100, 2),
            "Total Misclassification Cost": round(m_ord["total_ordinal_cost"], 1)
        }
    ]
    
    df_comp = pd.DataFrame(comparison_table)
    out_csv = METRICS_DIR / "baseline_collapse_proof.csv"
    df_comp.to_csv(out_csv, index=False)
    
    sig_results = {
        "stuart_maxwell_lr_vs_majority": sm_test_lr_vs_maj,
        "bootstrap_lr_vs_majority": boot_test_lr_vs_maj,
        "stuart_maxwell_ordinal_vs_lr": sm_test_ord_vs_lr,
        "bootstrap_ordinal_vs_lr": boot_test_ord_vs_lr
    }
    
    sig_json = METRICS_DIR / "significance_tests.json"
    with open(sig_json, "w") as f:
        json.dump(sig_results, f, indent=2)
        
    print(f"\n[EVIDENCE] Saved baseline collapse proof table -> {out_csv}")
    print(f"[EVIDENCE] Saved significance test results -> {sig_json}")
    print("\n" + df_comp.to_string(index=False))
    return df_comp, sig_results

if __name__ == "__main__":
    investigate_baseline_collapse(sample_n=25000)
