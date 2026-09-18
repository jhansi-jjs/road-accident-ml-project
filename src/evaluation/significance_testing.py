"""
src/evaluation/significance_testing.py
Statistical significance testing between classifier predictions:
1. Stuart-Maxwell test: Multiclass generalization of McNemar's test (df = K-1 = 2)
2. Paired Bootstrap Resampling Test: Non-parametric B=1000 test on QWK and Ordinal MAE
"""

from typing import Dict, Tuple
import numpy as np
from scipy import stats
from src.evaluation.ordinal_metrics import compute_qwk, compute_ordinal_mae
from src.utils.seed import set_global_seed

def stuart_maxwell_test(y_pred_a: np.ndarray, y_pred_b: np.ndarray) -> Dict[str, float]:
    """
    Computes the Stuart-Maxwell test for marginal homogeneity between two classifiers' predictions.
    This is the rigorous multiclass generalization of McNemar's test for K=3 classes.
    
    H0: Classifiers A and B have identical marginal error/prediction distributions.
    H1: Significant divergence in classification patterns.
    """
    classes = [1, 2, 3]
    k = len(classes)
    
    # Contingency table N between classifier A and classifier B predictions
    table = np.zeros((k, k), dtype=float)
    for p_a, p_b in zip(y_pred_a, y_pred_b):
        table[p_a - 1, p_b - 1] += 1
        
    # Marginal counts
    row_sums = np.sum(table, axis=1)  # classifier A marginals
    col_sums = np.sum(table, axis=0)  # classifier B marginals
    
    # Differences d (take first k-1 to avoid singularity)
    d = (row_sums - col_sums)[:k - 1]
    
    # Covariance matrix V
    V = np.zeros((k - 1, k - 1), dtype=float)
    for i in range(k - 1):
        for j in range(k - 1):
            if i == j:
                V[i, i] = row_sums[i] + col_sums[i] - 2 * table[i, i]
            else:
                V[i, j] = -(table[i, j] + table[j, i])
                
    try:
        V_inv = np.linalg.pinv(V)
        chi2_stat = float(d.T @ V_inv @ d)
        df = k - 1  # 2 degrees of freedom
        p_val = float(1.0 - stats.chi2.cdf(chi2_stat, df=df))
    except Exception as e:
        chi2_stat, df, p_val = 0.0, k - 1, 1.0
        
    return {
        "stuart_maxwell_chi2": chi2_stat,
        "degrees_of_freedom": df,
        "p_value": p_val,
        "statistically_significant_p05": bool(p_val < 0.05)
    }

def paired_bootstrap_test(y_true: np.ndarray, 
                          y_pred_a: np.ndarray, 
                          y_pred_b: np.ndarray, 
                          n_bootstraps: int = 1000, 
                          seed: int = 42) -> Dict[str, float]:
    """
    Performs paired bootstrap resampling (B=1000) on the test set to estimate:
    - Delta QWK (A - B) with 95% Confidence Interval and two-tailed p-value
    - Delta Ordinal MAE (A - B) with 95% Confidence Interval and two-tailed p-value
    """
    set_global_seed(seed)
    n = len(y_true)
    y_true_arr = np.array(y_true)
    y_pred_a_arr = np.array(y_pred_a)
    y_pred_b_arr = np.array(y_pred_b)
    
    qwk_diffs = []
    mae_diffs = []
    
    for _ in range(n_bootstraps):
        indices = np.random.choice(n, size=n, replace=True)
        yt_boot = y_true_arr[indices]
        ya_boot = y_pred_a_arr[indices]
        yb_boot = y_pred_b_arr[indices]
        
        qwk_a = compute_qwk(yt_boot, ya_boot)
        qwk_b = compute_qwk(yt_boot, yb_boot)
        qwk_diffs.append(qwk_a - qwk_b)
        
        mae_a = compute_ordinal_mae(yt_boot, ya_boot)
        mae_b = compute_ordinal_mae(yt_boot, yb_boot)
        mae_diffs.append(mae_a - mae_b)
        
    qwk_diffs = np.array(qwk_diffs)
    mae_diffs = np.array(mae_diffs)
    
    # 95% empirical bootstrap confidence intervals
    qwk_ci = np.percentile(qwk_diffs, [2.5, 97.5])
    mae_ci = np.percentile(mae_diffs, [2.5, 97.5])
    
    # Two-tailed empirical p-value for H0: difference = 0
    p_val_qwk = 2 * min(float(np.mean(qwk_diffs <= 0)), float(np.mean(qwk_diffs >= 0)))
    p_val_mae = 2 * min(float(np.mean(mae_diffs <= 0)), float(np.mean(mae_diffs >= 0)))
    
    return {
        "mean_delta_qwk": float(np.mean(qwk_diffs)),
        "qwk_ci_lower_95": float(qwk_ci[0]),
        "qwk_ci_upper_95": float(qwk_ci[1]),
        "p_val_delta_qwk": float(p_val_qwk),
        "mean_delta_mae": float(np.mean(mae_diffs)),
        "mae_ci_lower_95": float(mae_ci[0]),
        "mae_ci_upper_95": float(mae_ci[1]),
        "p_val_delta_mae": float(p_val_mae),
    }
