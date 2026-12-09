"""
src/evaluation/ordinal_metrics.py
Evaluation metrics tailored for ordinal accident severity:
- Quadratic Weighted Kappa (QWK)
- Ordinal Mean Absolute Error (MAE_ord)
- Macro-F1, Accuracy, Fatal Recall (Class 1 Recall)
- Expected Calibration Error (ECE)
- Conformal Prediction Empirical Coverage and Average Set Size
- Ordinal Misclassification Cost
"""

from typing import Dict, List, Union
import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score, accuracy_score, recall_score, precision_score, confusion_matrix
from src.preprocessing.imbalance import get_ordinal_cost_matrix

def compute_ordinal_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Computes MAE assuming classes 1, 2, 3 have ordinal distance 1."""
    return float(np.mean(np.abs(np.array(y_true) - np.array(y_pred))))

def compute_qwk(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Computes Quadratic Weighted Kappa (standard for ordinal evaluation)."""
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=[1, 2, 3]))

def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """
    Computes multiclass Expected Calibration Error (ECE).
    y_prob: (N, C) predicted probabilities
    """
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1) + 1  # 1-indexed classes
    accuracies = (predictions == np.array(y_true))
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n_samples = len(y_true)
    
    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            
    return float(ece)

def compute_ordinal_total_cost(y_true: np.ndarray, y_pred: np.ndarray, cost_matrix: np.ndarray = None) -> float:
    """Computes total cumulative misclassification cost under the asymmetric ordinal matrix."""
    if cost_matrix is None:
        cost_matrix = get_ordinal_cost_matrix()
        
    cm = confusion_matrix(y_true, y_pred, labels=[1, 2, 3])
    return float(np.sum(cm * cost_matrix))

def compute_conformal_metrics(prediction_sets: List[List[int]], y_true: np.ndarray) -> Dict[str, float]:
    """Computes overall marginal coverage, per-class empirical coverage, and average prediction set size."""
    y_true_arr = np.array(y_true, dtype=int)
    covered = np.array([y_true_arr[i] in prediction_sets[i] for i in range(len(y_true_arr))], dtype=float)
    coverage = float(np.mean(covered))
    avg_size = float(np.mean([len(s) for s in prediction_sets]))

    fatal_mask = (y_true_arr == 1)
    serious_mask = (y_true_arr == 2)
    slight_mask = (y_true_arr == 3)

    return {
        "conformal_coverage": coverage,
        "conformal_fatal_coverage": float(np.mean(covered[fatal_mask])) if np.any(fatal_mask) else 0.0,
        "conformal_serious_coverage": float(np.mean(covered[serious_mask])) if np.any(serious_mask) else 0.0,
        "conformal_slight_coverage": float(np.mean(covered[slight_mask])) if np.any(slight_mask) else 0.0,
        "conformal_avg_set_size": avg_size
    }

def evaluate_all_ordinal_metrics(y_true: np.ndarray, 
                                 y_pred: np.ndarray, 
                                 y_prob: np.ndarray = None, 
                                 prediction_sets: List[List[int]] = None) -> Dict[str, float]:
    """
    Comprehensive evaluation returning all publication-grade metrics.
    """
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    
    metrics = {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "macro_f1": float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        "qwk": compute_qwk(y_true_arr, y_pred_arr),
        "ordinal_mae": compute_ordinal_mae(y_true_arr, y_pred_arr),
        "fatal_recall": float(recall_score(y_true_arr == 1, y_pred_arr == 1, zero_division=0)),
        "fatal_precision": float(precision_score(y_true_arr == 1, y_pred_arr == 1, zero_division=0)),
        "serious_recall": float(recall_score(y_true_arr == 2, y_pred_arr == 2, zero_division=0)),
        "slight_recall": float(recall_score(y_true_arr == 3, y_pred_arr == 3, zero_division=0)),
        "total_ordinal_cost": compute_ordinal_total_cost(y_true_arr, y_pred_arr)
    }
    
    if y_prob is not None:
        metrics["ece"] = compute_ece(y_true_arr, y_prob)
        
    if prediction_sets is not None:
        conf_metrics = compute_conformal_metrics(prediction_sets, y_true_arr)
        metrics.update(conf_metrics)
        
    return metrics
