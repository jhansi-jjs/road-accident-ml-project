"""
src/preprocessing/imbalance.py
Class imbalance handling tailored to ordinal severity:
1. Resampling: SMOTE & ADASYN
2. Cost-Sensitive Learning: Asymmetric Ordinal Cost Matrix
3. Minimum Expected Cost (MEC) Bayes-optimal decision rule
"""

from typing import Tuple, Dict
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.utils.class_weight import compute_class_weight
from src.utils.seed import set_global_seed

def apply_smote(X: pd.DataFrame, y: pd.Series, seed: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Applies SMOTE oversampling to balance minority severity classes (Fatal and Serious).
    """
    set_global_seed(seed)
    smote = SMOTE(random_state=seed)
    X_res, y_res = smote.fit_resample(X, y)
    print(f"[IMBALANCE] SMOTE applied: resampled from {len(X):,} to {len(X_res):,} rows")
    return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=y.name)

def apply_adasyn(X: pd.DataFrame, y: pd.Series, seed: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Applies ADASYN adaptive synthetic sampling focused along difficult boundary regions.
    """
    set_global_seed(seed)
    adasyn = ADASYN(random_state=seed)
    X_res, y_res = adasyn.fit_resample(X, y)
    print(f"[IMBALANCE] ADASYN applied: resampled from {len(X):,} to {len(X_res):,} rows")
    return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=y.name)

def get_ordinal_cost_matrix(power: float = 2.0, fatal_penalty_multiplier: float = 5.0) -> np.ndarray:
    """
    Constructs an asymmetric, distance-weighted ordinal cost matrix C(true, pred).
    Classes are indexed as 1 (Fatal), 2 (Serious), 3 (Slight).
    
    Formula:
      C_{i, j} = |i - j|^power * penalty_multiplier_i
      
    Predicting Slight (3) when True is Fatal (1) incurs:
      |1 - 3|^2 * 5.0 = 4 * 5.0 = 20.0 (Catastrophic error)
    Predicting Serious (2) when True is Fatal (1) incurs:
      |1 - 2|^2 * 5.0 = 1 * 5.0 = 5.0
    Predicting Fatal (1) when True is Slight (3) incurs:
      |3 - 1|^2 * 1.0 = 4.0 (False alarm, far less hazardous)
    """
    classes = [1, 2, 3]
    n_classes = len(classes)
    cost_matrix = np.zeros((n_classes, n_classes), dtype=float)
    
    # Base penalty multiplier per true class [Fatal, Serious, Slight]
    penalties = {1: fatal_penalty_multiplier, 2: 2.0, 3: 1.0}
    
    for i_idx, true_cls in enumerate(classes):
        for j_idx, pred_cls in enumerate(classes):
            if true_cls == pred_cls:
                cost_matrix[i_idx, j_idx] = 0.0
            else:
                dist = abs(true_cls - pred_cls)
                cost_matrix[i_idx, j_idx] = (dist ** power) * penalties[true_cls]
                
    return cost_matrix

def predict_minimum_expected_cost(probabilities: np.ndarray, cost_matrix: np.ndarray = None) -> np.ndarray:
    """
    Applies the Bayes-optimal Minimum Expected Cost (MEC) decision rule:
      y_hat = argmin_j sum_i P(Y=i | x) * C_{i, j}
    
    Args:
      probabilities: (N, 3) array of calibrated predicted probabilities for classes [1, 2, 3]
      cost_matrix: (3, 3) cost matrix
    Returns:
      (N,) array of predicted class labels in {1, 2, 3}
    """
    if cost_matrix is None:
        cost_matrix = get_ordinal_cost_matrix()
        
    # Expected cost for choosing action j: E[C_j] = sum_i P(Y=i) * C_{i, j}
    # probabilities: (N, 3), cost_matrix: (3, 3) -> expected_costs: (N, 3)
    expected_costs = np.dot(probabilities, cost_matrix)
    best_indices = np.argmin(expected_costs, axis=1)
    
    # Map index 0, 1, 2 -> class labels 1, 2, 3
    classes = np.array([1, 2, 3])
    return classes[best_indices]

def get_class_weights(y: pd.Series) -> Dict[int, float]:
    """Computes balanced inverse-frequency class weights."""
    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return dict(zip(classes, weights))
