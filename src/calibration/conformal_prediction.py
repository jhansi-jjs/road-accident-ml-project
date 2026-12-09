"""
src/calibration/conformal_prediction.py
Split Conformal Prediction for Distribution-Free Uncertainty Quantification.
Targets finite-sample MARGINAL coverage P(Y in C(X)) >= 1 - alpha overall
(note: standard marginal split conformal does NOT provide per-class / conditional coverage).
Fitted exclusively on the 20% Calibration Split, evaluated on the 20% Held-out Test Split.
"""

from typing import List, Tuple, Dict
import numpy as np
from src.utils.seed import set_global_seed

class ConformalSeverityPredictor:
    """
    Implements Split Conformal Prediction for multiclass ordinal severity.
    Computes non-conformity scores on calibration data to construct prediction sets
    with finite-sample marginal validity under exchangeability.
    """
    def __init__(self, base_model, alpha: float = 0.10):
        """
        alpha: significance level (e.g. 0.10 targets ~90% overall marginal coverage)
        """
        self.base_model = base_model
        self.alpha = alpha
        self.q_hat = None
        self.classes_ = np.array([1, 2, 3])
        self.severity_map = {1: "High / Fatal", 2: "Medium / Serious", 3: "Low / Slight"}
        
    def calibrate(self, X_cal, y_cal):
        """
        Calibrates the non-conformity threshold on the held-out calibration set.
        Non-conformity score: s_i = 1 - P(Y = y_i | x_i)
        """
        print(f"[CONFORMAL] Calibrating conformal quantile on {len(X_cal):,} calibration samples (alpha={self.alpha})...")
        probs = self.base_model.predict_proba(X_cal)
        y_arr = np.array(y_cal, dtype=int)
        
        # Extract the model's assigned probability for the TRUE class
        # Classes are 1, 2, 3 -> index 0, 1, 2
        true_indices = y_arr - 1
        n_samples = len(y_arr)
        true_probs = probs[np.arange(n_samples), true_indices]
        
        # Non-conformity scores
        scores = 1.0 - true_probs
        
        # Conformal quantile with finite sample correction: ceil((n + 1) * (1 - alpha)) / n
        level = np.ceil((n_samples + 1) * (1.0 - self.alpha)) / n_samples
        level = min(1.0, max(0.0, level))
        self.q_hat = float(np.quantile(scores, level, method="higher"))
        print(f"[CONFORMAL] Calibrated quantile threshold q_hat = {self.q_hat:.4f} (marginal coverage target: {(1-self.alpha)*100:.1f}%)")
        return self
        
    def predict_sets(self, X) -> List[List[int]]:
        """
        Constructs prediction set C(x) = {c in {1, 2, 3} : 1 - P(Y=c|x) <= q_hat}.
        Targets overall marginal coverage ~1 - alpha (not class-conditional).
        """
        if self.q_hat is None:
            raise ValueError("Conformal predictor must be calibrated with calibrate(X_cal, y_cal) first.")
            
        probs = self.base_model.predict_proba(X)
        prediction_sets = []
        
        for p in probs:
            # c in {1, 2, 3} where 1 - p_c <= q_hat  <=>  p_c >= 1 - q_hat
            p_threshold = 1.0 - self.q_hat
            included = [self.classes_[idx] for idx, prob in enumerate(p) if prob >= p_threshold]
            
            # Fallback if threshold excludes all classes due to rounding
            if not included:
                included = [self.classes_[np.argmax(p)]]
                
            prediction_sets.append(included)
            
        return prediction_sets
        
    def predict_human_readable(self, X) -> List[List[str]]:
        sets = self.predict_sets(X)
        return [[self.severity_map[c] for c in s] for s in sets]
        
    def evaluate_coverage(self, X_test, y_test) -> Dict[str, float]:
        """
        Evaluates overall marginal empirical coverage, per-class empirical coverage
        (including Fatal Class 1), and average prediction set size on held-out test data.
        """
        pred_sets = self.predict_sets(X_test)
        y_test_arr = np.array(y_test, dtype=int)
        
        covered = np.array([y_test_arr[i] in pred_sets[i] for i in range(len(y_test_arr))], dtype=float)
        set_sizes = np.array([len(s) for s in pred_sets], dtype=float)
        
        coverage = float(np.mean(covered))
        avg_size = float(np.mean(set_sizes))
        
        fatal_mask = (y_test_arr == 1)
        serious_mask = (y_test_arr == 2)
        slight_mask = (y_test_arr == 3)
        
        fatal_cov = float(np.mean(covered[fatal_mask])) if np.any(fatal_mask) else 0.0
        serious_cov = float(np.mean(covered[serious_mask])) if np.any(serious_mask) else 0.0
        slight_cov = float(np.mean(covered[slight_mask])) if np.any(slight_mask) else 0.0
        
        print(f"[CONFORMAL EVALUATION] Target Marginal Coverage: {(1-self.alpha)*100:.1f}% (overall, not per-class)")
        print(f"  Overall Coverage: {coverage*100:.2f}% | Avg Set Size: {avg_size:.2f} classes")
        print(f"  Per-Class Coverage -> Fatal (1): {fatal_cov*100:.2f}% | Serious (2): {serious_cov*100:.2f}% | Slight (3): {slight_cov*100:.2f}%")
        return {
            "target_coverage": 1.0 - self.alpha,
            "empirical_coverage": coverage,
            "fatal_empirical_coverage": fatal_cov,
            "serious_empirical_coverage": serious_cov,
            "slight_empirical_coverage": slight_cov,
            "avg_prediction_set_size": avg_size
        }
