"""
src/calibration/conformal_prediction.py
Split Conformal Prediction for Distribution-Free Uncertainty Quantification.
Provides formal finite-sample coverage guarantees P(Y in C(X)) >= 1 - alpha.
Fitted exclusively on the 20% Calibration Split, evaluated on the 20% Held-out Test Split.
"""

from typing import List, Tuple, Dict
import numpy as np
from src.utils.seed import set_global_seed

class ConformalSeverityPredictor:
    """
    Implements Split Conformal Prediction for multiclass ordinal severity.
    Computes non-conformity scores on calibration data to produce valid prediction sets.
    """
    def __init__(self, base_model, alpha: float = 0.10):
        """
        alpha: significance level (e.g. 0.10 corresponds to 90% guaranteed coverage)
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
        print(f"[CONFORMAL] Calibrated quantile threshold q_hat = {self.q_hat:.4f} (coverage target: {(1-self.alpha)*100:.1f}%)")
        return self
        
    def predict_sets(self, X) -> List[List[int]]:
        """
        Constructs prediction set C(x) = {c in {1, 2, 3} : 1 - P(Y=c|x) <= q_hat}.
        Guaranteed to contain the true severity with probability >= 1 - alpha.
        """
        if self.q_hat is None:
            raise ValueError("Conformal predictor must be calibrated with calibrate(X_cal, y_cal) first.")
            
        probs = self.base_model.predict_proba(X)
        prediction_sets = []
        
        for p in probs:
            # c in {1, 2, 3} where 1 - p_c <= q_hat  <=>  p_c >= 1 - q_hat
            p_threshold = 1.0 - self.q_hat
            included = [self.classes_[idx] for idx, prob in enumerate(p) if prob >= p_threshold]
            
            # Fallback guarantee: if set is empty due to edge discretization, include top class
            if not included:
                included = [self.classes_[np.argmax(p)]]
                
            prediction_sets.append(included)
            
        return prediction_sets
        
    def predict_human_readable(self, X) -> List[List[str]]:
        sets = self.predict_sets(X)
        return [[self.severity_map[c] for c in s] for s in sets]
        
    def evaluate_coverage(self, X_test, y_test) -> Dict[str, float]:
        """
        Evaluates empirical coverage and efficiency (average set size) on held-out test data.
        """
        pred_sets = self.predict_sets(X_test)
        y_test_arr = np.array(y_test, dtype=int)
        
        covered = [y_test_arr[i] in pred_sets[i] for i in range(len(y_test_arr))]
        coverage = float(np.mean(covered))
        avg_size = float(np.mean([len(s) for s in pred_sets]))
        
        print(f"[CONFORMAL EVALUATION] Target Coverage: {(1-self.alpha)*100:.1f}%")
        print(f"  Empirical Coverage: {coverage*100:.2f}% | Average Set Size: {avg_size:.2f} classes")
        return {
            "target_coverage": 1.0 - self.alpha,
            "empirical_coverage": coverage,
            "avg_prediction_set_size": avg_size
        }
