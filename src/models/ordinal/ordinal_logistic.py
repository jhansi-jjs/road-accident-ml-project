"""
src/models/ordinal/ordinal_logistic.py
Proportional-Odds Ordinal Logistic Regression model (Cumulative Logit).
Estimates cumulative probabilities:
  logit(P(Y <= k)) = alpha_k - beta^T X
where the coefficient vector beta is shared across cutoffs alpha_1 < alpha_2,
preserving the proportional odds assumption.
"""

from typing import Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
import mord
from src.utils.seed import set_global_seed

class OrdinalLogisticRegression(BaseEstimator, ClassifierMixin):
    def __init__(self, alpha: float = 1.0, max_iter: int = 1000, verbose: int = 0):
        self.alpha = alpha
        self.max_iter = max_iter
        self.verbose = verbose
        self.classes_ = np.array([1, 2, 3])
        self.model_ = None
        self.feature_names_in_ = None
        
    def fit(self, X, y):
        set_global_seed(42)
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.array(X.columns)
        elif hasattr(X, "shape"):
            self.feature_names_in_ = np.array([f"f_{i}" for i in range(X.shape[1])])
            
        X_arr = np.asarray(X, dtype=float)
        # mord LogisticIT expects 0-indexed integer targets [0, 1, 2]
        y_arr = np.asarray(y, dtype=int)
        y_zero_indexed = y_arr - 1
        
        self.model_ = mord.LogisticIT(
            alpha=self.alpha,
            max_iter=self.max_iter,
            verbose=self.verbose
        )
        self.model_.fit(X_arr, y_zero_indexed)
        return self
        
    def predict_proba(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        probs = self.model_.predict_proba(X_arr)
        # If output shape doesn't match 3 classes, pad/normalize
        if probs.shape[1] < 3:
            full_probs = np.zeros((probs.shape[0], 3))
            full_probs[:, :probs.shape[1]] = probs
            probs = full_probs / np.sum(full_probs, axis=1, keepdims=True)
        return probs
        
    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        best_indices = np.argmax(probs, axis=1)
        return self.classes_[best_indices]
        
    @property
    def coef_(self) -> np.ndarray:
        return self.model_.coef_
        
    @property
    def theta_(self) -> np.ndarray:
        return self.model_.theta_
