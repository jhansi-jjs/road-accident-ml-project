"""
src/models/ordinal/ordinal_rf.py
Ordinal Random Forest via Frank & Hall (2001) Binary Decomposition.
Reference:
  Frank, E., & Hall, M. (2001). "A Simple Approach to Ordinal Classification".
  In European Conference on Machine Learning (pp. 145-156). Springer, Berlin, Heidelberg.

Decomposes a K-class ordinal classification problem into K-1 ordered binary subproblems:
  C_1 models P(Severity > 1)  [i.e., Serious or Slight vs Fatal]
  C_2 models P(Severity > 2)  [i.e., Slight vs Fatal or Serious]
Probabilities are recovered via:
  P(Y = 1) = 1 - P(Y > 1)
  P(Y = 2) = P(Y > 1) - P(Y > 2)
  P(Y = 3) = P(Y > 2)
"""

from typing import Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from src.utils.seed import set_global_seed

class OrdinalRandomForest(BaseEstimator, ClassifierMixin):
    def __init__(self, 
                 n_estimators: int = 100, 
                 max_depth: int = 15, 
                 class_weight: Optional[str] = "balanced", 
                 random_state: int = 42,
                 n_jobs: int = -1):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.class_weight = class_weight
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.classes_ = np.array([1, 2, 3])
        self.classifiers_ = []
        
    def fit(self, X, y):
        set_global_seed(self.random_state)
        self.classifiers_ = []
        y_arr = np.array(y)
        
        # Store feature names if available
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.array(X.columns)
        elif hasattr(X, "shape"):
            self.feature_names_in_ = np.array([f"f_{i}" for i in range(X.shape[1])])
            
        # Train K-1 = 2 binary classifiers
        # Binary Classifier 1: P(Y > 1)
        y_bin1 = (y_arr > 1).astype(int)
        clf1 = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            class_weight=self.class_weight,
            random_state=self.random_state,
            n_jobs=self.n_jobs
        )
        clf1.fit(X, y_bin1)
        self.classifiers_.append(clf1)
        
        # Binary Classifier 2: P(Y > 2)
        y_bin2 = (y_arr > 2).astype(int)
        clf2 = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            class_weight=self.class_weight,
            random_state=self.random_state + 1,
            n_jobs=self.n_jobs
        )
        clf2.fit(X, y_bin2)
        self.classifiers_.append(clf2)
        
        return self
        
    def predict_proba(self, X) -> np.ndarray:
        """
        Computes monotonic ordinal class probabilities for classes [1, 2, 3].
        """
        # p_gt1 = P(Y > 1)
        p_gt1 = self.classifiers_[0].predict_proba(X)[:, 1]
        # p_gt2 = P(Y > 2)
        p_gt2 = self.classifiers_[1].predict_proba(X)[:, 1]
        
        # Enforce monotonicity: P(Y > 2) cannot exceed P(Y > 1)
        p_gt2_monotonic = np.minimum(p_gt2, p_gt1)
        
        p1 = 1.0 - p_gt1
        p2 = p_gt1 - p_gt2_monotonic
        p3 = p_gt2_monotonic
        
        # Stack into (N, 3)
        probs = np.column_stack([p1, p2, p3])
        # Clip numerical inaccuracies and normalize to sum to 1
        probs = np.clip(probs, 0.0, 1.0)
        row_sums = probs.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        probs = probs / row_sums
        return probs
        
    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        best_indices = np.argmax(probs, axis=1)
        return self.classes_[best_indices]
        
    @property
    def feature_importances_(self) -> np.ndarray:
        """Aggregated feature importances across the binary decomposition models."""
        return (self.classifiers_[0].feature_importances_ + self.classifiers_[1].feature_importances_) / 2.0
