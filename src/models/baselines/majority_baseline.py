"""
src/models/baselines/majority_baseline.py
Majority-Class Classifier Baseline to formally test the Baseline Collapse Hypothesis.
In a dataset where Class 3 (Slight) is 85.11%, a dummy majority predictor achieves 85.11% accuracy,
revealing that raw multiclass accuracy is profoundly uninformative.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

class MajorityClassBaseline(BaseEstimator, ClassifierMixin):
    def __init__(self):
        self.majority_class_ = None
        self.classes_ = np.array([1, 2, 3])
        
    def fit(self, X, y):
        vals, counts = np.unique(y, return_counts=True)
        self.majority_class_ = vals[np.argmax(counts)]
        return self
        
    def predict(self, X):
        n_samples = len(X) if hasattr(X, "__len__") else X.shape[0]
        return np.full(n_samples, self.majority_class_, dtype=int)
        
    def predict_proba(self, X):
        n_samples = len(X) if hasattr(X, "__len__") else X.shape[0]
        probs = np.zeros((n_samples, len(self.classes_)), dtype=float)
        majority_idx = np.where(self.classes_ == self.majority_class_)[0][0]
        probs[:, majority_idx] = 1.0
        return probs
