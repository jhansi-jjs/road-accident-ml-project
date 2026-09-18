"""
src/models/baselines/random_baseline.py
Stratified Random Classifier Baseline.
Draws predictions according to class prior probabilities.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from src.utils.seed import set_global_seed

class StratifiedRandomBaseline(BaseEstimator, ClassifierMixin):
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.classes_ = np.array([1, 2, 3])
        self.priors_ = None
        
    def fit(self, X, y):
        set_global_seed(self.seed)
        vals, counts = np.unique(y, return_counts=True)
        # Ensure alignment with classes_ [1, 2, 3]
        total = float(len(y))
        count_dict = dict(zip(vals, counts))
        self.priors_ = np.array([count_dict.get(c, 0.0) / total for c in self.classes_])
        return self
        
    def predict(self, X):
        set_global_seed(self.seed)
        n_samples = len(X) if hasattr(X, "__len__") else X.shape[0]
        return np.random.choice(self.classes_, size=n_samples, p=self.priors_)
        
    def predict_proba(self, X):
        n_samples = len(X) if hasattr(X, "__len__") else X.shape[0]
        return np.tile(self.priors_, (n_samples, 1))
