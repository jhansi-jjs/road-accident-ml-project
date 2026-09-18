"""
src/models/deep_tabular/tabnet_model.py
TabNet deep tabular neural network baseline.
Reference:
  Arik, S. O., & Pfister, T. (2021). "TabNet: Attentive Interpretable Tabular Learning". AAAI.
"""

import numpy as np
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from src.utils.seed import set_global_seed

class TabNetTabularModel(BaseEstimator, ClassifierMixin):
    def __init__(self, 
                 n_d: int = 16, 
                 n_a: int = 16, 
                 n_steps: int = 3, 
                 gamma: float = 1.3, 
                 max_epochs: int = 15, 
                 batch_size: int = 512, 
                 seed: int = 42):
        self.n_d = n_d
        self.n_a = n_a
        self.n_steps = n_steps
        self.gamma = gamma
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.seed = seed
        self.classes_ = np.array([1, 2, 3])
        self.model = None
        self.feature_names_in_ = None
        
    def fit(self, X, y, eval_set=None):
        set_global_seed(self.seed)
        
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.array(X.columns)
            X_arr = X.values.astype(np.float32)
        else:
            X_arr = np.asarray(X, dtype=np.float32)
            self.feature_names_in_ = np.array([f"f_{i}" for i in range(X_arr.shape[1])])
            
        y_arr = np.asarray(y, dtype=int) - 1
        
        self.model = TabNetClassifier(
            n_d=self.n_d,
            n_a=self.n_a,
            n_steps=self.n_steps,
            gamma=self.gamma,
            seed=self.seed,
            verbose=0
        )
        
        self.model.fit(
            X_train=X_arr,
            y_train=y_arr,
            max_epochs=self.max_epochs,
            batch_size=self.batch_size,
            drop_last=False
        )
        return self
        
    def predict_proba(self, X) -> np.ndarray:
        X_arr = X.values.astype(np.float32) if hasattr(X, "values") else np.asarray(X, dtype=np.float32)
        return self.model.predict_proba(X_arr)
        
    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        best_indices = np.argmax(probs, axis=1)
        return self.classes_[best_indices]
