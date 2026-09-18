"""
src/models/ordinal/corn_loss_mlp.py
Deep Tabular Neural Network with Conditional Ordinal Representation (CORN) Loss.
Reference:
  Raschka, S., Cao, W., Mirjalili, V., & Marks, J. (2020).
  "Rank-consistent ordinal regression for neural networks with application to age estimation".
  Pattern Recognition Letters.

Architecture:
  Tabular MLP with BatchNorm, Dropout, Linear layers, and CORN loss for K=3 ordinal classes.
"""

from typing import Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from coral_pytorch.losses import corn_loss
from coral_pytorch.dataset import corn_label_from_logits
from sklearn.base import BaseEstimator, ClassifierMixin
from src.utils.seed import set_global_seed

class TabularCornMLP(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 64, num_classes: int = 3, dropout: float = 0.2):
        super().__init__()
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            # CORN outputs num_classes - 1 logits
            nn.Linear(hidden_dim // 2, num_classes - 1)
        )
        
    def forward(self, x):
        return self.net(x)

class CornOrdinalMLPClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, 
                 hidden_dim: int = 64, 
                 epochs: int = 15, 
                 batch_size: int = 256, 
                 lr: float = 0.001, 
                 dropout: float = 0.2, 
                 random_state: int = 42):
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.dropout = dropout
        self.random_state = random_state
        self.classes_ = np.array([1, 2, 3])
        self.model = None
        self.feature_names_in_ = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def fit(self, X, y):
        set_global_seed(self.random_state)
        
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.array(X.columns)
            X_arr = X.values
        else:
            X_arr = np.asarray(X)
            self.feature_names_in_ = np.array([f"f_{i}" for i in range(X_arr.shape[1])])
            
        y_arr = np.asarray(y, dtype=int) - 1  # 0-indexed [0, 1, 2]
        
        in_features = X_arr.shape[1]
        self.model = TabularCornMLP(
            in_features=in_features,
            hidden_dim=self.hidden_dim,
            num_classes=3,
            dropout=self.dropout
        ).to(self.device)
        
        dataset = TensorDataset(
            torch.tensor(X_arr, dtype=torch.float32),
            torch.tensor(y_arr, dtype=torch.long)
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        
        self.model.train()
        for epoch in range(self.epochs):
            for batch_x, batch_y in loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = corn_loss(logits, batch_y, num_classes=3)
                loss.backward()
                optimizer.step()
                
        return self
        
    def predict_proba(self, X) -> np.ndarray:
        self.model.eval()
        X_arr = X.values if hasattr(X, "values") else np.asarray(X)
        
        with torch.no_grad():
            tensor_x = torch.tensor(X_arr, dtype=torch.float32).to(self.device)
            logits = self.model(tensor_x)
            # Conditional probabilities for CORN:
            # P(Y > 0 | Y >= 0) = sigmoid(logit_0)
            # P(Y > 1 | Y >= 1) = sigmoid(logit_1)
            sigmoids = torch.sigmoid(logits)
            s0 = sigmoids[:, 0]
            s1 = sigmoids[:, 1]
            
            p0 = 1.0 - s0
            p1 = s0 * (1.0 - s1)
            p2 = s0 * s1
            
            probs = torch.stack([p0, p1, p2], dim=1).cpu().numpy()
            
        # Ensure row sums = 1
        probs = np.clip(probs, 0.0, 1.0)
        probs = probs / np.sum(probs, axis=1, keepdims=True)
        return probs
        
    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        best_indices = np.argmax(probs, axis=1)
        return self.classes_[best_indices]
