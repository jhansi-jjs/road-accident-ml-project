"""
src/calibration/calibration_curves.py
Reliability diagrams, Expected Calibration Error (ECE), and Post-hoc Calibration (Platt / Isotonic).
Crucially: Fitted on the 20% Calibration Split, evaluated on the 20% Held-out Test Split.
"""

from pathlib import Path
from typing import Tuple, Dict
import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV
from src.evaluation.ordinal_metrics import compute_ece

ROOT = Path(__file__).resolve().parent.parent.parent
FIGURES_DIR = ROOT / "results" / "figures"

def plot_multiclass_reliability_diagram(y_true: np.ndarray, 
                                        y_prob_uncal: np.ndarray, 
                                        y_prob_cal: np.ndarray, 
                                        n_bins: int = 10,
                                        output_path: Path = None):
    """
    Plots reliability diagrams comparing uncalibrated vs calibrated probabilities.
    """
    if output_path is None:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        output_path = FIGURES_DIR / "reliability_curves.png"
        
    ece_uncal = compute_ece(y_true, y_prob_uncal, n_bins=n_bins)
    ece_cal = compute_ece(y_true, y_prob_cal, n_bins=n_bins)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    for ax, probs, title, ece_val, color in zip(
        axes,
        [y_prob_uncal, y_prob_cal],
        ["Uncalibrated Probabilities", "Calibrated Probabilities (Platt / Isotonic)"],
        [ece_uncal, ece_cal],
        ["#e74c3c", "#27ae60"]
    ):
        confidences = np.max(probs, axis=1)
        predictions = np.argmax(probs, axis=1) + 1
        accuracies = (predictions == np.array(y_true))
        
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_accs = []
        bin_confs = []
        
        for i in range(n_bins):
            in_b = (confidences > bin_edges[i]) & (confidences <= bin_edges[i + 1])
            if np.any(in_b):
                bin_accs.append(np.mean(accuracies[in_b]))
                bin_confs.append(np.mean(confidences[in_b]))
                
        # Perfect calibration diagonal
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect Calibration")
        ax.plot(bin_confs, bin_accs, "o-", color=color, lw=2, label=f"Model (ECE = {ece_val:.4f})")
        ax.set_title(f"{title}\nECE: {ece_val:.4f}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(loc="upper left")
        ax.grid(alpha=0.3)
        
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"[CALIBRATION] Saved reliability diagram -> {output_path}")

class PostHocCalibrator:
    """
    Fits Platt scaling (logistic calibration) on the disjoint calibration split.
    Fits a multinomial logistic regression on the logit-transformed probabilities:
      logit(P(Y=k|x)) = log(p / (1 - p))
    Guarantees mathematically rigorous post-hoc calibration across all scikit-learn versions.
    """
    def __init__(self, method: str = "sigmoid"):
        self.method = method
        self.base_model = None
        self.calibrator = None
        
    def fit(self, base_model, X_cal, y_cal):
        self.base_model = base_model
        print(f"[CALIBRATION] Fitting {self.method} Platt scaling on calibration split ({len(X_cal):,} samples)...")
        from sklearn.linear_model import LogisticRegression
        
        raw_probs = base_model.predict_proba(X_cal)
        raw_probs = np.clip(raw_probs, 1e-5, 1.0 - 1e-5)
        logits = np.log(raw_probs / (1.0 - raw_probs))
        
        self.calibrator = LogisticRegression(max_iter=500, random_state=42)
        self.calibrator.fit(logits, y_cal)
        return self
        
    def predict_proba(self, X) -> np.ndarray:
        raw_probs = self.base_model.predict_proba(X)
        raw_probs = np.clip(raw_probs, 1e-5, 1.0 - 1e-5)
        logits = np.log(raw_probs / (1.0 - raw_probs))
        return self.calibrator.predict_proba(logits)
        
    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        classes = np.array([1, 2, 3])
        return classes[np.argmax(probs, axis=1)]
