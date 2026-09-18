"""
src/explainability/shap_analysis.py
Comprehensive SHAP explainability suite:
1. Global feature importance beeswarm & bar plots
2. Per-severity-class SHAP attributions (features driving Fatal vs Slight)
3. Local waterfall case studies for paper presentation
"""

from pathlib import Path
from typing import Tuple, List, Dict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

ROOT = Path(__file__).resolve().parent.parent.parent
FIGURES_DIR = ROOT / "results" / "figures"

def run_shap_analysis(model, 
                      X_sample: pd.DataFrame, 
                      feature_names: List[str] = None,
                      max_display: int = 15) -> Dict[str, np.ndarray]:
    """
    Computes TreeSHAP values for ensemble models (Random Forest / Ordinal RF).
    Generates publication-quality global, per-class, and local waterfall plots.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    if feature_names is None and hasattr(X_sample, "columns"):
        feature_names = list(X_sample.columns)
        
    print(f"[SHAP] Initializing TreeExplainer on {len(X_sample):,} representative samples...")
    
    # If OrdinalRandomForest, explain the primary severity detector (Classifier 1: P(Y > 1))
    target_estimator = model.classifiers_[0] if hasattr(model, "classifiers_") else model
    
    explainer = shap.TreeExplainer(target_estimator)
    shap_values = explainer(X_sample)
    
    # Check shape: if binary or multiclass
    # For binary TreeExplainer, shap_values may have shape (N, features) or (N, features, 2)
    if len(shap_values.shape) == 3:
        # Take positive class (Fatal/Severe risk)
        sv_matrix = shap_values.values[:, :, 1]
        base_val = shap_values.base_values[:, 1]
    else:
        sv_matrix = shap_values.values
        base_val = shap_values.base_values
        
    # 1. Global Summary Bar Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    mean_abs_shap = np.mean(np.abs(sv_matrix), axis=0)
    top_indices = np.argsort(mean_abs_shap)[::-1][:max_display]
    top_names = [feature_names[i] for i in top_indices]
    top_vals = mean_abs_shap[top_indices]
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, max_display))
    ax.barh(range(max_display), top_vals[::-1], color=colors)
    ax.set_yticks(range(max_display))
    ax.set_yticklabels(top_names[::-1], fontsize=9)
    ax.set_xlabel("Mean |SHAP Value| (Impact on Severity Decision)")
    ax.set_title("Global SHAP Feature Importance — Road Accident Severity Model", fontsize=11, fontweight="bold")
    plt.tight_layout()
    bar_path = FIGURES_DIR / "shap_summary_bar.png"
    fig.savefig(bar_path, dpi=200)
    plt.close(fig)
    print(f"[SHAP] Saved global importance bar plot -> {bar_path}")
    
    # 2. Global Beeswarm Plot
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(sv_matrix, X_sample, feature_names=feature_names, max_display=max_display, show=False)
    plt.title("SHAP Feature Attribution & Impact Direction (Beeswarm)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    beeswarm_path = FIGURES_DIR / "shap_beeswarm.png"
    plt.savefig(beeswarm_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[SHAP] Saved beeswarm plot -> {beeswarm_path}")
    
    # 3. Local Waterfall Case Studies for Paper
    # Case 1: Highest predicted risk instance (High severity case study)
    high_risk_idx = int(np.argmax(sv_matrix.sum(axis=1)))
    # Create an Explanation object for the waterfall plot
    single_exp = shap.Explanation(
        values=sv_matrix[high_risk_idx],
        base_values=float(np.mean(base_val)),
        data=X_sample.iloc[high_risk_idx].values if hasattr(X_sample, "iloc") else X_sample[high_risk_idx],
        feature_names=feature_names
    )
    
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(single_exp, max_display=10, show=False)
    plt.title("Case Study 1: High-Severity Accident Attribution (Waterfall)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    waterfall_path = FIGURES_DIR / "shap_waterfall_case_study.png"
    plt.savefig(waterfall_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[SHAP] Saved case study waterfall plot -> {waterfall_path}")
    
    return {
        "mean_abs_shap": mean_abs_shap,
        "feature_names": feature_names,
        "top_features": top_names
    }
