"""
src/explainability/shap_analysis.py
Rigorous TreeSHAP explainability suite for Frank & Hall (2001) Ordinal Random Forest:
- Unwraps PostHocCalibrator if present to point TreeExplainer at the underlying tree classifiers.
- Explicitly computes SHAP attributions for BOTH binary ordinal thresholds:
    1. Threshold 0 (classifiers_[0], label 0): P_uncal(Y = Fatal | x)
    2. Threshold 1 (classifiers_[1], label 0): P_uncal(Y <= Serious | x)  [Fatal or Serious]
- Verifies TreeSHAP additivity: base_value + sum(SHAP) == clf.predict_proba(x)[:, target_idx].
- Generates global importance, beeswarm, and local waterfall plots.
"""

import time
from pathlib import Path
from typing import Tuple, List, Dict, Any
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parent.parent.parent
FIGURES_DIR = ROOT / "results" / "figures"


def unwrap_ordinal_rf(model):
    """Unwraps PostHocCalibrator or ConformalSeverityPredictor to reach underlying tree classifiers."""
    curr = model
    while hasattr(curr, "base_model") and curr.base_model is not None:
        curr = curr.base_model
    return curr


def extract_binary_class_shap(clf, shap_result, expected_value, target_label: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Safely extracts (N, F) SHAP matrix and (N,) base values for `target_label` across SHAP versions:
      - SHAP >= 0.45 Explanation / ndarray of shape (N, F, 2)
      - Legacy SHAP list of 2 arrays [class0_matrix, class1_matrix]
      - 2D binary array (N, F)
    """
    classes = np.asarray(clf.classes_)
    matches = np.where(classes == target_label)[0]
    if len(matches) == 0:
        raise ValueError(f"Target class label {target_label} not found in classifier classes {classes}")
    class_idx = int(matches[0])

    # Handle shap.Explanation object
    if hasattr(shap_result, "values"):
        vals = np.asarray(shap_result.values)
        base = np.asarray(shap_result.base_values)
        if vals.ndim == 3:
            sv_matrix = vals[:, :, class_idx]
            base_vec = base[:, class_idx] if base.ndim == 2 else np.full(vals.shape[0], float(base[class_idx]))
        elif vals.ndim == 2:
            sv_matrix = vals
            base_vec = base if base.ndim == 1 else np.full(vals.shape[0], float(base))
        else:
            raise ValueError(f"Unexpected SHAP Explanation values shape: {vals.shape}")
        return sv_matrix, base_vec

    # Handle explainer.shap_values(...) numpy/list output
    if isinstance(shap_result, list):
        sv_matrix = np.asarray(shap_result[class_idx])
        exp_arr = np.atleast_1d(np.asarray(expected_value))
        base_val = float(exp_arr[class_idx] if len(exp_arr) > class_idx else exp_arr[0])
        return sv_matrix, np.full(sv_matrix.shape[0], base_val)

    vals = np.asarray(shap_result)
    if vals.ndim == 3:
        sv_matrix = vals[:, :, class_idx]
        exp_arr = np.atleast_1d(np.asarray(expected_value))
        base_val = float(exp_arr[class_idx] if len(exp_arr) > class_idx else exp_arr[0])
        return sv_matrix, np.full(sv_matrix.shape[0], base_val)
    elif vals.ndim == 2:
        sv_matrix = vals
        exp_arr = np.atleast_1d(np.asarray(expected_value))
        base_val = float(exp_arr[0])
        return sv_matrix, np.full(sv_matrix.shape[0], base_val)
    raise ValueError(f"Unsupported SHAP output shape: {vals.shape}")


def verify_shap_additivity(clf, sv_matrix: np.ndarray, base_vec: np.ndarray, X, target_label: int = 0, tol: float = 1e-8) -> float:
    """
    Verifies TreeSHAP local accuracy / additivity against the classifier's predicted probability:
      base_value + sum_j phi_j(x) == clf.predict_proba(x)[:, class_idx]
    Returns maximum absolute discrepancy across all rows.
    """
    class_idx = int(np.where(np.asarray(clf.classes_) == target_label)[0][0])
    probs = clf.predict_proba(X)[:, class_idx]
    reconstructed = base_vec + np.sum(sv_matrix, axis=1)
    max_err = float(np.max(np.abs(reconstructed - probs)))
    if max_err > tol:
        raise AssertionError(
            f"TreeSHAP additivity check failed for class={target_label}: max_err={max_err:.3e} > tol={tol:.3e}"
        )
    return max_err


def run_shap_analysis(model,
                      X_sample: pd.DataFrame,
                      feature_names: List[str] = None,
                      max_display: int = 15) -> Dict[str, Any]:
    """
    Computes TreeSHAP values for BOTH Frank & Hall binary classifiers on X_sample:
      - classifiers_[0], label 0 -> P_uncal(Y = Fatal | x)
      - classifiers_[1], label 0 -> P_uncal(Y <= Serious | x)
    Verifies exact probability additivity and generates publication plots.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt
    if feature_names is None and hasattr(X_sample, "columns"):
        feature_names = list(X_sample.columns)

    base_model = unwrap_ordinal_rf(model)
    print(f"[SHAP] Computing TreeSHAP on {len(X_sample):,} samples (underlying model: {type(base_model).__name__})...")

    t0 = time.perf_counter()
    if hasattr(base_model, "classifiers_") and len(base_model.classifiers_) >= 2:
        clf_fatal = base_model.classifiers_[0]    # binary: (Y > 1) -> label 0 is Y == 1 (Fatal)
        clf_severe = base_model.classifiers_[1]   # binary: (Y > 2) -> label 0 is Y <= 2 (Fatal or Serious)
    else:
        clf_fatal = base_model
        clf_severe = None

    # 1. Explain P_uncal(Y = Fatal | x)
    exp_fatal = shap.TreeExplainer(clf_fatal)
    raw_sv_fatal = exp_fatal(X_sample)
    sv_fatal, base_fatal = extract_binary_class_shap(clf_fatal, raw_sv_fatal, exp_fatal.expected_value, target_label=1 if not hasattr(base_model, "classifiers_") else 0)
    fatal_label = 1 if not hasattr(base_model, "classifiers_") else 0
    max_err_fatal = verify_shap_additivity(clf_fatal, sv_fatal, base_fatal, X_sample, target_label=fatal_label)
    print(f"[SHAP] Threshold 0 [P_uncal(Y=Fatal)] additivity max error: {max_err_fatal:.3e}")

    # 2. Explain P_uncal(Y <= Serious | x)
    sv_severe = None
    max_err_severe = None
    if clf_severe is not None:
        exp_severe = shap.TreeExplainer(clf_severe)
        raw_sv_severe = exp_severe(X_sample)
        sv_severe, base_severe = extract_binary_class_shap(clf_severe, raw_sv_severe, exp_severe.expected_value, target_label=0)
        max_err_severe = verify_shap_additivity(clf_severe, sv_severe, base_severe, X_sample, target_label=0)
        print(f"[SHAP] Threshold 1 [P_uncal(Y<=Serious)] additivity max error: {max_err_severe:.3e}")

    elapsed_s = time.perf_counter() - t0
    print(f"[SHAP] Batch TreeSHAP completed in {elapsed_s:.3f}s for {len(X_sample)} instances")

    # Mean |SHAP| for P_uncal(Y=Fatal | x)
    mean_abs_fatal = np.mean(np.abs(sv_fatal), axis=0)
    mean_signed_fatal = np.mean(sv_fatal, axis=0)
    top_indices = np.argsort(mean_abs_fatal)[::-1][:max_display]
    top_names = [feature_names[i] for i in top_indices]
    top_vals = mean_abs_fatal[top_indices]

    # 1. Global Summary Bar Plot — P_uncal(Y = Fatal | x)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(top_names)))
    ax.barh(range(len(top_names)), top_vals[::-1], color=colors)
    ax.set_yticks(range(len(top_names)))
    ax.set_yticklabels(top_names[::-1], fontsize=9)
    ax.set_xlabel("Mean |SHAP Value| on P_uncal(Y = Fatal | x)")
    ax.set_title("Global TreeSHAP Importance — Fatal Threshold P(Y = Fatal | x)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    bar_path = FIGURES_DIR / "shap_summary_bar.png"
    fig.savefig(bar_path, dpi=200)
    plt.close(fig)
    print(f"[SHAP] Saved global importance bar plot -> {bar_path}")

    # 2. Global Beeswarm Plot — P_uncal(Y = Fatal | x)
    plt.figure(figsize=(10, 7))
    shap.summary_plot(sv_fatal, X_sample, feature_names=feature_names, max_display=max_display, show=False)
    plt.title("TreeSHAP Attribution & Impact Direction — P_uncal(Y = Fatal | x)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    beeswarm_path = FIGURES_DIR / "shap_beeswarm.png"
    plt.savefig(beeswarm_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[SHAP] Saved beeswarm plot -> {beeswarm_path}")

    # 3. Local Waterfall Case Study — Highest Uncalibrated Fatal Risk Sample
    high_risk_idx = int(np.argmax(base_fatal + sv_fatal.sum(axis=1)))
    single_exp = shap.Explanation(
        values=sv_fatal[high_risk_idx],
        base_values=float(base_fatal[high_risk_idx]),
        data=X_sample.iloc[high_risk_idx].values if hasattr(X_sample, "iloc") else X_sample[high_risk_idx],
        feature_names=feature_names
    )

    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(single_exp, max_display=10, show=False)
    plt.title("Local Case Study: TreeSHAP Attribution for P_uncal(Y = Fatal | x)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    waterfall_path = FIGURES_DIR / "shap_waterfall_case_study.png"
    plt.savefig(waterfall_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[SHAP] Saved case study waterfall plot -> {waterfall_path}")

    mean_abs_severe = np.mean(np.abs(sv_severe), axis=0) if sv_severe is not None else None
    top_severe_names = None
    if mean_abs_severe is not None:
        top_sev_idx = np.argsort(mean_abs_severe)[::-1][:max_display]
        top_severe_names = [feature_names[i] for i in top_sev_idx]

    return {
        "mean_abs_shap": mean_abs_fatal,
        "mean_abs_shap_fatal": mean_abs_fatal,
        "mean_signed_shap_fatal": mean_signed_fatal,
        "mean_abs_shap_severe": mean_abs_severe,
        "feature_names": feature_names,
        "top_features": top_names,
        "top_features_fatal": top_names,
        "top_features_severe": top_severe_names,
        "additivity_max_err_fatal": max_err_fatal,
        "additivity_max_err_severe": max_err_severe,
        "batch_elapsed_seconds": elapsed_s,
    }
