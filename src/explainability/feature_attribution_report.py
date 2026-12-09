"""
src/explainability/feature_attribution_report.py
Genuine local TreeSHAP attribution engine and data-driven policy report generator.
Replaces importance-weight proxies with exact per-prediction Shapley values from
both Frank & Hall (2001) ordinal threshold classifiers:
  - Threshold 0 (classifiers_[0], label 0): P_uncal(Y = Fatal | x)
  - Threshold 1 (classifiers_[1], label 0): P_uncal(Y <= Serious | x)
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd
import shap

from src.explainability.shap_analysis import (
    unwrap_ordinal_rf,
    extract_binary_class_shap,
    verify_shap_additivity,
)

ROOT = Path(__file__).resolve().parent.parent.parent
METRICS_DIR = ROOT / "results" / "metrics"


def _format_feature_explanation(col: str, raw_val: float, shap_fatal: float, shap_severe: Optional[float]) -> str:
    """Formats a plain-language attribution message describing whether the active feature raised or lowered risk."""
    clean_name = col.replace("_", " ")
    direction = "increases" if shap_fatal >= 0 else "reduces"

    if col == "Speed_limit":
        return f"Speed limit of {int(round(raw_val))} mph {direction} predicted fatal collision probability"
    if col == "Number_of_Vehicles":
        return f"{int(round(raw_val))} involved vehicle(s) {direction} predicted fatal risk"
    if col == "Police_Force":
        return f"Police force jurisdiction (code {int(round(raw_val))}) {direction} baseline crash severity risk"
    if col == "1st_Road_Class":
        return f"Primary road class {int(round(raw_val))} {direction} predicted severity"
    if col == "2nd_Road_Class":
        return f"Secondary road class {int(round(raw_val))} {direction} junction risk"
    if col == "Day_of_Week":
        return f"Day of week ({int(round(raw_val))}) {direction} collision risk"
    if col == "Year":
        return f"Crash year ({int(round(raw_val))}) {direction} baseline risk trend"
    if col == "Urban_or_Rural_Area_2":
        state = "Rural setting" if raw_val > 0 else "Non-rural (urban) setting"
        return f"{state} {direction} fatal crash probability"
    if "Light_Conditions" in col:
        return f"Lighting condition ({clean_name}) {direction} visibility-related risk"
    if "Road_Surface" in col:
        return f"Road surface ({clean_name}) {direction} braking risk"
    if "Weather" in col:
        return f"Weather ({clean_name}) {direction} hazard exposure"
    if "Road_Type" in col:
        return f"Road geometry ({clean_name}) {direction} impact risk"
    return f"{clean_name} {direction} predicted fatal severity risk"


class PrewarmedOrdinalShapExplainer:
    """
    Prewarms TreeExplainer objects for both binary threshold classifiers inside
    an OrdinalRandomForest (unwrapping any PostHocCalibrator wrapper).
    Computes exact local TreeSHAP attributions and validates additivity per instance.
    """

    def __init__(self, model, feature_cols: List[str]):
        t0 = time.perf_counter()
        self.base_model = unwrap_ordinal_rf(model)
        self.feature_cols = list(feature_cols)

        if not hasattr(self.base_model, "classifiers_") or len(self.base_model.classifiers_) < 2:
            raise ValueError(
                f"Expected OrdinalRandomForest with 2 binary classifiers, got {type(self.base_model).__name__}"
            )

        self.clf_fatal = self.base_model.classifiers_[0]   # P(Y > 1): label 0 => Y == 1 (Fatal)
        self.clf_severe = self.base_model.classifiers_[1]  # P(Y > 2): label 0 => Y <= 2 (Fatal/Serious)

        self.exp_fatal = shap.TreeExplainer(self.clf_fatal)
        self.exp_severe = shap.TreeExplainer(self.clf_severe)
        self.prewarm_seconds = time.perf_counter() - t0
        print(
            f"[SHAP] Prewarmed TreeExplainers for both Frank & Hall thresholds "
            f"(classifiers_[0]: P(Y=Fatal), classifiers_[1]: P(Y<=Serious)) in {self.prewarm_seconds:.4f}s"
        )

    def explain_instance(
        self,
        X_scaled_df: pd.DataFrame,
        raw_input_series: pd.Series,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """
        Computes genuine local TreeSHAP contributions for a single collision query.
        Returns signed SHAP values for both ordinal thresholds, base values,
        additivity verification errors, and measured inference time (ms).
        """
        t0 = time.perf_counter()

        raw_sv_fatal = self.exp_fatal(X_scaled_df)
        sv_fatal_mat, base_fatal_vec = extract_binary_class_shap(
            self.clf_fatal, raw_sv_fatal, self.exp_fatal.expected_value, target_label=0
        )
        add_err_fatal = verify_shap_additivity(
            self.clf_fatal, sv_fatal_mat, base_fatal_vec, X_scaled_df, target_label=0
        )

        raw_sv_severe = self.exp_severe(X_scaled_df)
        sv_severe_mat, base_severe_vec = extract_binary_class_shap(
            self.clf_severe, raw_sv_severe, self.exp_severe.expected_value, target_label=0
        )
        add_err_severe = verify_shap_additivity(
            self.clf_severe, sv_severe_mat, base_severe_vec, X_scaled_df, target_label=0
        )

        latency_ms = (time.perf_counter() - t0) * 1000.0

        phi_fatal = sv_fatal_mat[0]
        phi_severe = sv_severe_mat[0]
        base_fatal = float(base_fatal_vec[0])
        base_severe = float(base_severe_vec[0])

        # Rank features by absolute local SHAP contribution on the Fatal threshold,
        # breaking ties by severe-threshold contribution.
        combined_mag = np.abs(phi_fatal) + 0.5 * np.abs(phi_severe)
        sorted_indices = np.argsort(combined_mag)[::-1]

        factors = []
        for idx in sorted_indices:
            col = self.feature_cols[idx]
            raw_val = float(raw_input_series.get(col, 0.0))
            sf = float(phi_fatal[idx])
            ss = float(phi_severe[idx])
            # Include active binary flags and continuous features with non-zero local SHAP
            is_continuous = col in {
                "Police_Force", "Number_of_Vehicles", "Day_of_Week",
                "1st_Road_Class", "Speed_limit", "2nd_Road_Class", "Year"
            }
            if is_continuous or raw_val > 0 or abs(sf) >= 1e-4:
                factors.append({
                    "feature": col,
                    "raw_value": raw_val,
                    "shap_fatal": round(sf, 6),
                    "shap_severe": round(ss, 6),
                    "direction": "positive" if sf >= 0 else "negative",
                    "explanation": _format_feature_explanation(col, raw_val, sf, ss),
                })
            if len(factors) >= top_k:
                break

        uncal_prob_fatal = float(base_fatal + np.sum(phi_fatal))
        uncal_prob_severe = float(base_severe + np.sum(phi_severe))

        return {
            "factors": factors,
            "metadata": {
                "method": "TreeSHAP (Exact Tree Path Algorithm)",
                "explained_targets": {
                    "shap_fatal": "Uncalibrated binary classifier C_0 (P_uncal(Y = Fatal | x), class index 0)",
                    "shap_severe": "Uncalibrated binary classifier C_1 (P_uncal(Y <= Serious | x), class index 0)",
                },
                "base_value_fatal": round(base_fatal, 6),
                "base_value_severe": round(base_severe, 6),
                "uncal_prob_fatal": round(uncal_prob_fatal, 6),
                "uncal_prob_severe": round(uncal_prob_severe, 6),
                "additivity_error_fatal": add_err_fatal,
                "additivity_error_severe": add_err_severe,
                "shap_latency_ms": round(latency_ms, 2),
            },
        }


def generate_policy_attribution_report(
    feature_names: List[str],
    mean_abs_shap_fatal: np.ndarray,
    mean_abs_shap_severe: Optional[np.ndarray] = None,
    additivity_max_err_fatal: float = 0.0,
    additivity_max_err_severe: Optional[float] = None,
    output_path: Path = None,
):
    """
    Generates a data-driven JSON summary of the top global TreeSHAP drivers
    actually observed from the evaluated model and sample.
    """
    if output_path is None:
        METRICS_DIR.mkdir(parents=True, exist_ok=True)
        output_path = METRICS_DIR / "feature_attribution_summary.json"

    top_fatal_idx = np.argsort(mean_abs_shap_fatal)[::-1][:10]
    top_fatal = [
        {
            "rank": rank + 1,
            "feature": feature_names[idx],
            "mean_abs_shap_fatal": round(float(mean_abs_shap_fatal[idx]), 6),
        }
        for rank, idx in enumerate(top_fatal_idx)
    ]

    top_severe = []
    if mean_abs_shap_severe is not None:
        top_sev_idx = np.argsort(mean_abs_shap_severe)[::-1][:10]
        top_severe = [
            {
                "rank": rank + 1,
                "feature": feature_names[idx],
                "mean_abs_shap_severe": round(float(mean_abs_shap_severe[idx]), 6),
            }
            for rank, idx in enumerate(top_sev_idx)
        ]

    report = {
        "method": "TreeSHAP on Frank & Hall (2001) OrdinalRandomForest underlying binary classifiers",
        "threshold_0_target": "P_uncal(Y = Fatal | x) [classifiers_[0], class label 0]",
        "threshold_1_target": "P_uncal(Y <= Serious | x) [classifiers_[1], class label 0]",
        "additivity_verification": {
            "max_abs_err_fatal": float(additivity_max_err_fatal),
            "max_abs_err_severe": float(additivity_max_err_severe) if additivity_max_err_severe is not None else None,
        },
        "top_global_drivers_fatal": top_fatal,
        "top_global_drivers_severe": top_severe,
    }

    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[EXPLAINABILITY] Saved data-driven SHAP attribution report -> {output_path}")
    return report
