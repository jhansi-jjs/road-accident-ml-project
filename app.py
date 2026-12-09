"""
app.py — Enhanced Decision-Support System for Road Accident Severity Prediction
Root entry point.
Run: python app.py
Then open: http://localhost:5000
"""

import json
import os
import sys
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
try:
    from flask_cors import CORS
except ImportError:
    CORS = lambda app: None
import joblib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing.imbalance import get_ordinal_cost_matrix, predict_minimum_expected_cost
from src.explainability.feature_attribution_report import PrewarmedOrdinalShapExplainer

app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)

MODELS_DIR = ROOT / "models"
METRICS_DIR = ROOT / "results" / "metrics"
ORDINAL_MODEL_PATH = MODELS_DIR / "ordinal_rf_model.pkl"
CALIBRATED_MODEL_PATH = MODELS_DIR / "calibrated_ordinal_model.pkl"
CONFORMAL_PATH = MODELS_DIR / "conformal_predictor.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"

LEAKAGE_COLS = {
    "Number_of_Casualties",
    "Did_Police_Officer_Attend_Scene_of_Accident_Yes",
    "Did_Police_Officer_Attend_Scene_of_Accident",
}

POLICE_FORCE_MAP = {
    "Metropolitan Police (London)": 1, "Cumbria": 3, "Lancashire": 4,
    "Merseyside": 5, "Greater Manchester": 6, "Cheshire": 7,
    "Northumbria": 10, "Durham": 11, "North Yorkshire": 16,
    "West Yorkshire": 17, "Humberside": 20, "South Yorkshire": 21,
    "Nottinghamshire": 22, "Lincolnshire": 23, "Derbyshire": 24,
    "Staffordshire": 30, "West Mercia": 31, "West Midlands": 32,
    "Warwickshire": 33, "Northamptonshire": 34, "Leicestershire": 35,
    "Cambridgeshire": 36, "Norfolk": 37, "Suffolk": 38,
    "Bedfordshire": 39, "Hertfordshire": 40, "Essex": 41,
    "Thames Valley": 42, "Hampshire": 43, "Surrey": 44,
    "Kent": 45, "Sussex": 46, "City of London": 47,
    "Devon and Cornwall": 48, "Avon and Somerset": 49,
    "Gloucestershire": 50, "Wiltshire": 51, "Strathclyde (Scotland)": 52,
    "Lothian and Borders (Scotland)": 53, "Central Scotland": 54,
    "Tayside (Scotland)": 55, "Grampian (Scotland)": 56,
    "Northern Ireland": 57, "Dyfed-Powys (Wales)": 58,
    "Gwent (Wales)": 59, "North Wales": 60,
}

# Global runtime artifact state
scaler = None
conformal = None
calibrated_model = None
model = None
shap_explainer = None
FEATURE_COLUMNS = []


def load_artifacts(models_dir: Path = MODELS_DIR):
    """
    Loads required serialized artifacts and prewarms TreeSHAP explainers.
    Reuses the embedded calibrated_model / ordinal RF inside conformal_predictor.pkl
    when present to minimize cloud memory footprint (e.g. Render 512MB tier).
    Never falls back to dummy predictions.
    """
    global scaler, conformal, calibrated_model, model, shap_explainer, FEATURE_COLUMNS

    scaler_path = models_dir / "scaler.pkl"
    conf_path = models_dir / "conformal_predictor.pkl"
    cal_path = models_dir / "calibrated_ordinal_model.pkl"
    ord_path = models_dir / "ordinal_rf_model.pkl"

    print("[INFO] Loading model artifacts...")
    scaler = joblib.load(scaler_path) if scaler_path.exists() else None
    conformal = joblib.load(conf_path) if conf_path.exists() else None

    if conformal is not None and hasattr(conformal, "base_model") and conformal.base_model is not None:
        calibrated_model = conformal.base_model
        model = getattr(calibrated_model, "base_model", None)
    else:
        calibrated_model = joblib.load(cal_path) if cal_path.exists() else None
        if calibrated_model is not None and hasattr(calibrated_model, "base_model"):
            model = calibrated_model.base_model
        else:
            model = joblib.load(ord_path) if ord_path.exists() else None

    if model is not None and hasattr(model, "feature_names_in_"):
        FEATURE_COLUMNS = list(model.feature_names_in_)
        leaked = [c for c in FEATURE_COLUMNS if c in LEAKAGE_COLS]
        if leaked:
            raise RuntimeError(
                f"Loaded model contains post-accident leakage features {leaked}. "
                "Re-train with `python -m src.train_full_system` (strict_dispatch_only=True)."
            )
        shap_explainer = PrewarmedOrdinalShapExplainer(calibrated_model or model, FEATURE_COLUMNS)
        print(f"[INFO] Loaded Ordinal RF model ({len(FEATURE_COLUMNS)} prediction-time features) and prewarmed SHAP.")
    else:
        FEATURE_COLUMNS = []
        shap_explainer = None
        print("[WARN] Required model artifacts missing. /api/predict will return HTTP 503 until trained.")


load_artifacts()


def _missing_artifacts_list():
    missing = []
    if model is None:
        missing.append("models/ordinal_rf_model.pkl")
    if calibrated_model is None:
        missing.append("models/calibrated_ordinal_model.pkl")
    if conformal is None:
        missing.append("models/conformal_predictor.pkl")
    if scaler is None:
        missing.append("models/scaler.pkl")
    if shap_explainer is None:
        missing.append("shap_explainer")
    return missing


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/health")
def health():
    missing = _missing_artifacts_list()
    if missing:
        return jsonify({"status": "unavailable", "missing_artifacts": missing}), 503
    return jsonify({
        "status": "ready",
        "feature_count": len(FEATURE_COLUMNS),
        "shap_prewarm_seconds": round(shap_explainer.prewarm_seconds, 4),
    })


@app.route("/api/police-forces")
def police_forces():
    return jsonify(list(POLICE_FORCE_MAP.keys()))


@app.route("/api/hotspots-map")
def hotspots_map():
    html_path = ROOT / "results" / "figures" / "accident_hotspots_map.html"
    if html_path.exists():
        return send_from_directory(html_path.parent, html_path.name)
    return "<h3>Map not generated yet. Run `python -m src.train_full_system` first.</h3>", 404


@app.route("/api/ablation-study")
def ablation_study():
    csv_path = METRICS_DIR / "ablation_study.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        return jsonify({
            "evaluation_protocol": "Single stratified 60/20/20 split (sample_n=25,000 -> 15,000 train / 5,000 cal / 5,000 held-out test, seed=42, no post-accident leakage)",
            "rows": df.fillna("N/A").to_dict(orient="records"),
        })
    return jsonify({"error": "ablation_study.csv not found"}), 404


@app.route("/api/model-stats")
def model_stats():
    collapse_csv = METRICS_DIR / "baseline_collapse_proof.csv"
    benchmark_csv = METRICS_DIR / "benchmark_comparison.csv"
    ablation_csv = METRICS_DIR / "ablation_study.csv"
    conformal_json = METRICS_DIR / "conformal_coverage_summary.json"
    sig_json = METRICS_DIR / "significance_tests.json"

    payload = {
        "dataset": {
            "source": "UK Department for Transport (DfT) STATS19 / Kaggle devansodariya/road-accident-united-kingdom-uk-dataset (OGL v3.0)",
            "total_records": 1504150,
            "fatal_count": 19441,
            "fatal_percent": 1.29,
            "serious_count": 204504,
            "serious_percent": 13.60,
            "slight_count": 1280205,
            "slight_percent": 85.11,
        },
        "baseline_collapse": {
            "evaluation_protocol": "Single stratified 60/20/20 split (sample_n=25,000 -> 5,000 held-out test, seed=42, no leakage)",
            "rows": pd.read_csv(collapse_csv).fillna("N/A").to_dict(orient="records") if collapse_csv.exists() else [],
        },
        "cv_benchmark": {
            "evaluation_protocol": "Stratified 5-Fold Cross-Validation (sample_n=20,000, seed=42, mean +/- std, no leakage)",
            "rows": pd.read_csv(benchmark_csv).fillna("N/A").to_dict(orient="records") if benchmark_csv.exists() else [],
        },
        "ablation_study": {
            "evaluation_protocol": "Single stratified 60/20/20 split (sample_n=25,000 -> 5,000 held-out test, seed=42, no leakage)",
            "rows": pd.read_csv(ablation_csv).fillna("N/A").to_dict(orient="records") if ablation_csv.exists() else [],
        },
        "conformal_summary": json.loads(conformal_json.read_text()) if conformal_json.exists() else None,
        "significance_tests": json.loads(sig_json.read_text()) if sig_json.exists() else None,
    }
    return jsonify(payload)


@app.route("/api/predict", methods=["POST"])
def predict():
    missing = _missing_artifacts_list()
    if missing:
        return jsonify({
            "error": (
                f"Model artifacts unavailable ({', '.join(missing)}). "
                "Preset fallback predictions are disabled. Run `python -m src.train_full_system` "
                "after preparing outputs/cleaned_dataset.csv."
            ),
            "missing_artifacts": missing,
        }), 503

    try:
        data = request.get_json() or {}
        input_dict = {col: 0.0 for col in FEATURE_COLUMNS}

        # Prediction-time / at-crash inputs ONLY (post-crash leakage fields removed)
        input_dict["Police_Force"] = float(POLICE_FORCE_MAP.get(data.get("police_force"), 1))
        input_dict["Number_of_Vehicles"] = float(data.get("num_vehicles", 1))
        input_dict["Day_of_Week"] = float(data.get("day_of_week", 1))
        input_dict["1st_Road_Class"] = float(data.get("road_class_1", 3))
        input_dict["Speed_limit"] = float(data.get("speed_limit", 30))
        input_dict["2nd_Road_Class"] = float(data.get("road_class_2", 0))
        input_dict["Year"] = float(data.get("year", 2014))

        def set_flag(prefix, value):
            key = f"{prefix}{value}"
            if key in input_dict:
                input_dict[key] = 1.0

        set_flag("Road_Type_", data.get("road_type", "Single carriageway"))
        set_flag("Weather_Conditions_", data.get("weather", "Fine without high winds"))
        set_flag("Road_Surface_Conditions_", data.get("road_surface", "Normal"))
        set_flag("Light_Conditions_", data.get("light", "Daylight: Street light present"))
        set_flag("Junction_Control_", data.get("junction", "Giveway or uncontrolled"))
        set_flag("Pedestrian_Crossing-Human_Control_", data.get("ped_human", "None within 50 metres"))
        set_flag("Pedestrian_Crossing-Physical_Facilities_", data.get("ped_physical", "No physical crossing within 50 meters"))

        if data.get("urban_rural") == "Rural":
            if "Urban_or_Rural_Area_2" in input_dict:
                input_dict["Urban_or_Rural_Area_2"] = 1.0
        elif data.get("urban_rural") == "Unallocated":
            if "Urban_or_Rural_Area_3" in input_dict:
                input_dict["Urban_or_Rural_Area_3"] = 1.0

        sample = pd.DataFrame([input_dict])[FEATURE_COLUMNS].astype(float)
        sample_scaled_df = pd.DataFrame(scaler.transform(sample), columns=FEATURE_COLUMNS)

        proba = calibrated_model.predict_proba(sample_scaled_df)[0].tolist()

        cost_mat = get_ordinal_cost_matrix(power=2.0, fatal_penalty_multiplier=5.0)
        prediction = int(predict_minimum_expected_cost(np.array([proba]), cost_matrix=cost_mat)[0])

        raw_sets = conformal.predict_sets(sample_scaled_df)[0]
        label_conv = {1: "High", 2: "Medium", 3: "Low"}
        conformal_set = [label_conv[int(c)] for c in raw_sets]

        shap_result = shap_explainer.explain_instance(sample_scaled_df, sample.iloc[0], top_k=5)

        severity_map = {1: "High", 2: "Medium", 3: "Low"}
        full_titles = {
            1: "Fatal / High Severity Collision",
            2: "Serious / Medium Severity Collision",
            3: "Slight / Low Severity Incident",
        }
        actions = {
            1: "CRITICAL: Dispatch Level 1 Trauma Units and road closure protocols.",
            2: "URGENT: Dispatch medical response and traffic management patrol.",
            3: "ROUTINE: Local patrol verification; non-emergency recovery.",
        }

        return jsonify({
            "severity": prediction,
            "severity_label": severity_map[prediction],
            "severity_title": full_titles[prediction],
            "recommended_action": actions[prediction],
            "probabilities": {
                "High": round(proba[0] * 100, 1),
                "Medium": round(proba[1] * 100, 1),
                "Low": round(proba[2] * 100, 1),
            },
            "conformal_prediction_set": conformal_set,
            "conformal_coverage_target": "90.0% overall marginal target (not per-class)",
            "top_contributing_factors": shap_result["factors"],
            "shap_metadata": shap_result["metadata"],
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"[INFO] Starting enhanced decision-support server on port {port}")
    app.run(debug=False, host="0.0.0.0", port=port)
