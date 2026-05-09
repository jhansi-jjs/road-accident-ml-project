"""
app.py — Flask backend for Road Accident Severity Prediction Web App
Run: python app.py
Then open: http://localhost:5000
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import pandas as pd
import os

app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)

# ── Load model ────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "models", "random_forest_model.pkl")

print(f"[INFO] Loading model from {MODEL_PATH} ...")
model = joblib.load(MODEL_PATH)
print("[INFO] Model loaded successfully!")

# ── Feature columns (exact order from training) ───────────────────────────────
FEATURE_COLUMNS = [
    'Police_Force', 'Number_of_Vehicles', 'Number_of_Casualties',
    'Day_of_Week', '1st_Road_Class', 'Speed_limit', '2nd_Road_Class', 'Year',
    'Road_Type_One way street', 'Road_Type_Roundabout',
    'Road_Type_Single carriageway', 'Road_Type_Slip road', 'Road_Type_Unknown',
    'Weather_Conditions_Fine without high winds',
    'Weather_Conditions_Fog or mist', 'Weather_Conditions_Other',
    'Weather_Conditions_Raining with high winds',
    'Weather_Conditions_Raining without high winds',
    'Weather_Conditions_Snowing with high winds',
    'Weather_Conditions_Snowing without high winds',
    'Weather_Conditions_Unknown',
    'Road_Surface_Conditions_Flood (Over 3cm of water)',
    'Road_Surface_Conditions_Frost/Ice', 'Road_Surface_Conditions_Normal',
    'Road_Surface_Conditions_Snow', 'Road_Surface_Conditions_Wet/Damp',
    'Light_Conditions_Darkness: Street lighting unknown',
    'Light_Conditions_Darkness: Street lights present and lit',
    'Light_Conditions_Darkness: Street lights present but unlit',
    'Light_Conditions_Daylight: Street light present',
    'Urban_or_Rural_Area_2', 'Urban_or_Rural_Area_3',
    'Junction_Control_Automatic traffic signal',
    'Junction_Control_Giveway or uncontrolled',
    'Junction_Control_Stop Sign', 'Junction_Control_Unknown',
    'Pedestrian_Crossing-Human_Control_Control by school crossing patrol',
    'Pedestrian_Crossing-Human_Control_None within 50 metres',
    'Pedestrian_Crossing-Human_Control_Unknown',
    'Pedestrian_Crossing-Physical_Facilities_Footbridge or subway',
    'Pedestrian_Crossing-Physical_Facilities_No physical crossing within 50 meters',
    'Pedestrian_Crossing-Physical_Facilities_Pedestrian phase at traffic signal junction',
    'Pedestrian_Crossing-Physical_Facilities_Unknown',
    'Pedestrian_Crossing-Physical_Facilities_Zebra crossing',
    'Pedestrian_Crossing-Physical_Facilities_non-junction pedestrian crossing',
    'Did_Police_Officer_Attend_Scene_of_Accident_Yes',
]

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

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/api/police-forces")
def police_forces():
    return jsonify(list(POLICE_FORCE_MAP.keys()))

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        input_dict = {col: 0.0 for col in FEATURE_COLUMNS}

        # Numeric
        input_dict['Police_Force']         = POLICE_FORCE_MAP.get(data['police_force'], 1)
        input_dict['Number_of_Vehicles']   = float(data['num_vehicles'])
        input_dict['Number_of_Casualties'] = float(data['num_casualties'])
        input_dict['Day_of_Week']          = float(data['day_of_week'])
        input_dict['1st_Road_Class']       = float(data['road_class_1'])
        input_dict['Speed_limit']          = float(data['speed_limit'])
        input_dict['2nd_Road_Class']       = float(data['road_class_2'])
        input_dict['Year']                 = float(data['year'])

        # One-hot categoricals
        def set_flag(prefix, value):
            key = f"{prefix}{value}"
            if key in input_dict:
                input_dict[key] = 1.0

        set_flag('Road_Type_', data['road_type'])
        set_flag('Weather_Conditions_', data['weather'])
        set_flag('Road_Surface_Conditions_', data['road_surface'])
        set_flag('Light_Conditions_', data['light'])
        set_flag('Junction_Control_', data['junction'])
        set_flag('Pedestrian_Crossing-Human_Control_', data['ped_human'])
        set_flag('Pedestrian_Crossing-Physical_Facilities_', data['ped_physical'])

        if data['urban_rural'] == 'Rural':
            input_dict['Urban_or_Rural_Area_2'] = 1.0
        elif data['urban_rural'] == 'Unallocated':
            input_dict['Urban_or_Rural_Area_3'] = 1.0

        if data['police_attended'] == 'Yes':
            input_dict['Did_Police_Officer_Attend_Scene_of_Accident_Yes'] = 1.0

        sample = pd.DataFrame([input_dict])[FEATURE_COLUMNS].astype(float)
        prediction = int(model.predict(sample)[0])
        proba = model.predict_proba(sample)[0].tolist()

        severity_map = {1: "High", 2: "Medium", 3: "Low"}
        return jsonify({
            "severity": prediction,
            "severity_label": severity_map[prediction],
            "probabilities": {
                "High": round(proba[0] * 100, 1),
                "Medium": round(proba[1] * 100, 1),
                "Low": round(proba[2] * 100, 1),
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/model-stats")
def model_stats():
    return jsonify({
        "models": [
            {"name": "Logistic Regression", "accuracy": 50.26, "precision": 79.67, "recall": 50.26, "f1": 59.97},
            {"name": "Decision Tree",       "accuracy": 83.38, "precision": 76.29, "recall": 83.38, "f1": 78.76},
            {"name": "Random Forest",       "accuracy": 84.80, "precision": 77.96, "recall": 84.80, "f1": 79.04},
            {"name": "SVM (LinearSVC)",     "accuracy": 82.59, "precision": 77.70, "recall": 82.59, "f1": 77.62},
        ],
        "dataset": {
            "total_records": 1504150,
            "features": 46,
            "classes": 3,
            "train_size": 1203320,
            "test_size": 300830,
        },
        "top_features": [
            {"name": "Police Force",      "importance": 0.2203},
            {"name": "Day of Week",       "importance": 0.1483},
            {"name": "Year",              "importance": 0.1434},
            {"name": "1st Road Class",    "importance": 0.0750},
            {"name": "No. of Vehicles",   "importance": 0.0535},
            {"name": "2nd Road Class",    "importance": 0.0467},
            {"name": "Speed Limit",       "importance": 0.0402},
            {"name": "No. of Casualties", "importance": 0.0329},
        ]
    })

if __name__ == "__main__":
    print("[INFO] Starting server at http://localhost:5000")
    print("[INFO] Open this URL in your browser or share on local network")
    app.run(debug=False, host="0.0.0.0", port=5000)
