"""
predict.py
22AIE304 Machine Learning Project: Road Accident Severity Prediction
Interactive predictor — prompts user for inputs and predicts severity.
"""

import joblib
import pandas as pd

# ── Load model ────────────────────────────────────────────────────────────────
model = joblib.load("models/random_forest_model.pkl")
#Model expects EXACT SAME columns used during training.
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

# ── Police force name → ID mapping ───────────────────────────────────────────
POLICE_FORCE_MAP = {
    "Metropolitan Police (London)": 1,
    "Cumbria": 3,
    "Lancashire": 4,
    "Merseyside": 5,
    "Greater Manchester": 6,
    "Cheshire": 7,
    "Northumbria": 10,
    "Durham": 11,
    "North Yorkshire": 16,
    "West Yorkshire": 17,
    "Humberside": 20,
    "South Yorkshire": 21,
    "Nottinghamshire": 22,
    "Lincolnshire": 23,
    "Derbyshire": 24,
    "Staffordshire": 30,
    "West Mercia": 31,
    "West Midlands": 32,
    "Warwickshire": 33,
    "Northamptonshire": 34,
    "Leicestershire": 35,
    "Cambridgeshire": 36,
    "Norfolk": 37,
    "Suffolk": 38,
    "Bedfordshire": 39,
    "Hertfordshire": 40,
    "Essex": 41,
    "Thames Valley": 42,
    "Hampshire": 43,
    "Surrey": 44,
    "Kent": 45,
    "Sussex": 46,
    "City of London": 47,
    "Devon and Cornwall": 48,
    "Avon and Somerset": 49,
    "Gloucestershire": 50,
    "Wiltshire": 51,
    "Strathclyde (Scotland)": 52,
    "Lothian and Borders (Scotland)": 53,
    "Central Scotland": 54,
    "Tayside (Scotland)": 55,
    "Grampian (Scotland)": 56,
    "Northern Ireland": 57,
    "Dyfed-Powys (Wales)": 58,
    "Gwent (Wales)": 59,
    "North Wales": 60,
}

 
def ask_int(prompt, min_val, max_val):      #Reusable input function.
    while True:
        try:
            val = int(input(prompt))
            if min_val <= val <= max_val:
                return val
            print(f"  Please enter a value between {min_val} and {max_val}.")
        except ValueError:
            print("  Invalid input. Please enter a whole number.")


def ask_choice(prompt, options):
    print(prompt)
    for i, opt in enumerate(options, 1):  #enumerate (Adds numbering.) #1.monday, 2.tuesday, etc.
        print(f"  {i}. {opt}")
    while True:
        try:
            choice = int(input("  Enter number: "))
            if 1 <= choice <= len(options):
                return options[choice - 1]
            print(f"  Please enter a number between 1 and {len(options)}.")
        except ValueError:
            print("  Invalid input. Please enter a number.")


def get_inputs():
    print("\n" + "=" * 55)
    print("   ACCIDENT SEVERITY PREDICTOR")
    print("   Enter the details of the accident below")
    print("=" * 55 + "\n")

    # ── Police Force ──────────────────────────────────────────
    police_force_name = ask_choice("Police Force (Region):", list(POLICE_FORCE_MAP.keys()))
    police_force      = POLICE_FORCE_MAP[police_force_name]

    # ── Numeric inputs ────────────────────────────────────────
    number_of_vehicles   = ask_int("\nNumber of Vehicles involved (1–30): ", 1, 30)
    number_of_casualties = ask_int("Number of Casualties (1–50): ", 1, 50)
    day_of_week          = ask_choice("\nDay of Week:",
                                      ['Sunday', 'Monday', 'Tuesday', 'Wednesday',
                                       'Thursday', 'Friday', 'Saturday'])
    day_of_week_id       = ['Sunday','Monday','Tuesday','Wednesday',
                             'Thursday','Friday','Saturday'].index(day_of_week) + 1

    road_class_options   = [
        '1 - Motorway', '2 - A(M) Road', '3 - A Road',
        '4 - B Road', '5 - C Road', '6 - Unclassified'
    ]
    first_road_class  = ask_choice("\n1st Road Class:", road_class_options)
    first_road_class  = int(first_road_class[0])

    speed_limit       = ask_choice("\nSpeed Limit (mph):",
                                   ['20', '30', '40', '50', '60', '70'])
    speed_limit       = int(speed_limit)

    second_road_class = ask_choice("\n2nd Road Class (0 if none):",
                                   ['0 - None'] + road_class_options)
    second_road_class = int(second_road_class[0])

    year = ask_int("\nYear of Accident (e.g. 2023): ", 2000, 2030)

    # ── Categorical inputs ────────────────────────────────────
    road_type_options = [
        'One way street', 'Roundabout', 'Single carriageway',
        'Slip road', 'Unknown'
    ]
    road_type_choice = ask_choice("\nRoad Type:", road_type_options)

    weather_options = [
        'Fine without high winds', 'Fog or mist', 'Other',
        'Raining with high winds', 'Raining without high winds',
        'Snowing with high winds', 'Snowing without high winds', 'Unknown'
    ]
    weather_choice = ask_choice("\nWeather Conditions:", weather_options)

    surface_options = [
        'Flood (Over 3cm of water)', 'Frost/Ice', 'Normal', 'Snow', 'Wet/Damp'
    ]
    surface_choice = ask_choice("\nRoad Surface Conditions:", surface_options)

    light_options = [
        'Darkness: Street lighting unknown',
        'Darkness: Street lights present and lit',
        'Darkness: Street lights present but unlit',
        'Daylight: Street light present'
    ]
    light_choice = ask_choice("\nLight Conditions:", light_options)

    urban_rural = ask_choice("\nArea Type:", ['Urban', 'Rural', 'Unallocated'])

    junction_options = [
        'Automatic traffic signal', 'Giveway or uncontrolled',
        'Stop Sign', 'Unknown', 'None'
    ]
    junction_choice = ask_choice("\nJunction Control:", junction_options)

    ped_human_options = [
        'Control by school crossing patrol',
        'None within 50 metres',
        'Unknown'
    ]
    ped_human_choice = ask_choice("\nPedestrian Crossing - Human Control:", ped_human_options)

    ped_physical_options = [
        'Footbridge or subway',
        'No physical crossing within 50 meters',
        'Pedestrian phase at traffic signal junction',
        'Unknown',
        'Zebra crossing',
        'non-junction pedestrian crossing'
    ]
    ped_physical_choice = ask_choice("\nPedestrian Crossing - Physical Facilities:", ped_physical_options)

    police_attended = ask_choice("\nDid Police Officer Attend Scene?", ['Yes', 'No'])

    # ── Build feature dict ────────────────────────────────────
    input_dict = {col: 0.0 for col in FEATURE_COLUMNS}

    input_dict['Police_Force']         = police_force
    input_dict['Number_of_Vehicles']   = number_of_vehicles
    input_dict['Number_of_Casualties'] = number_of_casualties
    input_dict['Day_of_Week']          = day_of_week_id
    input_dict['1st_Road_Class']       = first_road_class
    input_dict['Speed_limit']          = speed_limit
    input_dict['2nd_Road_Class']       = second_road_class
    input_dict['Year']                 = year

    key = f'Road_Type_{road_type_choice}'
    if key in input_dict:
        input_dict[key] = 1.0

    key = f'Weather_Conditions_{weather_choice}'
    if key in input_dict:
        input_dict[key] = 1.0

    key = f'Road_Surface_Conditions_{surface_choice}'
    if key in input_dict:
        input_dict[key] = 1.0

    key = f'Light_Conditions_{light_choice}'
    if key in input_dict:
        input_dict[key] = 1.0

    if urban_rural == 'Rural':
        input_dict['Urban_or_Rural_Area_2'] = 1.0
    elif urban_rural == 'Unallocated':
        input_dict['Urban_or_Rural_Area_3'] = 1.0

    if junction_choice != 'None':
        key = f'Junction_Control_{junction_choice}'
        if key in input_dict:
            input_dict[key] = 1.0

    key = f'Pedestrian_Crossing-Human_Control_{ped_human_choice}'
    if key in input_dict:
        input_dict[key] = 1.0

    key = f'Pedestrian_Crossing-Physical_Facilities_{ped_physical_choice}'
    if key in input_dict:
        input_dict[key] = 1.0

    if police_attended == 'Yes':
        input_dict['Did_Police_Officer_Attend_Scene_of_Accident_Yes'] = 1.0

    return input_dict, {
        'Region':       police_force_name,
        'Vehicles':     number_of_vehicles,
        'Casualties':   number_of_casualties,
        'Day':          day_of_week,
        'Speed Limit':  f"{speed_limit} mph",
        'Weather':      weather_choice,
        'Road Surface': surface_choice,
        'Light':        light_choice,
        'Area':         urban_rural,
        'Year':         year,
    }


def main():
    while True:
        input_dict, summary = get_inputs()
        sample = pd.DataFrame([input_dict])[FEATURE_COLUMNS].astype(float)

        prediction = model.predict(sample)[0]
        severity_map = {1: "HIGH   ⚠️  (Serious/Fatal)", 
                        2: "MEDIUM ⚡ (Slight-Serious)", 
                        3: "LOW    ✅ (Slight)"}

        print("\n" + "=" * 55)
        print("   ACCIDENT SUMMARY")
        print("=" * 55)
        for k, v in summary.items():
            print(f"  {k:<15}: {v}")
        print("=" * 55)
        print(f"  PREDICTED SEVERITY : {severity_map.get(prediction, 'Unknown')}")
        print("=" * 55)

        again = input("\nPredict another scenario? (yes/no): ").strip().lower()
        if again not in ('yes', 'y'):
            print("\nExiting predictor. Goodbye!")
            break


if __name__ == "__main__":
    main()