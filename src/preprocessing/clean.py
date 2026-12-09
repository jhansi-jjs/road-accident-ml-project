"""
src/preprocessing/clean.py
Data ingestion, raw UK DfT STATS19 cleaning, missing value imputation,
and label-leakage audit for UK DfT road accident data.

Usage:
  1. Prepare real dataset from Kaggle (data/UK_Accident.csv -> outputs/cleaned_dataset.csv):
       python -m src.preprocessing.clean --prepare
  2. Generate synthetic smoke-test data (SMOKE TEST ONLY, NOT FOR REPORTED RESULTS):
       python -m src.preprocessing.clean --smoke-test
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_CSV = ROOT / "outputs" / "cleaned_dataset.csv"
SMOKE_TEST_CSV = ROOT / "outputs" / "smoke_test_dataset.csv"
RAW_CSV = ROOT / "data" / "UK_Accident.csv"

# Post-crash operational response / outcome entanglement features.
# These variables are only finalized AFTER the crash outcome occurs and MUST
# be excluded from prediction-time modeling to avoid label leakage.
LEAKAGE_RISK_COLS = [
    "Did_Police_Officer_Attend_Scene_of_Accident",
    "Number_of_Casualties"
]

RAW_DROP_COLS = [
    "Unnamed: 0",
    "Accident_Index",
    "Location_Easting_OSGR",
    "Location_Northing_OSGR",
    "Longitude",
    "Latitude",
    "LSOA_of_Accident_Location",
    "Special_Conditions_at_Site",
    "Carriageway_Hazards",
    "Date",
    "Time",
    "Local_Authority_(District)",
    "Local_Authority_(Highway)",
    "1st_Road_Number",
    "2nd_Road_Number",
]

ONEHOT_CLEAN_COLS = [
    "Road_Type",
    "Weather_Conditions",
    "Road_Surface_Conditions",
    "Light_Conditions",
    "Urban_or_Rural_Area",
]


def clean_raw_dataset(raw_path: Path = RAW_CSV, output_path: Path = PROCESSED_CSV) -> Path:
    """
    Reproducibly prepares outputs/cleaned_dataset.csv from raw Kaggle data/UK_Accident.csv.
    Matches the verified schema expected by all evaluation, training, and serving pipelines.
    """
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_path}.\n"
            "Download 'Road Accident (United Kingdom (UK)) Dataset' (UK_Accident.csv) from Kaggle:\n"
            "  https://www.kaggle.com/datasets/devansodariya/road-accident-united-kingdom-uk-dataset\n"
            "Place UK_Accident.csv inside data/ and re-run `python -m src.preprocessing.clean --prepare`.\n"
            "See docs/dataset_setup.md for full instructions."
        )

    print(f"[PREPARE] Reading raw UK DfT dataset from {raw_path} ...")
    df = pd.read_csv(raw_path, low_memory=False)
    print(f"[PREPARE] Raw rows: {len(df):,}, columns: {len(df.columns)}")

    df = df.drop(columns=RAW_DROP_COLS, errors="ignore")
    df = df.fillna("Unknown")

    present_cat = [c for c in ONEHOT_CLEAN_COLS if c in df.columns]
    df_encoded = pd.get_dummies(df, columns=present_cat, drop_first=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_encoded.to_csv(output_path, index=False)
    print(f"[PREPARE] Saved cleaned dataset ({len(df_encoded):,} rows x {len(df_encoded.columns)} cols) -> {output_path}")
    return output_path


def generate_smoke_test_sample(
    output_path: Path = SMOKE_TEST_CSV,
    n_rows: int = 1200,
    seed: int = 42,
) -> Path:
    """
    SMOKE TEST ONLY — SYNTHETIC DATA, NOT FOR REPORTED RESULTS.

    Generates a small synthetic schema-compatible CSV strictly for CI / code-path
    smoke tests when the real Kaggle CSV is unavailable. Output is written to
    outputs/smoke_test_dataset.csv (never outputs/cleaned_dataset.csv).
    """
    print("\n" + "!" * 76)
    print("WARNING: SMOKE TEST ONLY — GENERATING SYNTHETIC DATA (NOT FOR REPORTED RESULTS)")
    print("!" * 76)
    rng = np.random.default_rng(seed)

    y = rng.choice([1, 2, 3], size=n_rows, p=[0.015, 0.135, 0.85])
    df = pd.DataFrame({
        "Police_Force": rng.integers(1, 61, size=n_rows),
        "Accident_Severity": y,
        "Number_of_Vehicles": rng.integers(1, 5, size=n_rows),
        "Day_of_Week": rng.integers(1, 8, size=n_rows),
        "1st_Road_Class": rng.integers(1, 7, size=n_rows),
        "Speed_limit": rng.choice([20, 30, 40, 50, 60, 70], size=n_rows),
        "Junction_Control": rng.choice(
            ["Giveway or uncontrolled", "Automatic traffic signal", "Stop Sign", "Unknown"],
            size=n_rows,
        ),
        "2nd_Road_Class": rng.integers(0, 7, size=n_rows),
        "Pedestrian_Crossing-Human_Control": rng.choice(
            ["None within 50 metres", "Control by school crossing patrol", "Unknown"],
            size=n_rows,
        ),
        "Pedestrian_Crossing-Physical_Facilities": rng.choice(
            [
                "No physical crossing within 50 meters",
                "Pedestrian phase at traffic signal junction",
                "Zebra crossing",
            ],
            size=n_rows,
        ),
        "Year": rng.integers(2005, 2015, size=n_rows),
        "Road_Type_One way street": rng.integers(0, 2, size=n_rows),
        "Road_Type_Roundabout": rng.integers(0, 2, size=n_rows),
        "Road_Type_Single carriageway": rng.integers(0, 2, size=n_rows),
        "Road_Type_Slip road": rng.integers(0, 2, size=n_rows),
        "Road_Type_Unknown": rng.integers(0, 2, size=n_rows),
        "Weather_Conditions_Fine without high winds": rng.integers(0, 2, size=n_rows),
        "Weather_Conditions_Fog or mist": rng.integers(0, 2, size=n_rows),
        "Weather_Conditions_Other": rng.integers(0, 2, size=n_rows),
        "Weather_Conditions_Raining with high winds": rng.integers(0, 2, size=n_rows),
        "Weather_Conditions_Raining without high winds": rng.integers(0, 2, size=n_rows),
        "Weather_Conditions_Snowing with high winds": rng.integers(0, 2, size=n_rows),
        "Weather_Conditions_Snowing without high winds": rng.integers(0, 2, size=n_rows),
        "Weather_Conditions_Unknown": rng.integers(0, 2, size=n_rows),
        "Road_Surface_Conditions_Flood (Over 3cm of water)": rng.integers(0, 2, size=n_rows),
        "Road_Surface_Conditions_Frost/Ice": rng.integers(0, 2, size=n_rows),
        "Road_Surface_Conditions_Normal": rng.integers(0, 2, size=n_rows),
        "Road_Surface_Conditions_Snow": rng.integers(0, 2, size=n_rows),
        "Road_Surface_Conditions_Wet/Damp": rng.integers(0, 2, size=n_rows),
        "Light_Conditions_Darkness: Street lighting unknown": rng.integers(0, 2, size=n_rows),
        "Light_Conditions_Darkness: Street lights present and lit": rng.integers(0, 2, size=n_rows),
        "Light_Conditions_Darkness: Street lights present but unlit": rng.integers(0, 2, size=n_rows),
        "Light_Conditions_Daylight: Street light present": rng.integers(0, 2, size=n_rows),
        "Urban_or_Rural_Area_2": rng.integers(0, 2, size=n_rows),
        "Urban_or_Rural_Area_3": rng.integers(0, 2, size=n_rows),
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[SMOKE TEST ONLY] Synthetic dataset saved -> {output_path} ({n_rows} rows). NOT FOR REPORTED RESULTS.")
    return output_path


def audit_features(df: pd.DataFrame, strict_dispatch_only: bool = True) -> pd.DataFrame:
    """
    Performs label-leakage audit on tabular features.
    By default (strict_dispatch_only=True), drops post-crash outcome/response columns
    not known at collision prediction time (casualty counts, police attendance).
    """
    print("\n[LEAKAGE AUDIT] Auditing features for post-crash outcome entanglement...")
    for col in LEAKAGE_RISK_COLS:
        matching = [c for c in df.columns if col in c]
        for m in matching:
            if strict_dispatch_only:
                print(f"  [EXCLUDED (Strict Prediction-Time Mode)] Dropping post-crash leakage feature: {m}")
                df = df.drop(columns=[m])
            else:
                print(f"  [INCLUDED (Leaky Benchmark Mode)] Retaining flagged feature with leakage warning: {m}")
    return df


def load_clean_data(
    strict_dispatch_only: bool = True,
    sample_n: int = None,
    data_path: Path = None,
) -> pd.DataFrame:
    """
    Loads processed UK DfT dataset with validation and strict leakage filtering.
    If outputs/cleaned_dataset.csv is missing but data/UK_Accident.csv exists, prepares it automatically.
    If sample_n is specified, performs stratified sampling to ensure rapid experimentation.
    """
    target_csv = data_path if data_path is not None else PROCESSED_CSV
    if not target_csv.exists():
        if data_path is None and RAW_CSV.exists():
            print(f"[INFO] {PROCESSED_CSV} not found, building from raw {RAW_CSV} ...")
            clean_raw_dataset(RAW_CSV, PROCESSED_CSV)
        else:
            raise FileNotFoundError(
                f"Cleaned dataset not found at {target_csv}.\n"
                "To prepare the real dataset:\n"
                "  1. Download UK_Accident.csv from https://www.kaggle.com/datasets/devansodariya/road-accident-united-kingdom-uk-dataset\n"
                "  2. Save it to data/UK_Accident.csv\n"
                "  3. Run: python -m src.preprocessing.clean --prepare\n"
                "See docs/dataset_setup.md for detailed setup instructions."
            )

    if target_csv.resolve() == SMOKE_TEST_CSV.resolve():
        print("[WARNING] Running on SYNTHETIC SMOKE TEST dataset — SMOKE TEST ONLY, NOT FOR REPORTED RESULTS.")

    print(f"[INFO] Ingesting dataset from: {target_csv}")
    df = pd.read_csv(target_csv)
    print(f"[INFO] Raw records loaded: {len(df):,} rows, {len(df.columns)} columns")

    # Audit leakage features
    df = audit_features(df, strict_dispatch_only=strict_dispatch_only)

    # Validate target column
    if "Accident_Severity" not in df.columns:
        raise ValueError("Target 'Accident_Severity' missing from dataset.")

    df["Accident_Severity"] = df["Accident_Severity"].astype(int)

    if sample_n and sample_n < len(df):
        from sklearn.model_selection import train_test_split
        print(f"[INFO] Applying stratified sampling for efficient research cycle: {sample_n:,} records")
        df, _ = train_test_split(
            df, train_size=sample_n, stratify=df["Accident_Severity"], random_state=42
        )
        df = df.reset_index(drop=True)
        print(f"[INFO] Stratified sample: {len(df):,} records")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UK DfT dataset cleaning & leakage audit CLI.")
    parser.add_argument("--prepare", action="store_true", help="Clean raw data/UK_Accident.csv into outputs/cleaned_dataset.csv")
    parser.add_argument("--smoke-test", action="store_true", help="Generate synthetic smoke-test CSV (SMOKE TEST ONLY, NOT FOR REPORTED RESULTS)")
    args = parser.parse_args()

    if args.prepare:
        clean_raw_dataset()
    elif args.smoke_test:
        generate_smoke_test_sample()
    else:
        df = load_clean_data(sample_n=10000)
        print(df["Accident_Severity"].value_counts(normalize=True))
