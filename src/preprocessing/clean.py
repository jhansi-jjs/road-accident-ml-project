"""
src/preprocessing/clean.py
Data ingestion, missing value imputation, and label-leakage audit for UK DfT accident data.
"""

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_CSV = ROOT / "outputs" / "cleaned_dataset.csv"
RAW_CSV = ROOT / "data" / "UK_Accident.csv"

# Post-crash operational response / outcome entanglement features
LEAKAGE_RISK_COLS = [
    "Did_Police_Officer_Attend_Scene_of_Accident",
    "Number_of_Casualties"
]

def audit_features(df: pd.DataFrame, strict_dispatch_only: bool = False) -> pd.DataFrame:
    """
    Performs label-leakage audit on tabular features.
    If strict_dispatch_only is True, drops downstream outcome-correlated operational features.
    """
    print("\n[LEAKAGE AUDIT] Auditing features for post-crash outcome entanglement...")
    for col in LEAKAGE_RISK_COLS:
        matching = [c for c in df.columns if col in c]
        for m in matching:
            if strict_dispatch_only:
                print(f"  [EXCLUDED (Strict Pre-Dispatch Mode)] Dropping potentially entangled feature: {m}")
                df = df.drop(columns=[m])
            else:
                print(f"  [INCLUDED (Benchmark Comparison Mode)] Retaining flagged feature with leakage warning: {m}")
    return df

def load_clean_data(strict_dispatch_only: bool = False, sample_n: int = None) -> pd.DataFrame:
    """
    Loads processed UK DfT dataset with validation and optional leakage filtering.
    If sample_n is specified, performs stratified sampling to ensure rapid experimentation.
    """
    if not PROCESSED_CSV.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at {PROCESSED_CSV}. Ensure outputs/cleaned_dataset.csv exists.")
    
    print(f"[INFO] Ingesting dataset from: {PROCESSED_CSV}")
    df = pd.read_csv(PROCESSED_CSV)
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
    df = load_clean_data(sample_n=10000)
    print(df["Accident_Severity"].value_counts(normalize=True))
