"""
src/utils/logger.py
Structured experiment logging to results/experiment_log.csv for reproducible reporting.
"""

import os
import datetime
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
LOG_FILE = ROOT / "results" / "experiment_log.csv"

def log_experiment(model_name: str, 
                   imbalance_method: str, 
                   metrics: dict, 
                   hyperparameters: dict = None, 
                   notes: str = ""):
    """Logs an experiment run with timestamp, model, hyperparameters, and evaluation metrics."""
    os.makedirs(LOG_FILE.parent, exist_ok=True)
    
    entry = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": model_name,
        "imbalance_method": imbalance_method,
        "notes": notes,
        **{f"param_{k}": v for k, v in (hyperparameters or {}).items()},
        **metrics
    }
    
    df_entry = pd.DataFrame([entry])
    if LOG_FILE.exists():
        existing = pd.read_csv(LOG_FILE)
        combined = pd.concat([existing, df_entry], ignore_index=True)
        combined.to_csv(LOG_FILE, index=False)
    else:
        df_entry.to_csv(LOG_FILE, mode="w", header=True, index=False)
    print(f"[LOGGER] Logged experiment '{model_name}' -> {LOG_FILE}")
