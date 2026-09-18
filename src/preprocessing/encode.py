"""
src/preprocessing/encode.py
Feature encoding, standardization, 60/20/20 stratified train/cal/test split, and K-Fold generation.
"""

from typing import Tuple, Generator
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from src.utils.seed import set_global_seed

TARGET = "Accident_Severity"

def preprocess_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separates X and y, one-hot encodes any leftover categorical columns consistently.
    """
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)
    
    str_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    if str_cols:
        X = pd.get_dummies(X, columns=str_cols, drop_first=True)
        
    X = X.astype(float)
    return X, y

def get_three_way_split(X: pd.DataFrame, 
                        y: pd.Series, 
                        seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, StandardScaler]:
    """
    Splits data into a strict 60/20/20 Train / Calibration / Test split stratified on severity.
    StandardScaler is fitted ONLY on the train split to prevent data leakage.
    """
    set_global_seed(seed)
    
    # First split: 60% Train, 40% Temp (Calibration + Test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=seed
    )
    
    # Second split: 40% Temp divided evenly into 20% Calibration, 20% Test
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )
    
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
    X_cal_scaled = pd.DataFrame(scaler.transform(X_cal), columns=X.columns, index=X_cal.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)
    
    print(f"[INFO] 60/20/20 Split generated:")
    print(f"  Train:       {len(X_train):,} rows ({len(X_train)/len(X):.1%}) | Fatal count: {(y_train == 1).sum():,}")
    print(f"  Calibration: {len(X_cal):,} rows ({len(X_cal)/len(X):.1%}) | Fatal count: {(y_cal == 1).sum():,}")
    print(f"  Test:        {len(X_test):,} rows ({len(X_test)/len(X):.1%}) | Fatal count: {(y_test == 1).sum():,}")
    
    return X_train_scaled, X_cal_scaled, X_test_scaled, y_train, y_cal, y_test, scaler

def get_stratified_kfolds(X: pd.DataFrame, 
                          y: pd.Series, 
                          n_splits: int = 5, 
                          seed: int = 42) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
    """
    Generates 5-fold stratified cross-validation splits preserving the rare Fatal class proportion.
    """
    set_global_seed(seed)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return skf.split(X, y)
