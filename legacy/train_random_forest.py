"""
train_random_forest.py
Member 2 — Random Forest Model (Primary / Best Model)
22AIE304 Machine Learning Project: Road Accident Severity Prediction

Uses SMOTE to fix severe class imbalance (High severity = only 1% of data).
Without SMOTE the model predicts Low for almost everything.

Outputs:
  models/random_forest_model.pkl
  results/random_forest_confusion_matrix.png
"""

import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT          = Path(__file__).resolve().parent
PROCESSED_CSV = ROOT / "outputs" / "cleaned_dataset.csv"
RAW_CSV       = ROOT / "data" / "UK_Accident.csv"
MODEL_OUT     = ROOT / "models" / "random_forest_model.pkl"
RESULTS_DIR   = ROOT / "results"
CM_OUT        = RESULTS_DIR / "random_forest_confusion_matrix.png"

TARGET       = "Accident_Severity"
TEST_SIZE    = 0.2
RANDOM_STATE = 42
TUNE_SAMPLE_FRAC = 0.20


def load_data():
    if PROCESSED_CSV.exists():
        print(f"[INFO] Loading processed dataset: {PROCESSED_CSV}")
        df = pd.read_csv(PROCESSED_CSV)
        print(f"[INFO] Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")
        X = df.drop(columns=[TARGET])
        y = df[TARGET]

        str_cols = X.select_dtypes(include=['object', 'string']).columns.tolist()
        if str_cols:
            print(f"[INFO] One-hot encoding leftover string columns: {str_cols}")
            X = pd.get_dummies(X, columns=str_cols, drop_first=True)

        X = X.astype(float)
        print(f"[INFO] Final feature matrix: {X.shape[0]:,} rows x {X.shape[1]} columns")
        return X, y

    if not RAW_CSV.exists():
        print("[ERROR] Neither processed nor raw CSV found.")
        sys.exit(1)


def main():
    # 1. Load data
    X, y = load_data()

    # 2. Train-test split BEFORE SMOTE
    # CRITICAL: SMOTE is applied ONLY on training data
    # Test data must remain original/real — never oversample test data
    # If we apply SMOTE before split, test data gets synthetic samples
    # which gives falsely high accuracy (data leakage)
    print("\n[INFO] Splitting data (test_size=0.2, random_state=42) ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        stratify=y  # ensures all 3 classes represented in both sets
    )
    print(f"[INFO] Train: {len(X_train):,} rows  |  Test: {len(X_test):,} rows")
    print(f"[INFO] Train class distribution BEFORE SMOTE:")
    print(y_train.value_counts().sort_index())

    # 3. Apply SMOTE on training data only
    # SMOTE = Synthetic Minority Oversampling Technique
    # For each minority class sample, it finds K nearest neighbors
    # and creates NEW synthetic samples along the line between them
    # This is different from just duplicating — it creates realistic new data
    #
    # sampling_strategy='not majority' means:
    #   - Leave Low (majority) as is
    #   - Oversample High and Medium to match Low count
    print("\n[INFO] Applying SMOTE to balance training classes ...")
    print("[INFO] This may take several minutes on large data ...")

    # Use a 20% sample for SMOTE to save memory and time
    # Then train final model on SMOTE-balanced full data
    from sklearn.model_selection import train_test_split as tts
    X_smote_in, _, y_smote_in, _ = tts(
        X_train, y_train,
        train_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    smote = SMOTE(
        sampling_strategy='not majority',  # balance minority classes
        random_state=RANDOM_STATE,
        k_neighbors=5,  # use 5 nearest neighbors to create synthetic samples
    )

    t_smote = time.time()
    X_resampled, y_resampled = smote.fit_resample(X_smote_in, y_smote_in)
    print(f"[INFO] SMOTE completed in {time.time()-t_smote:.1f}s")
    print(f"[INFO] Class distribution AFTER SMOTE:")
    print(pd.Series(y_resampled).value_counts().sort_index())

    # 4. Hyperparameter search on SMOTE-balanced data
    param_dist = {
        "n_estimators":      [100, 200, 300],
        "max_depth":         [10, 20, 30, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf":  [1, 2, 4],
        "max_features":      ["sqrt", "log2"],
        "class_weight":      ["balanced"],  # extra safety on top of SMOTE
    }

    print("\n[INFO] Starting RandomizedSearchCV on SMOTE-balanced data ...")

    search = RandomizedSearchCV(
        estimator=RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        param_distributions=param_dist,
        n_iter=20,
        scoring="f1_macro",   # macro F1 — treats all classes equally
        # weighted F1 was biased toward Low class
        # macro F1 gives equal weight to High, Medium, Low
        cv=3,
        n_jobs=1,
        verbose=1,
        random_state=RANDOM_STATE,
        refit=True,
    )

    t0 = time.time()
    search.fit(X_resampled, y_resampled)
    tune_elapsed = time.time() - t0

    best_params = search.best_params_
    print(f"\n[INFO] Tuning completed in {tune_elapsed:.1f}s")
    print(f"[INFO] Best parameters  : {best_params}")
    print(f"[INFO] Best CV F1 score : {search.best_score_:.4f}")

    # 5. Refit best model on FULL SMOTE-balanced training data
    print(f"\n[INFO] Refitting on full SMOTE-balanced training set ...")

    # Apply SMOTE on full training data for final model
    smote_full = SMOTE(
        sampling_strategy='not majority',
        random_state=RANDOM_STATE,
        k_neighbors=5,
    )
    print("[INFO] Applying SMOTE on full training data (this takes longer) ...")
    t_s2 = time.time()
    X_full_res, y_full_res = smote_full.fit_resample(X_train, y_train)
    print(f"[INFO] Full SMOTE done in {time.time()-t_s2:.1f}s")
    print(f"[INFO] Full resampled size: {len(X_full_res):,} rows")
    print(f"[INFO] Full class distribution:")
    print(pd.Series(y_full_res).value_counts().sort_index())

    best_model = RandomForestClassifier(
        **best_params,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    t1 = time.time()
    best_model.fit(X_full_res, y_full_res)
    refit_elapsed = time.time() - t1
    print(f"[INFO] Refit completed in {refit_elapsed:.1f}s")

    # 6. Evaluate on ORIGINAL test set (no SMOTE on test)
    y_pred = best_model.predict(X_test)

    acc         = accuracy_score(y_test, y_pred)
    f1_macro    = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")

    print(f"\n{'='*55}")
    print(f"  RANDOM FOREST + SMOTE — TEST SET RESULTS")
    print(f"{'='*55}")
    print(f"  Accuracy          : {acc:.4f}  ({acc * 100:.2f}%)")
    print(f"  Macro F1          : {f1_macro:.4f}")
    print(f"  Weighted F1       : {f1_weighted:.4f}")
    print(f"{'='*55}")
    print("\n[RESULT] Classification Report:")
    print(classification_report(
        y_test, y_pred,
        labels=[1, 2, 3],
        target_names=["High(1)", "Medium(2)", "Low(3)"],
        zero_division=0,
    ))

    # 7. Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=[1, 2, 3])
    RESULTS_DIR.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Greens",
        xticklabels=["High(1)", "Medium(2)", "Low(3)"],
        yticklabels=["High(1)", "Medium(2)", "Low(3)"],
        ax=ax,
    )
    ax.set_title("Random Forest + SMOTE — Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    fig.savefig(CM_OUT, dpi=150)
    plt.close(fig)
    print(f"\n[SAVED] Confusion matrix -> {CM_OUT}")

    # 8. Save model
    MODEL_OUT.parent.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL_OUT)
    print(f"[SAVED] Model            -> {MODEL_OUT}")

    print(f"\n[INFO] Total runtime: {tune_elapsed + refit_elapsed:.1f}s")


if __name__ == "__main__":
    main()