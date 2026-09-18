"""
train_logistic_regression.py
22AIE304 Machine Learning Project: Road Accident Severity Prediction

Outputs:
  models/logistic_regression_model.pkl
  results/logistic_regression_confusion_matrix.png
"""

import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT          = Path(__file__).resolve().parent
PROCESSED_CSV = ROOT / "outputs" / "cleaned_dataset.csv"
MODEL_OUT     = ROOT / "models" / "logistic_regression_model.pkl"
RESULTS_DIR   = ROOT / "results"
CM_OUT        = RESULTS_DIR / "logistic_regression_confusion_matrix.png"

TARGET       = "Accident_Severity"
TEST_SIZE    = 0.2
RANDOM_STATE = 42


def load_data(): #load and preprocess dataset
    print(f"[INFO] Loading processed dataset: {PROCESSED_CSV}")
    df = pd.read_csv(PROCESSED_CSV)
    print(f"[INFO] Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")
                    #prints number of rows and columns in the loaded dataset
    X = df.drop(columns=[TARGET]) #Contains input features.
    y = df[TARGET]  #Contains labels.

    # Fix: encode leftover string columns
    str_cols = X.select_dtypes(include=['object', 'string']).columns.tolist()
    if str_cols:                                                     #Converts into Python list.
        print(f"[INFO] One-hot encoding leftover string columns: {str_cols}")
        X = pd.get_dummies(X, columns=str_cols, drop_first=True)

    X = X.astype(float)
    print(f"[INFO] Final feature matrix: {X.shape[0]:,} rows x {X.shape[1]} columns")
    return X, y #Sends processed features and target back.


def main():
    # 1. Load data
    X, y = load_data() #Calls preprocessing function.

    # 2. Train-test split
    print("\n[INFO] Splitting data (test_size=0.2, random_state=42) ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"[INFO] Train: {len(X_train):,} rows  |  Test: {len(X_test):,} rows")

    # 3. Train — Pipeline: scaler + LogisticRegression
    # LR needs scaled features. solver='saga' is fastest for large datasets.
    # max_iter=1000 ensures convergence.
    print("\n[INFO] Training Logistic Regression pipeline ...")
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("lr",     LogisticRegression(
                       solver="saga",  #supports multiclass classification
                       max_iter=1000,
                       random_state=RANDOM_STATE,
                       class_weight="balanced",
                       
                   )),
    ])

    t0 = time.time()
    pipeline.fit(X_train, y_train)  #learning happens.

#1. StandardScaler fits on training data
 #2. Features scaled
#3. Logistic Regression learns weights
#4. Decision boundary created

    elapsed = time.time() - t0
    print(f"[INFO] Training completed in {elapsed:.1f}s")

    # 4. Evaluate
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n[RESULT] Test Accuracy: {acc:.4f}  ({acc * 100:.2f}%)")
    print("\n[RESULT] Classification Report:")
    print(classification_report(
        y_test, y_pred,
        labels=[1, 2, 3],
        target_names=["High(1)", "Medium(2)", "Low(3)"],
        zero_division=0,
    ))

    # 5. Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=[1, 2, 3])
    RESULTS_DIR.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(                                 #Visualizes confusion matrix.
        cm, annot=True, fmt="d", cmap="Purples",
        xticklabels=["High(1)", "Medium(2)", "Low(3)"],
        yticklabels=["High(1)", "Medium(2)", "Low(3)"],
        ax=ax,
    )
    ax.set_title("Logistic Regression — Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    fig.savefig(CM_OUT, dpi=150)
    plt.close(fig)
    print(f"\n[SAVED] Confusion matrix  -> {CM_OUT}")

    # 6. Save model
    MODEL_OUT.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_OUT)
    print(f"[SAVED] Model             -> {MODEL_OUT}")


if __name__ == "__main__":
    main()